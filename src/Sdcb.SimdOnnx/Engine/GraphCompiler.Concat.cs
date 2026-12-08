using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Engine;

internal static partial class GraphCompiler
{
    private sealed partial class Compiler
    {
        /// <summary>Narrowest concat input a 1x1 conv reads in place: every input is a K block of its own, and a
        /// block of a few channels costs a partial-sum reload + store for a handful of FMAs.</summary>
        internal const int MinConcatSegment = 8;

        /// <summary>
        /// CPU NHWC plans (after layout planning, before arena planning): removes Concat copies.
        /// <list type="bullet">
        /// <item>Channel concat read only by 1x1 convs (CSP / ELAN / HGNet blocks): never materialized. Each conv
        /// gets the inputs (<see cref="ConvP.ConcatIn"/>) and its GEMM reads the K blocks from them in place
        /// (<see cref="GemmSchedule.TryRunSegments"/>); the inputs may have other readers.</item>
        /// <item>Concat along the outermost non-1 storage dim (a contiguous slab per input): an input with a single
        /// writer and no buffer of its own beyond the value is planned as a sub-range of the output buffer
        /// (returned map: buffer → (parent buffer, element offset)), so its producer writes it in place;
        /// <see cref="ConcatP.InPlace"/> marks it and the Concat node goes when every input is in place.</item>
        /// </list>
        /// Pure memory layout: the results are bit-identical. SIMDONNX_NOFUSE_CONCAT=1 disables it (A/B).
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static Dictionary<int, (int parent, int off)>? FuseConcat(List<ExecNode> nodes, List<CValue> values,
            List<int> bufSize, int[] inputValues, int[] outputValues)
        {
            if (!nodes.Any(n => n.Op == ExecOp.Concat)) return null;
            var ioBufs = new HashSet<int>();
            foreach (int v in inputValues) if (values[v].Buf >= 0) ioBufs.Add(values[v].Buf);
            foreach (int v in outputValues) if (values[v].Buf >= 0) ioBufs.Add(values[v].Buf);
            // buffer -> reading nodes (by In or param operand) and writing nodes
            var readers = new Dictionary<int, List<int>>();
            var writers = new Dictionary<int, List<int>>();
            static void Note(Dictionary<int, List<int>> d, int b, int j)
            {
                if (b < 0) return;
                if (!d.TryGetValue(b, out var l)) d[b] = l = new List<int>(2);
                if (l.Count == 0 || l[^1] != j) l.Add(j);
            }
            for (int j = 0; j < nodes.Count; j++)
            {
                ExecNode m = nodes[j];
                foreach (int v in m.In) Note(readers, values[v].Buf, j);
                foreach (int v in m.ParamRefs()) Note(readers, values[v].Buf, j);
                foreach (int v in m.Out) Note(writers, values[v].Buf, j);
            }
            var dead = new bool[nodes.Count];
            bool segments = GemmSchedule.SegmentsSupported;
            Dictionary<int, (int, int)>? sub = null;
            for (int ci = 0; ci < nodes.Count; ci++)
            {
                ExecNode c = nodes[ci];
                if (c.Op != ExecOp.Concat || c.Out.Length != 1 || c.P is not ConcatP cp) continue;
                int o = c.Out[0], ob = values[o].Buf;
                if (ob < 0 || ioBufs.Contains(ob) || !writers.TryGetValue(ob, out var ow) || ow.Count != 1) continue;
                if (segments && TryConcatInto1x1(nodes, values, readers, c, ci))
                {
                    // the output buffer is never written nor read: no value keeps it
                    foreach (CValue v in values) if (v.Buf == ob) v.Buf = -1;
                    dead[ci] = true;
                    continue;
                }
                if (TrySlabInPlace(values, bufSize, ioBufs, writers, c, ci, cp, sub ??= new()) && cp.InPlace!.All(x => x))
                    dead[ci] = true;
                else if (TryChannelSlices(nodes, values, bufSize, ioBufs, readers, writers, c, ci, cp, sub)
                    && cp.InPlace!.All(x => x))
                    dead[ci] = true;
            }
            int w = 0;
            for (int i = 0; i < nodes.Count; i++)
                if (!dead[i]) nodes[w++] = nodes[i];
            nodes.RemoveRange(w, nodes.Count - w);
            return sub is { Count: > 0 } ? sub : null;
        }

        /// <summary>Channel concat (NHWC) whose every reader is a plain 1x1 conv on it: the convs read the inputs.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool TryConcatInto1x1(List<ExecNode> nodes, List<CValue> values, Dictionary<int, List<int>> readers,
            ExecNode c, int ci)
        {
            CValue o = values[c.Out[0]];
            int ob = o.Buf;
            if (!IsNhwcStorage(o) || (o.Layout ?? Layout.Identity(4))[((ConcatP)c.P!).Axis] != 1) return false;
            foreach (int v in c.In)
            {
                CValue x = values[v];
                if (x.Buf < 0 || x.Buf == ob || x.DType != o.DType || !IsNhwcStorage(x) || x.Shape[1] < MinConcatSegment
                    || x.Shape[0] != o.Shape[0] || x.Shape[2] != o.Shape[2] || x.Shape[3] != o.Shape[3]) return false;
            }
            if (!readers.TryGetValue(ob, out var rs) || rs.Count == 0) return false;
            foreach (int ri in rs)
            {
                ExecNode r = nodes[ri];
                if (ri <= ci || r.Op != ExecOp.Conv || r.Ext is not null || r.P is not ConvP p || p.ConcatIn is not null
                    || p.Pool is not null || p.Group != 1 || p.Kernel is not [1, 1] || p.Strides is not [1, 1]
                    || p.Pads.Any(x => x != 0) || r.In.Length != 2 || values[r.In[1]].Floats is null) return false;
                CValue x = values[r.In[0]];
                if (x.Buf != ob || !x.Shape.AsSpan().SequenceEqual(o.Shape) || !IsNhwcStorage(x)) return false;
                foreach (int pv in r.ParamRefs()) if (values[pv].Buf == ob) return false;
            }
            foreach (int ri in rs) ((ConvP)nodes[ri].P!).ConcatIn = (int[])c.In.Clone();
            return true;
        }

        /// <summary>
        /// Channel concat (NHWC, one image): an input whose only reader is the concat and whose single producer
        /// can store with a pixel stride (direct / Winograd conv, max pool, resize without addend, another channel concat)
        /// becomes a strided view of the output (<see cref="CValue.RowStride"/>): its producer writes its channel
        /// slice in place. Views inside the input (a nested concat) are rebased. True when any input moved.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool TryChannelSlices(List<ExecNode> nodes, List<CValue> values, List<int> bufSize, HashSet<int> ioBufs,
            Dictionary<int, List<int>> readers, Dictionary<int, List<int>> writers, ExecNode c, int ci, ConcatP cp,
            Dictionary<int, (int, int)> sub)
        {
            CValue o = values[c.Out[0]];
            int ob = o.Buf;
            if (!IsNhwcStorage(o) || o.Shape[0] != 1 || o.RowStride != 0 || (o.Layout ?? Layout.Identity(4))[cp.Axis] != 1
                || sub.ContainsKey(ob)) return false;
            int total = o.Shape[1];
            bool any = false;
            bool[] inPlace = cp.InPlace ?? new bool[c.In.Length];
            for (int k = 0, c0 = 0; k < c.In.Length; c0 += values[c.In[k]].Shape[1], k++)
            {
                if (inPlace[k]) continue;
                CValue x = values[c.In[k]];
                int xb = x.Buf;
                if (xb < 0 || xb == ob || ioBufs.Contains(xb) || sub.ContainsKey(xb) || x.DType != o.DType || x.RowStride != 0
                    || !IsNhwcStorage(x) || x.Shape[0] != 1 || x.Shape[2] != o.Shape[2] || x.Shape[3] != o.Shape[3]
                    || bufSize[xb] != x.ElementCount) continue;
                if (!readers.TryGetValue(xb, out var xr) || xr.Count != 1 || xr[0] != ci) continue;
                if (!writers.TryGetValue(xb, out var xw) || xw.Count != 1 || xw[0] >= ci || !StridedProducer(nodes[xw[0]], values, xb)) continue;
                bool dup = false;
                for (int j = 0; j < c.In.Length; j++) dup |= j != k && values[c.In[j]].Buf == xb;
                if (dup) continue;
                // slab sub-ranges of xb (an in-place slab concat into it) would lose their parent
                bool parent = false;
                foreach (var s in sub.Values) parent |= s.Item1 == xb;
                if (parent) continue;
                // every value on xb (the producer's output, its aliases, views a nested concat planned inside it)
                // moves into the output at channel c0
                foreach (CValue v in values)
                {
                    if (v.Buf != xb) continue;
                    v.Buf = ob;
                    v.ViewOffset = c0 + (v.RowStride > 0 ? v.ViewOffset : 0);
                    v.RowStride = total;
                }
                inPlace[k] = any = true;
            }
            if (!any) return false;
            cp.InPlace = inPlace;
            return true;
        }

        /// <summary>Node <paramref name="w"/> (the single writer of buffer <paramref name="xb"/>) has a kernel that stores
        /// its NHWC output with a pixel stride (see Session.ExecNhwc), and reads nothing on <paramref name="xb"/>.</summary>
        private static bool StridedProducer(ExecNode w, List<CValue> values, int xb)
        {
            if (w.Ext is not null || w.Out.Length != 1 || values[w.Out[0]].Buf != xb || !IsNhwcStorage(values[w.Out[0]])) return false;
            // (a nested concat's in-place inputs already live in xb: it skips them)
            bool[]? done = (w.P as ConcatP)?.InPlace;
            for (int k = 0; k < w.In.Length; k++)
                if (values[w.In[k]].Buf == xb && !(done is not null && done[k])) return false;
            switch (w.Op)
            {
                case ExecOp.MaxPool:
                    return w.In.Length == 1 && IsNhwcStorage(values[w.In[0]]);
                case ExecOp.ResizeBilinear or ExecOp.ResizeNearest:
                    return w.In.Length == 1 && IsNhwcStorage(values[w.In[0]]);
                case ExecOp.Conv when w.P is ConvP p:
                {
                    if (p.AddValue >= 0 || p.PostAdd >= 0 || p.ConcatIn is not null || w.In.Length != 2 || !IsNhwcStorage(values[w.In[0]])) return false;
                    int[] ws = values[w.In[1]].Shape;
                    return ws.Length == 4 && values[w.In[1]].Floats is not null && Nhwc.StridedConvPath(p);
                }
                case ExecOp.Concat when w.P is ConcatP wp:
                    // a channel concat (its own in-place inputs are rebased with it); not one holding slab sub-ranges
                    return (values[w.Out[0]].Layout ?? Layout.Identity(4))[wp.Axis] == 1
                        && w.In.All(v => values[v].Buf >= 0);
                default:
                    return false;
            }
        }

        /// <summary>Rank-4 value stored channels-last (equivalently, up to size-1 dims).</summary>
        private static bool IsNhwcStorage(CValue v) =>
            v.Shape.Length == 4 && Layout.Equivalent(v.Shape, v.Layout ?? Layout.Identity(4), Layout.Nhwc);

        /// <summary>Concat whose storage rows before the axis are all 1: each eligible input buffer becomes a
        /// sub-range of the output buffer. True when the node was considered (InPlace set).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool TrySlabInPlace(List<CValue> values, List<int> bufSize, HashSet<int> ioBufs,
            Dictionary<int, List<int>> writers, ExecNode c, int ci, ConcatP cp, Dictionary<int, (int, int)> sub)
        {
            CValue o = values[c.Out[0]];
            int ob = o.Buf;
            int[] po = o.PhysShape, lo = o.Layout ?? Layout.Identity(o.Shape.Length);
            if (cp.Axis < 0 || cp.Axis >= po.Length) return false;
            for (int d = 0; d < cp.Axis; d++) if (po[d] != 1) return false;
            if (bufSize[ob] != o.ElementCount) return false;
            bool any = false;
            var inPlace = new bool[c.In.Length];
            long off = 0;
            for (int k = 0; k < c.In.Length; k++)
            {
                CValue x = values[c.In[k]];
                int xb = x.Buf;
                long count = x.ElementCount;
                bool ok = xb >= 0 && xb != ob && !ioBufs.Contains(xb) && !sub.ContainsKey(xb) && x.DType == o.DType
                    && x.Shape.Length == o.Shape.Length && bufSize[xb] == count && count > 0
                    && writers.TryGetValue(xb, out var xw) && xw.Count == 1 && xw[0] < ci
                    && Layout.Equivalent(x.Shape, x.Layout ?? Layout.Identity(x.Shape.Length), lo);
                for (int j = 0; ok && j < k; j++) ok = values[c.In[j]].Buf != xb;
                for (int d = 0; ok && d < x.Shape.Length; d++)
                    ok = d == lo[cp.Axis] || x.Shape[d] == o.Shape[d];
                if (ok && off + count <= int.MaxValue)
                {
                    sub[xb] = (ob, (int)off);
                    inPlace[k] = any = true;
                }
                off += count;
            }
            if (!any) return false;
            cp.InPlace = inPlace;
            return true;
        }
    }
}
