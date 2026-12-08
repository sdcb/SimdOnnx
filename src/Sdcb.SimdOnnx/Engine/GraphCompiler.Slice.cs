using System.Runtime.CompilerServices;

namespace Sdcb.SimdOnnx.Engine;

internal static partial class GraphCompiler
{
    private sealed partial class Compiler
    {
        /// <summary>
        /// CPU plans (after <see cref="FuseConcat"/>, before arena planning): a Slice whose output is one contiguous
        /// range of its input's storage (every non-1 output dim dense in the input, e.g. the per-level value chunks
        /// of deformable attention, [1, 13125, 8, 32] → [1, 10000, 8, 32]) becomes a view: its output buffer is
        /// planned as a sub-range of the input buffer (same map as the in-place concat inputs) and the node goes.
        /// Only when nothing writes either buffer afterwards (no in-place op on the input, no other writer of the
        /// output) and neither is a graph input / output. Pure memory layout: results are bit-identical.
        /// SIMDONNX_NOFUSE_SLICE=1 disables it (A/B).
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static Dictionary<int, (int parent, int off)>? FuseSliceViews(List<ExecNode> nodes, List<CValue> values,
            List<int> bufSize, int[] inputValues, int[] outputValues, Dictionary<int, (int parent, int off)>? sub)
        {
            if (!nodes.Any(n => n.Op == ExecOp.Slice)) return sub;
            var ioBufs = new HashSet<int>();
            foreach (int v in inputValues) if (values[v].Buf >= 0) ioBufs.Add(values[v].Buf);
            foreach (int v in outputValues) if (values[v].Buf >= 0) ioBufs.Add(values[v].Buf);
            // buffer -> writing node indices (ascending); buffers holding strided views
            var writers = new Dictionary<int, List<int>>();
            for (int j = 0; j < nodes.Count; j++)
                foreach (int v in nodes[j].Out)
                {
                    int b = values[v].Buf;
                    if (b < 0) continue;
                    if (!writers.TryGetValue(b, out var l)) writers[b] = l = new List<int>(1);
                    if (l.Count == 0 || l[^1] != j) l.Add(j);
                }
            var strided = new HashSet<int>();
            foreach (CValue v in values) if (v.Buf >= 0 && v.RowStride > 0) strided.Add(v.Buf);
            var parents = new HashSet<int>();
            if (sub is not null) foreach (var s in sub.Values) parents.Add(s.parent);
            var dead = new bool[nodes.Count];
            bool any = false;
            for (int si = 0; si < nodes.Count; si++)
            {
                ExecNode n = nodes[si];
                if (n.Op != ExecOp.Slice || n.Ext is not null || n.P is not SliceP p || n.In.Length != 1 || n.Out.Length != 1) continue;
                CValue x = values[n.In[0]], o = values[n.Out[0]];
                int xb = x.Buf, ob = o.Buf;
                if (xb < 0 || ob < 0 || xb == ob || ioBufs.Contains(xb) || ioBufs.Contains(ob) || strided.Contains(xb)
                    || strided.Contains(ob) || x.DType != o.DType || o.ElementCount == 0 || bufSize[ob] != o.ElementCount
                    || (sub is not null && sub.ContainsKey(ob)) || parents.Contains(ob)) continue;
                if (!writers.TryGetValue(ob, out var ow) || ow.Count != 1 || ow[0] != si) continue;
                if (writers.TryGetValue(xb, out var xw) && xw[^1] > si) continue;
                if (ContiguousSlice(x.PhysShape, o.PhysShape, p) is not long off || off + o.ElementCount > bufSize[xb]) continue;
                (sub ??= new())[ob] = (xb, checked((int)off));
                parents.Add(xb);
                dead[si] = any = true;
            }
            if (!any) return sub;
            int w = 0;
            for (int i = 0; i < nodes.Count; i++)
                if (!dead[i]) nodes[w++] = nodes[i];
            nodes.RemoveRange(w, nodes.Count - w);
            return sub;
        }

        /// <summary>Element offset of the slice in its (dense) input when the output is one contiguous run of
        /// it (as <see cref="Kernels.Ops.Slice"/> addresses it: physical axes, normalized starts), else null.</summary>
        internal static long? ContiguousSlice(int[] inShape, int[] outShape, SliceP p)
        {
            int rank = inShape.Length;
            if (outShape.Length != rank) return null;
            var start = new int[rank];
            var step = new int[rank];
            Array.Fill(step, 1);
            for (int i = 0; i < p.Axes.Length; i++)
            {
                if ((uint)p.Axes[i] >= (uint)rank) return null;
                start[p.Axes[i]] = p.Starts[i];
                step[p.Axes[i]] = p.Steps[i];
            }
            long off = 0, inStr = 1, expect = 1;
            for (int d = rank - 1; d >= 0; d--)
            {
                if (start[d] < 0 || (outShape[d] > 0 && start[d] + (long)(outShape[d] - 1) * step[d] >= inShape[d])) return null;
                off += start[d] * inStr;
                if (outShape[d] != 1)
                {
                    if ((long)step[d] * inStr != expect) return null;
                    expect *= outShape[d];
                }
                inStr *= inShape[d];
            }
            return off;
        }
    }
}
