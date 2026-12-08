using System.Runtime.CompilerServices;

namespace Sdcb.SimdOnnx.Engine;

internal static partial class GraphCompiler
{
    private sealed partial class Compiler
    {
        /// <summary>
        /// CPU NHWC plans (after layout planning, before <see cref="FuseConcat"/>): y = act(conv1x1(x)) + s, a residual
        /// added after the activation (CSP / HGNet / RT-DETR neck blocks: conv → act → Add(·, skip)), becomes the conv
        /// with <see cref="ConvP.PostAdd"/> = s writing y directly: its GEMM adds s per finished output block while the
        /// block is in cache, and the separate pass over three full tensors goes. Only when the conv output has no other
        /// reader, s is complete before the conv (and not written afterwards), and y does not share a buffer with s or
        /// the conv's inputs. The same fp32 add per element: results are bit-identical.
        /// SIMDONNX_NOFUSE_POSTADD=1 disables it (A/B).
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FusePostAdd(List<ExecNode> nodes, List<CValue> values)
        {
            if (!nodes.Any(n => n.Op == ExecOp.Elementwise)) return;
            var writers = new Dictionary<int, List<int>>();
            var readers = new Dictionary<int, List<int>>();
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
            bool any = false;
            for (int ei = 0; ei < nodes.Count; ei++)
            {
                ExecNode e = nodes[ei];
                if (e.Op != ExecOp.Elementwise || e.Ext is not null || e.P is not EwP { Op: EwOp.Add, Act: ActivationKind.None }
                    || e.In.Length != 2 || e.Out.Length != 1 || e.In[0] == e.In[1]) continue;
                // the later of two eligible 1x1 convs (the other operand must be complete before it)
                int best = -1, bestCi = -1;
                // by buffer: the Add may read a view (Reshape / Identity alias) of the conv output
                for (int k = 0; k < 2; k++)
                    if (values[e.In[k]].Buf is >= 0 and int kb && writers.TryGetValue(kb, out var kw) && kw.Count == 1
                        && kw[0] is int ci && ci > bestCi && !dead[ci]
                        && PostAddable(nodes, values, readers, writers, e, ei, k, ci))
                        (best, bestCi) = (k, ci);
                if (best < 0) continue;
                ExecNode c = nodes[bestCi];
                ((ConvP)c.P!).PostAdd = e.In[1 - best];
                c.Out[0] = e.Out[0];
                dead[ei] = any = true;
                // the conv now writes y: later candidates see it as y's writer
                int yb = values[e.Out[0]].Buf;
                writers[yb] = [bestCi];
            }
            if (!any) return;
            int w = 0;
            for (int i = 0; i < nodes.Count; i++)
                if (!dead[i]) nodes[w++] = nodes[i];
            nodes.RemoveRange(w, nodes.Count - w);
        }

        private static bool PostAddable(List<ExecNode> nodes, List<CValue> values, Dictionary<int, List<int>> readers,
            Dictionary<int, List<int>> writers, ExecNode e, int ei, int k, int ci)
        {
            ExecNode c = nodes[ci];
            if (ci >= ei || c.Op != ExecOp.Conv || c.Ext is not null || c.P is not ConvP p || c.Out.Length != 1
                || p.Pool is not null || p.PostAdd >= 0 || p.Group != 1 || p.Kernel is not [1, 1] || p.Strides is not [1, 1]
                || p.Dilations.Any(d => d != 1) || p.Pads.Any(x => x != 0)) return false;
            CValue cv = values[e.In[k]], co = values[c.Out[0]], s = values[e.In[1 - k]], y = values[e.Out[0]];
            int cb = cv.Buf, sb = s.Buf, yb = y.Buf;
            if (cb < 0 || co.Buf != cb || sb < 0 || yb < 0 || sb == cb || sb == yb) return false;
            foreach (CValue v in (CValue[])[cv, co, s, y])
                if (v.RowStride != 0 || v.Floats is not null || !IsNhwcStorage(v) || !v.Shape.AsSpan().SequenceEqual(y.Shape)
                    || !(v.Layout ?? Layout.Identity(4)).AsSpan().SequenceEqual(y.Layout ?? Layout.Identity(4))) return false;
            // the conv output: written by the conv only, read by the Add only
            if (!writers.TryGetValue(cb, out var cw) || cw.Count != 1 || cw[0] != ci) return false;
            if (!readers.TryGetValue(cb, out var cr) || cr.Count != 1 || cr[0] != ei) return false;
            // the skip: complete before the conv and not overwritten until the Add
            if (writers.TryGetValue(sb, out var sw) && sw[^1] >= ci) return false;
            // y: the Add's own buffer (or the conv output's), never one the conv reads
            if (!writers.TryGetValue(yb, out var yw) || !(yw.Count == 1 && yw[0] == ei || yb == cb && yw.Count == 2 && yw[1] == ei)) return false;
            foreach (int v in c.In) if (values[v].Buf == yb) return false;
            foreach (int v in c.ParamRefs()) if (values[v].Buf == yb) return false;
            return true;
        }
    }
}
