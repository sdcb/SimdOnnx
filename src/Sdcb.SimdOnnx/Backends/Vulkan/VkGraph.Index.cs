using Sdcb.SimdOnnx.Engine;
using CK = Sdcb.SimdOnnx.Engine.ConstKind;

namespace Sdcb.SimdOnnx.Backends.Vulkan;

// Runtime index ops on Vulkan (topk, gather_el, gather_ax, gathernd, argmax, onehot shaders). Every operand is in
// the logical layout (LayoutPlanner); index operands are fp32 buffers (a constant one is packed CK.F32, a runtime
// one makes the plan RuntimeIntegers, so the whole graph runs with fp32 storage).
internal sealed partial class VkGraphModel
{
    /// <summary>Largest K the topk shader sorts in shared memory.</summary>
    internal const int MaxTopK = 1024;

    private static long Prod(int[] s, int from, int to)
    {
        long p = 1;
        for (int i = from; i < to; i++) p *= s[i];
        return p;
    }

    private static uint[] Pad6(IEnumerable<long> v)
    {
        uint[] r = new uint[6];
        int i = 0;
        foreach (long x in v) r[i++] = checked((uint)x);
        for (; i < 6; i++) r[i] = 1;
        return r;
    }

    /// <summary>Index-op operands that must be packed fp32 when constant.</summary>
    internal static IEnumerable<(int v, bool f32)> IndexConsts(ExecNode n) => n.Op switch
    {
        ExecOp.GatherElements or ExecOp.Gather or ExecOp.GatherND => [(n.In[0], false), (n.In[1], true)],
        ExecOp.ScatterElements or ExecOp.ScatterND => [(n.In[0], false), (n.In[1], true), (n.In[2], false)],
        ExecOp.OneHot => [(n.In[0], true)],
        _ => [(n.In[0], false)],
    };

    private void EmitIndex(ExecNode n, List<VkDispatch> output)
    {
        CValue[] V = _plan.Values;
        CValue o = V[n.Out[0]];
        uint total = checked((uint)o.ElementCount);
        if (total == 0) return;
        (uint gx, uint gy) = G2(total);
        switch (n.Op)
        {
            case ExecOp.TopK:
            {
                var p = (TopKP)n.P!;
                int[] s = V[n.In[0]].Shape;
                long inner = Prod(s, p.Axis + 1, s.Length), rows = Prod(s, 0, p.Axis) * inner;
                if (p.K > MaxTopK) throw new NotSupportedException($"Vulkan TopK: K = {p.K} > {MaxTopK}.");
                if (rows > 65535) throw new NotSupportedException($"Vulkan TopK: {rows} rows.");
                uint kp = 1;
                while (kp < p.K) kp <<= 1;
                output.Add(Dispatch(n, "topk", [Bind(n.In[0]), Bind(n.Out[0])],
                    PcOf((uint)s[p.Axis], (uint)p.K, (uint)inner, kp, p.Largest ? 1u : 0u), (uint)rows));
                break;
            }
            case ExecOp.GatherElements or ExecOp.ScatterElements:
            {
                var p = (IndexP)n.P!;
                bool scatter = n.Op == ExecOp.ScatterElements;
                int[] ds = V[n.In[0]].Shape, iShape = V[n.In[1]].Shape;
                if (ds.Length > 6) throw new NotSupportedException($"Vulkan {n.Op}: rank {ds.Length} > 6.");
                long[] st = Kernels.IndexOps.Strides(ds);
                uint[] sh = Pad6(iShape.Select(d => (long)d)), str = Pad6(st);
                uint count = checked((uint)V[n.In[1]].ElementCount);
                if (scatter) output.Add(Dispatch(n, "unary", [Bind(n.In[0], CK.Raw), Bind(n.Out[0])], PcOf(total, 4), G(total)));
                if (count == 0) break;
                (uint sx, uint sy) = G2(count);
                var pc = new List<uint> { count, (uint)iShape.Length, (uint)p.Axis, (uint)ds[p.Axis] };
                pc.AddRange(sh); pc.AddRange(str); pc.Add(scatter ? 1u : 0u);
                output.Add(Dispatch(n, "gather_el",
                    [Bind(scatter ? n.In[2] : n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])], PcOf([.. pc]), sx, sy));
                break;
            }
            case ExecOp.Gather:
            {
                var p = (IndexP)n.P!;
                int[] ds = V[n.In[0]].Shape;
                long inner = Prod(ds, p.Axis + 1, ds.Length);
                output.Add(Dispatch(n, "gather_ax", [Bind(n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])],
                    PcOf(total, (uint)Math.Max(V[n.In[1]].ElementCount, 1), (uint)inner, (uint)ds[p.Axis]), gx, gy));
                break;
            }
            case ExecOp.GatherND or ExecOp.ScatterND:
            {
                var p = (IndexP)n.P!;
                bool scatter = n.Op == ExecOp.ScatterND;
                int[] ds = V[n.In[0]].Shape, iShape = V[n.In[1]].Shape;
                int m = iShape[^1], b = p.BatchDims;
                long slice = Prod(ds, b + m, ds.Length), tuples = Prod(iShape, 0, iShape.Length - 1);
                long batches = Prod(iShape, 0, b), perBatch = batches == 0 ? 1 : Math.Max(tuples / batches, 1);
                long[] st = Kernels.IndexOps.Strides(ds);
                if (scatter) output.Add(Dispatch(n, "unary", [Bind(n.In[0], CK.Raw), Bind(n.Out[0])], PcOf(total, 4), G(total)));
                uint count = checked((uint)(tuples * slice));
                if (count == 0) break;
                (uint sx, uint sy) = G2(count);
                var pc = new List<uint> { count, (uint)slice, (uint)m, (uint)perBatch, (uint)Prod(ds, b, ds.Length), scatter ? 1u : 0u };
                pc.AddRange(Pad6(ds.Skip(b).Take(m).Select(d => (long)d)));
                pc.AddRange(Pad6(st.Skip(b).Take(m)));
                output.Add(Dispatch(n, "gathernd",
                    [Bind(scatter ? n.In[2] : n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])], PcOf([.. pc]), sx, sy));
                break;
            }
            case ExecOp.ArgMax:
            {
                var p = (ArgP)n.P!;
                int[] s = V[n.In[0]].Shape;
                long inner = Prod(s, p.Axis + 1, s.Length);
                output.Add(Dispatch(n, "argmax", [Bind(n.In[0]), Bind(n.Out[0])],
                    PcOf(total, (uint)s[p.Axis], (uint)inner, p.Max ? 1u : 0u, p.SelectLast ? 1u : 0u), gx, gy));
                break;
            }
            case ExecOp.OneHot:
            {
                var p = (OneHotP)n.P!;
                long inner = Prod(o.Shape, p.Axis + 1, o.Shape.Length);
                output.Add(Dispatch(n, "onehot", [Bind(n.In[0], CK.F32), Bind(n.Out[0])],
                    PcOfF([total, (uint)p.Depth, (uint)inner], p.Off, p.On), gx, gy));
                break;
            }
            default:
                throw new NotSupportedException($"Vulkan: ExecOp {n.Op} is not an index op.");
        }
    }
}
