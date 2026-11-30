using Sdcb.SimdOnnx.Engine;
using CK = Sdcb.SimdOnnx.Engine.ConstKind;

namespace Sdcb.SimdOnnx.Backends.Metal;

// Runtime index ops on Metal (Shaders/index.metal). Every operand is in the logical layout; index operands are fp32
// buffers (a constant one is packed CK.F32). Each kernel is instantiated for half (_h) and float (_f) data;
// IndexKernel picks the one matching the graph's activation storage (plans with runtime integers run on the fp32
// library, where half is float anyway).
internal sealed partial class MtlGraphModel
{
    /// <summary>Largest K the topk kernel sorts in threadgroup memory.</summary>
    internal const int MaxTopK = 1024;

    /// <summary>The index kernel build for this graph's activation storage (fp16: _h, fp32: _f).</summary>
    private string IndexKernel(string name) => name + (Es == 2 ? "_h" : "_f");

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

    private IEnumerable<MtlDispatch> EmitIndex(ExecNode n)
    {
        CValue[] V = _plan.Values;
        CValue o = V[n.Out[0]];
        uint total = checked((uint)o.ElementCount);
        if (total == 0) yield break;
        // the unary copy of the graph's storage build (the fp32 library is the same MSL with half -> float)
        MtlDispatch Copy(int from) => Dispatch(n, "unary", [Bind(from, CK.Raw), Bind(n.Out[0])], PcOf(total, 4), G(total));
        switch (n.Op)
        {
            case ExecOp.TopK:
            {
                var p = (TopKP)n.P!;
                int[] s = V[n.In[0]].Shape;
                long inner = Prod(s, p.Axis + 1, s.Length), rows = Prod(s, 0, p.Axis) * inner;
                if (p.K > MaxTopK) throw new NotSupportedException($"Metal TopK: K = {p.K} > {MaxTopK}.");
                uint kp = 1;
                while (kp < p.K) kp <<= 1;
                yield return Dispatch(n, IndexKernel("topk"), [Bind(n.In[0]), Bind(n.Out[0])],
                    PcOf((uint)s[p.Axis], (uint)p.K, (uint)inner, kp, p.Largest ? 1u : 0u), checked((uint)rows));
                break;
            }
            case ExecOp.GatherElements or ExecOp.ScatterElements:
            {
                var p = (IndexP)n.P!;
                bool scatter = n.Op == ExecOp.ScatterElements;
                int[] ds = V[n.In[0]].Shape, iShape = V[n.In[1]].Shape;
                if (ds.Length > 6) throw new NotSupportedException($"Metal {n.Op}: rank {ds.Length} > 6.");
                uint count = checked((uint)V[n.In[1]].ElementCount);
                if (scatter) yield return Copy(n.In[0]);
                if (count == 0) break;
                var pc = new List<uint> { count, (uint)iShape.Length, (uint)p.Axis, (uint)ds[p.Axis] };
                pc.AddRange(Pad6(iShape.Select(d => (long)d)));
                pc.AddRange(Pad6(Kernels.IndexOps.Strides(ds)));
                pc.Add(scatter ? 1u : 0u);
                yield return Dispatch(n, IndexKernel("gather_el"),
                    [Bind(scatter ? n.In[2] : n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])], PcOf([.. pc]), G(count));
                break;
            }
            case ExecOp.Gather:
            {
                var p = (IndexP)n.P!;
                int[] ds = V[n.In[0]].Shape;
                yield return Dispatch(n, IndexKernel("gather_ax"), [Bind(n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])],
                    PcOf(total, (uint)Math.Max(V[n.In[1]].ElementCount, 1), (uint)Prod(ds, p.Axis + 1, ds.Length), (uint)ds[p.Axis]),
                    G(total));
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
                if (scatter) yield return Copy(n.In[0]);
                uint count = checked((uint)(tuples * slice));
                if (count == 0) break;
                var pc = new List<uint> { count, (uint)slice, (uint)m, (uint)perBatch, (uint)Prod(ds, b, ds.Length), scatter ? 1u : 0u };
                pc.AddRange(Pad6(ds.Skip(b).Take(m).Select(d => (long)d)));
                pc.AddRange(Pad6(Kernels.IndexOps.Strides(ds).Skip(b).Take(m)));
                yield return Dispatch(n, IndexKernel("gathernd"),
                    [Bind(scatter ? n.In[2] : n.In[0], CK.Raw), Bind(n.In[1], CK.F32), Bind(n.Out[0])], PcOf([.. pc]), G(count));
                break;
            }
            case ExecOp.ArgMax:
            {
                var p = (ArgP)n.P!;
                int[] s = V[n.In[0]].Shape;
                yield return Dispatch(n, IndexKernel("argmax"), [Bind(n.In[0]), Bind(n.Out[0])],
                    PcOf(total, (uint)s[p.Axis], (uint)Prod(s, p.Axis + 1, s.Length), p.Max ? 1u : 0u, p.SelectLast ? 1u : 0u), G(total));
                break;
            }
            case ExecOp.OneHot:
            {
                var p = (OneHotP)n.P!;
                yield return Dispatch(n, IndexKernel("onehot"), [Bind(n.In[0], CK.F32), Bind(n.Out[0])],
                    PcOfF([total, (uint)p.Depth, (uint)Prod(o.Shape, p.Axis + 1, o.Shape.Length)], p.Off, p.On), G(total));
                break;
            }
            default:
                throw new NotSupportedException($"Metal: ExecOp {n.Op} is not an index op.");
        }
    }
}
