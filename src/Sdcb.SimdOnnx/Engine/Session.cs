using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sdcb.SimdOnnx.Kernels;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

/// <summary>
/// A reusable inference session over a compiled <see cref="ExecPlan"/>.
/// Not thread-safe; create one per thread or serialize externally.
/// </summary>
internal sealed unsafe class InferenceSession : IDisposable
{
    private readonly ExecPlan _plan;
    // native so Dispose frees it deterministically: multi-GB LOH arenas of evicted
    // sessions otherwise pile up until a (rare, on big-RAM hosts) gen2 GC
    private nint _arena;
    private readonly long _arenaBytes;
    private readonly bool _ownsArena;
    private readonly int[] _offsets;
    private readonly long[] _nodeTicks;
    private readonly int _inputValue, _outputValue;

    public InferenceSession(CompiledModel model) : this(model.Plan) { }

    internal InferenceSession(ExecPlan plan) : this(plan, 0) { }

    /// <summary>
    /// Session over <paramref name="plan"/>. With <paramref name="arena"/> = 0 the session owns a
    /// fresh zeroed native arena; otherwise it borrows the caller's arena (at least
    /// ArenaFloats floats; contents need not be zero — every buffer is written before it is
    /// read), which outlives the session and is never freed by it.
    /// </summary>
    internal InferenceSession(ExecPlan plan, nint arena)
    {
        KernelStatics.EnsureInitialized();
        PreJit.Start();
        _plan = plan;
        _arenaBytes = (long)plan.ArenaFloats * sizeof(float);
        if (arena == 0)
        {
            // calloc: large blocks come straight from fresh OS pages (already zero, faulted in lazily
            // by the parallel kernels) instead of a single-threaded multi-GB memset up front
            _arena = (nint)NativeMemory.AllocZeroed((nuint)Math.Max(_arenaBytes, 64));
            _ownsArena = true;
            if (_arenaBytes > 0) GC.AddMemoryPressure(_arenaBytes);
        }
        else _arena = arena;
        _offsets = plan.BufOffset;
        _inputValue = plan.InputValue;
        _outputValue = plan.OutputValue;
        _nodeTicks = new long[plan.Nodes.Length];
        CpuKernels.Pack(plan, null);
        // loop bodies up front (own arenas, packed with the outer plan): none of it lands in the first run
        foreach (ExecNode n in plan.Nodes)
            if (n.P is LoopP { Body: { } bp }) (_bodies ??= new())[n] = new InferenceSession(bp);
    }
    /// <summary>Input tensor shape (e.g. [1,3,H,W]).</summary>
    public int[] InputShape => _plan.Values[_inputValue].Shape;
    /// <summary>Intra-op thread budget of <see cref="Run"/> (0 = process default).</summary>
    public int Threads { get; set; }
    internal ExecPlan Plan => _plan;
    public int[] OutputShape => GetOutputShape(0);

    /// <summary>The writable input window inside the arena (NCHW float).</summary>
    public Span<float> Input => GetSpan(_inputValue);
    /// <summary>Number of graph inputs (<see cref="GetInput(int)"/>).</summary>
    public int InputCount => _plan.Inputs.Length;
    /// <summary>The writable window of graph input <paramref name="index"/> (graph order; 0 is <see cref="Input"/>).</summary>
    public Span<float> GetInput(int index) => GetSpan(_plan.Inputs[index]);
    /// <summary>Logical shape of graph input <paramref name="index"/>.</summary>
    public int[] GetInputShape(int index) => _plan.Values[_plan.Inputs[index]].Shape;
    /// <summary>Name of graph input <paramref name="index"/>.</summary>
    public string GetInputName(int index) => _plan.Values[_plan.Inputs[index]].Name;
    /// <summary>The output tensor after <see cref="Run"/>.</summary>
    public ReadOnlySpan<float> Output => GetOutput(0);
    /// <summary>Number of graph outputs (<see cref="GetOutput(int)"/>).</summary>
    public int OutputCount => _plan.Outputs.Length;
    /// <summary>Graph output <paramref name="index"/> (graph order; 0 is <see cref="Output"/>) after <see cref="Run"/>.</summary>
    public ReadOnlySpan<float> GetOutput(int index)
    {
        Span<float> s = GetSpan(_plan.Outputs[index]);
        if (_plan.OutputDyn is null || _loops is null) return s;
        long n = 1;
        foreach (int d in GetOutputShape(index)) n *= d;
        return s[..checked((int)n)];
    }
    /// <summary>Logical shape of graph output <paramref name="index"/> (after <see cref="Run"/> for an output whose
    /// extent a loop decides).</summary>
    public int[] GetOutputShape(int index) => _plan.OutputDyn is not null && _loops is { } l
        ? l.OutputShape(_plan, index) : _plan.Values[_plan.Outputs[index]].Shape;
    /// <summary>Name of graph output <paramref name="index"/>.</summary>
    public string GetOutputName(int index) => _plan.OutputName(index);

    /// <summary>(n, h, t|s, d) strided view of an arena value (see <see cref="AttentionP"/>): logical axis dims[j]
    /// (-1: size 1), axis <paramref name="fix"/> (if >= 0) pinned to <paramref name="fixIndex"/>, any layout.</summary>
    private AttnView AttnViewOf(int valueId, int[] dims, int fix, int fixIndex)
    {
        CValue v = _plan.Values[valueId];
        long S(int j) => dims[j] < 0 ? 0 : AxisStride(v, dims[j]);
        float* p = Arena + _offsets[v.Buf] + (v.RowStride > 0 ? v.ViewOffset : 0) + (fix < 0 ? 0 : fixIndex * AxisStride(v, fix));
        return new AttnView(p, S(0), S(1), S(2), S(3));
    }

    /// <summary>Element stride of logical <paramref name="axis"/> in <paramref name="v"/>'s storage (any layout; a
    /// strided channel slice keeps its pixels <see cref="CValue.RowStride"/> apart).</summary>
    internal static long AxisStride(CValue v, int axis)
    {
        int[] l = v.Layout ?? Layout.Identity(v.Shape.Length), ps = v.PhysShape;
        long st = 1;
        for (int j = ps.Length - 1; j >= 0 && l[j] != axis; j--)
            st = j == ps.Length - 1 && v.RowStride > 0 ? v.RowStride : st * ps[j];
        return st;
    }

    private static readonly int[] s_attnOut4 = [0, 1, 2, 3], s_attnOut3 = [-1, 0, 1, 2];

    public Span<float> GetSpan(int valueId)
    {
        CValue v = _plan.Values[valueId];
        if (v.Buf >= 0 && v.RowStride > 0)
        {
            // strided channel slice: pixel 0 .. the last pixel's channels
            int c = v.Shape[(v.Layout ?? Layout.Identity(v.Shape.Length))[^1]];
            long px = v.ElementCount / c;
            return new Span<float>(Arena + _offsets[v.Buf] + v.ViewOffset, checked((int)((px - 1) * v.RowStride + c)));
        }
        if (v.Buf >= 0)
            return new Span<float>(Arena + _offsets[v.Buf], checked((int)v.ElementCount));
        if (v.Floats != null) return v.Floats;
        throw new InvalidOperationException($"Value '{v.Name}' has no float storage.");
    }

    public ReadOnlySpan<float> GetIn(int valueId)
    {
        if (valueId < 0) return ReadOnlySpan<float>.Empty;
        return GetSpan(valueId);
    }

    /// <summary>Runs the graph. Input must already be written to <see cref="Input"/>.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public void Run()
    {
        _loops?.Clear();
        using var par = Par.Use(Threads);
        ExecNode[] nodes = _plan.Nodes;
        CValue[] values = _plan.Values;
        bool prof = s_profile || EngineProfile.Enabled;
        for (int i = 0; i < nodes.Length; i++)
        {
            ExecNode n = nodes[i];
            long t0 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            try { Exec(n); }
            catch (Exception ex)
            {
                string In(int v) => v < 0 ? "-" : $"{values[v].Name}:{string.Join('x', values[v].Shape)}";
                throw new InvalidOperationException(
                    $"node[{i}] {n.Op} '{n.Name}' in=[{string.Join(", ", n.In.Select(In))}] out=[{string.Join(", ", n.Out.Select(In))}]", ex);
            }
            if (prof)
            {
                long dt = System.Diagnostics.Stopwatch.GetTimestamp() - t0;
                _nodeTicks[i] += dt;
                if (EngineProfile.Enabled) EngineProfile.Add(n, dt);
            }
        }
    }

    private static readonly bool s_profile = Environment.GetEnvironmentVariable("GCDRNET_PROF") == "1";

    /// <summary>Per-op-type profile (ticks), populated when GCDRNET_PROF=1.</summary>
    internal Dictionary<ExecOp, TimeSpan> Profile()
    {
        var d = new Dictionary<ExecOp, TimeSpan>();
        for (int i = 0; i < _plan.Nodes.Length; i++)
        {
            ExecOp op = _plan.Nodes[i].Op;
            d.TryGetValue(op, out var cur);
            d[op] = cur + TimeSpan.FromSeconds((double)_nodeTicks[i] / System.Diagnostics.Stopwatch.Frequency);
        }
        return d;
    }

    /// <summary>Per-node profile (node index, op, name, ticks→time), populated when GCDRNET_PROF=1.</summary>
    internal IEnumerable<(int i, ExecNode n, TimeSpan t)> NodeProfile() =>
        _plan.Nodes.Select((n, i) => (i, n, TimeSpan.FromSeconds((double)_nodeTicks[i] / System.Diagnostics.Stopwatch.Frequency)));

    /// <summary>Clears the GCDRNET_PROF counters (e.g. after a warmup run).</summary>
    internal void ResetProfile() => Array.Clear(_nodeTicks);

    /// <summary>Debug/test: run a single node by index. Arena must be pre-initialized.</summary>
    internal void ExecNode(int i) => Exec(_plan.Nodes[i]);

    internal int[] ShapeOf(int valueId) => _plan.Values[valueId].Shape;

    /// <summary>Debug/test: read an activation value's arena region.</summary>
    internal ReadOnlySpan<float> ValueSpan(int valueId) => GetSpan(valueId);

    private void Exec(ExecNode n)
    {
        CValue[] values = _plan.Values;
        if (_plan.Nhwc && ExecNhwc(n)) return;
        switch (n.Op)
        {
            case ExecOp.Conv:
            {
                var p = (ConvP)n.P!;
                CValue x = values[n.In[0]], w = values[n.In[1]], o = values[n.Out[0]];
                ReadOnlySpan<float> bias = p.BiasValue >= 0 ? GetIn(p.BiasValue) : ReadOnlySpan<float>.Empty;
                ReadOnlySpan<float> add = p.AddValue >= 0 ? GetIn(p.AddValue) : ReadOnlySpan<float>.Empty;
                Ops.Conv(GetIn(n.In[0]), x.Shape, GetIn(n.In[1]), w.Shape, bias,
                    GetSpan(n.Out[0]), o.Shape, p, add);
                break;
            }
            case ExecOp.MaxPool:
            {
                var p = (PoolP)n.P!;
                Ops.MaxPool(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p);
                break;
            }
            case ExecOp.Elementwise:
            {
                var p = (EwP)n.P!;
                Ops.Elementwise(GetIn(n.In[0]), PhysAligned(n.In[0], n.Out[0]),
                    GetIn(n.In[1]), PhysAligned(n.In[1], n.Out[0]),
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p.Op, p.Act);
                break;
            }
            case ExecOp.Sqrt: Ops.Sqrt(GetIn(n.In[0]), GetSpan(n.Out[0])); break;
            case ExecOp.Unary:
            {
                var p = (UnaryP)n.P!;
                ReadOnlySpan<float> s = GetIn(n.In[0]);
                Span<float> d = GetSpan(n.Out[0]);
                // the vectorised math kernels cover Exp .. Pow; the integer / logic kinds (Trunc, Not, Bool, ...) are scalar
                if (p.Kind <= UnaryKind.Pow) { fixed (float* sp = s, dp = d) MathOps.Unary(sp, dp, d.Length, p.Kind, p.Arg); }
                else { fixed (float* sp = s, dp = d) Strided.Unary(sp, dp, d.Length, p.Kind, p.Arg); }
                break;
            }
            case ExecOp.Reduce:
            {
                var p = (ReduceP)n.P!;
                (long outer, long r, long inner) = p.Split(values[n.In[0]]);
                ReadOnlySpan<float> s = GetIn(n.In[0]);
                Span<float> d = GetSpan(n.Out[0]);
                fixed (float* sp = s, dp = d) MathOps.Reduce(sp, dp, outer, r, inner, p.Kind);
                break;
            }
            case ExecOp.Loop: RunLoop(n); break;
            case ExecOp.Where:
            {
                int[] os = values[n.Out[0]].PhysShape;
                fixed (float* c = GetIn(n.In[0]), x = GetIn(n.In[1]), y = GetIn(n.In[2]), d = GetSpan(n.Out[0]))
                    Strided.Where(c, Strided.BroadcastStrides(PhysAligned(n.In[0], n.Out[0]), os.Length),
                        x, Strided.BroadcastStrides(PhysAligned(n.In[1], n.Out[0]), os.Length),
                        y, Strided.BroadcastStrides(PhysAligned(n.In[2], n.Out[0]), os.Length), os, d);
                break;
            }
            case ExecOp.HardSwish: Ops.Activation(GetIn(n.In[0]), GetSpan(n.Out[0]), ActivationKind.HardSwish); break;
            case ExecOp.Swish: Ops.Activation(GetIn(n.In[0]), GetSpan(n.Out[0]), ActivationKind.Swish); break;
            case ExecOp.LeakyRelu or ExecOp.Tanh or ExecOp.Clip:
            {
                ReadOnlySpan<float> s = GetIn(n.In[0]);
                Span<float> d = GetSpan(n.Out[0]);
                fixed (float* sp = s, dp = d)
                {
                    if (n.P is LeakyReluP lp) Act.ApplyLeakyRelu(sp, dp, s.Length, lp.Alpha);
                    else if (n.P is ClipP cp) Act.ApplyClip(sp, dp, s.Length, cp.Min, cp.Max);
                    else if (n.P is TanhP tp) Act.ApplyTanh(sp, dp, s.Length, tp.InScale, tp.OutScale);
                    else Act.ApplyTanh(sp, dp, s.Length);
                }
                break;
            }
            case ExecOp.DepthToSpace or ExecOp.SpaceToDepth:
            {
                // NCHW plans (the NHWC path is in ExecNhwc)
                var p = (DepthToSpaceP)n.P!;
                int[] i = values[n.In[0]].Shape;
                for (int b = 0; b < i[0]; b++)
                    if (n.Op == ExecOp.DepthToSpace)
                        Nhwc.DepthToSpace(Img(n.In[0], b, i[0]), i[2], i[3], i[1], ImgOut(n.Out[0], b, i[0]), p.Block, p.Crd, nhwc: false);
                    else
                        Nhwc.SpaceToDepth(Img(n.In[0], b, i[0]), i[2], i[3], i[1], ImgOut(n.Out[0], b, i[0]), p.Block, p.Crd, nhwc: false);
                break;
            }
            case ExecOp.Softmax:
            {
                int[] s = values[n.In[0]].Shape;
                Ops.Softmax(GetIn(n.In[0]), GetSpan(n.Out[0]), s[^1]);
                break;
            }
            case ExecOp.ReduceMean:
            {
                int[] s = values[n.In[0]].Shape;
                Ops.ReduceMeanLast(GetIn(n.In[0]), GetSpan(n.Out[0]), s[^1]);
                break;
            }
            case ExecOp.Attention:
            {
                var p = (AttentionP)n.P!;
                CValue o = values[n.Out[0]];
                int rank = o.Shape.Length;
                int[] oDims = rank == 4 ? s_attnOut4 : s_attnOut3;
                int t = o.Shape[^2], dv = o.Shape[^1], h = o.Shape[^3], nb = rank == 4 ? o.Shape[0] : 1;
                int s = values[n.In[1]].Shape[p.Dims[1][2]], d = values[n.In[0]].Shape[p.Dims[0][3]];
                Attn.Run(AttnViewOf(n.In[0], p.Dims[0], p.FixAxis[0], p.FixIndex[0]),
                    AttnViewOf(n.In[1], p.Dims[1], p.FixAxis[1], p.FixIndex[1]),
                    AttnViewOf(n.In[2], p.Dims[2], p.FixAxis[2], p.FixIndex[2]),
                    AttnViewOf(n.Out[0], oDims, -1, 0), nb, h, t, s, d, dv, p.Scale);
                break;
            }
            case ExecOp.MatMul:
                Ops.MatMul(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), values[n.In[1]].Shape,
                    GetSpan(n.Out[0]), values[n.Out[0]].Shape);
                break;
            case ExecOp.AvgPool:
                Ops.AvgPool(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, (PoolP)n.P!);
                break;
            case ExecOp.GlobalAvgPool:
                Ops.GlobalAvgPool(GetIn(n.In[0]), values[n.In[0]].PhysShape, GetSpan(n.Out[0]));
                break;
            case ExecOp.Relu: Ops.Relu(GetIn(n.In[0]), GetSpan(n.Out[0])); break;
            case ExecOp.Sigmoid: Ops.Sigmoid(GetIn(n.In[0]), GetSpan(n.Out[0])); break;
            case ExecOp.Erf: Ops.Erf(GetIn(n.In[0]), GetSpan(n.Out[0])); break;
            case ExecOp.Gelu: Ops.Gelu(GetIn(n.In[0]), GetSpan(n.Out[0])); break;
            case ExecOp.LayerNorm:
            {
                var p = (LnP)n.P!;
                Ops.LayerNorm(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetIn(n.In[1]), GetIn(n.In[2]), GetSpan(n.Out[0]), p.Eps);
                break;
            }
            case ExecOp.Gemm:
            {
                var p = (GemmP)n.P!;
                ReadOnlySpan<float> bias = p.BiasValue >= 0 ? GetIn(p.BiasValue) : ReadOnlySpan<float>.Empty;
                Ops.Gemm(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetIn(n.In[1]), values[n.In[1]].PhysShape, bias,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p);
                break;
            }
            case ExecOp.ResizeBilinear:
            {
                var p = (ResizeP)n.P!;
                Ops.ResizeBilinear(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p.Scales,
                    p.FuseRelu ? ActivationKind.Relu : ActivationKind.None, p.AlignCorners);
                break;
            }
            case ExecOp.Pad:
            {
                var p = (PadP)n.P!;
                Ops.Pad(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p);
                break;
            }
            case ExecOp.Transpose:
            {
                var p = (TransposeP)n.P!;
                Ops.Transpose(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p.Perm);
                break;
            }
            case ExecOp.Slice:
            {
                var p = (SliceP)n.P!;
                Ops.Slice(GetIn(n.In[0]), values[n.In[0]].PhysShape,
                    GetSpan(n.Out[0]), values[n.Out[0]].PhysShape, p);
                break;
            }
            case ExecOp.Concat: RunConcat(n); break;
            case ExecOp.Copy:
                GetIn(n.In[0]).CopyTo(GetSpan(n.Out[0]));
                break;
            case ExecOp.GridSample: RunGridSample(n); break;
            case ExecOp.SpaceToBatch or ExecOp.BatchToSpace:
            {
                bool toBatch = n.Op == ExecOp.SpaceToBatch;
                CValue sv = values[toBatch ? n.In[0] : n.Out[0]];
                int[] s4 = sv.Shape;
                bool nhwc = sv.Layout is { } sl && !Layout.Equivalent(s4, sl, Layout.Identity(4));
                Sample.SpaceBatch(GetIn(n.In[0]), GetSpan(n.Out[0]), s4[0], s4[1], s4[2], s4[3],
                    ((BlockP)n.P!).Block, nhwc, toBatch);
                break;
            }
            case ExecOp.PRelu:
            {
                CValue x = values[n.In[0]];
                int[] l = x.Layout ?? Layout.Identity(x.Shape.Length);
                int[] ps = x.PhysShape;
                int inner = 1;
                for (int k = Array.IndexOf(l, 1) + 1; k < ps.Length; k++) inner *= ps[k];
                Sample.PRelu(GetIn(n.In[0]), GetSpan(n.Out[0]), ((PReluP)n.P!).Slope, inner);
                break;
            }
            case ExecOp.TopK:
            {
                var p = (TopKP)n.P!;
                IndexOps.TopK(GetIn(n.In[0]), values[n.In[0]].Shape, p.Axis, p.K, p.Largest, GetSpan(n.Out[0]));
                break;
            }
            case ExecOp.GatherElements:
                IndexOps.GatherElements(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), values[n.In[1]].Shape,
                    ((IndexP)n.P!).Axis, GetSpan(n.Out[0]));
                break;
            case ExecOp.ScatterElements:
                IndexOps.ScatterElements(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), values[n.In[1]].Shape,
                    GetIn(n.In[2]), ((IndexP)n.P!).Axis, GetSpan(n.Out[0]));
                break;
            case ExecOp.Gather:
                IndexOps.Gather(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), ((IndexP)n.P!).Axis, GetSpan(n.Out[0]));
                break;
            case ExecOp.GatherND:
                IndexOps.GatherND(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), values[n.In[1]].Shape,
                    ((IndexP)n.P!).BatchDims, GetSpan(n.Out[0]));
                break;
            case ExecOp.ScatterND:
                IndexOps.ScatterND(GetIn(n.In[0]), values[n.In[0]].Shape, GetIn(n.In[1]), values[n.In[1]].Shape,
                    GetIn(n.In[2]), GetSpan(n.Out[0]));
                break;
            case ExecOp.ArgMax:
            {
                var p = (ArgP)n.P!;
                IndexOps.Arg(GetIn(n.In[0]), values[n.In[0]].Shape, p.Axis, p.Max, p.SelectLast, GetSpan(n.Out[0]));
                break;
            }
            case ExecOp.OneHot:
            {
                var p = (OneHotP)n.P!;
                IndexOps.OneHot(GetIn(n.In[0]), values[n.Out[0]].Shape, p.Axis, p.Depth, p.Off, p.On, GetSpan(n.Out[0]));
                break;
            }
            case ExecOp.Ext:
                n.Ext!.RunCpu(this, n);
                break;
            case ExecOp.HardSigmoid:
            {
                var p = (HardSigmoidP)n.P!;
                Nhwc.HardSigmoid(GetIn(n.In[0]), GetSpan(n.Out[0]), p.Alpha, p.Beta);
                break;
            }
            case ExecOp.ChannelGate:
            {
                var p = (ChannelGateP)n.P!;
                int[] s = values[n.In[0]].Shape;   // [N,C,H,W]; NHWC storage in layout-planned plans
                int nb = s[0], c = s[1], hw = s[2] * s[3], r = values[n.In[1]].Shape[0];
                ReadOnlySpan<float> x = GetIn(n.In[0]), w1 = GetIn(n.In[1]), w2 = GetIn(n.In[2]);
                ReadOnlySpan<float> b1 = GetIn(p.B1), b2 = GetIn(p.B2);
                Span<float> o = GetSpan(n.Out[0]);
                for (int b = 0; b < nb; b++)
                    Nhwc.ChannelGate(x.Slice(b * c * hw, c * hw), hw, c, _plan.Nhwc, w1, b1, w2, b2, r, p, o.Slice(b * c, c));
                break;
            }
            default:
                throw new NotSupportedException($"ExecOp {n.Op}");
        }
    }

    /// <summary>Channels-last kernels for the layout-sensitive ops; false = generic (storage-shape) path.
    /// Spatial kernels address one image; N &gt; 1 loops over the batch.</summary>
    private bool ExecNhwc(ExecNode n)
    {
        CValue[] values = _plan.Values;
        switch (n.Op)
        {
            case ExecOp.Conv:
            {
                var p = (ConvP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                int nb = i[0];
                if (p.Pool is not null)
                {
                    if (p.PostAdd >= 0) throw new NotSupportedException($"Conv '{n.Name}': a post-activation residual with a fused pool.");
                    for (int b = 0; b < nb; b++)
                        Nhwc.ConvPool(Img(n.In[0], b, nb), i[1], i[2], i[3], ImgOut(n.Out[0], b, nb), o[1], o[2], o[3],
                            p, (NhwcConvPlan)p.KernelPlan!);
                    return true;
                }
                int ldo = values[n.Out[0]].RowStride;
                // one call for the whole batch: kernels shard batch × rows in a single parallel region
                ReadOnlySpan<float> addAll = p.AddValue >= 0 ? GetIn(p.AddValue) : ReadOnlySpan<float>.Empty;
                ReadOnlySpan<float> post = p.PostAdd >= 0 ? GetIn(p.PostAdd) : ReadOnlySpan<float>.Empty;
                if (p.ConcatIn is { } segs)
                {
                    ConvConcat(n, p, segs, nb * o[1] * o[2], o[3], addAll, post);
                    return true;
                }
                var kp = (NhwcConvPlan)p.KernelPlan!;
                if (!post.IsEmpty)
                {
                    // the 1x1 GEMM sums the residual per finished block; any other path adds it after the conv
                    if (ldo <= 0 && Nhwc.GemmSched && !kp.Depthwise && kp.WinoU is null
                        && p.Kernel is [1, 1] && p.Strides is [1, 1] && p.Pads.All(x => x == 0)
                        && GemmSchedule.TryRun(GetIn(n.In[0]), nb * i[1] * i[2], i[3], GetSpan(n.Out[0]), o[3], kp, addAll, p.Act, post))
                        return true;
                    Nhwc.Conv(GetIn(n.In[0]), i[1], i[2], i[3], GetSpan(n.Out[0]), o[1], o[2], o[3], p, kp, addAll, nb, ldo);
                    AddPost(n.Out[0], post);
                    return true;
                }
                Nhwc.Conv(GetIn(n.In[0]), i[1], i[2], i[3], GetSpan(n.Out[0]), o[1], o[2], o[3],
                    p, kp, addAll, nb, ldo);
                return true;
            }
            case ExecOp.MaxPool:
            {
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.MaxPool(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[1], o[2], (PoolP)n.P!,
                        values[n.Out[0]].RowStride);
                return true;
            }
            case ExecOp.AvgPool:
            {
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.AvgPool(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[1], o[2], (PoolP)n.P!);
                return true;
            }
            case ExecOp.ResizeBilinear:
            {
                var p = (ResizeP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.ResizeBilinear(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[1], o[2],
                        p.Scales[2], p.Scales[3], p.FuseRelu ? ActivationKind.Relu : ActivationKind.None,
                        n.In.Length > 1 ? Img(n.In[1], b, i[0]) : default, p.AddRelu, p.AlignCorners, values[n.Out[0]].RowStride);
                return true;
            }
            case ExecOp.Pad:
            {
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.Pad(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[1], o[2], (PadP)n.P!);
                return true;
            }
            case ExecOp.Gemm when ((GemmP)n.P!).KernelPlan is NhwcConvPlan gk:
            {
                var p = (GemmP)n.P!;
                int k = values[n.In[0]].Shape[^1], m = (int)(values[n.In[0]].ElementCount / k);
                Nhwc.Gemm(GetIn(n.In[0]), m, k, GetSpan(n.Out[0]), values[n.Out[0]].Shape[^1], gk, p.Act);
                return true;
            }
            case ExecOp.GlobalAvgPool:
            {
                int[] i = Nhwc4(values[n.In[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.GlobalAvgPool(Img(n.In[0], b, i[0]), i[1] * i[2], i[3], ImgOut(n.Out[0], b, i[0]));
                return true;
            }
            case ExecOp.ConvTranspose:
            {
                var p = (ConvTP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.ConvTranspose(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[3],
                        p.Kernel[0], p.Kernel[1], (ConvTPlan)p.KernelPlan!, p.Act);
                return true;
            }
            case ExecOp.DepthToSpace:
            {
                var p = (DepthToSpaceP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.DepthToSpace(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), p.Block, p.Crd, nhwc: true);
                return true;
            }
            case ExecOp.SpaceToDepth:
            {
                var p = (DepthToSpaceP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.SpaceToDepth(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), p.Block, p.Crd, nhwc: true);
                return true;
            }
            case ExecOp.ResizeNearest:
            {
                var p = (ResizeNearestP)n.P!;
                int[] i = Nhwc4(values[n.In[0]]), o = Nhwc4(values[n.Out[0]]);
                for (int b = 0; b < i[0]; b++)
                    Nhwc.ResizeNearest(Img(n.In[0], b, i[0]), i[1], i[2], i[3], ImgOut(n.Out[0], b, i[0]), o[1], o[2], p.Scales[2], p.Scales[3],
                        n.In.Length > 1 ? Img(n.In[1], b, i[0]) : default, p.AddRelu, values[n.Out[0]].RowStride);
                return true;
            }
            default:
                return false;
        }
    }

    /// <summary>
    /// GridSample. Channels-last output: the input and grid are read through their strides (see
    /// <see cref="LayoutPlanner"/>, CPU plans accept any input storage with C innermost and H right outside W,
    /// and any grid storage with Wo, 2 innermost), so the value relayouts in front of deformable attention go.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private void RunGridSample(ExecNode n)
    {
        CValue[] values = _plan.Values;
        CValue x = values[n.In[0]], g = values[n.In[1]], o = values[n.Out[0]];
        int[] id4 = Layout.Identity(4), s = x.Shape;
        var p = (GridSampleP)n.P!;
        int ho = o.Shape[2], wo = o.Shape[3];
        if (!Layout.Equivalent(o.Shape, o.Layout ?? id4, Layout.Nhwc) || o.RowStride > 0)
        {
            if (!Layout.Equivalent(o.Shape, o.Layout ?? id4, id4) || !Layout.Equivalent(s, x.Layout ?? id4, id4)
                || !Layout.Equivalent(g.Shape, g.Layout ?? id4, id4) || x.RowStride > 0 || g.RowStride > 0)
                throw new NotSupportedException($"GridSample '{n.Name}': input / output storage orders differ.");
            Sample.GridSample(GetIn(n.In[0]), s[0], s[1], s[2], s[3], GetIn(n.In[1]), GetSpan(n.Out[0]), ho, wo, p, false);
            return;
        }
        if (!GridSampleStrides(x, g, out long sb, out long sp, out long gsb, out long gsr))
            throw new NotSupportedException($"GridSample '{n.Name}': unsupported input / grid storage.");
        ReadOnlySpan<float> xs = GetIn(n.In[0]), gs = GetIn(n.In[1]);
        Span<float> ds = GetSpan(n.Out[0]);
        int nb = s[0], c = s[1], h = s[2], w = s[3];
        long xEnd = (nb - 1) * sb + ((long)h * w - 1) * sp + c, gEnd = (nb - 1) * gsb + (ho - 1) * gsr + (long)wo * 2;
        if (xs.Length < xEnd || gs.Length < gEnd || ds.Length < (long)nb * ho * wo * c)
            throw new ArgumentException($"GridSample '{n.Name}': buffer too small.");
        fixed (float* xp = xs, gp = gs, dp = ds)
            Sample.GridSampleNhwc(xp, sb, sp, nb, c, h, w, gp, gsb, gsr, dp, ho, wo, p);
    }

    /// <summary>GridSample strides (elements): input batch / pixel (C contiguous, rows w pixels apart), grid batch /
    /// row ((x, y) pairs contiguous along Wo). False when the storage does not have that form.</summary>
    internal static bool GridSampleStrides(CValue x, CValue g, out long sb, out long sp, out long gsb, out long gsr)
    {
        gsb = gsr = 0;
        return GridInputStrides(x, out sb, out sp) && GridStrides(g, out gsb, out gsr);
    }

    internal static bool GridInputStrides(CValue x, out long sb, out long sp)
    {
        int[] s = x.Shape;
        sb = AxisStride(x, 0);
        long sc = AxisStride(x, 1), sh = AxisStride(x, 2), sw = AxisStride(x, 3);
        sp = s[3] > 1 ? sw : sh;
        return s.Length == 4 && (s[1] == 1 || sc == 1) && (s[2] == 1 || s[3] == 1 || sh == s[3] * sw) && (s[2] * s[3] == 1 || sp >= s[1]);
    }

    internal static bool GridStrides(CValue g, out long gsb, out long gsr)
    {
        int[] s = g.Shape;
        gsb = AxisStride(g, 0);
        gsr = AxisStride(g, 1);
        return s.Length == 4 && s[3] == 2 && AxisStride(g, 3) == 1 && (s[2] == 1 || AxisStride(g, 2) == 2);
    }

    /// <summary>
    /// Concat along a physical axis: per outer row, each input's row (count elements) in input order. Inputs
    /// planned in place inside the output (<see cref="ConcatP.InPlace"/>) are skipped. No allocation per run.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private void RunConcat(ExecNode n)
    {
        var p = (ConcatP)n.P!;
        CValue[] values = _plan.Values;
        if (p.Rows is not { } rows)
        {
            // shapes are fixed per plan: computed once (a benign race between sessions computes the same value)
            int[] os = values[n.Out[0]].PhysShape;
            int inner = 1, outerRows = 1;
            for (int d = p.Axis + 1; d < os.Length; d++) inner *= os[d];
            for (int d = 0; d < p.Axis; d++) outerRows *= os[d];
            int[] counts = new int[n.In.Length];
            for (int k = 0; k < counts.Length; k++) counts[k] = values[n.In[k]].PhysShape[p.Axis] * inner;
            p.Rows = rows = (outerRows, counts);
        }
        (int outer, int[] cnt) = rows;
        bool[]? inPlace = p.InPlace;
        Span<float> dst = GetSpan(n.Out[0]);
        int ni = n.In.Length, total = 0, pitch = values[n.Out[0]].RowStride;
        bool arena = true;
        for (int k = 0; k < ni; k++)
        {
            total += cnt[k];
            arena &= values[n.In[k]].Buf >= 0;
        }
        // a strided output (this concat is itself a channel slice of a wider one) keeps its rows pitch apart
        if (pitch <= 0) pitch = total;
        fixed (float* dp = dst)
        {
            if (outer >= 1024 && arena)
            {
                float** src = stackalloc float*[ni];
                for (int k = 0; k < ni; k++)
                    src[k] = inPlace is not null && inPlace[k] ? null : Arena + _offsets[values[n.In[k]].Buf] + values[n.In[k]].ViewOffset;
                Nhwc.ConcatInner(src, cnt, ni, pitch, outer, dp);
                return;
            }
            for (int o = 0; o < outer; o++)
            {
                long off = (long)o * pitch;
                for (int k = 0; k < ni; k++)
                {
                    int count = cnt[k];
                    if (count != 0 && (inPlace is null || !inPlace[k]))
                        GetIn(n.In[k]).Slice(o * count, count).CopyTo(new Span<float>(dp + off, count));
                    off += count;
                }
            }
        }
    }

    /// <summary>out += post (dense, same shape): a <see cref="ConvP.PostAdd"/> residual the conv kernel did not sum.</summary>
    private void AddPost(int outValue, ReadOnlySpan<float> post)
    {
        Span<float> d = GetSpan(outValue);
        int[] shape = [d.Length];
        Ops.Elementwise(d, shape, post, shape, d, shape, EwOp.Add);
    }

    /// <summary>
    /// 1x1 conv over a channel concat that was never materialized (<see cref="ConvP.ConcatIn"/>): the GEMM reads
    /// its K blocks from the inputs in place; without a segmented GEMM on this tier (or with the scheduler
    /// switched off) the concat is gathered into scratch and the conv runs as usual.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private void ConvConcat(ExecNode n, ConvP p, int[] segs, int m, int oc, ReadOnlySpan<float> add, ReadOnlySpan<float> post = default)
    {
        CValue[] values = _plan.Values;
        var kp = (NhwcConvPlan)p.KernelPlan!;
        int ns = segs.Length, k = 0;
        float** sa = stackalloc float*[ns];
        int* sk = stackalloc int[ns];
        bool arena = true;
        for (int s = 0; s < ns; s++)
        {
            CValue x = values[segs[s]];
            arena &= x.Buf >= 0;
            arena &= x.RowStride == 0;
            sa[s] = x.Buf >= 0 ? Arena + _offsets[x.Buf] + x.ViewOffset : null;
            sk[s] = checked((int)(x.ElementCount / m));
            k += sk[s];
        }
        Span<float> dst = GetSpan(n.Out[0]);
        if (arena && GemmSchedule.TryRunSegments(sa, sk, ns, m, dst, oc, kp, add, p.Act, post)) return;
        float[] a = System.Buffers.ArrayPool<float>.Shared.Rent(checked(m * k));
        try
        {
            for (int s = 0, c0 = 0; s < ns; c0 += sk[s], s++)
            {
                ReadOnlySpan<float> x = GetIn(segs[s]);
                int w = sk[s];
                for (int r = 0; r < m; r++) x.Slice(r * w, w).CopyTo(a.AsSpan(r * k + c0, w));
            }
            int[] o = Nhwc4(values[n.Out[0]]);
            Nhwc.Conv(a.AsSpan(0, m * k), o[1], o[2], k, dst, o[1], o[2], oc, p, kp, add, o[0]);
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(a); }
        if (!post.IsEmpty) AddPost(n.Out[0], post);
    }

    /// <summary>[N, H, W, C] of a rank-4 logical NCHW value. The layout pass guarantees NHWC-equivalent
    /// storage for NHWC kernels, but an equivalent layout (size-1 dims) keeps its own PhysShape order.</summary>
    private static int[] Nhwc4(CValue v) => v.Shape is [var nn, var c, var h, var w] ? [nn, h, w, c] : v.PhysShape;

    /// <summary>Image <paramref name="b"/> of an <paramref name="nb"/>-image batch tensor.</summary>
    private ReadOnlySpan<float> Img(int v, int b, int nb)
    {
        ReadOnlySpan<float> s = GetIn(v);
        if (nb == 1) return s;
        int per = s.Length / nb;
        return s.Slice(b * per, per);
    }

    private Span<float> ImgOut(int v, int b, int nb)
    {
        Span<float> s = GetSpan(v);
        if (nb == 1) return s;
        int per = s.Length / nb;
        return s.Slice(b * per, per);
    }

    /// <summary>
    /// Broadcast operand shape in the output's physical axis order. The layout pass stores an operand
    /// in the output layout restricted to its own dims, so its data can be addressed with this shape
    /// (a [C,1,1] const against an NHWC output becomes [1,1,1,C]).
    /// </summary>
    private int[] PhysAligned(int v, int outV)
    {
        CValue a = _plan.Values[v], o = _plan.Values[outV];
        if (o.Layout is not { } lo) return a.PhysShape;
        // also for same-shape operands: an equivalent layout (size-1 dims) has its own PhysShape order
        int off = lo.Length - a.Shape.Length;
        int[] p = new int[lo.Length];
        for (int i = 0; i < lo.Length; i++) p[i] = lo[i] - off >= 0 ? a.Shape[lo[i] - off] : 1;
        return p;
    }

    private float* Arena => _arena != 0 ? (float*)_arena : throw new ObjectDisposedException(nameof(InferenceSession));

    public void Dispose()
    {
        if (_bodies is { } b) foreach (InferenceSession s in b.Values) s.Dispose();
        _bodies = null;
        Free();
        GC.SuppressFinalize(this);
    }

    // ---------- Loop ----------
    private Dictionary<ExecNode, InferenceSession>? _bodies;
    private LoopRunState? _loops;

    private static void WriteHost(ConstTensor t, Span<float> dst)
    {
        if (t.Data.Length != dst.Length)
            throw new InvalidOperationException($"Loop: host value of {t.Data.Length} elements for a {dst.Length}-element input.");
        for (int i = 0; i < dst.Length; i++) dst[i] = (float)t.Data[i];
    }

    /// <summary>
    /// Runs a loop on the host's schedule: per iteration the host side (counters, positions) is evaluated here and
    /// written into the body's host inputs, the body plan runs, and its carried outputs become the next inputs.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private void RunLoop(ExecNode n)
    {
        var p = (LoopP)n.P!;
        LoopRunState st = _loops ??= new LoopRunState();
        InferenceSession? body = null;
        if (p.Body is { } bp)
        {
            _bodies ??= new();
            if (!_bodies.TryGetValue(n, out body)) _bodies[n] = body = new InferenceSession(bp);
            body.Threads = Threads;
            for (int k = 0; k < n.In.Length; k++) GetIn(n.In[k]).CopyTo(body.GetInput(k));
        }
        int o0 = p.CondOutput >= 0 ? 1 : 0;
        ConstTensor[] hc = p.InitialCarried();
        long trips = 0;
        bool go = p.MaxTrips != 0;
        while (go && (p.TripCount < 0 || trips < p.TripCount))
        {
            LoopP.HostTrip ht = p.Trip(trips, hc);
            bool cont = ht.Continues;
            if (body is not null)
            {
                for (int k = 0; k < p.HostInputs.Length; k++)
                    WriteHost(ht.Inputs[k], body.GetInput(p.DeviceCarried + p.OuterRefs + k));
                body.Run();
                if (p.CondOutput >= 0 && body.GetOutput(p.CondOutput)[0] == 0) cont = false;
                for (int j = 0; j < p.DeviceCarried; j++) body.GetOutput(o0 + j).CopyTo(body.GetInput(j));
                for (int k = 0; k < p.Outs.Length; k++)
                    if (p.Outs[k].Kind == LoopOutKind.Scan)
                    {
                        ReadOnlySpan<float> row = body.GetOutput(o0 + p.DeviceCarried + p.Outs[k].Index);
                        row.CopyTo(GetSpan(n.Out[k]).Slice(checked((int)(trips * row.Length))));
                    }
            }
            hc = ht.Next;
            trips++;
            go = cont;
        }
        for (int k = 0; k < p.Outs.Length; k++)
            if (p.Outs[k].Kind == LoopOutKind.DeviceCarried)
                body!.GetInput(p.Outs[k].Index).CopyTo(GetSpan(n.Out[k]));
        st.Finish(_plan, n, trips, hc);
        foreach (var (k, data) in st.HostWrites(n)) data.CopyTo(GetSpan(n.Out[k]));
    }

    ~InferenceSession() => Free();

    private void Free()
    {
        nint p = Interlocked.Exchange(ref _arena, 0);
        if (p == 0 || !_ownsArena) return;
        NativeMemory.Free((void*)p);
        if (_arenaBytes > 0) GC.RemoveMemoryPressure(_arenaBytes);
    }
}
