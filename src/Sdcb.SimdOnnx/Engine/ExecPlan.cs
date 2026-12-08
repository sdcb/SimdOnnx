namespace Sdcb.SimdOnnx.Engine;

/// <summary>Executable op set — the lowered form the session runs.</summary>
internal enum ExecOp
{
    Conv,            // NCHW conv, optional bias + fused activation
    MaxPool,         // NCHW pooling
    Elementwise,     // Add/Sub/Mul/Div with broadcast (incl. scalar const)
    Relu,
    Sigmoid,
    Erf,             // elementwise erf (normally fused into Gelu)
    Gelu,            // exact-erf GELU, elementwise
    LayerNorm,       // normalize over last dim
    Gemm,            // [.., M, K] x [K, N] + bias[N]
    ResizeBilinear,  // NCHW, half_pixel, per-axis scales
    Pad,             // constant / reflect on trailing dims
    Transpose,       // arbitrary permute (physical perm in layout-planned plans)
    Slice,           // strided subrange copy
    Concat,          // axis join
    Copy,            // plain copy (for Squeeze/Unsqueeze/identity leftovers)
    HardSigmoid,     // clamp(alpha·x + beta, 0, 1)
    GlobalAvgPool,   // mean over H,W (GlobalAveragePool / ReduceMean axes=[2,3] keepdims)
    ConvTranspose,   // stride == kernel, no pad (non-overlapping taps), optional bias + act
    ResizeNearest,   // nearest, asymmetric, floor
    MatMul,          // batched [.., M, K] x [.., K, N], both activations (const B lowers to Gemm)
    Softmax,         // over the last axis
    ReduceMean,      // mean over the last axis, keepdims
    Sqrt,
    AvgPool,         // NCHW average pooling (PoolP; count_include_pad = 0)
    HardSwish,       // x * clamp(x / 6 + 0.5, 0, 1) (CPU plans: HardSigmoid + Mul)
    Swish,           // x * sigmoid(x) (CPU plans: Sigmoid + Mul)
    Ext,             // consumer-registered operator (ExecNode.Ext)
    ChannelGate,     // squeeze-excitation gate: GAP -> 1x1 conv (+act) -> 1x1 conv -> (hard) sigmoid, [N,C,1,1]
    Attention,       // softmax(scale * q k^T) v over strided q / k / v views
    LeakyRelu,       // x >= 0 ? x : alpha * x (LeakyReluP)
    Tanh,
    Clip,            // clamp(x, min, max) (ClipP)
    DepthToSpace,    // NCHW [N, C*b*b, H, W] -> [N, C, H*b, W*b] (DepthToSpaceP)
    SpaceToDepth,    // NCHW [N, C, H*b, W*b] -> [N, C*b*b, H, W] (DepthToSpaceP: the inverse channel order)
    Sink,            // compile-time only: reads the extra graph outputs so passes keep them (removed before planning)
    Where,           // out = cond != 0 ? x : y, broadcast over In = [cond, x, y]
    Unary,           // elementwise math (UnaryP: floor, ceil, round, trunc, abs, neg, exp, log, reciprocal, sign, not, ...)
    Reduce,          // sum / mean / max / min over one contiguous logical axis run, keepdims (ReduceP)
    GridSample,      // [N,C,H,W] sampled at grid [N,Ho,Wo,2] (x, y in [-1, 1]) -> [N,C,Ho,Wo] (GridSampleP)
    PRelu,           // x >= 0 ? x : slope[c] * x, per-channel constant slope (PReluP)
    SpaceToBatch,    // [N,C,H,W] -> [N·b², C, ⌈H/b⌉, ⌈W/b⌉], batch n·b² + i·b + j = pixels (y·b + i, x·b + j), zeros past H / W (BlockP)
    BatchToSpace,    // the inverse, cropped to the output's H, W (BlockP)
    // ---- runtime index ops (indices are float32-carried integers, see docs/decisions.md); logical layout ----
    TopK,            // In = [x] -> indices of the K best along an axis, sorted (TopKP); values come from a GatherElements
    GatherElements,  // In = [data, indices]: out[i] = data[i with axis := indices[i]] (IndexP)
    ScatterElements, // In = [data, indices, updates]: out = data; out[i with axis := indices[i]] = updates[i] (IndexP)
    Gather,          // In = [data, indices]: out = data[:axis] + indices.shape + data[axis+1:] (IndexP)
    GatherND,        // In = [data, indices [.., m]]: index tuples into the leading dims after BatchDims (IndexP)
    ScatterND,       // In = [data, indices [.., m], updates]: out = data with the addressed slices replaced (IndexP)
    ArgMax,          // In = [x]: index of the max (Min: the min) along an axis (ArgP); keepdims is a shape-only matter
    OneHot,          // In = [indices]: out = indices == d ? On : Off, depth inserted at Axis (OneHotP)
    Loop,            // ONNX Loop: a body plan run per iteration (LoopP; In = device carried inits + outer refs)
}

internal enum ActivationKind { None, Relu, Sigmoid, Gelu, HardSwish, Swish }

internal enum PadMode { Constant, Reflect, Edge }

/// <summary>Binary elementwise ops. Comparisons and logic produce 1 / 0 (runtime integers and booleans are
/// carried as float32, see docs/decisions.md); And / Or / Xor read any non-zero operand as true. Mod has the
/// divisor's sign (ONNX fmod = 0), FMod the dividend's (fmod = 1).</summary>
internal enum EwOp { Add, Sub, Mul, Div, Min, Max, Pow, Mod, FMod, Equal, Less, Greater, LessEq, GreaterEq, And, Or, Xor, NotEqual }

/// <summary>Elementwise math of <see cref="ExecOp.Unary"/> (the GPU shaders' mode numbers follow this order).
/// Not / Bool give 1 / 0 (x == 0 / x != 0), Trunc rounds toward zero (a float → integer Cast).</summary>
internal enum UnaryKind { Exp, Log, Floor, Ceil, Neg, Abs, Reciprocal, Round, Sign, Sqrt, Pow, Trunc, Not, Bool, Sin, Cos, Softplus }

internal sealed class UnaryP
{
    public UnaryKind Kind;
    /// <summary><see cref="UnaryKind.Pow"/>: the constant exponent.</summary>
    public float Arg;
    public override string ToString() => Kind.ToString();
}

// ---- per-op parameter records (resolved at compile time) ----

/// <summary>TopK: the indices of the <see cref="K"/> largest (or smallest) values along <see cref="Axis"/>, best
/// first; equal values keep the lower index first (onnxruntime's order).</summary>
internal sealed class TopKP
{
    public int Axis;
    public int K;
    public bool Largest = true;
    public override string ToString() => $"axis={Axis} k={K} {(Largest ? "largest" : "smallest")}";
}

/// <summary>Axis (Gather / GatherElements / ScatterElements) or batch dims (GatherND / ScatterND) of an index op.</summary>
internal sealed class IndexP
{
    public int Axis;
    public int BatchDims;
    public override string ToString() => $"axis={Axis} batch_dims={BatchDims}";
}

/// <summary>ArgMax / ArgMin along <see cref="Axis"/> (the output shape already dropped or kept the axis).</summary>
internal sealed class ArgP
{
    public int Axis;
    public bool Max = true;
    public bool SelectLast;
    public override string ToString() => $"{(Max ? "max" : "min")} axis={Axis}{(SelectLast ? " last" : "")}";
}

/// <summary>OneHot: out = (indices wrapped into [0, Depth)) == d ? On : Off, d along output axis <see cref="Axis"/>.</summary>
internal sealed class OneHotP
{
    public int Axis;
    public int Depth;
    public float Off, On = 1f;
    public override string ToString() => $"axis={Axis} depth={Depth}";
}

internal sealed class ConvP
{
    public required int[] Pads;      // [top, left, bottom, right] spatial only
    public required int[] Strides;   // [sh, sw]
    public required int[] Dilations; // [dh, dw]
    public required int[] Kernel;    // [kh, kw]
    public int Group = 1;
    public ActivationKind Act;
    public PadMode PadMode = PadMode.Constant;
    public float PadValue;           // constant-mode fill
    public int BiasValue = -1;       // value id of per-channel bias, -1 none
    public int AddValue = -1;        // value id of same-shape residual addend, -1 none
    /// <summary>CPU NHWC plans, 1x1 convs: value id of a same-shape addend summed after the activation
    /// (out = act(conv + bias [+ AddValue]) + PostAdd; GraphCompiler.FusePostAdd), -1 none.</summary>
    public int PostAdd = -1;
    public object? KernelPlan;       // packed weights / kernel choice, filled at plan build
    // NHWC plans: fused 2x2/2 max pool epilogue — Out[0] is the pooled tensor
    public PoolP? Pool;
    /// <summary>CPU NHWC plans, 1x1 convs: In[0] is a channel concat of these values (dense NHWC, in order) that is
    /// never materialized — the GEMM reads its K blocks from them in place (In[0] has no buffer then).</summary>
    public int[]? ConcatIn;
}

internal sealed class PoolP
{
    public required int[] Kernel;
    public required int[] Strides;
    public required int[] Pads;
    public bool FuseRelu;
    public bool CountIncludePad;     // AvgPool only
}

internal sealed class EwP
{
    public required EwOp Op;
    public ActivationKind Act;
}

internal sealed class LnP
{
    public float Eps;
}

internal sealed class GemmP
{
    public bool TransB;             // B stored [N,K] when true (onnx transB=1)
    public int BiasValue = -1;
    public ActivationKind Act;
    public object? KernelPlan;      // backend-private packed B, filled at session build
}

internal sealed class ResizeP
{
    public required float[] Scales; // per-dim, only [.., sh, sw] used
    /// <summary>align_corners: src = dst · (in − 1) / (out − 1) instead of half-pixel centers.</summary>
    public bool AlignCorners;
    public bool FuseRelu;           // relu on the resized value (before the optional add)
    // optional same-shape addend in In[1] (NHWC plans): out = [relu](resize(x)) + [relu](In[1])
    public bool AddRelu;            // relu on the addend
}

internal sealed class HardSigmoidP
{
    public float Alpha, Beta;
}

internal sealed class ConvTP
{
    public required int[] Kernel;    // [kh, kw] == strides
    public int BiasValue = -1;       // [oc] const (also folded from a trailing Add([1,oc,1,1] const))
    public ActivationKind Act;
    public object? KernelPlan;
}

internal sealed class ResizeNearestP
{
    public required float[] Scales;
    // optional same-shape addend in In[1] (NHWC plans): out = resize(x) + [relu](In[1])
    public bool AddRelu;
}

/// <summary>GridSample (ONNX opset 16 / 20 2-D): bilinear or nearest, zeros or border padding.</summary>
internal sealed class GridSampleP
{
    public bool Nearest;            // else bilinear
    public bool Border;             // else zeros
    public bool AlignCorners;
}

internal sealed class BlockP
{
    public int Block;
}

/// <summary>PRelu with a constant slope of C values broadcast along axis 1 (logical).</summary>
internal sealed class PReluP
{
    public required float[] Slope;  // [C]
}

internal sealed class LeakyReluP
{
    public float Alpha = 0.01f;
}

/// <summary>OutScale · tanh(InScale · x) (scalar Muls around a Tanh fold in; null P = 1, 1).</summary>
internal sealed class TanhP
{
    public float InScale = 1f, OutScale = 1f;
}

internal sealed class ClipP
{
    public float Min = float.NegativeInfinity, Max = float.PositiveInfinity;
}

internal sealed class DepthToSpaceP
{
    public int Block;
    /// <summary>CRD: input channel c·b² + i·b + j feeds output (c, h·b + i, w·b + j); DCR: (i·b + j)·C + c.
    /// SpaceToDepth uses the same correspondence the other way round.</summary>
    public bool Crd;
}

/// <summary>
/// Squeeze-excitation gate (In = [x, W1, W2]; W1 [R,C,1,1], W2 [C,R,1,1]):
/// s[n,c] = gate(b2[c] + Σ_r W2[c,r]·act1(b1[r] + Σ_k W1[r,k]·mean_hw(x[n,k]))) + Offset, out [N,C,1,1].
/// </summary>
internal sealed class ChannelGateP
{
    public int B1 = -1, B2 = -1;    // [R] / [C] bias value ids, -1 none
    public ActivationKind Act1;     // None / Relu
    public bool Hard;               // clamp(Alpha·z + Beta, 0, 1), else sigmoid(z)
    public float Alpha, Beta;
    public float Offset;            // 1 when x·s + x folded into x·(s + 1)
}

/// <summary>
/// Scaled dot-product attention, out[n,h,t,:] = Σ_s softmax_s(Scale · q[n,h,t,:]·k[n,h,s,:]) v[n,h,s,:]
/// ([N,H,T,D] logical). In = [q, k, v] are views of earlier values: operand i reads In[i] at
/// logical index Dims[i] = the axes holding (n, h, t|s, d) (-1: size 1), with axis FixAxis[i]
/// (if >= 0) pinned to FixIndex[i]; any physical layout.
/// </summary>
internal sealed class AttentionP
{
    public float Scale = 1f;
    public required int[][] Dims;
    public required int[] FixAxis;
    public required int[] FixIndex;
    /// <summary>Output logical->physical layout chosen at fusion (its consumer's transpose dissolves).</summary>
    public int[]? OutLayout;
}

internal enum ReduceKind { Sum, Mean, Max, Min }

/// <summary>
/// Reduction over logical axes [Axis, Axis + Count) with keepdims (the output has the input's rank, those dims 1).
/// The layout pass keeps the run contiguous in storage; kernels see it as [outer, R, inner] of the storage shape
/// (<see cref="ReduceP.Split"/>).
/// </summary>
internal sealed class ReduceP
{
    public ReduceKind Kind;
    public int Axis, Count;

    /// <summary>(outer, reduced, inner) element counts of <paramref name="x"/>'s storage for this run.</summary>
    public (long outer, long r, long inner) Split(CValue x)
    {
        int[] l = x.Layout ?? Engine.Layout.Identity(x.Shape.Length), ps = x.PhysShape;
        int lo = int.MaxValue, hi = -1;
        for (int i = 0; i < l.Length; i++)
            if (l[i] >= Axis && l[i] < Axis + Count && ps[i] != 1) { lo = Math.Min(lo, i); hi = Math.Max(hi, i); }
        long outer = 1, r = 1, inner = 1;
        if (hi < 0) { foreach (int d in ps) outer *= d; return (outer, 1, 1); }
        for (int i = 0; i < ps.Length; i++)
            if (i < lo) outer *= ps[i]; else if (i <= hi) r *= ps[i]; else inner *= ps[i];
        return (outer, r, inner);
    }
}

internal sealed class PadP
{
    public required int[] Pads;     // [2*rank] begin..end
    public PadMode Mode = PadMode.Constant;
    public float Value;
}

internal sealed class TransposeP
{
    public required int[] Perm;
}

internal sealed class SliceP
{
    public required int[] Starts;
    public required int[] Ends;
    public required int[] Axes;
    public required int[] Steps;
}

internal sealed class ConcatP
{
    public int Axis;
    /// <summary>CPU plans: inputs already written in place inside the output buffer (their buffers are
    /// sub-ranges of it, see GraphCompiler.FuseConcat), which the kernel skips; null = none.</summary>
    public bool[]? InPlace;
    /// <summary>Session cache (physical shapes are fixed per plan): rows before the axis and per-input row
    /// widths (elements per outer row).</summary>
    internal (int outer, int[] counts)? Rows;
}

/// <summary>A resolved tensor value: compile-time constant or activation.</summary>
internal sealed class CValue
{
    public int[] Shape = [];
    public int DType;            // onnx dtype: 1 float, 7 int64
    public long[]? Ints;         // compile-time int content
    public float[]? Floats;      // compile-time float content (weights or small consts)
    public int Buf = -1;         // activation buffer id; >= 0 → runtime tensor
    public string Name = "";
    /// <summary>Physical dim order: physical dim i holds logical dim Layout[i]. null = identity.</summary>
    public int[]? Layout;
    /// <summary>Zero-copy view source (reshape/squeeze/unsqueeze/identity); -1 none.</summary>
    public int AliasOf = -1;
    /// <summary>CPU plans: &gt; 0 = a channel slice of a wider channels-last tensor in <see cref="Buf"/> (a concat input
    /// its producer writes in place, GraphCompiler.FuseConcat): element <see cref="ViewOffset"/> holds pixel 0,
    /// pixels are RowStride floats apart. 0 = dense.</summary>
    public int RowStride;
    /// <summary>Element offset of a strided view (<see cref="RowStride"/>) into its buffer.</summary>
    public int ViewOffset;
    /// <summary>Precision-sensitive activation (sampling coordinates, ...): GPU plans holding one use fp32
    /// storage (<see cref="ExecPlan.ExactStorage"/>). Runtime integers count as exact without the flag.</summary>
    public bool Exact;
    /// <summary>Host value (a loop counter or something computed from one): <see cref="Ints"/> / <see cref="Floats"/>
    /// hold its compile-time stand-in, the host evaluates the real value (see GraphCompiler.Loop.cs).</summary>
    public bool Host;
    /// <summary>The loop node a host value outside a loop body derives from.</summary>
    public ExecNode? HostLoop;
    public bool IsInt => Ints != null;
    public bool IsConst => Ints != null || Floats != null;
    public bool IsActivation => Buf >= 0;
    public long ElementCount => Shape.Aggregate(1L, (a, b) => a * b);
    /// <summary>Shape in storage order — what kernels address by.</summary>
    public int[] PhysShape => Layout is null ? Shape : Engine.Layout.Phys(Shape, Layout);
}

/// <summary>A buffer reference into either the activation arena or a const array.</summary>
internal readonly unsafe struct FBuf
{
    public readonly float[]? Data;
    public readonly float* Ptr;
    public readonly int Offset;
    public readonly int Length;
    public FBuf(float[] data, int offset, int length) { Data = data; Offset = offset; Length = length; }
    public FBuf(float* ptr, int length) { Ptr = ptr; Length = length; }
    public Span<float> Span => Data != null ? Data.AsSpan(Offset, Length) : new Span<float>(Ptr, Length);
}

/// <summary>One executable step: op + value ids.</summary>
internal sealed class ExecNode
{
    public required ExecOp Op;
    public required int[] In;    // value ids
    public required int[] Out;
    public object? P;
    public ExtOp? Ext;           // set when Op == ExecOp.Ext
    public int SrcNode = -1;     // onnx node index (diagnostics)
    public string Name = "";

    /// <summary>Value ids read through op params rather than <see cref="In"/> (bias / residual operands).</summary>
    public IEnumerable<int> ParamRefs()
    {
        // core params without an iterator (compile passes call this per node); extensions as before
        if (Ext is null)
            return P switch
            {
                ConvP { ConcatIn: { } ci } c => ConvRefs(c, ci),
                ConvP { PostAdd: >= 0 } c => ConvRefs(c, []),
                ConvP { BiasValue: >= 0, AddValue: >= 0 } c => [c.BiasValue, c.AddValue],
                ConvP { BiasValue: >= 0 } c => [c.BiasValue],
                ConvP { AddValue: >= 0 } c => [c.AddValue],
                GemmP { BiasValue: >= 0 } g => [g.BiasValue],
                ConvTP { BiasValue: >= 0 } t => [t.BiasValue],
                ChannelGateP { B1: >= 0, B2: >= 0 } s => [s.B1, s.B2],
                ChannelGateP { B1: >= 0 } s => [s.B1],
                ChannelGateP { B2: >= 0 } s => [s.B2],
                _ => Array.Empty<int>(),
            };
        return ParamRefsWithExt();
    }

    private static int[] ConvRefs(ConvP c, int[] concatIn)
    {
        var r = new List<int>(concatIn.Length + 2);
        if (c.BiasValue >= 0) r.Add(c.BiasValue);
        if (c.AddValue >= 0) r.Add(c.AddValue);
        if (c.PostAdd >= 0) r.Add(c.PostAdd);
        r.AddRange(concatIn);
        return [.. r];
    }

    private IEnumerable<int> ParamRefsWithExt()
    {
        switch (P)
        {
            case ConvP c:
                if (c.BiasValue >= 0) yield return c.BiasValue;
                if (c.AddValue >= 0) yield return c.AddValue;
                if (c.PostAdd >= 0) yield return c.PostAdd;
                if (c.ConcatIn is { } ci) foreach (int v in ci) yield return v;
                break;
            case GemmP g: if (g.BiasValue >= 0) yield return g.BiasValue; break;
            case ConvTP t: if (t.BiasValue >= 0) yield return t.BiasValue; break;
        }
        if (Ext is not null)
            foreach (int v in Ext.ParamRefs(this)) yield return v;
    }
}

/// <summary>Compiled graph ready for a session: exec nodes + buffer plan.</summary>
internal sealed class ExecPlan
{
    public required ExecNode[] Nodes;
    public required CValue[] Values;
    public required int[] BufSize;      // floats per activation buffer
    public required int[] BufOffset;    // arena offset per buffer
    public required int ArenaFloats;
    public required int InputValue;
    /// <summary>Every graph input, in graph order (InputValues[0] == InputValue); their buffers sit back to
    /// back in input order at the start of the input region.</summary>
    public int[] InputValues = [];
    public required int OutputValue;
    /// <summary>Every graph output, in graph order (OutputValues[0] == OutputValue). With more than one,
    /// their buffers sit back to back, in output order, in a region of their own at the end of the arena.</summary>
    public int[] OutputValues = [];
    /// <summary>Graph output names, in graph order (the ONNX names; the planned values may be renamed copies).</summary>
    public string[] OutputNames = [];

    /// <summary>Name of graph output <paramref name="index"/>.</summary>
    internal string OutputName(int index) => index < OutputNames.Length ? OutputNames[index] : Values[Outputs[index]].Name;
    /// <summary>
    /// Some activation carries integers (indices, counters, positions: an integer ONNX type other than bool) at
    /// runtime. They are float32 values, exact up to 2^24; fp16 storage is exact only up to 2048, so GPU backends
    /// run such a plan with fp32 storage (Vulkan and Metal). See docs/decisions.md.
    /// </summary>
    public bool RuntimeIntegers;
    /// <summary>
    /// Some activation must keep fp32 precision on the GPU (<see cref="CValue.Exact"/>, or a runtime integer),
    /// or the caller asked for it (<see cref="CompileOptions.ExactStorage"/>): Vulkan and Metal then compile the
    /// whole graph with fp32 storage (one flag per graph, not per buffer).
    /// </summary>
    public bool ExactStorage;
    /// <summary>Host-side evaluation after the plan's loops (values derived from loop counters), null without loops.</summary>
    public HostProgram? PostHost;
    /// <summary>Per graph output: where its length is decided at run time (a loop's trip count or a slice
    /// bounded by one), null when every output shape is static.</summary>
    public DynDim?[]? OutputDyn;
    /// <summary>Rank-4 activations stored channels-last (layout pass ran).</summary>
    public bool Nhwc;
    /// <summary>Input/output stay in plan layout (no boundary relayout); else logical NCHW.</summary>
    public bool PhysicalIo;
    /// <summary>The options the plan was compiled with (backend kernel choices read them).</summary>
    public CompileOptions? Options;

    /// <summary>Graph inputs, in graph order (plans built before multi-input support: the one input).</summary>
    internal int[] Inputs => InputValues.Length > 0 ? InputValues : [InputValue];

    /// <summary>Graph outputs, in graph order.</summary>
    internal int[] Outputs => OutputValues.Length > 0 ? OutputValues : [OutputValue];

    /// <summary>Arena span [first, first + count) in elements holding every output and each output's element
    /// offset into it (one output: just its buffer).</summary>
    internal (long first, long count, long[] offsets) OutputRegion()
    {
        int[] outs = Outputs;
        long first = long.MaxValue, end = 0;
        foreach (int v in outs) first = Math.Min(first, BufOffset[Values[v].Buf]);
        var offs = new long[outs.Length];
        for (int k = 0; k < outs.Length; k++)
        {
            long o = BufOffset[Values[outs[k]].Buf];
            offs[k] = o - first;
            end = Math.Max(end, o + Values[outs[k]].ElementCount);
        }
        return (first, end - first, offs);
    }

    /// <summary>Arena span [first, end) in elements holding every input (input buffers are planned back to
    /// back, input 0 first) and each input's element offset into it.</summary>
    internal (long first, long count, long[] offsets) InputRegion()
    {
        int[] ins = Inputs;
        long first = BufOffset[Values[ins[0]].Buf], end = first;
        var offs = new long[ins.Length];
        for (int k = 0; k < ins.Length; k++)
        {
            long o = BufOffset[Values[ins[k]].Buf];
            if (o < first) throw new InvalidOperationException("graph inputs are not laid out in input order");
            offs[k] = o - first;
            end = Math.Max(end, o + Values[ins[k]].ElementCount);
        }
        return (first, end - first, offs);
    }
}

/// <summary>Backend a plan is compiled for (fusions are restricted to what it implements).</summary>
internal enum PlanTarget { Cpu, Vulkan, Metal }

/// <summary>Plan compilation options.</summary>
/// <param name="Nhwc">plan in NHWC (channels-last) layout.</param>
/// <param name="PhysicalIo">graph input / output stay in the physical layout (no boundary transposes).</param>
/// <param name="MemFuse">memory fusions (conv+pool and extension memory passes; NHWC only).</param>
/// <param name="Target">backend the plan runs on.</param>
/// <param name="Extensions">consumer-registered operators and graph passes.</param>
/// <param name="OutputName">tensor to stop at instead of the graph output (nodes it does not need are dropped).</param>
/// <param name="LogicalOutput">output in the logical (ONNX) layout even when the I/O is physical.</param>
/// <param name="Fuse">structural fusions.</param>
/// <param name="StagedCoopConv">shared-staged conv_cm for dense convs on SG16 (Intel Xe2) devices (see below).</param>
/// <param name="Vec4Eltwise">GPU maxpool / bilinear / depthwise take 4 channels per invocation; null = the device default.</param>
/// <param name="InputShapes">shapes of graph inputs after the first (null entries: the model's static dims).</param>
internal sealed record CompileOptions(bool Nhwc, bool PhysicalIo = false, bool MemFuse = true,
    PlanTarget Target = PlanTarget.Cpu, EngineExtensions? Extensions = null, string? OutputName = null,
    bool LogicalOutput = false, bool Fuse = true, bool StagedCoopConv = false, bool? Vec4Eltwise = null,
    IReadOnlyList<int[]?>? InputShapes = null)
{
    // InputShapes: shapes of the graph inputs after the first (null / missing: the model's static
    // dims). Compared by reference in backend graph caches: reuse one options instance per shape set.
    // Vec4Eltwise: GPU maxpool / bilinear / depthwise take 4 channels per invocation when c % 4 == 0.
    // null = the device default (VkDevice.Vec4Eltwise: integrated and Intel GPUs); true everywhere
    // matches the old OCR engine, which used the vec4 kernels on every device.
    // StagedCoopConv: on 8x16x16 (SG16, Intel Xe2) devices, take the shared-staged conv_cm build
    // for dense convs. Much faster on wide feature maps, but some workloads (the OCR models)
    // intermittently lose the device with it on the Arc B580, so the default is the direct-load
    // family (pw_dot / conv_kdot / gemm_cm8). Opt in only for workloads stress-tested with it.
    /// <summary>
    /// Let the arena reuse the input buffers after their last read. Off by default: the input then
    /// stays intact for the whole run, so a caller may read or rerun it afterwards. A caller that
    /// writes a fresh input before every run (and reads only the output) can turn it on to lower the
    /// peak, e.g. a detector whose input is live while the first layers' outputs peak.
    /// </summary>
    public bool ReleaseInputs { get; init; }
    /// <summary>
    /// Compile GPU plans with fp32 activation storage even when no value is marked exact. For models whose
    /// activations overflow or lose too much in fp16 (large-magnitude necks before a thresholded output, e.g.
    /// PP-OCRv4 seal detection); costs bandwidth and the fp16-only fast paths. CPU plans are unaffected.
    /// </summary>
    public bool ExactStorage { get; init; }
    /// <summary>
    /// Fuse Resize → (Relu) → Add(·, [Relu](skip)) → 1x1 Conv (at most 8 outputs) → (Relu | Sigmoid)
    /// into one op that never stores the full-resolution intermediates (NHWC plans; e.g. U-Net style
    /// decoder tails). On by default; the output is the same up to float rounding.
    /// </summary>
    public bool FuseUpHead { get; init; } = true;
    /// <summary>
    /// Fuse the shift-MLP subgraph (constant Pad → 5-way channel split → per-group roll along H or W →
    /// Concat → unpad Slice) into one channel-shift op. On by default; the output is identical.
    /// </summary>
    public bool FuseChannelShift { get; init; } = true;
    /// <summary>
    /// Fuse Clip(Div(a, Clip(b, min = eps &gt; 0)), lo, hi), a guarded division, into one op that GPUs
    /// compute in fp32 (no fp16 rounding of max(b, eps) in between). On by default.
    /// </summary>
    public bool FuseSafeDiv { get; init; } = true;
    /// <summary>
    /// CPU NHWC plans: remove Concat copies (inputs read in place by 1x1 convs, or written in place by their
    /// producers; GraphCompiler.FuseConcat). On by default (SIMDONNX_NOFUSE_CONCAT=1 turns it off); the output is
    /// identical. GPU plans never get it.
    /// </summary>
    public bool FuseConcat { get; init; } = true;
    /// <summary>
    /// CPU plans: a Slice that is one contiguous range of its input becomes a view of the input buffer (no copy;
    /// GraphCompiler.FuseSliceViews). On by default (SIMDONNX_NOFUSE_SLICE=1 turns it off); the output is identical.
    /// </summary>
    public bool FuseSliceViews { get; init; } = true;
    /// <summary>
    /// CPU NHWC plans: a residual Add after a 1x1 conv's activation is summed by the conv's GEMM while its output
    /// tiles are in cache (<see cref="ConvP.PostAdd"/>; GraphCompiler.FusePostAdd). On by default
    /// (SIMDONNX_NOFUSE_POSTADD=1 turns it off); the output is identical.
    /// </summary>
    public bool FusePostAdd { get; init; } = true;
    /// <summary>
    /// CPU plans: kernels that read operands through strides (GridSample input and grid) take them in their
    /// planned storage order instead of a relayouted copy (LayoutPlanner). On by default (SIMDONNX_NOSTRIDED=1
    /// turns it off); the output is identical.
    /// </summary>
    public bool StridedOperands { get; init; } = true;
    public bool Gpu => Target != PlanTarget.Cpu;
    /// <summary>SIMDONNX_NHWC=0 (or legacy GCDRNET_NHWC=0) forces the all-NCHW plan (A/B oracle).</summary>
    public static bool DefaultNhwc { get; } = Env.Flag("NHWC") != "0";
    public static CompileOptions Default => new(DefaultNhwc);
    /// <summary>SIMDONNX_NOFUSE_MEM=1 disables the CPU memory fusions.</summary>
    public static bool MemFusions { get; } = Env.Flag("NOFUSE_MEM") != "1";
}

/// <summary>Engine environment switches: SIMDONNX_X, falling back to the legacy GCDRNET_X.</summary>
internal static class Env
{
    // read once per name: knobs are set before the engine starts, and compiles query them per node
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, string?> s_flags = new();

    public static string? Flag(string name) => s_flags.GetOrAdd(name, static n =>
        Environment.GetEnvironmentVariable("SIMDONNX_" + n) ?? Environment.GetEnvironmentVariable("GCDRNET_" + n));
}
