using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

/// <summary>
/// Compiles an <see cref="OnnxModel"/> into an <see cref="ExecPlan"/> for a
/// concrete input shape. All ONNX dynamic-shape plumbing (Shape/Squeeze/Div/
/// Mod/Concat/Slice on int64 scalars) is evaluated at compile time; remaining
/// float ops are emitted with fully resolved shapes.
/// </summary>
internal static partial class GraphCompiler
{
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static ExecPlan Compile(OnnxModel model, ReadOnlySpan<int> inputShape) =>
        Compile(model, inputShape, CompileOptions.Default);

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static ExecPlan Compile(OnnxModel model, ReadOnlySpan<int> inputShape, CompileOptions opt)
    {
        Kernels.KernelStatics.EnsureInitialized();   // constant folding and packing may run kernels
        var c = new Compiler(model);
        return c.Run(inputShape, opt);
    }

    /// <summary>Vulkan small-conv shaders (uphead skip recompute, convpool): dense stride-1
    /// conv, ic &lt; 8, oc a multiple of 8 (&lt;= 128), weights fit the 16 KB staging.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static bool GpuSmallConv(ConvP cp, int[] wShape, int ic) =>
        cp.Group == 1 && ic < 8 && wShape.Length == 4 && wShape[0] % 8 == 0 && wShape[0] <= 128
        && (long)wShape[0] * ic * wShape[2] * wShape[3] <= 4096
        && cp.Strides.All(s => s == 1) && cp.Dilations.All(d => d == 1)
        && cp.Act is ActivationKind.None or ActivationKind.Relu;

    internal static int[] ResolveReshapeShape(int[] inShape, long[] spec, bool allowZero, int inElems) =>
        Compiler.ResolveReshape(inShape, spec, allowZero, inElems);

    /// <summary>Row-major element strides of <paramref name="shape"/>.</summary>
    internal static int[] Strides(int[] shape)
    {
        int[] s = new int[shape.Length];
        int acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--) { s[i] = acc; acc *= shape[i]; }
        return s;
    }

    internal static void SliceRange(int[] inShape, long[] starts, long[] ends, long[] axes, long[] steps,
        out int[] outShape, out int[] st, out int[] en, out int[] step) =>
        Compiler.SliceBounds(inShape, starts, ends, axes, steps, out outShape, out st, out en, out step);

    private sealed partial class Compiler
    {
        private readonly OnnxModel _m;
        private readonly List<CValue> _values = [];
        private readonly Dictionary<string, int> _byName = new(StringComparer.Ordinal);
        private readonly List<ExecNode> _nodes = [];
        private readonly List<int> _bufSize = [];
        /// <summary>Tensor names some node reads or the graph outputs (optional outputs nobody reads may be skipped).</summary>
        private readonly HashSet<string> _consumed = new(StringComparer.Ordinal);
        /// <summary>value -> the smaller value it is a pure broadcast copy of (runtime Expand / x + 0 over constants
        /// too large to fold, see <see cref="FoldWouldExpand"/>). Elementwise consumers read the smaller value and
        /// broadcast it themselves, so the copies are pruned unless something needs the full tensor.</summary>
        private readonly Dictionary<int, int> _bcastOf = [];
        private int _inputValue = -1;
        private readonly List<int> _inputValues = [];

        public Compiler(OnnxModel m) => _m = m;

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int AddValue(CValue v)
        {
            int id = _values.Count;
            _values.Add(v);
            if (v.Name.Length != 0) _byName[v.Name] = id;
            return id;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int NewBuf(int size)
        {
            int id = _bufSize.Count;
            _bufSize.Add(size);
            return id;
        }

        private CValue V(int id) => _values[id];

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int Input(int i, OnnxNodeData n)
        {
            string name = n.Inputs[i];
            if (name.Length == 0) return -1;
            if (!_byName.TryGetValue(name, out int id))
                throw new InvalidDataException($"Node '{n.Name}' ({n.OpType}): input '{name}' not produced.");
            return id;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int[] Inputs(OnnxNodeData n, int skip = 0)
        {
            int[] ids = new int[n.Inputs.Count - skip];
            for (int i = skip; i < n.Inputs.Count; i++) ids[i - skip] = Input(i, n);
            return ids;
        }

        /// <summary>Int list given as input <paramref name="i"/> (newer opsets) or as attribute <paramref name="attr"/> (older); null if neither.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private long[]? IntsArg(OnnxNodeData n, int i, string attr)
        {
            if (n.Inputs.Count > i && n.Inputs[i].Length > 0) return V(Input(i, n)).Ints;
            long[] a = n.IntsAttr(attr);
            return a.Length > 0 || n.Attr(attr) is not null ? a : null;
        }

        private int _curNi;   // onnx node index currently being emitted (for SrcNode)
        private CompileOptions? _opt;

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int Emit(ExecOp op, int[] ins, CValue output, object? p, OnnxNodeData n)
        {
            int outId = AddValue(output);
            _nodes.Add(new ExecNode { Op = op, In = ins, Out = [outId], P = p, SrcNode = _curNi, Name = n.Name });
            return outId;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        public ExecPlan Run(ReadOnlySpan<int> inputShape, CompileOptions opt)
        {
            _opt = opt;
            _loopOpt = opt;
            OnnxGraphData g = _m.Graph;
            // sized up front: the emitters grow these one node / value at a time
            _values.Capacity = g.Initializers.Count + 2 * g.Nodes.Count + 16;
            _nodes.Capacity = g.Nodes.Count + 16;
            _bufSize.Capacity = g.Nodes.Count + 16;
#if !NETSTANDARD2_0
            _byName.EnsureCapacity(g.Initializers.Count + 2 * g.Nodes.Count + 16);
#endif
            foreach (OnnxTensorData t in g.Initializers)
            {
                int[] dims = t.DimsArray();
                if (ConstFold.IsFloatType(t.DataType))
                    AddValue(new CValue { Name = t.Name, Shape = dims, DType = 1, Floats = t.AsFloats() });
                else
                    AddValue(new CValue { Name = t.Name, Shape = dims, DType = t.DataType, Ints = t.AsInt64s() });
            }
            // graph inputs (some exporters also list the initializers there): the first takes inputShape,
            // the others CompileOptions.InputShapes or their static dims from the model
            var inputs = g.Inputs.Where(i => !_byName.ContainsKey(i.Name)).ToList();
            if (inputs.Count == 0) throw new NotSupportedException("The graph has no input.");
            for (int k = 0; k < inputs.Count; k++)
            {
                int[] shape;
                if (k == 0) shape = inputShape.ToArray();
                else if (opt.InputShapes is { } given && given.Count >= k && given[k - 1] is { } gs) shape = (int[])gs.Clone();
                else if (inputs[k].Shape is { } ms && ms.All(d => d > 0)) shape = ms;
                else throw new ArgumentException(
                    $"Graph input '{inputs[k].Name}' has dynamic dims: pass its shape in CompileOptions.InputShapes.", nameof(opt));
                int elems = 1;
                foreach (int d in shape) elems *= d;
                int buf = NewBuf(elems);
                // an integer / bool graph input is a runtime integer (float32-carried); keep its ONNX type
                int dtype = inputs[k].ElementType is 0 or OnnxTensorData.TypeFloat16 or OnnxTensorData.TypeDouble
                    ? 1 : inputs[k].ElementType;
                _inputValues.Add(AddValue(new CValue { Name = inputs[k].Name, Shape = shape, DType = dtype, Buf = buf }));
            }
            _inputValue = _inputValues[0];
            foreach (OnnxNodeData cn in g.Nodes)
                foreach (string i in cn.Inputs) if (i.Length > 0) _consumed.Add(i);
            foreach (var go in g.Outputs) _consumed.Add(go.Name);

            for (int ni = 0; ni < g.Nodes.Count; ni++)
            {
                OnnxNodeData n = g.Nodes[ni];
                _curNi = ni;
                EmitNode(n);
            }

            // graph outputs
            string[] names;
            int[] outputValues;
            if (opt.OutputName is { } outName)
            {
                if (!_byName.TryGetValue(outName, out int ov))
                    throw new ArgumentException($"Tensor '{outName}' is not produced by the graph.", nameof(opt));
                names = [outName];
                if (V(ov).Host) ov = HostFeed(ov);   // a loop counter read as an output
                if (V(ov).Buf < 0) ov = MaterializeOutput(ov, outName, []);
                outputValues = [ov];
            }
            else
            {
                if (g.Outputs.Count == 0) throw new NotSupportedException("The graph has no output.");
                names = g.Outputs.Select(o => o.Name).ToArray();
                outputValues = new int[names.Length];
                for (int k = 0; k < outputValues.Length; k++)
                {
                    if (!_byName.TryGetValue(names[k], out int ov))
                        throw new InvalidDataException($"Graph output '{names[k]}' is not produced.");
                    if (V(ov).Host) ov = HostFeed(ov);
                    outputValues[k] = names.Length == 1 && V(ov).Buf >= 0 ? ov : MaterializeOutput(ov, names[k], outputValues.AsSpan(0, k));
                }
            }
            FinishHost(outputValues);
            DynDim?[]? dyn = null;
            if (_dyn.Count > 0)
            {
                dyn = new DynDim?[names.Length];
                for (int k = 0; k < names.Length; k++)
                {
                    if (!_dyn.TryGetValue(names[k], out DynDim? d)) continue;
                    int[] shape = V(outputValues[k]).Shape;
                    // the run's output is a prefix of the planned buffer: every dim before the run-time sized one is 1
                    for (int a = 0; a < d.Axis; a++)
                        if (shape[a] != 1)
                            throw new NotSupportedException($"Output '{names[k]}': a run-time sized dim {d.Axis} after a dim of size {shape[a]}.");
                    dyn[k] = d;
                }
                if (dyn.All(x => x is null)) dyn = null;
            }
            ExecPlan plan = FuseAndPlan(_m, _nodes, _values, _bufSize, [.. _inputValues], outputValues, opt);
            if (names.Length > 1) plan.OutputNames = names;
            plan.PostHost = _hostProg;
            plan.OutputDyn = dyn;
            return plan;
        }

        /// <summary>
        /// One of several graph outputs as a runtime value with a buffer of its own: a constant (folded shape
        /// math, e.g. a detection count) becomes a value the plan writes on every run, and an output that shares
        /// its buffer with a graph input or an earlier output gets a copy.
        /// </summary>
        private int MaterializeOutput(int v, string name, ReadOnlySpan<int> earlier)
        {
            CValue x = V(v);
            bool shared = false;
            if (x.Buf >= 0)
            {
                foreach (int i in _inputValues) shared |= V(i).Buf == x.Buf;
                foreach (int o in earlier) shared |= V(o).Buf == x.Buf;
                if (!shared) return v;
            }
            else
            {
                float[] data = x.Floats ?? x.Ints?.Select(i => (float)i).ToArray()
                    ?? throw new InvalidDataException($"Graph output '{name}' has no value.");
                v = AddValue(new CValue { Name = name + "__const", Shape = x.Shape, DType = 1, Floats = data });
            }
            // x + 0: a plain copy that every backend runs (a broadcast scalar operand)
            int zero = AddValue(new CValue { Name = name + "__zero", Shape = [], DType = 1, Floats = [0f] });
            return Emit(ExecOp.Elementwise, [v, zero], ActivationValue(name + "__out", V(v).Shape), new EwP { Op = EwOp.Add },
                new OnnxNodeData { Name = name, OpType = "Output" });
        }

        // ---------- fusion + buffer planning ----------
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static ExecPlan FuseAndPlan(OnnxModel model, List<ExecNode> nodes, List<CValue> values,
            List<int> bufSize, int[] inputValues, int[] outputValues, CompileOptions opt)
        {
            int inputValue = inputValues[0];
            int outputValue = outputValues[0];
            // extra outputs: a sink node reads them, so the passes see them as used and keep them
            ExecNode? sink = outputValues.Length > 1
                ? new ExecNode { Op = ExecOp.Sink, In = outputValues.Skip(1).ToArray(), Out = [], Name = "outputs" } : null;
            if (sink is not null) nodes.Add(sink);
            // fusion passes operate on the logical graph and are layout-blind;
            // physical layout is decided afterwards by LayoutPlanner
            Prune(nodes, values, outputValue);
            bool fuse = opt.Fuse && Env.Flag("NOFUSE") != "1";
            if (fuse)
            {
                Fuse(model, nodes, values, outputValue, opt);
                RunPasses(PassStage.Logical, nodes, values, outputValue, opt);
                // NHWC-only kernels (CPU channels-last + GPU); the NCHW oracle plan keeps the plain ops
                if (opt.Nhwc && Env.Flag("NOFUSE_UP") != "1")
                    FuseResizeAdd(nodes, values, outputValue);
            }
            if (opt.Nhwc)
                LayoutPlanner.Run(nodes, values, bufSize, inputValues, ref outputValue, opt.PhysicalIo,
                    opt.PhysicalIo && !opt.LogicalOutput, cpu: !opt.Gpu && opt.StridedOperands && Env.Flag("NOSTRIDED") != "1");
            if (opt.Nhwc && opt.MemFuse && CompileOptions.MemFusions && fuse)
            {
                RunPasses(PassStage.Physical, nodes, values, outputValue, opt);
                FuseMemory(nodes, values, outputValue, opt.Gpu);
            }

            if (sink is not null)
            {
                // the layout pass may have pointed the sink at relayouted copies
                outputValues = [outputValue, .. sink.In];
                nodes.Remove(sink);
            }
            else outputValues = [outputValue];   // the layout pass may have replaced it with a relayouted copy
            if (fuse && opt.Nhwc && !opt.Gpu && opt.FusePostAdd && Env.Flag("NOFUSE_POSTADD") != "1")
                FusePostAdd(nodes, values);
            // CPU only: GPU plans keep their concats (shaders address dense buffers)
            Dictionary<int, (int parent, int off)>? subBufs = fuse && opt.Nhwc && !opt.Gpu && opt.FuseConcat && Env.Flag("NOFUSE_CONCAT") != "1"
                ? FuseConcat(nodes, values, bufSize, inputValues, outputValues) : null;
            if (fuse && opt.Nhwc && !opt.Gpu && opt.FuseSliceViews && Env.Flag("NOFUSE_SLICE") != "1")
                subBufs = FuseSliceViews(nodes, values, bufSize, inputValues, outputValues, subBufs);
            PlanArena(nodes, values, bufSize, inputValues, outputValues, opt.ReleaseInputs,
                out int[] offsets, out int arenaFloats, subBufs);
            if (Env.Flag("DUMP") == "2")
            {
                string Vs(int v) => v < 0 ? "-" : $"v{v}/b{values[v].Buf}[{string.Join('x', values[v].Shape)}]{(values[v].Layout is { } l && !Layout.IsIdentity(l) ? Layout.Str(l) : "")}";
                for (int i = 0; i < nodes.Count; i++)
                {
                    ExecNode m = nodes[i];
                    string extra = m.P switch
                    {
                        TransposeP t => $" perm=[{string.Join(',', t.Perm)}]",
                        ConvP c => $" k={c.Kernel[0]}x{c.Kernel[1]} s={c.Strides[0]} g={c.Group} add={Vs(c.AddValue)}{(c.PostAdd >= 0 ? $" postadd={Vs(c.PostAdd)}" : "")} act={c.Act}{(c.Pool is { } pl ? $" +maxpool{(pl.FuseRelu ? "+relu" : "")}" : "")}{(c.ConcatIn is { } ci ? $" concat=[{string.Join(' ', ci.Select(Vs))}]" : "")}",
                        GemmP g => $" act={g.Act}",
                        ConcatP c => $" axis={c.Axis}{(c.InPlace is { } ip ? $" inplace={ip.Count(x => x)}/{ip.Length}" : "")}",
                        EwP e => $" {e.Op} act={e.Act}",
                        _ => m.Ext is { } x ? $" {x.Name} {m.P}" : "",
                    };
                    Console.Error.WriteLine($"  #{i,-3} {m.Op,-14} {string.Join(' ', m.In.Select(Vs))} -> {string.Join(' ', m.Out.Select(Vs))}{extra}");
                }
            }
            if (Env.Flag("DUMP") == "1")
            {
                var hist = nodes.GroupBy(m => m.Ext?.Name ?? m.Op.ToString()).OrderByDescending(g => g.Count());
                Console.Error.WriteLine($"[plan] {nodes.Count} nodes, arena {arenaFloats * 4.0 / 1e6:F1} MB");
                foreach (var h in hist) Console.Error.WriteLine($"  {h.Key,-14} x{h.Count()}");
            }
            return new ExecPlan
            {
                Nodes = nodes.ToArray(),
                Values = values.ToArray(),
                BufSize = bufSize.ToArray(),
                BufOffset = offsets,
                ArenaFloats = arenaFloats,
                InputValue = inputValue,
                InputValues = inputValues,
                OutputValue = outputValue,
                OutputValues = outputValues,
                RuntimeIntegers = nodes.Any(nd => nd.Out.Any(o => values[o].Buf >= 0 && IsIntegerType(values[o].DType))
                    || nd.P is LoopP { Body.RuntimeIntegers: true }),
                ExactStorage = opt.ExactStorage
                    // Exact counts for constants too (a constant GridSample grid): the GPU packs constants in the
                    // plan's storage type
                    || nodes.Any(nd => nd.Out.Concat(nd.In).Any(o => values[o].Exact || (values[o].Buf >= 0 && IsIntegerType(values[o].DType)))
                        || nd.P is LoopP { Body.ExactStorage: true }),
                Nhwc = opt.Nhwc,
                PhysicalIo = opt.Nhwc && opt.PhysicalIo,
                Options = opt,
            };
        }

        /// <summary>Drops nodes that do not contribute to the output (heads cut at an inner tensor).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void Prune(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var live = new HashSet<int>();
            void Mark(int v) { while (v >= 0 && live.Add(v)) v = values[v].AliasOf; }
            Mark(outputValue);
            var keep = new bool[nodes.Count];
            for (int i = nodes.Count - 1; i >= 0; i--)
            {
                ExecNode n = nodes[i];
                if (n.Op == ExecOp.Sink) keep[i] = true;
                foreach (int o in n.Out)
                    if (live.Contains(o)) { keep[i] = true; break; }
                if (!keep[i]) continue;
                foreach (int v in n.In) Mark(v);
                foreach (int v in n.ParamRefs()) Mark(v);
            }
            // one compaction instead of a RemoveAt per dead node (a head cut drops the whole tail)
            int w = 0;
            for (int i = 0; i < nodes.Count; i++)
                if (keep[i]) nodes[w++] = nodes[i];
            nodes.RemoveRange(w, nodes.Count - w);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void RunPasses(PassStage stage, List<ExecNode> nodes, List<CValue> values, int outputValue, CompileOptions opt)
        {
            var ctx = new PassContext(nodes, values, outputValue, opt);
            // built-in pattern fusions first, in the slot consumer extensions run in
            if (stage == PassStage.Logical)
            {
                if (opt.FuseChannelShift) FuseShiftPass.Instance.Run(ctx);
                if (opt.FuseUpHead) FuseUpHeadPass.Instance.Run(ctx);
                if (opt.FuseSafeDiv) FuseSafeDivPass.Instance.Run(ctx);
            }
            else if (opt.FuseUpHead) UpHeadSkipRecomputePass.Instance.Run(ctx);
            if (opt.Extensions is not { } ext) return;
            foreach (GraphPass p in ext.Passes)
                if (p.Stage == stage) p.Run(ctx);
        }

        /// <summary>Structural fusions over the exec node list (single consumer chains).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void Fuse(OnnxModel model, List<ExecNode> nodes, List<CValue> values, int outputValue, CompileOptions opt)
        {
            // pass 1: Pad -> Conv  (fold reflect/constant padding into the conv)
            // pass 2: Conv -> Relu (activation epilogue)
            // pass 3: Div(x,√2) Erf Add(x,1) Mul(x,0.5) Mul(x0) -> Gelu
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode n = nodes[i];
                if (n.Op == ExecOp.Conv && n.P is ConvP cp && cp.Pads.All(p => p == 0))
                {
                    int src = n.In[0];
                    ExecNode? pad = nodes.FirstOrDefault(m => m.Out.Length == 1 && m.Out[0] == src && m.Op == ExecOp.Pad);
                    if (pad != null && SoleUse(nodes, src, i) && pad.P is PadP pp && pp.Mode != PadMode.Edge &&
                        PadsOnlySpatial(pp.Pads, values[src].Shape.Length))
                    {
                        cp.Pads = [pp.Pads[2], pp.Pads[3], pp.Pads[2 + values[src].Shape.Length], pp.Pads[3 + values[src].Shape.Length]];
                        cp.PadMode = pp.Mode;
                        cp.PadValue = pp.Value;
                        n.In[0] = pad.In[0];
                        nodes.RemoveAt(nodes.IndexOf(pad));
                        i--;
                        continue;
                    }
                }
            }
            // Relu/Sigmoid/elementwise-tail fusions
            FuseBiasAdd(model, nodes, values, outputValue);
            FuseLayerNorm(nodes, values);
            FuseGatedAct(nodes, values, outputValue);
            for (int i = 0; i + 1 < nodes.Count; i++)
            {
                ExecNode a = nodes[i], b = nodes[i + 1];
                if (a.Op == ExecOp.Conv && b.Op == ExecOp.Relu && b.In[0] == a.Out[0] &&
                    SoleUse(nodes, a.Out[0], i + 1))
                {
                    ((ConvP)a.P!).Act = ActivationKind.Relu;
                    a.Out = [b.Out[0]];   // keeps the graph output value when b produced it
                    nodes.RemoveAt(i + 1);
                    i--;
                }
                else if (a.Op == ExecOp.BatchToSpace && b.Op == ExecOp.Relu && b.In[0] == a.Out[0] && i > 0 &&
                    nodes[i - 1] is { Op: ExecOp.Conv, P: ConvP { Act: ActivationKind.None, AddValue: < 0, Pool: null } } dc &&
                    dc.Out[0] == a.In[0] && SoleUse(nodes, a.In[0], i) && SoleUse(nodes, a.Out[0], i + 1))
                {
                    // decomposed dilated conv: the relu moves into the conv epilogue (an elementwise
                    // op commutes with the phase shuffle)
                    ((ConvP)dc.P!).Act = ActivationKind.Relu;
                    a.Out = [b.Out[0]];
                    nodes.RemoveAt(i + 1);
                    i--;
                }
                else if (a.Op == ExecOp.MaxPool && b.Op == ExecOp.Relu && b.In[0] == a.Out[0] &&
                    SoleUse(nodes, a.Out[0], i + 1))
                {
                    ((PoolP)a.P!).FuseRelu = true;
                    a.Out = [b.Out[0]];   // keeps the graph output value when b produced it
                    nodes.RemoveAt(i + 1);
                    i--;
                }
                else if (a.Op == ExecOp.ResizeBilinear && b.Op == ExecOp.Relu && b.In[0] == a.Out[0] &&
                    SoleUse(nodes, a.Out[0], i + 1))
                {
                    ((ResizeP)a.P!).FuseRelu = true;
                    a.Out = [b.Out[0]];   // keeps the graph output value when b produced it
                    nodes.RemoveAt(i + 1);
                    i--;
                }
                else if (a.Op == ExecOp.Elementwise && b.Op == ExecOp.Relu && b.In[0] == a.Out[0] &&
                    SoleUse(nodes, a.Out[0], i + 1))
                {
                    ((EwP)a.P!).Act = ActivationKind.Relu;
                    a.Out = [b.Out[0]];   // keeps the graph output value when b produced it
                    nodes.RemoveAt(i + 1);
                    i--;
                }
            }
            FuseConvResidual(nodes, values, outputValue);
            FuseGelu(nodes, values);
            FuseConvTBias(nodes, values);
            CommuteActBeforeTranspose(nodes, values);
            FuseLateAct(nodes, values);
            if (Env.Flag("NOFUSE_SE") != "1") FuseChannelGate(nodes, values, outputValue);
            FuseScaledTanh(nodes, values, outputValue);
            FuseSpaceToDepth(nodes, values, outputValue);
            if (Env.Flag("NOFUSE_ATTN") != "1" && FuseAttention(nodes, values, outputValue))
                Prune(nodes, values, outputValue);   // the q / k / v slices and transposes it reads through
        }

        /// <summary>
        /// Squeeze-excitation: GlobalAvgPool -> 1x1 Conv (+relu) -> 1x1 Conv -> HardSigmoid / Sigmoid becomes
        /// one <see cref="ExecOp.ChannelGate"/> (every [N,*,1,1] intermediate read by the chain only), and
        /// Add(x, Mul(x, s)) of such a gate folds into Mul(x, s + 1): one full-size pass less.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseChannelGate(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var bx = new BufIndex(nodes, values, outputValue);
            static bool Pointwise(ConvP c) => c.Group == 1 && c.Kernel is [1, 1] && c.Strides is [1, 1]
                && c.Pads.All(q => q == 0) && c.Dilations.All(d => d == 1) && c.AddValue < 0 && c.Pool is null;
            // the producer of a value read through any zero-copy view (paddle2onnx reshapes between the SE
            // convs), when that read is the buffer's only one and the view keeps the dims
            ExecNode? Feed(int v)
            {
                if (!bx.Single(v) || bx.Producer(v) is not { Out.Length: 1 } m) return null;
                return Squeezed(values[m.Out[0]].Shape).SequenceEqual(Squeezed(values[v].Shape)) ? m : null;
            }
            bool any = false;
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode gate = nodes[i];
                if (gate.Op is not (ExecOp.HardSigmoid or ExecOp.Sigmoid) || gate.In.Length != 1) continue;
                if (Feed(gate.In[0]) is not { P: ConvP c2 } conv2 || !Pointwise(c2) || c2.Act != ActivationKind.None) continue;
                if (Feed(conv2.In[0]) is not { P: ConvP c1 } conv1 || !Pointwise(c1)
                    || c1.Act is not (ActivationKind.None or ActivationKind.Relu)) continue;
                if (Feed(conv1.In[0]) is not { Op: ExecOp.GlobalAvgPool } gap) continue;
                int x = gap.In[0];
                int[] w1 = values[conv1.In[1]].Shape, w2 = values[conv2.In[1]].Shape;
                if (values[x].Shape.Length != 4 || w1.Length != 4 || w2.Length != 4
                    || values[conv1.In[1]].Floats is null || values[conv2.In[1]].Floats is null) continue;
                int c = values[x].Shape[1], r = w1[0];
                // the GPU gate kernels keep the channel means and the hidden layer in shared memory
                if (w1[1] != c || w2[0] != c || w2[1] != r || c > 2048 || r > 1024) continue;
                var p = new ChannelGateP { B1 = c1.BiasValue, B2 = c2.BiasValue, Act1 = c1.Act };
                if (gate.P is HardSigmoidP hp) { p.Hard = true; p.Alpha = hp.Alpha; p.Beta = hp.Beta; }
                var fused = new ExecNode
                {
                    Op = ExecOp.ChannelGate, In = [x, conv1.In[1], conv2.In[1]], Out = gate.Out, P = p,
                    SrcNode = gate.SrcNode, Name = gate.Name,
                };
                // x keeps one reader (gap -> gate); the intermediates' buffers are dead
                nodes[nodes.IndexOf(gap)] = null!;
                nodes[nodes.IndexOf(conv1)] = null!;
                nodes[nodes.IndexOf(conv2)] = null!;
                nodes[i] = fused;
                bx.SetProducer(gate.Out[0], fused);
                any = true;
            }
            if (!any) return;
            nodes.RemoveAll(n => n is null);

            // x + x·s == x·(s + 1): the residual Add of an RSE block folds into the gate
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode add = nodes[i];
                if (add is null || add.Op != ExecOp.Elementwise || add.P is not EwP { Op: EwOp.Add, Act: ActivationKind.None }
                    || add.In.Length != 2) continue;
                for (int k = 0; k < 2; k++)
                {
                    int x = add.In[k], m = add.In[1 - k];
                    if (!bx.Single(m) || bx.Producer(m) is not { Op: ExecOp.Elementwise, P: EwP { Op: EwOp.Mul, Act: ActivationKind.None } } mul
                        || mul.In.Length != 2 || mul.Out[0] != m) continue;
                    int s = mul.In[0] == x ? mul.In[1] : mul.In[1] == x ? mul.In[0] : -1;
                    if (s < 0 || !bx.Single(s) || bx.Producer(s) is not { P: ChannelGateP { Offset: 0f } gp } g || g.In[0] != x) continue;
                    if (!values[x].Shape.SequenceEqual(values[add.Out[0]].Shape)) continue;
                    gp.Offset = 1f;
                    mul.Out = add.Out;
                    bx.SetProducer(add.Out[0], mul);
                    bx.Unread(x);
                    nodes[i] = null!;
                    break;
                }
            }
            nodes.RemoveAll(n => n is null);
        }

        /// <summary>Mul(x, s) -> Tanh -> Mul(·, t) with scalar consts s, t (soft clamps such as 3·tanh(x / 3))
        /// becomes one Tanh with <see cref="TanhP"/> scales: two full-size passes less.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseScaledTanh(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var bx = new BufIndex(nodes, values, outputValue);
            float Scalar(int v) => values[v].Floats is [var f] ? f : float.NaN;
            bool any = false;
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode t = nodes[i];
                if (t is null || t.Op != ExecOp.Tanh || t.In.Length != 1) continue;
                var p = (TanhP?)t.P ?? new TanhP();
                // input side: x * s (either operand order), the product read only by the tanh
                if (bx.Single(t.In[0]) && bx.Producer(t.In[0]) is { Op: ExecOp.Elementwise, P: EwP { Op: EwOp.Mul, Act: ActivationKind.None } } m
                    && m.Out[0] == t.In[0] && m.In.Length == 2)
                {
                    int k = !float.IsNaN(Scalar(m.In[1])) ? 1 : !float.IsNaN(Scalar(m.In[0])) ? 0 : -1;
                    if (k >= 0 && values[m.In[1 - k]].Shape.SequenceEqual(values[t.Out[0]].Shape))
                    {
                        p.InScale *= Scalar(m.In[k]);
                        t.In = [m.In[1 - k]];
                        nodes[nodes.IndexOf(m)] = null!;
                        any = true;
                    }
                }
                // output side: tanh(·) * t, the tanh read only by that Mul
                int o = t.Out[0];
                if (bx.Single(o) && nodes.Find(x => x is not null && x.In.Contains(o)) is
                    { Op: ExecOp.Elementwise, P: EwP { Op: EwOp.Mul, Act: ActivationKind.None } } mo && mo.In.Length == 2)
                {
                    int k = mo.In[0] == o ? 1 : 0;
                    if (mo.In[1 - k] == o && !float.IsNaN(Scalar(mo.In[k])) && values[mo.Out[0]].Shape.SequenceEqual(values[o].Shape))
                    {
                        p.OutScale *= Scalar(mo.In[k]);
                        t.Out = mo.Out;
                        bx.SetProducer(mo.Out[0], t);
                        nodes[nodes.IndexOf(mo)] = null!;
                        any = true;
                    }
                }
                t.P = p;
            }
            if (any) nodes.RemoveAll(n => n is null);
        }

        /// <summary>
        /// Zero-copy reshapes -> one rank 5/6 Transpose -> zero-copy reshapes from a [N,C,H,W] value to
        /// [N,C·b²,H/b,W/b] (a pixel unshuffle as torch exports it) becomes one <see cref="ExecOp.SpaceToDepth"/>
        /// when its element map is SpaceToDepth's (CRD or DCR order): checked along every output axis and at
        /// pseudo-random points. Saves the rank-6 relayouts the planner would otherwise insert.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseSpaceToDepth(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var bx = new BufIndex(nodes, values, outputValue);
            bool any = false;
            for (int ti = 0; ti < nodes.Count; ti++)
            {
                ExecNode t = nodes[ti];
                if (t.Op != ExecOp.Transpose || t.P is not TransposeP tp || t.In.Length != 1 || values[t.In[0]].Shape.Length < 5) continue;
                // back to the materialized 4D source through same-buffer views
                int u = t.In[0], x = u;
                while (values[x].AliasOf is int a and >= 0 && values[a].Buf == values[x].Buf) x = a;
                if (values[x].Shape.Length != 4 || values[x].Buf < 0) continue;
                // forward: the transpose output is read only through one chain of views ending at a 4D value
                int w = t.Out[0], wb = values[w].Buf, y = w;
                if (w == outputValue || !bx.Single(w)) continue;
                while (true)
                {
                    int next = -1, kids = 0;
                    for (int v = 0; v < values.Count; v++)
                        if (values[v].AliasOf == y && values[v].Buf == wb && Readers(v)) { next = v; kids++; }
                    if (kids != 1) break;
                    y = next;
                }
                if (y == w || values[y].Shape.Length != 4 || nodes.Any(m => m != t && m.In.Any(v => values[v].Buf == wb && v != y))) continue;
                int[] xs = values[x].Shape, ys = values[y].Shape;
                if (xs[0] != ys[0] || ys[1] % xs[1] != 0) continue;
                int bb = ys[1] / xs[1], b = (int)Math.Round(Math.Sqrt(bb));
                if (b < 2 || b * b != bb || xs[2] != ys[2] * b || xs[3] != ys[3] * b) continue;
                int[] ws = values[w].Shape, us = values[u].Shape;
                long Map(long yflat)
                {
                    // y and w share row-major element order, as do u and x; the transpose links w to u
                    Span<long> iw = stackalloc long[ws.Length], iu = stackalloc long[us.Length];
                    for (int d = ws.Length - 1; d >= 0; d--) { iw[d] = yflat % ws[d]; yflat /= ws[d]; }
                    for (int d = 0; d < ws.Length; d++) iu[tp.Perm[d]] = iw[d];
                    long f = 0;
                    for (int d = 0; d < us.Length; d++) f = f * us[d] + iu[d];
                    return f;
                }
                long Want(long n, long c, long h, long wq, bool crd)
                {
                    int cx = xs[1];
                    long sub = crd ? c % bb : c / cx, ch = crd ? c / bb : c % cx;
                    long i = sub / b, j = sub % b;
                    return ((n * cx + ch) * xs[2] + h * b + i) * xs[3] + wq * b + j;
                }
                bool Matches(bool crd)
                {
                    long total = (long)ys[0] * ys[1] * ys[2] * ys[3];
                    var rng = new Random(17);
                    for (int k = 0; k < 4096; k++)
                    {
                        long n, c, h, wq;
                        if (k < 4 * 64)
                        {
                            // sweep one axis at a time (others at a non-zero point)
                            int axis = k / 64, step = k % 64;
                            long[] idx = [ys[0] / 2, ys[1] / 3, ys[2] / 3, ys[3] / 3];
                            idx[axis] = Math.Min(ys[axis] - 1, (long)step * ys[axis] / 64);
                            (n, c, h, wq) = (idx[0], idx[1], idx[2], idx[3]);
                        }
                        else
                        {
                            long r = (long)(rng.NextDouble() * total);
                            wq = r % ys[3]; r /= ys[3]; h = r % ys[2]; r /= ys[2]; c = r % ys[1]; n = r / ys[1];
                        }
                        long yflat = ((n * ys[1] + c) * ys[2] + h) * ys[3] + wq;
                        if (Map(yflat) != Want(n, c, h, wq, crd)) return false;
                    }
                    return true;
                }
                bool? crdMode = Matches(true) ? true : Matches(false) ? false : null;
                if (crdMode is null) continue;
                // y becomes the produced value (the transpose's buffer, same size); w and the views are dead
                values[y].AliasOf = -1;
                nodes[ti] = new ExecNode
                {
                    Op = ExecOp.SpaceToDepth, In = [x], Out = [y], P = new DepthToSpaceP { Block = b, Crd = crdMode.Value },
                    SrcNode = t.SrcNode, Name = t.Name,
                };
                any = true;
            }
            if (any) Prune(nodes, values, outputValue);

            // a view somebody reads (directly or through further views)
            bool Readers(int v)
            {
                foreach (ExecNode m in nodes) if (m.In.Contains(v)) return true;
                foreach (CValue c in values) if (c.AliasOf == v) return true;
                return v == outputValue;
            }
        }

        private static int[] Squeezed(int[] shape) => shape.Where(d => d != 1).ToArray();

        /// <summary>Producers and reader counts per activation buffer: zero-copy views share their source's
        /// buffer, so a read through any view counts and dead views (folded shape math) do not.</summary>
        private sealed class BufIndex
        {
            private readonly List<CValue> _values;
            private readonly Dictionary<int, ExecNode> _prod = new();
            private readonly Dictionary<int, int> _readers = new();
            private readonly int _outBuf;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public BufIndex(List<ExecNode> nodes, List<CValue> values, int outputValue)
            {
                _values = values;
                _outBuf = values[outputValue].Buf;
                foreach (ExecNode m in nodes)
                {
                    if (m is null) continue;
                    foreach (int o in m.Out) if (values[o].Buf >= 0) _prod[values[o].Buf] = m;
                    foreach (int v in m.In) Read(v, 1);
                    foreach (int v in m.ParamRefs()) Read(v, 1);
                }
            }
            private void Read(int v, int d)
            {
                int b = _values[v].Buf;
                if (b >= 0) _readers[b] = (_readers.TryGetValue(b, out int n) ? n : 0) + d;
            }
            public ExecNode? Producer(int v) => _values[v].Buf is int b and >= 0 && _prod.TryGetValue(b, out ExecNode? m) ? m : null;
            /// <summary>One node reads the value's buffer, which is not the graph output's.</summary>
            public bool Single(int v) => _values[v].Buf is int b and >= 0 && b != _outBuf && _readers.TryGetValue(b, out int n) && n == 1;
            public void SetProducer(int v, ExecNode m) { if (_values[v].Buf >= 0) _prod[_values[v].Buf] = m; }
            public void Unread(int v) => Read(v, -1);
        }

        /// <summary>
        /// MatMul(Softmax([scale ·] MatMul(q, kᵀ)), v) becomes one <see cref="ExecOp.Attention"/> reading q / k / v
        /// through the transposes, single-index slices (a packed qkv tensor) and scalar Muls that produce them, so
        /// none of those copies runs (the transposes would be relayouts: MatMul reads identity layouts). GPU and CPU
        /// plans (<see cref="Kernels.Attn"/>); SIMDONNX_NOFUSE_ATTN=1 disables it. Rank 3 or 4, head sizes up to 64
        /// (the GPU kernel keeps one query row and its accumulator in registers).
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool FuseAttention(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var ix = new UseIndex(nodes, values);   // exact producers: the walk below maps axes through views itself
            var bx = new BufIndex(nodes, values, outputValue);
            bool Single(int v) => bx.Single(v);
            // producer of v through same-shape views (Identity / no-op reshapes)
            ExecNode? Prod(int v)
            {
                while (ix.Producer(v) is null && values[v].AliasOf is int a and >= 0 && values[a].Buf == values[v].Buf
                    && values[a].Shape.SequenceEqual(values[v].Shape)) v = a;
                return ix.Producer(v);
            }
            float ScalarOf(int v) => values[v].Floats is { Length: 1 } f ? f[0] : float.NaN;
            bool any = false;
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode pv = nodes[i];
                if (pv is null || pv.Op != ExecOp.MatMul || pv.In.Length != 2) continue;
                int rank = values[pv.Out[0]].Shape.Length;
                if (rank is not (3 or 4)) continue;
                if (Prod(pv.In[0]) is not { Op: ExecOp.Softmax } sm || !Single(pv.In[0])) continue;
                float scale = 1f;
                int sv = sm.In[0];
                var dead = new List<ExecNode> { sm };
                if (Prod(sv) is { Op: ExecOp.Elementwise, P: EwP { Act: ActivationKind.None } ep } scl
                    && ep.Op is EwOp.Mul or EwOp.Div && Single(sv))
                {
                    int ci = !float.IsNaN(ScalarOf(scl.In[1])) ? 1 : ep.Op == EwOp.Mul && !float.IsNaN(ScalarOf(scl.In[0])) ? 0 : -1;
                    if (ci >= 0)
                    {
                        float f = ScalarOf(scl.In[ci]);
                        scale = ep.Op == EwOp.Mul ? f : 1f / f;
                        sv = scl.In[1 - ci];
                        dead.Add(scl);
                    }
                }
                if (Prod(sv) is not { Op: ExecOp.MatMul } qk || qk.In.Length != 2 || !Single(sv)) continue;
                dead.Add(qk);
                int[] qs = values[qk.In[0]].Shape, ks = values[qk.In[1]].Shape, vs = values[pv.In[1]].Shape;
                if (qs.Length != rank || ks.Length != rank || vs.Length != rank || values[sv].Shape.Length != rank) continue;
                bool batchOk = true;
                for (int d = 0; d < rank - 2; d++) batchOk &= qs[d] == ks[d] && qs[d] == vs[d];
                if (!batchOk || ks[^2] != qs[^1] || vs[^2] != ks[^1] || qs[^1] > 64 || vs[^1] > 64) continue;
                // canonical (n, h, t|s, d) axes of each MatMul operand; rank 3 has no n
                int b = rank - 4;   // -1 for rank 3
                int[] qDims = [b >= 0 ? 0 : -1, rank - 3, rank - 2, rank - 1];
                int[] kDims = [b >= 0 ? 0 : -1, rank - 3, rank - 1, rank - 2];   // the operand is kᵀ
                int[] vDims = [b >= 0 ? 0 : -1, rank - 3, rank - 2, rank - 1];
                var q = Walk(qk.In[0], qDims, allowScale: true);
                var k = Walk(qk.In[1], kDims, allowScale: true);
                var v = Walk(pv.In[1], vDims, allowScale: false);
                if (q.src < 0 || k.src < 0 || v.src < 0) continue;
                scale *= q.scale * k.scale;
                // the consumer's [0,2,1,3] transpose (heads back next to the head size) dissolves into our layout
                int[]? outLayout = null;
                int ov = pv.Out[0];
                if (rank == 4 && bx.Single(ov) && nodes.Find(m => m is not null && m.In.Contains(ov)) is
                    { Op: ExecOp.Transpose, P: TransposeP { Perm: [0, 2, 1, 3] } })
                    outLayout = [0, 2, 1, 3];
                var att = new ExecNode
                {
                    Op = ExecOp.Attention, In = [q.src, k.src, v.src], Out = pv.Out, SrcNode = pv.SrcNode, Name = pv.Name,
                    P = new AttentionP
                    {
                        Scale = scale, Dims = [q.dims, k.dims, v.dims], FixAxis = [q.fix, k.fix, v.fix],
                        FixIndex = [q.fixIndex, k.fixIndex, v.fixIndex], OutLayout = outLayout,
                    },
                };
                foreach (ExecNode d in dead) { ix.Remove(d); nodes[nodes.IndexOf(d)] = null!; }
                ix.Remove(pv);
                nodes[i] = att;
                ix.Add(att);
                any = true;
            }
            if (any) nodes.RemoveAll(n => n is null);
            return any;

            // follows a MatMul operand back through transposes, squeeze / unsqueeze views, one single-index
            // slice and (q / k) scalar Muls to the value the kernel reads
            (int src, int[] dims, int fix, int fixIndex, float scale) Walk(int v, int[] dims, bool allowScale)
            {
                dims = (int[])dims.Clone();
                int fix = -1, fixIndex = 0;
                float scale = 1f;
                for (int guard = 0; guard < 16; guard++)
                {
                    CValue cv = values[v];
                    ExecNode? p = ix.Producer(v);
                    if (p is { Op: ExecOp.Transpose, P: TransposeP tp } && p.In.Length == 1)
                    {
                        for (int j = 0; j < 4; j++) if (dims[j] >= 0) dims[j] = tp.Perm[dims[j]];
                        if (fix >= 0) fix = tp.Perm[fix];
                        v = p.In[0];
                        continue;
                    }
                    if (p is { Op: ExecOp.Slice, P: SliceP sp } && p.In.Length == 1 && fix < 0)
                    {
                        int[] ss = values[p.In[0]].Shape;
                        int axis = -1, start = 0;
                        bool ok = true;
                        for (int a = 0; a < sp.Axes.Length && ok; a++)
                        {
                            int ax = sp.Axes[a] < 0 ? sp.Axes[a] + ss.Length : sp.Axes[a];
                            int st = sp.Starts[a] < 0 ? sp.Starts[a] + ss[ax] : Math.Min(sp.Starts[a], ss[ax]);
                            int en = sp.Ends[a] < 0 ? sp.Ends[a] + ss[ax] : Math.Min(sp.Ends[a], ss[ax]);
                            if (st == 0 && en == ss[ax] && sp.Steps[a] == 1) continue;   // full range
                            if (en - st != 1 || sp.Steps[a] != 1 || axis >= 0 || dims.Contains(ax)) ok = false;
                            axis = ax; start = st;
                        }
                        if (!ok || axis < 0) break;
                        fix = axis; fixIndex = start;
                        v = p.In[0];
                        continue;
                    }
                    if (allowScale && p is { Op: ExecOp.Elementwise, P: EwP { Op: EwOp.Mul, Act: ActivationKind.None } }
                        && p.In.Length == 2 && Single(v))
                    {
                        int ci = !float.IsNaN(ScalarOf(p.In[1])) ? 1 : !float.IsNaN(ScalarOf(p.In[0])) ? 0 : -1;
                        if (ci < 0 || !values[p.In[1 - ci]].Shape.SequenceEqual(cv.Shape)) break;
                        scale *= ScalarOf(p.In[ci]);
                        v = p.In[1 - ci];
                        continue;
                    }
                    // squeeze / unsqueeze view: the same non-1 dims in the same order
                    if (p is null && cv.AliasOf >= 0 && values[cv.AliasOf].Buf == cv.Buf && fix < 0)
                    {
                        int[] from = cv.Shape, to = values[cv.AliasOf].Shape;
                        int[] map = new int[from.Length];
                        int t = 0;
                        bool ok = true;
                        for (int a = 0; a < from.Length && ok; a++)
                        {
                            if (from[a] == 1) { map[a] = -1; continue; }
                            while (t < to.Length && to[t] == 1) t++;
                            if (t >= to.Length || to[t] != from[a]) ok = false;
                            else map[a] = t++;
                        }
                        while (ok && t < to.Length) if (to[t++] != 1) ok = false;
                        if (!ok) break;
                        for (int j = 0; j < 4; j++) if (dims[j] >= 0) dims[j] = map[dims[j]];
                        v = cv.AliasOf;
                        continue;
                    }
                    break;
                }
                // every axis the kernel does not index must be size 1 (or the pinned slice axis)
                int[] sh = values[v].Shape;
                for (int a = 0; a < sh.Length; a++)
                    if (sh[a] != 1 && a != fix && Array.IndexOf(dims, a) < 0) return (-1, dims, -1, 0, 1f);
                if (values[v].Buf < 0) return (-1, dims, -1, 0, 1f);
                return (v, dims, fix, fixIndex, scale);
            }
        }

        // act(T(x)) == T(act(x)) for elementwise unary act: move a sole-consumer
        // act node in front of its transpose producer so producer fusions (e.g.
        // Gemm->Gelu) can see it.
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void CommuteActBeforeTranspose(List<ExecNode> nodes, List<CValue> values)
        {
            for (int g = 0; g < nodes.Count; g++)
            {
                ExecNode act = nodes[g];
                if (act.Op is not (ExecOp.Relu or ExecOp.Gelu or ExecOp.Sigmoid or ExecOp.Erf)
                    || act.In.Length != 1) continue;
                int t = nodes.FindIndex(m => m.Out.Length == 1 && m.Out[0] == act.In[0]);
                if (t < 0 || t >= g || nodes[t].Op != ExecOp.Transpose) continue;
                ExecNode tr = nodes[t];
                if (tr.In.Length != 1 || !SoleUse(nodes, tr.Out[0], g)) continue;
                // rewire as x --act--> y --T--> z: swap the two Out ids so
                // downstream consumers of z read the transposed value as before.
                // y now holds act(x) in x's layout — fix its registered shape.
                int y = tr.Out[0], z = act.Out[0];
                values[y].Shape = values[tr.In[0]].Shape;
                act.In[0] = tr.In[0]; act.Out[0] = y;
                tr.In[0] = y; tr.Out[0] = z;
                nodes.RemoveAt(g);
                nodes.Insert(t, act);
            }
        }

        // Sole-consumer activation fusion, buffer-aware (consumers reached through
        // reshape/squeeze Buf-aliases count as uses of the producer's buffer) and
        // adjacency-independent. Retargets the act's output buffer onto the
        // producer's so downstream aliases keep their shape metadata.
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseLateAct(List<ExecNode> nodes, List<CValue> values)
        {
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode a = nodes[i];
                if (a is null) continue;   // fused away (compacted below)
                bool can = a.P switch
                {
                    ConvP c => c.Act == ActivationKind.None,
                    ConvTP c => c.Act == ActivationKind.None,
                    PoolP p => !p.FuseRelu,
                    ResizeP r => !r.FuseRelu,
                    EwP e => e.Act == ActivationKind.None,
                    GemmP g => g.Act == ActivationKind.None,
                    _ => false,
                };
                if (!can || a.Out.Length != 1) continue;
                int ob = values[a.Out[0]].Buf;
                if (ob < 0) continue;

                int u = -1, uses = 0;
                for (int j = 0; j < nodes.Count && uses <= 1; j++)
                {
                    if (j == i || nodes[j] is not { } m) continue;
                    foreach (int iv in m.In)
                        if (values[iv].Buf == ob) { u = j; uses++; break; }
                }
                if (uses != 1) continue;
                ExecNode b = nodes[u];
                if (b.In.Length != 1 || values[b.In[0]].Buf != ob) continue;
                ActivationKind got = b.Op switch
                {
                    ExecOp.Relu => ActivationKind.Relu,
                    ExecOp.Gelu => ActivationKind.Gelu,
                    ExecOp.Sigmoid => ActivationKind.Sigmoid,
                    ExecOp.HardSwish => ActivationKind.HardSwish,
                    ExecOp.Swish => ActivationKind.Swish,
                    _ => ActivationKind.None,
                };
                bool ok = a.P switch
                {
                    ConvP => got is ActivationKind.Relu or ActivationKind.Gelu or ActivationKind.HardSwish or ActivationKind.Swish,
                    ConvTP => got is ActivationKind.Relu or ActivationKind.Sigmoid,
                    PoolP or ResizeP or EwP => got == ActivationKind.Relu,
                    GemmP => got is ActivationKind.Relu or ActivationKind.Gelu or ActivationKind.HardSwish or ActivationKind.Swish,
                    _ => false,
                };
                if (!ok) continue;

                switch (a.P)
                {
                    case ConvP c: c.Act = got; break;
                    case ConvTP c: c.Act = got; break;
                    case PoolP p: p.FuseRelu = true; break;
                    case ResizeP r: r.FuseRelu = true; break;
                    case EwP e: e.Act = ActivationKind.Relu; break;
                    case GemmP g: g.Act = got; break;
                }
                int ab = values[b.Out[0]].Buf;
                if (ab >= 0 && ab != ob)
                {
                    foreach (CValue v in values)
                        if (v.Buf == ab) v.Buf = ob;
                    // b.Out is now an unproduced view of a.Out: record it so the
                    // layout pass can follow the alias chain
                    values[b.Out[0]].AliasOf = a.Out[0];
                }
                else
                {
                    Redirect(nodes, values, b.Out[0], a.Out[0]);
                }
                nodes[u] = null!;   // one compaction instead of a RemoveAt per fusion
            }
            nodes.RemoveAll(n => n is null);
        }

        /// <summary>
        /// Conv -> MaxPool(2x2/2) memory fusion (after layout planning): the conv output's only
        /// reader is the pool, so the conv emits pooled rows directly (<see cref="ConvP.Pool"/>) and
        /// the full-resolution conv output is never stored. GPU plans only get it for small-ic stem
        /// convs (<see cref="GpuSmallConv"/>, staged weights).
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseMemory(List<ExecNode> nodes, List<CValue> values, int outputValue, bool gpu)
        {
            var ctx = new PassContext(nodes, values, outputValue, new CompileOptions(true));
            for (int pi = 0; pi < nodes.Count; pi++)
            {
                ExecNode m = nodes[pi];
                if (m.Op != ExecOp.MaxPool || m.P is not PoolP pp || pp.Kernel is not [2, 2] || pp.Strides is not [2, 2]
                    || pp.Pads.Any(x => x != 0) || m.In.Length != 1) continue;
                int v = m.In[0], ci = ctx.Producer(v);
                if (ci < 0 || ci > pi || nodes[ci].P is not ConvP cp || cp.Group != 1 || cp.AddValue >= 0 || cp.Pool is not null
                    || ctx.Uses(v) != 1 || !ctx.IsNhwc4(v) || !ctx.IsNhwc4(m.Out[0])) continue;
                int[] cs = values[v].Shape, ps = values[m.Out[0]].Shape;
                if (cs[2] != ps[2] * 2 || cs[3] != ps[3] * 2) continue;
                int xin = nodes[ci].In[0];
                if (gpu && (!GpuSmallConv(cp, values[nodes[ci].In[1]].Shape, values[xin].Shape[1])
                    || values[xin].Shape[2] != cs[2] || values[xin].Shape[3] != cs[3])) continue;
                cp.Pool = pp;
                nodes[ci].Out = [m.Out[0]];
                nodes.RemoveAt(pi);
                pi--;
            }
        }

        /// <summary>
        /// Resize -> Add(., [Relu](skip)) becomes a Resize with an addend (In[1]) in NHWC plans, so
        /// the full-resolution resize output is never stored. The fused node takes the Add's position.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseResizeAdd(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var ctx = new PassContext(nodes, values, outputValue, new CompileOptions(true));
            for (int ai = 0; ai < nodes.Count; ai++)
            {
                ExecNode add = nodes[ai];
                if (add.Op != ExecOp.Elementwise || add.In.Length != 2 || add.P is not EwP { Op: EwOp.Add, Act: ActivationKind.None })
                    continue;
                ExecNode? rs = null, relu = null;
                int skip = -1;
                for (int k = 0; k < 2 && rs is null; k++)
                {
                    int u = add.In[k], o = add.In[1 - k];
                    int ri = ctx.Producer(u);
                    if (ri < 0 || nodes[ri].Op is not (ExecOp.ResizeBilinear or ExecOp.ResizeNearest) || nodes[ri].In.Length != 1) continue;
                    if (ctx.Uses(u) != 1 || !ctx.SameShape(u, add.Out[0]) || !ctx.SameShape(o, add.Out[0]) || values[o].Buf < 0) continue;
                    rs = nodes[ri];
                    skip = o;
                    int pi = ctx.Producer(o);
                    if (pi >= 0 && nodes[pi].Op == ExecOp.Relu && nodes[pi].In.Length == 1 && ctx.Uses(o) == 1
                        && values[nodes[pi].In[0]].Buf >= 0 && ctx.SameShape(nodes[pi].In[0], o))
                    {
                        relu = nodes[pi];
                        skip = relu.In[0];
                    }
                }
                if (rs is null) continue;
                int rIdx = nodes.IndexOf(rs);
                rs.In = [rs.In[0], skip];
                if (rs.P is ResizeP rp) rp.AddRelu = relu is not null;
                else ((ResizeNearestP)rs.P!).AddRelu = relu is not null;
                rs.Out = [add.Out[0]];
                nodes[ai] = rs;      // producer precedes consumer: rIdx < ai
                nodes.RemoveAt(rIdx);
                if (relu is not null) nodes.Remove(relu);
                ai = -1;
            }
        }

        /// <summary>
        /// Conv -> Add(·, residual) (skip connections): the same-shape addend folds into the conv epilogue.
        /// Matches through zero-copy aliases (Identity / reshape views) and non-adjacent Adds, as long as
        /// the addend is produced before the conv and the conv output has no other reader.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseConvResidual(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            int Root(int v)
            {
                while (values[v].AliasOf >= 0 && values[values[v].AliasOf].Buf == values[v].Buf) v = values[v].AliasOf;
                return v;
            }
            // value -> producing node and buffer -> reading nodes, kept current across fusions; fused Adds
            // are only marked dead (indices stay stable) and dropped at the end
            var producer = new Dictionary<int, int>();
            var readers = new Dictionary<int, List<int>>();
            void AddReader(int buf, int j)
            {
                if (buf < 0) return;
                if (!readers.TryGetValue(buf, out var l)) readers[buf] = l = new List<int>(2);
                if (l.Count == 0 || l[^1] != j) { if (!l.Contains(j)) l.Add(j); }
            }
            for (int j = 0; j < nodes.Count; j++)
            {
                ExecNode m = nodes[j];
                if (m.Out.Length == 1 && !producer.ContainsKey(m.Out[0])) producer[m.Out[0]] = j;
                foreach (int iv in m.In) AddReader(values[iv].Buf, j);
                foreach (int iv in m.ParamRefs()) AddReader(values[iv].Buf, j);
            }
            int Producer(int v) => producer.TryGetValue(v, out int j) ? j : -1;
            var dead = new bool[nodes.Count];
            for (int bi = 0; bi < nodes.Count; bi++)
            {
                ExecNode b = nodes[bi];
                if (b.Op != ExecOp.Elementwise || b.In.Length != 2 || b.P is not EwP { Op: EwOp.Add } ep ||
                    ep.Act is not (ActivationKind.None or ActivationKind.Relu))
                    continue;
                for (int k = 0; k < 2; k++)
                {
                    int ci = Producer(Root(b.In[k]));
                    if (ci < 0 || ci > bi || nodes[ci].Op != ExecOp.Conv || nodes[ci].P is not ConvP cp) continue;
                    if (cp.Act != ActivationKind.None || cp.Group > 1 || cp.AddValue >= 0) continue;
                    int outV = nodes[ci].Out[0], other = b.In[1 - k];
                    int buf = values[outV].Buf;
                    if (buf < 0 || buf == values[outputValue].Buf
                        || !readers.TryGetValue(buf, out var rd) || rd.Count != 1 || rd[0] != bi) continue;
                    if (!values[other].Shape.SequenceEqual(values[b.Out[0]].Shape) ||
                        !values[outV].Shape.SequenceEqual(values[b.Out[0]].Shape)) continue;
                    int op = Producer(Root(other));
                    if (op >= ci) continue;
                    cp.AddValue = other;
                    cp.Act = ep.Act;
                    // the conv now writes the Add's result; readers of the old Add output follow
                    int addOut = b.Out[0];
                    nodes[ci].Out = [addOut];
                    producer[addOut] = ci;
                    producer.Remove(outV);
                    foreach (int iv in b.In)
                        if (values[iv].Buf >= 0 && readers.TryGetValue(values[iv].Buf, out var l)) l.Remove(bi);
                    AddReader(values[other].Buf, ci);
                    dead[bi] = true;
                    break;
                }
            }
            int w = 0;
            for (int j = 0; j < nodes.Count; j++)
                if (!dead[j]) nodes[w++] = nodes[j];
            nodes.RemoveRange(w, nodes.Count - w);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        internal static void Redirect(List<ExecNode> nodes, List<CValue> values, int oldValue, int newValue)
        {
            foreach (ExecNode m in nodes)
            {
                if (m is null) continue;   // a pass's fused-away slot
                for (int i = 0; i < m.In.Length; i++)
                    if (m.In[i] == oldValue) m.In[i] = newValue;
            }
            if (values[oldValue].Name.Length != 0 && values[newValue].Name.Length == 0)
                values[newValue].Name = values[oldValue].Name;
        }

        /// <summary>True when value `v`'s only consumer is node index `useIdx`, once.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        internal static bool SoleUse(List<ExecNode> nodes, int v, int useIdx)
        {
            int count = 0;
            for (int i = 0; i < nodes.Count; i++)
                foreach (int inp in nodes[i].In)
                    if (inp == v)
                    {
                        if (i != useIdx) return false;
                        if (++count > 1) return false;
                    }
            return count == 1;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool PadsOnlySpatial(int[] pads, int rank)
        {
            if (pads.Length != 2 * rank) return false;
            for (int i = 0; i < 2; i++) if (pads[i] != 0 || pads[i + rank] != 0) return false;
            return true;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseGelu(List<ExecNode> nodes, List<CValue> values)
        {
            bool IsEw(ExecNode m, EwOp op) => m.Op == ExecOp.Elementwise && ((EwP)m.P!).Op == op && m.In.Length == 2;
            int Other(ExecNode m, int v) => m.In[0] == v ? m.In[1] : m.In[1] == v ? m.In[0] : -1;
            // paddle2onnx order: Div(X, sqrt2) -> Erf -> Add(+1) -> Mul(X, ·) -> Mul(·, 0.5)
            for (int i = 0; i + 4 < nodes.Count; i++)
            {
                ExecNode d = nodes[i], erf = nodes[i + 1], a1 = nodes[i + 2], mx = nodes[i + 3], mh = nodes[i + 4];
                if (!IsEw(d, EwOp.Div) || erf.Op != ExecOp.Erf || !IsEw(a1, EwOp.Add) || !IsEw(mx, EwOp.Mul) || !IsEw(mh, EwOp.Mul))
                    continue;
                if (erf.In[0] != d.Out[0] || !IsScalarConst(values, d.In[1], MathF.Sqrt(2f))) continue;
                int o1 = Other(a1, erf.Out[0]);
                if (o1 < 0 || !IsScalarConst(values, o1, 1f)) continue;
                if (Other(mx, a1.Out[0]) != d.In[0]) continue;
                int o2 = Other(mh, mx.Out[0]);
                if (o2 < 0 || !IsScalarConst(values, o2, 0.5f)) continue;
                if (!SoleUse(nodes, d.Out[0], i + 1) || !SoleUse(nodes, erf.Out[0], i + 2)
                    || !SoleUse(nodes, a1.Out[0], i + 3) || !SoleUse(nodes, mx.Out[0], i + 4)) continue;
                values[mh.Out[0]].Shape = values[d.In[0]].Shape;
                nodes[i] = new ExecNode { Op = ExecOp.Gelu, In = [d.In[0]], Out = mh.Out, P = null, SrcNode = d.SrcNode, Name = d.Name };
                nodes.RemoveRange(i + 1, 4);
            }
            // Div(X, sqrt2) -> Erf -> Add(+1) -> Mul(*0.5) -> Mul(*X)
            for (int i = 0; i + 4 < nodes.Count; i++)
            {
                ExecNode d = nodes[i], erf = nodes[i + 1], a1 = nodes[i + 2], mh = nodes[i + 3], mx = nodes[i + 4];
                if (d.Op != ExecOp.Elementwise || ((EwP)d.P!).Op != EwOp.Div ||
                    erf.Op != ExecOp.Erf ||
                    a1.Op != ExecOp.Elementwise || ((EwP)a1.P!).Op != EwOp.Add ||
                    mh.Op != ExecOp.Elementwise || ((EwP)mh.P!).Op != EwOp.Mul ||
                    mx.Op != ExecOp.Elementwise || ((EwP)mx.P!).Op != EwOp.Mul)
                    continue;
                if (erf.In[0] != d.Out[0] || a1.In[0] != erf.Out[0] && a1.In[1] != erf.Out[0] ||
                    (mh.In[0] != a1.Out[0] && mh.In[1] != a1.Out[0]) ||
                    (mx.In[0] != mh.Out[0] && mx.In[1] != mh.Out[0]))
                    continue;
                if (!IsScalarConst(values, d.In[1], MathF.Sqrt(2f))) continue;
                int a1Other = a1.In[0] == erf.Out[0] ? a1.In[1] : a1.In[0];
                int mhOther = mh.In[0] == a1.Out[0] ? mh.In[1] : mh.In[0];
                int mxOther = mx.In[0] == mh.Out[0] ? mx.In[1] : mx.In[0];
                if (!IsScalarConst(values, a1Other, 1f) || !IsScalarConst(values, mhOther, 0.5f)) continue;
                if (mxOther != d.In[0]) continue;
                // emit single Gelu
                values[mx.Out[0]].Shape = values[d.In[0]].Shape;
                nodes[i] = new ExecNode { Op = ExecOp.Gelu, In = [d.In[0]], Out = mx.Out, P = null, SrcNode = d.SrcNode, Name = d.Name };
                nodes.RemoveRange(i + 1, 4);
            }
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static bool IsScalarConst(List<CValue> values, int v, float expected)
        {
            CValue cv = values[v];
            return cv.Floats is { Length: 1 } f && MathF.Abs(f[0] - expected) < 1e-6f;
        }

        /// <summary>Producer and use-count index of a node list (fusion passes: O(1) lookups
        /// instead of a scan per candidate), kept current as passes rewrite nodes. Uses count node
        /// inputs plus aliasing views.</summary>
        private sealed class UseIndex
        {
            private ExecNode?[] _prod;
            private int[] _uses;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public UseIndex(List<ExecNode> nodes, List<CValue> values)
            {
                _prod = new ExecNode?[values.Count + 16];
                _uses = new int[values.Count + 16];
                foreach (ExecNode m in nodes) Add(m);
                foreach (CValue v in values)
                    if (v.AliasOf >= 0) _uses[v.AliasOf]++;
            }
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            private void Grow(int v)
            {
                if (v < _prod.Length) return;
                Array.Resize(ref _prod, v * 2 + 16);
                Array.Resize(ref _uses, v * 2 + 16);
            }
            public ExecNode? Producer(int v) => v >= 0 && v < _prod.Length ? _prod[v] : null;
            public int Uses(int v) => v >= 0 && v < _uses.Length ? _uses[v] : 0;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public void SetProducer(int v, ExecNode m) { Grow(v); _prod[v] = m; }
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public void Unuse(int v) { Grow(v); _uses[v]--; }
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public void Add(ExecNode m)
            {
                if (m.Out.Length == 1) SetProducer(m.Out[0], m);
                foreach (int v in m.In) { Grow(v); _uses[v]++; }
            }
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            public void Remove(ExecNode m)
            {
                foreach (int o in m.Out)
                    if (Producer(o) == m) _prod[o] = null;
                foreach (int v in m.In) _uses[v]--;
            }
        }

        /// <summary>Conv/Gemm -> Add(per-channel const) folds into the producer's bias (the producer then
        /// writes the Add's output value directly).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseBiasAdd(OnnxModel model, List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            var ix = new UseIndex(nodes, values);
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode b = nodes[i];
                if (b is null || b.Op != ExecOp.Elementwise || b.P is not EwP { Op: EwOp.Add } ep || b.In.Length != 2) continue;
                for (int k = 0; k < 2; k++)
                {
                    int pv = b.In[k], cv = b.In[1 - k];
                    if (values[cv].Floats is not { } cf || values[pv].Buf < 0 || pv == outputValue) continue;
                    // nodes are topologically ordered: the producer precedes b; the sole use (no alias view) is b
                    if (ix.Producer(pv) is not { } a || ix.Uses(pv) != 1) continue;
                    if (!values[b.Out[0]].Shape.SequenceEqual(values[pv].Shape)) continue;
                    int[] os = values[pv].Shape, s = values[cv].Shape;
                    int ch, existing;
                    if (a.P is ConvP { Act: ActivationKind.None, AddValue: < 0 } cp && os.Length == 4)
                    {
                        ch = os[1];
                        // const right-aligned against [N,C,H,W]: only the channel dim may differ from 1
                        bool ok = s.Length >= 3 && s[^3] == ch && cf.Length == ch;
                        if (!ok) continue;
                        existing = cp.BiasValue;
                    }
                    else if (a.P is GemmP { Act: ActivationKind.None } gp)
                    {
                        ch = os[^1];
                        if (s.Length < 1 || s[^1] != ch || cf.Length != ch) continue;
                        existing = gp.BiasValue;
                    }
                    else continue;
                    float[]? prior = existing >= 0 ? values[existing].Floats! : null;
                    float[] bias = model.Derive(values[cv].Name + "__bias|" + (existing >= 0 ? values[existing].Name : ""), cf, prior, () =>
                    {
                        float[] sum = (float[])cf.Clone();
                        if (prior is not null)
                            for (int c = 0; c < ch; c++) sum[c] += prior[c];
                        return sum;
                    });
                    int bv = values.Count;
                    values.Add(new CValue { Name = values[cv].Name + "__bias", Shape = [ch], DType = 1, Floats = bias });
                    if (a.P is ConvP c2) { c2.BiasValue = bv; c2.Act = ep.Act; }
                    else if (a.P is GemmP g2) { g2.BiasValue = bv; g2.Act = ep.Act; }
                    a.Out = [b.Out[0]];
                    ix.SetProducer(b.Out[0], a);
                    ix.Unuse(pv);
                    ix.Unuse(cv);
                    nodes[i] = null!;   // compacted below: one pass instead of a RemoveAt per fusion
                    break;
                }
            }
            nodes.RemoveAll(n => n is null);
        }

        private static bool IsAliased(List<CValue> values, int v)
        {
            foreach (CValue c in values)
                if (c.AliasOf == v) return true;
            return false;
        }

        /// <summary>Mul(x, HardSigmoid(x)) → HardSwish(x) and Mul(x, Sigmoid(x)) → Swish(x); conv/gemm epilogues
        /// then absorb them (<see cref="FuseLateAct"/>; Vulkan kernels without one run a trailing in-place pass).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseGatedAct(List<ExecNode> nodes, List<CValue> values, int outputValue)
        {
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode mul = nodes[i];
                if (mul.Op != ExecOp.Elementwise || mul.P is not EwP { Op: EwOp.Mul, Act: ActivationKind.None } || mul.In.Length != 2) continue;
                for (int k = 0; k < 2; k++)
                {
                    int x = mul.In[k], g = mul.In[1 - k];
                    // the gate's producer precedes the mul (topological order)
                    int gi = i - 1;
                    while (gi >= 0 && !(nodes[gi].Out.Length == 1 && nodes[gi].Out[0] == g)) gi--;
                    if (gi < 0) continue;
                    ExecNode gate = nodes[gi];
                    ExecOp op;
                    if (gate.Op == ExecOp.Sigmoid) op = ExecOp.Swish;
                    else if (gate.Op == ExecOp.HardSigmoid && gate.P is HardSigmoidP hp
                        && MathF.Abs(hp.Alpha - 1f / 6f) < 1e-6f && hp.Beta == 0.5f) op = ExecOp.HardSwish;
                    else continue;
                    if (gate.In[0] != x || g == outputValue || !SoleUse(nodes, g, i) || IsAliased(values, g)) continue;
                    if (!values[mul.Out[0]].Shape.SequenceEqual(values[x].Shape)) continue;
                    nodes[i] = new ExecNode { Op = op, In = [x], Out = mul.Out, P = null, SrcNode = mul.SrcNode, Name = mul.Name };
                    nodes.RemoveAt(gi);
                    i--;
                    break;
                }
            }
        }

        /// <summary>paddle2onnx's decomposed layer norm over the last axis:
        /// m = mean(x); d = x - m; y = d / sqrt(mean(d·d) + eps) · gamma + beta.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseLayerNorm(List<ExecNode> nodes, List<CValue> values)
        {
            var ix = new UseIndex(nodes, values);
            var dead = new HashSet<ExecNode>();
            ExecNode? Prod(int v) => ix.Producer(v);
            int Uses(int v) => ix.Uses(v);
            bool Ew(ExecNode? m, EwOp op) => m is not null && m.Op == ExecOp.Elementwise && m.P is EwP { Act: ActivationKind.None } e && e.Op == op && m.In.Length == 2;
            bool Const(int v) => values[v].Floats is not null;
            for (int i = 0; i < nodes.Count; i++)
            {
                ExecNode add = nodes[i];
                if (dead.Contains(add) || !Ew(add, EwOp.Add)) continue;
                int mulV = add.In[0], beta = add.In[1];
                if (!Const(beta)) (mulV, beta) = (beta, mulV);
                ExecNode? mul = Prod(mulV);
                if (!Const(beta) || !Ew(mul, EwOp.Mul) || Uses(mulV) != 1) continue;
                int divV = mul!.In[0], gamma = mul.In[1];
                if (!Const(gamma)) (divV, gamma) = (gamma, divV);
                ExecNode? div = Prod(divV);
                if (!Const(gamma) || !Ew(div, EwOp.Div) || Uses(divV) != 1) continue;
                int subV = div!.In[0], sqrtV = div.In[1];
                ExecNode? sqrt = Prod(sqrtV), sub = Prod(subV);
                if (sqrt is null || sub is null || sqrt.Op != ExecOp.Sqrt || Uses(sqrtV) != 1 || !Ew(sub, EwOp.Sub)) continue;
                int epsV = sqrt.In[0];
                ExecNode? epsAdd = Prod(epsV);
                if (!Ew(epsAdd, EwOp.Add) || Uses(epsV) != 1) continue;
                int varV = epsAdd!.In[0], epsC = epsAdd.In[1];
                if (!Const(epsC)) (varV, epsC) = (epsC, varV);
                ExecNode? vmean = Prod(varV);
                if (values[epsC].Floats is not { Length: 1 } ef || vmean is null || vmean.Op != ExecOp.ReduceMean || Uses(varV) != 1) continue;
                int powV = vmean.In[0];
                ExecNode? pow = Prod(powV);
                if (!Ew(pow, EwOp.Mul) || pow!.In[0] != subV || pow.In[1] != subV || Uses(powV) != 1) continue;
                int x = sub.In[0], meanV = sub.In[1];
                ExecNode? rmean = Prod(meanV);
                if (rmean is null || rmean.Op != ExecOp.ReduceMean || rmean.In[0] != x || Uses(meanV) != 1 || Uses(subV) != 3) continue;
                int c = values[x].Shape[^1];
                bool PerLast(int v) => values[v].Floats!.Length == c && values[v].Shape.Length >= 1 && values[v].Shape[^1] == c;
                if (!PerLast(gamma) || !PerLast(beta)) continue;
                var ln = new ExecNode
                {
                    Op = ExecOp.LayerNorm, In = [x, gamma, beta], Out = add.Out,
                    P = new LnP { Eps = ef[0] }, SrcNode = add.SrcNode, Name = add.Name,
                };
                foreach (ExecNode d in (ExecNode[])[rmean, sub, pow, vmean, epsAdd, sqrt, div, mul, add])
                {
                    ix.Remove(d);
                    dead.Add(d);
                }
                dead.Remove(add);
                nodes[i] = ln;
                ix.Add(ln);
            }
            if (dead.Count > 0) nodes.RemoveAll(dead.Contains);
        }

        /// <summary>ConvTranspose -> Add(const [1,oc,1,1]) folds into the transposed conv's bias.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void FuseConvTBias(List<ExecNode> nodes, List<CValue> values)
        {
            for (int i = 0; i + 1 < nodes.Count; i++)
            {
                ExecNode a = nodes[i], b = nodes[i + 1];
                if (a.P is not ConvTP cp || cp.BiasValue >= 0
                    || b.Op != ExecOp.Elementwise || b.P is not EwP { Op: EwOp.Add } ep || b.In.Length != 2) continue;
                int o = b.In[0] == a.Out[0] ? b.In[1] : b.In[1] == a.Out[0] ? b.In[0] : -1;
                int oc = values[a.Out[0]].Shape[1];
                if (o < 0 || !SoleUse(nodes, a.Out[0], i + 1) || values[o].Floats is not { Length: var len } || len != oc
                    || values[o].Shape.Length == 4 && values[o].Shape[1] != oc) continue;
                cp.BiasValue = o;
                cp.Act = ep.Act;
                Redirect(nodes, values, b.Out[0], a.Out[0]);
                nodes.RemoveAt(i + 1);
                i--;
            }
        }

        /// <summary>Lifetime-based arena packing (def-order, free-list reuse).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static void PlanArena(List<ExecNode> nodes, List<CValue> values,
            List<int> bufSize, int[] inputValues, int[] outputValues, bool releaseInputs,
            out int[] offsets, out int arenaFloats, Dictionary<int, (int parent, int off)>? subBufs = null)
        {
            int inputValue = inputValues[0];
            int outputValue = outputValues[0];
            int bufCount = bufSize.Count;
            // 32 floats: 128 B in fp32, 64 B in fp16 — GPU arena offsets bind as storage-buffer descriptors,
            // which must honour minStorageBufferOffsetAlignment (64 B on most desktop GPUs)
            const int Align = 32;
            int AlignUp(int v) => (v + Align - 1) & ~(Align - 1);

            int[] def = Enumerable.Repeat(int.MaxValue, bufCount).ToArray();
            int[] use = Enumerable.Repeat(-1, bufCount).ToArray();
            for (int ni = 0; ni < nodes.Count; ni++)
            {
                ExecNode n = nodes[ni];
                foreach (int iv in n.In)
                {
                    int b = values[iv].Buf;
                    if (b >= 0) { use[b] = Math.Max(use[b], ni); def[b] = Math.Min(def[b], ni); }
                }
                // value ids carried in params (conv bias/residual, gemm bias, extensions) count as uses
                foreach (int iv in n.ParamRefs())
                {
                    int b = values[iv].Buf;
                    if (b >= 0) { use[b] = Math.Max(use[b], ni); def[b] = Math.Min(def[b], ni); }
                }
                foreach (int ov in n.Out)
                {
                    int b = values[ov].Buf;
                    if (b >= 0) def[b] = Math.Min(def[b], ni);
                }
            }
            // an output nobody reads (a loop's counter consumed only at compile time) still lives through the node
            // that writes it: it must not share space with that node's other outputs
            for (int b = 0; b < bufCount; b++)
                if (def[b] != int.MaxValue && use[b] < def[b]) use[b] = def[b];
            // sub-range buffers (in-place concat inputs, FuseConcat): placed inside their root buffer, which then
            // lives from the first write into any part of it to the last read of any part
            (int root, int off) Root(int b)
            {
                int off = 0;
                while (subBufs!.TryGetValue(b, out var s)) { off += s.off; b = s.parent; }
                return (b, off);
            }
            if (subBufs is not null)
                foreach (int b in subBufs.Keys)
                {
                    if (def[b] == int.MaxValue) continue;
                    int r = Root(b).root;
                    def[r] = Math.Min(def[r], def[b]);
                    use[r] = Math.Max(use[r], use[b]);
                }
            if (subBufs is not null)
                foreach (int b in subBufs.Keys) def[b] = int.MaxValue;
            int inputBuf = values[inputValue].Buf;
            int outputBuf = values[outputValue].Buf;
            // inputs, in input order, are placed first and back to back: GPU sessions stage them as one region
            int[] inRank = Enumerable.Repeat(int.MaxValue, bufCount).ToArray();
            for (int k = 0; k < inputValues.Length; k++)
            {
                int ib = values[inputValues[k]].Buf;
                inRank[ib] = k;
                def[ib] = -1;
                // keep inputs + output live for the whole run: callers may read
                // Input (e.g. two-stage pipelines reusing it) after Run(), unless they opted out
                if (!releaseInputs) use[ib] = nodes.Count;
            }
            use[outputBuf] = nodes.Count;
            // several outputs: each gets a slot of its own in a region after everything else (placed below)
            var outBufs = new List<int>();
            if (outputValues.Length > 1)
                foreach (int ov in outputValues)
                {
                    int ob = values[ov].Buf;
                    if (ob < 0 || outBufs.Contains(ob) || inRank[ob] != int.MaxValue)
                        throw new InvalidOperationException($"Output '{values[ov].Name}' has no buffer of its own.");
                    outBufs.Add(ob);
                }

            var order = Enumerable.Range(0, bufCount)
                .Where(b => def[b] != int.MaxValue && !outBufs.Contains(b))
                .OrderBy(b => def[b]).ThenBy(b => inRank[b]).ThenByDescending(b => bufSize[b]).ToList();
            var active = new List<int>();   // placed buf ids still live
            var free = new List<(int off, int size)>();
            offsets = new int[bufCount];
            Array.Fill(offsets, -1);
            int bump = 0;
            foreach (int b in order)
            {
                // release dead bufs before allocating this one
                for (int i = active.Count - 1; i >= 0; i--)
                {
                    int ob = active[i];
                    if (use[ob] < def[b])
                    {
                        active.RemoveAt(i);
                        free.Add((offsets[ob], AlignUp(bufSize[ob])));
                    }
                }
                int need = AlignUp(bufSize[b]);
                int bestIdx = -1;
                for (int fi = 0; fi < free.Count; fi++)
                    if (free[fi].size >= need && (bestIdx < 0 || free[fi].size < free[bestIdx].size))
                        bestIdx = fi;
                if (bestIdx >= 0)
                {
                    var chunk = free[bestIdx];
                    offsets[b] = chunk.off;
                    free.RemoveAt(bestIdx);
                    if (chunk.size > need) free.Add((chunk.off + need, chunk.size - need));
                }
                else
                {
                    offsets[b] = bump;
                    bump += need;
                }
                active.Add(b);
            }
            arenaFloats = bump;

            // greedy by size (largest first, lowest-waste gap among lifetime-overlapping
            // placements): usually much tighter than def-order free lists; keep the better one
            {
                // the input (live for the whole run) goes first, at offset 0: pipelines can
                // then stack another plan's arena right after it
                var bySize = order.OrderBy(b => inRank[b]).ThenByDescending(b => bufSize[b]).ThenBy(b => def[b]).ToList();
                var placed = new List<int>(bySize.Count);
                int[] off2 = new int[bufCount];
                Array.Fill(off2, -1);
                int top = 0;
                var conflicts = new List<(int off, int end)>();
                foreach (int b in bySize)
                {
                    int need = AlignUp(bufSize[b]);
                    conflicts.Clear();
                    foreach (int o in placed)
                        if (!(use[o] < def[b] || use[b] < def[o]))
                            conflicts.Add((off2[o], off2[o] + AlignUp(bufSize[o])));
                    conflicts.Sort();
                    int best = -1, bestWaste = int.MaxValue, cur = 0;
                    foreach (var (o, e) in conflicts)
                    {
                        if (o - cur >= need && o - cur - need < bestWaste) { best = cur; bestWaste = o - cur - need; }
                        cur = Math.Max(cur, e);
                    }
                    off2[b] = best >= 0 ? best : cur;
                    top = Math.Max(top, off2[b] + need);
                    placed.Add(b);
                }
                if (top <= bump)
                {
                    offsets = off2;
                    arenaFloats = top;
                }
            }
            foreach (int ob in outBufs)
            {
                offsets[ob] = arenaFloats;
                arenaFloats += AlignUp(bufSize[ob]);
            }
            if (subBufs is not null)
                foreach (int b in subBufs.Keys)
                {
                    var (r, off) = Root(b);
                    offsets[b] = offsets[r] < 0 ? -1 : offsets[r] + off;
                }
            if (Env.Flag("DUMP") == "3")
            {
                long peak = 0; int at = -1;
                for (int ni = -1; ni <= nodes.Count; ni++)
                {
                    long s = 0;
                    for (int b = 0; b < bufCount; b++) if (def[b] != int.MaxValue && def[b] <= ni && use[b] >= ni) s += AlignUp(bufSize[b]);
                    if (s > peak) { peak = s; at = ni; }
                }
                Console.Error.WriteLine($"[arena] {arenaFloats * 4.0 / 1e6:F1} MB (freelist {bump * 4.0 / 1e6:F1}), live-peak {peak * 4.0 / 1e6:F1} MB at #{at}, input {bufSize[inputBuf] * 4.0 / 1e6:F1} MB off {offsets[inputBuf]}");
                for (int b = 0; b < bufCount; b++)
                    if (def[b] != int.MaxValue && def[b] <= at && use[b] >= at)
                        Console.Error.WriteLine($"    b{b,-4} {bufSize[b] * 4.0 / 1e6,8:F1} MB  #{def[b]}..#{use[b]}  {(def[b] >= 0 && def[b] < nodes.Count ? nodes[def[b]].Op : "input")}");
            }
        }

        /// <summary>An integer ONNX element type other than bool (bool 0 / 1 is exact in any float format).</summary>
        private static bool IsIntegerType(int dt) => dt is OnnxTensorData.TypeUInt8 or OnnxTensorData.TypeInt8
            or OnnxTensorData.TypeUInt16 or OnnxTensorData.TypeInt16 or OnnxTensorData.TypeInt32 or OnnxTensorData.TypeInt64
            or OnnxTensorData.TypeUInt32 or OnnxTensorData.TypeUInt64;

        private bool AllInputsConst(OnnxNodeData n)
        {
            foreach (string s in n.Inputs)
                if (s.Length != 0 && !V(Input(n.Inputs.IndexOf(s), n)).IsConst) return false;
            return true;
        }

        /// <summary>
        /// A broadcast over constants (x + zeros, Expand, Where, Tile, ConstantOfShape) whose result is larger than
        /// <see cref="ConstFold.MaxElements"/> and than every input: folding it would materialize (and keep, per
        /// plan) a tensor the runtime op produces from the small inputs on the fly. paddle2onnx's
        /// broadcast_tensors (full_like + add over mask-sized [N, 300, 200, 200] grids in PP-DocLayoutV3) are
        /// the case: folding them took gigabytes at compile time. Such nodes run as runtime ops instead.
        /// </summary>
        private bool FoldWouldExpand(OnnxNodeData n)
        {
            if (!ExpandingOps.Contains(n.OpType)) return false;
            long biggest = 0;
            int[]? shape = null;
            for (int i = 0; i < n.Inputs.Count; i++)
            {
                if (n.Inputs[i].Length == 0) continue;
                CValue v = V(Input(i, n));
                biggest = Math.Max(biggest, v.ElementCount);
                if (n.OpType is "Expand" or "Tile" && i > 0) continue;
                if (n.OpType == "Where" || i == 0 || ElementwiseOps.Contains(n.OpType))
                    shape = shape is null ? v.Shape : ConstFold.TryBroadcast(shape, v.Shape);
                if (shape is null) return false;
            }
            long elems;
            switch (n.OpType)
            {
                case "Expand":
                {
                    long[]? t = V(Input(1, n)).Ints;
                    if (t is null || shape is null) return false;
                    int[]? b = ConstFold.TryBroadcast(shape, Array.ConvertAll(t, d => (int)Math.Clamp(d, 0, int.MaxValue)));
                    if (b is null) return false;
                    elems = b.Aggregate(1L, (a, d) => a * d);
                    break;
                }
                case "Tile":
                {
                    long[]? reps = V(Input(1, n)).Ints;
                    if (reps is null || shape is null) return false;
                    elems = V(Input(0, n)).ElementCount;
                    foreach (long r in reps) elems *= Math.Max(r, 0);
                    break;
                }
                default:
                    if (shape is null) return false;
                    elems = shape.Aggregate(1L, (a, d) => a * d);
                    break;
            }
            return elems > ConstFold.MaxElements && elems > biggest;
        }

        private static readonly HashSet<string> ElementwiseOps = new(StringComparer.Ordinal)
        {
            "Add", "Sub", "Mul", "Div", "Mod", "Pow", "Min", "Max", "Sum", "Equal", "Less", "Greater", "LessOrEqual",
            "GreaterOrEqual", "And", "Or", "Xor",
        };

        private static readonly HashSet<string> ExpandingOps = new(ElementwiseOps, StringComparer.Ordinal)
        {
            "Where", "Expand", "Tile",
        };

        /// <summary>Integer constant operand <paramref name="i"/> of <paramref name="n"/> (shapes, axes); a run-time
        /// value there is not supported.</summary>
        private long[] ConstInts(OnnxNodeData n, int i, string what) =>
            V(Input(i, n)) is var v && v.Ints is { } ints ? ints
            : v.Floats is { } f ? Array.ConvertAll(f, e => ConstTensor.ToLong(e))
            : throw new NotSupportedException($"{n.OpType} '{n.Name}': the {what} input must be a constant (it is computed at run time).");

        /// <summary>
        /// Constant Slice of a float constant (e.g. q / k / v thirds of a fused attention projection) straight from
        /// the float array: the generic fold widens the whole input to double first (two transient copies of the
        /// weight per slice, which leave large-object-heap holes behind). Same values (float → double → float is
        /// exact). False when an operand is not a plain constant int list.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private bool TryFoldFloatSlice(OnnxNodeData n, CValue x0, float[] xf)
        {
            if (IntsArg(n, 1, "starts") is not { } starts || IntsArg(n, 2, "ends") is not { } ends) return false;
            if (n.Inputs.Count > 3 && n.Inputs[3].Length > 0 && V(Input(3, n)).Ints is null) return false;
            if (n.Inputs.Count > 4 && n.Inputs[4].Length > 0 && V(Input(4, n)).Ints is null) return false;
            int r = x0.Shape.Length;
            long[] axes = IntsArg(n, 3, "axes") ?? Enumerable.Range(0, starts.Length).Select(i => (long)i).ToArray();
            long[] steps = IntsArg(n, 4, "steps") ?? starts.Select(_ => 1L).ToArray();
            if (axes.Length != starts.Length || ends.Length != starts.Length || steps.Length != starts.Length) return false;
            SliceRange(x0.Shape, starts, ends, axes, steps, out int[] os, out int[] st, out _, out int[] sp);
            int[] fs = new int[r], fstep = Enumerable.Repeat(1, r).ToArray();
            for (int i = 0; i < axes.Length; i++)
            {
                int a = checked((int)(axes[i] < 0 ? axes[i] + r : axes[i]));
                fs[a] = st[i];
                fstep[a] = sp[i];
            }
            long count = 1;
            foreach (int d in os) count *= d;
            float[] data = new float[checked((int)count)];
            int[] inStr = Strides(x0.Shape);
            int[] c = new int[r];
            for (long e = 0; e < count; e++)
            {
                long off = 0;
                for (int d = 0; d < r; d++) off += (fs[d] + (long)c[d] * fstep[d]) * inStr[d];
                data[e] = xf[off];
                for (int d = r - 1; d >= 0 && ++c[d] == os[d]; d--) c[d] = 0;
            }
            AddValue(new CValue { Name = n.Outputs[0], Shape = os, DType = 1, Floats = _m.Intern(n.Outputs[0] + "__fold", data) });
            return true;
        }

        /// <summary>Evaluates a node over constant inputs (<see cref="ConstFold"/>) and binds its outputs as constants.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void Fold(OnnxNodeData n)
        {
            string op = n.OpType;
            if (op == "Where" && TrySelectConst(n)) return;
            CValue x0 = V(Input(0, n));
            // views of a constant keep its array: packed-weight caches and GPU const pools match by reference
            if (op is "Identity" or "Dropout" or "Reshape" or "Squeeze" or "Unsqueeze" or "Flatten")
            {
                int[] shape = op switch
                {
                    "Reshape" => ResolveReshape(x0.Shape, ConstInts(n, 1, "shape"), n.IntAttr("allowzero") == 1, checked((int)x0.ElementCount)),
                    "Squeeze" => SqueezeShape(x0.Shape, IntsArg(n, 1, "axes")),
                    "Unsqueeze" => UnsqueezeShape(x0.Shape, IntsArg(n, 1, "axes")!),
                    "Flatten" => FlattenShape(x0.Shape, n.IntAttr("axis", 1)),
                    _ => x0.Shape,
                };
                AddValue(new CValue { Name = n.Outputs[0], Shape = shape, DType = x0.DType, Floats = x0.Floats, Ints = x0.Ints });
                if (AnyHost(n)) MarkHostFold(n);
                return;
            }
            if (op == "Slice" && x0.Floats is { } xf && !AnyHost(n) && TryFoldFloatSlice(n, x0, xf)) return;
            var ins = new ConstTensor?[n.Inputs.Count];
            for (int i = 0; i < ins.Length; i++)
            {
                if (n.Inputs[i].Length == 0) continue;
                CValue v = V(Input(i, n));
                double[] d = v.Floats is { } f ? Array.ConvertAll(f, e => (double)e) : Array.ConvertAll(v.Ints!, e => (double)e);
                ins[i] = new ConstTensor(v.Shape, d, v.Floats is not null ? OnnxTensorData.TypeFloat : v.DType);
            }
            ConstTensor[] outs = ConstFold.Eval(n, ins, _m.Opset);
            for (int k = 0; k < outs.Length && k < n.Outputs.Count; k++)
            {
                if (n.Outputs[k].Length == 0) continue;
                ConstTensor t = outs[k];
                if (t.IsFloat)
                    AddValue(new CValue
                    {
                        Name = n.Outputs[k], Shape = t.Shape, DType = 1,
                        Floats = _m.Intern(n.Outputs[k] + "__fold", Array.ConvertAll(t.Data, e => (float)e)),
                    });
                else
                    AddValue(new CValue { Name = n.Outputs[k], Shape = t.Shape, DType = t.DType, Ints = Array.ConvertAll(t.Data, ConstTensor.ToLong) });
            }
            if (AnyHost(n)) MarkHostFold(n);
        }

        private static int[] SqueezeShape(int[] s, long[]? axes)
        {
            if (axes is null || axes.Length == 0) return s.Where(d => d != 1).ToArray();
            int r = s.Length;
            var ax = axes.Select(a => (int)(a < 0 ? a + r : a)).ToHashSetCompat();
            return s.Where((_, i) => !ax.Contains(i)).ToArray();
        }

        private static int[] UnsqueezeShape(int[] s, long[] axes)
        {
            int r = s.Length + axes.Length;
            var ax = axes.Select(a => (int)(a < 0 ? a + r : a)).ToHashSetCompat();
            int[] o = new int[r];
            for (int i = 0, k = 0; i < r; i++) o[i] = ax.Contains(i) ? 1 : s[k++];
            return o;
        }

        private static int[] FlattenShape(int[] s, long axis)
        {
            int a = (int)(axis < 0 ? axis + s.Length : axis);
            int outer = 1, inner = 1;
            for (int i = 0; i < s.Length; i++) { if (i < a) outer *= s[i]; else inner *= s[i]; }
            return [outer, inner];
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitNode(OnnxNodeData n)
        {
            string op = n.OpType;
            // Shape → int tensor of input dims
            if (op == "Shape")
            {
                PinDynShape(n.Inputs[0]);
                CValue x = V(Input(0, n));
                if (x.Shape is null) throw new InvalidDataException("Shape input has no known shape.");
                int start = (int)n.IntAttr("start", 0);
                int end = (int)n.IntAttr("end", x.Shape.Length);
                int rank = x.Shape.Length;
                if (start < 0) start += rank;
                if (end < 0) end += rank;
                start = Math.Clamp(start, 0, rank);
                end = Math.Clamp(end, 0, rank);
                long[] dims = x.Shape.AsSpan()[start..end].ToArray().Select(d => (long)d).ToArray();
                AddValue(new CValue { Name = n.Outputs[0], Shape = [dims.Length], DType = 7, Ints = dims });
                return;
            }
            if (op == "Size")
            {
                PinDynShape(n.Inputs[0]);
                CValue x = V(Input(0, n));
                AddValue(new CValue { Name = n.Outputs[0], Shape = [], DType = 7, Ints = [x.ElementCount] });
                return;
            }
            if (op == "Constant")
            {
                OnnxAttributeData? a = n.Attr("value");
                if (a?.Tensor is OnnxTensorData t)
                {
                    if (ConstFold.IsFloatType(t.DataType))
                        AddValue(new CValue { Name = n.Outputs[0], Shape = t.DimsArray(), DType = 1, Floats = t.AsFloats() });
                    else
                        AddValue(new CValue { Name = n.Outputs[0], Shape = t.DimsArray(), DType = t.DataType, Ints = t.AsInt64s() });
                    return;
                }
                throw new NotSupportedException("Constant without tensor value.");
            }

            if (op == "Loop") { EmitLoop(n); return; }

            // constant folding: every present input is a compile-time constant (weights, folded shape math), or a
            // host value (a loop counter: folded over its stand-in, re-evaluated by the host)
            if (ConstFold.Ops.Contains(op) && AllInputsConst(n) && !FoldWouldExpand(n))
            {
                Fold(n);
                return;
            }
            if (AnyHost(n)) EmitHostOperands(n);
            else EmitOp(n);
            PropagateDyn(n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitOp(OnnxNodeData n)
        {
            string op = n.OpType;
            // ---- float ops ----
            switch (op)
            {
                case "Pad": EmitPad(n); break;
                case "Conv": EmitConv(n); break;
                case "MaxPool": EmitPool(n); break;
                case "Relu": EmitUnary(n, ExecOp.Relu); break;
                case "Sigmoid": EmitUnary(n, ExecOp.Sigmoid); break;
                case "Erf": EmitUnary(n, ExecOp.Erf); break;
                case "LayerNormalization": EmitLayerNorm(n); break;
                case "Gemm": EmitGemm(n); break;
                case "Resize": EmitResize(n); break;
                case "Transpose": EmitTranspose(n); break;
                case "Slice": EmitSlice(n); break;
                case "Concat": EmitConcat(n); break;
                case "Split": EmitSplit(n); break;
                case "Reshape": EmitReshape(n); break;
                case "Squeeze": EmitSqueeze(n); break;
                case "Unsqueeze": EmitUnsqueeze(n); break;
                case "Add" or "Sub" or "Mul" or "Div" or "Max" or "Min" or "Sum" or "Mod" or "Equal" or "Less" or "Greater"
                    or "LessOrEqual" or "GreaterOrEqual" or "And" or "Or" or "Xor":
                    EmitElementwise(n, op);
                    break;
                case "Identity": Alias(n); break;
                case "Dropout": EmitDropout(n); break;
                case "Not" or "Neg" or "Abs" or "Floor" or "Ceil" or "Round" or "Exp" or "Log" or "Reciprocal" or "Sign"
                    or "Sin" or "Cos" or "Softplus":
                    EmitUnaryMath(n);
                    break;
                case "Cast": EmitCast(n); break;
                case "Where": EmitWhere(n); break;
                case "Expand": EmitExpand(n); break;
                case "Tile": EmitTile(n); break;
                case "Flatten": EmitFlatten(n); break;
                case "ReduceSum": EmitReduce(n, ReduceKind.Sum); break;
                case "ReduceMax": EmitReduce(n, ReduceKind.Max); break;
                case "ReduceMin": EmitReduce(n, ReduceKind.Min); break;
                case "Einsum": EmitEinsum(n); break;
                case "HardSwish":
                {
                    // x · HardSigmoid(x; 1/6, 1/2): the gated-activation fusion turns it into the hardswish
                    // op / conv epilogue exactly as for the decomposed form exporters usually write
                    CValue x = V(Input(0, n));
                    int g = Emit(ExecOp.HardSigmoid, [Input(0, n)], ActivationValue(n.Outputs[0] + "__hsig", x.Shape),
                        new HardSigmoidP { Alpha = 1f / 6f, Beta = 0.5f }, n);
                    Emit(ExecOp.Elementwise, [Input(0, n), g], ActivationValue(n.Outputs[0], x.Shape), new EwP { Op = EwOp.Mul }, n);
                    break;
                }
                case "HardSigmoid":
                    Emit(ExecOp.HardSigmoid, [Input(0, n)], ActivationValue(n.Outputs[0], V(Input(0, n)).Shape),
                        new HardSigmoidP { Alpha = n.FloatAttr("alpha", 0.2f), Beta = n.FloatAttr("beta", 0.5f) }, n);
                    break;
                case "GlobalAveragePool": EmitGlobalAvg(n); break;
                case "ReduceMean": EmitReduceMean(n); break;
                case "ConvTranspose": EmitConvTranspose(n); break;
                case "AveragePool": EmitPool(n, avg: true); break;
                case "BatchNormalization": EmitBatchNorm(n); break;
                case "MatMul": EmitMatMul(n); break;
                case "Softmax": EmitSoftmax(n); break;
                case "Sqrt": EmitUnary(n, ExecOp.Sqrt); break;
                case "Tanh": EmitUnary(n, ExecOp.Tanh); break;
                case "LeakyRelu":
                    Emit(ExecOp.LeakyRelu, [Input(0, n)], ActivationValue(n.Outputs[0], V(Input(0, n)).Shape),
                        new LeakyReluP { Alpha = n.FloatAttr("alpha", 0.01f) }, n);
                    break;
                case "Clip": EmitClip(n); break;
                case "DepthToSpace": EmitDepthToSpace(n); break;
                case "Pow": EmitPow(n); break;
                case "GridSample": EmitGridSample(n); break;
                case "PRelu": EmitPRelu(n); break;
                case "TopK": EmitTopK(n); break;
                case "GatherElements": EmitGatherElements(n); break;
                case "ScatterElements" or "Scatter": EmitScatterElements(n); break;
                case "Gather": EmitGather(n); break;
                case "GatherND": EmitGatherND(n); break;
                case "ScatterND": EmitScatterND(n); break;
                case "ArgMax": EmitArg(n, max: true); break;
                case "ArgMin": EmitArg(n, max: false); break;
                case "OneHot": EmitOneHot(n); break;
                case "Range":
                    throw new NotSupportedException($"Range '{n.Name}': runtime start / limit / delta give a data-dependent length.");
                default:
                    throw new NotSupportedException($"Op '{op}' not supported (node '{n.Name}').");
            }
        }

        // ---------- float ops ----------
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private CValue ActivationValue(string name, int[] shape)
        {
            int elems = 1;
            foreach (int d in shape) elems = checked(elems * d);
            return new CValue { Name = name, Shape = shape, DType = 1, Buf = NewBuf(elems) };
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void Alias(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            AddValue(new CValue { Name = n.Outputs[0], Shape = x.Shape, DType = x.DType, Buf = x.Buf, Floats = x.Floats, Ints = x.Ints, AliasOf = x.Buf >= 0 ? Input(0, n) : -1 });
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitPad(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            // opset >= 11: pads / constant_value as inputs; older: attributes
            long[] pads = IntsArg(n, 1, "pads")
                ?? throw new InvalidDataException($"Pad '{n.Name}': no pads.");
            if (n.Inputs.Count > 3 && n.Inputs[3].Length > 0)
                throw new NotSupportedException($"Pad '{n.Name}': axes input.");
            if (pads.Length != 2 * x.Shape.Length)
                throw new InvalidDataException($"Pad '{n.Name}': {pads.Length} pads for rank {x.Shape.Length}.");
            float val = n.Inputs.Count > 2 && n.Inputs[2].Length > 0
                ? V(Input(2, n)) switch
                {
                    { Host: false, Floats: [var f] } => f,
                    { Host: false, Ints: [var iv] } => iv,
                    { IsConst: true } cv => throw new NotSupportedException($"Pad '{n.Name}': constant_value of {cv.ElementCount} elements (a scalar expected)."),
                    _ => throw new NotSupportedException($"Pad '{n.Name}': constant_value is computed at run time."),
                }
                : n.FloatAttr("value", 0f);
            PadMode mode = n.StringAttr("mode", "constant") switch
            {
                "reflect" => PadMode.Reflect,
                "constant" => PadMode.Constant,
                "edge" => PadMode.Edge,
                var s => throw new NotSupportedException($"Pad mode '{s}'"),
            };
            int[] shape = x.Shape.ToArray();
            for (int i = 0; i < shape.Length; i++)
                shape[i] += checked((int)(pads[i] + pads[i + shape.Length]));
            Emit(ExecOp.Pad, [Input(0, n)], ActivationValue(n.Outputs[0], shape),
                new PadP { Pads = pads.Select(p => (int)p).ToArray(), Mode = mode, Value = val }, n);
        }

        /// <summary>
        /// A "same" stride-1 dilated conv (dilation d, zero pads a multiple of d) as a plain conv over the
        /// d² phase sub-images: SpaceToBatch → conv (dilation 1, pads / d) → BatchToSpace. Every backend
        /// then runs it on its regular (tensor-core / packed) conv kernels. Rows / columns past the input
        /// (H, W not multiples of d) read as zeros, which is the conv's own zero padding there.
        /// </summary>
        private bool TryEmitDilatedConv(OnnxNodeData n, CValue x, int[] wd, int[] pads, int[] strides, int[] dil,
            int group, int biasV, int[] outShape)
        {
            int d = dil[0];
            if (dil[1] != d || d < 2 || group != 1 || strides.Any(s => s != 1) || x.Buf < 0) return false;
            // channels-last CPU plans run dilated taps natively (gathered rows): no shuffles, and no
            // tiny padded sub-images for large dilations. GPU conv kernels have no dilation.
            if (_opt is { Gpu: false, Nhwc: true } && Env.Flag("DILATED_S2B") != "1") return false;
            if (outShape[2] != x.Shape[2] || outShape[3] != x.Shape[3]) return false;
            if (pads[0] % d != 0 || pads[1] % d != 0) return false;
            int kh = wd[2], kw = wd[3];
            int pt = pads[0] / d, pl = pads[1] / d, pb = kh - 1 - pt, pr = kw - 1 - pl;
            if (pb < 0 || pr < 0) return false;
            int hs = (x.Shape[2] + d - 1) / d, ws = (x.Shape[3] + d - 1) / d;
            int nb = checked(x.Shape[0] * d * d);
            int s2b = Emit(ExecOp.SpaceToBatch, [Input(0, n)],
                ActivationValue(n.Outputs[0] + "__s2b", [nb, x.Shape[1], hs, ws]), new BlockP { Block = d }, n);
            int conv = Emit(ExecOp.Conv, [s2b, Input(1, n)], ActivationValue(n.Outputs[0] + "__dconv", [nb, wd[0], hs, ws]),
                new ConvP
                {
                    Pads = [pt, pl, pb, pr], Strides = [1, 1], Dilations = [1, 1],
                    Kernel = [kh, kw], Group = 1, BiasValue = biasV,
                }, n);
            Emit(ExecOp.BatchToSpace, [conv], ActivationValue(n.Outputs[0], outShape), new BlockP { Block = d }, n);
            return true;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGridSample(OnnxNodeData n)
        {
            CValue x = V(Input(0, n)), g = V(Input(1, n));
            if (x.Shape.Length != 4 || g.Shape.Length != 4 || g.Shape[3] != 2 || g.Shape[0] != x.Shape[0])
                throw new NotSupportedException($"GridSample '{n.Name}': only 2-D sampling ([N,C,H,W] at [N,Ho,Wo,2]).");
            if (x.Buf < 0 && x.Floats is null)
                throw new NotSupportedException($"GridSample '{n.Name}': input has no float data.");
            bool nearest = n.StringAttr("mode", "bilinear") switch
            {
                "bilinear" or "linear" => false,
                "nearest" => true,
                var m => throw new NotSupportedException($"GridSample '{n.Name}': mode '{m}'."),
            };
            bool border = n.StringAttr("padding_mode", "zeros") switch
            {
                "zeros" => false,
                "border" => true,
                var m => throw new NotSupportedException($"GridSample '{n.Name}': padding_mode '{m}'."),
            };
            // fp16 quantizes a [-1, 1] coordinate to ~0.12 px on a 500 px axis: GPU plans keep the grid in fp32
            g.Exact = true;
            Emit(ExecOp.GridSample, [Input(0, n), Input(1, n)],
                ActivationValue(n.Outputs[0], [x.Shape[0], x.Shape[1], g.Shape[1], g.Shape[2]]),
                new GridSampleP { Nearest = nearest, Border = border, AlignCorners = n.IntAttr("align_corners") != 0 }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitPRelu(OnnxNodeData n)
        {
            CValue x = V(Input(0, n)), s = V(Input(1, n));
            float[]? slope = s.Floats;
            if (slope is { Length: 1 })
            {
                Emit(ExecOp.LeakyRelu, [Input(0, n)], ActivationValue(n.Outputs[0], x.Shape),
                    new LeakyReluP { Alpha = slope[0] }, n);
                return;
            }
            // one slope per channel (axis 1), broadcast over the rest
            int off = x.Shape.Length - s.Shape.Length;
            bool perChannel = slope is not null && x.Shape.Length >= 2 && slope.Length == x.Shape[1] && off >= 0
                && s.Shape.Select((d, i) => i + off == 1 ? d == x.Shape[1] : d == 1).All(ok => ok);
            if (!perChannel)
            {
                // any other broadcast: relu(x) + slope · (x − relu(x)) on the elementwise kernels
                int xi = Input(0, n), si = Input(1, n);
                int[] shape = ConstFold.Broadcast(x.Shape, s.Shape);
                string o = n.Outputs[0];
                int r = Emit(ExecOp.Relu, [xi], ActivationValue(o + "__relu", x.Shape), null, n);
                int m = Emit(ExecOp.Elementwise, [xi, r], ActivationValue(o + "__neg", x.Shape), new EwP { Op = EwOp.Sub }, n);
                int sm = Emit(ExecOp.Elementwise, [m, si], ActivationValue(o + "__scaled", shape), new EwP { Op = EwOp.Mul }, n);
                Emit(ExecOp.Elementwise, [r, sm], ActivationValue(o, shape), new EwP { Op = EwOp.Add }, n);
                return;
            }
            Emit(ExecOp.PRelu, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], x.Shape), new PReluP { Slope = slope! }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitConv(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            CValue w = V(Input(1, n));
            int[] wd = w.Shape;
            if (wd.Length != 4 || x.Shape.Length != 4)
                throw new NotSupportedException($"Conv '{n.Name}': rank {x.Shape.Length} (only 2-D convolution).");
            int[] pads = n.IntsAttr("pads").Select(v => (int)v).ToArray();
            if (pads.Length == 0) pads = new int[2 * (wd.Length - 2)];
            int[] strides = n.IntsAttr("strides").Select(v => (int)v).ToArray();
            if (strides.Length == 0) strides = Enumerable.Repeat(1, wd.Length - 2).ToArray();
            int[] dil = n.IntsAttr("dilations").Select(v => (int)v).ToArray();
            if (dil.Length == 0) dil = Enumerable.Repeat(1, wd.Length - 2).ToArray();
            pads = AutoPads(n, pads, x.Shape.AsSpan()[2..].ToArray(), wd.AsSpan()[2..].ToArray(), strides, dil);
            int group = (int)n.IntAttr("group", 1);
            int[] outShape = new int[wd.Length];
            outShape[0] = x.Shape[0];
            outShape[1] = wd[0];
            for (int d = 0; d < wd.Length - 2; d++)
            {
                int eff = dil[d] * (wd[2 + d] - 1) + 1;
                outShape[2 + d] = (x.Shape[2 + d] + pads[d] + pads[d + wd.Length - 2] - eff) / strides[d] + 1;
            }
            int biasV = n.Inputs.Count > 2 && n.Inputs[2].Length > 0 ? Input(2, n) : -1;
            if (dil.Any(d => d != 1) && TryEmitDilatedConv(n, x, wd, pads, strides, dil, group, biasV, outShape)) return;
            Emit(ExecOp.Conv, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], outShape),
                new ConvP
                {
                    Pads = pads, Strides = strides, Dilations = dil,
                    Kernel = wd.AsSpan()[2..].ToArray(), Group = group, BiasValue = biasV,
                }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitPool(OnnxNodeData n, bool avg = false)
        {
            CValue x = V(Input(0, n));
            if (x.Shape.Length != 4) throw new NotSupportedException($"{n.OpType} '{n.Name}': rank-4 only.");
            bool ceil = n.IntAttr("ceil_mode", 0) != 0;
            int[] kernel = n.IntsAttr("kernel_shape").Select(v => (int)v).ToArray();
            int[] strides = n.IntsAttr("strides").Select(v => (int)v).ToArray();
            if (strides.Length == 0) strides = Enumerable.Repeat(1, kernel.Length).ToArray();   // ONNX default: 1
            int[] pads = n.IntsAttr("pads").Select(v => (int)v).ToArray();
            if (pads.Length == 0) pads = new int[2 * kernel.Length];
            if (n.IntsAttr("dilations").Any(d => d != 1))
                throw new NotSupportedException($"{n.OpType} '{n.Name}': dilations.");
            if (n.Outputs.Count > 1 && n.Outputs[1].Length > 0)
                throw new NotSupportedException($"{n.OpType} '{n.Name}': Indices output.");
            bool autoPad = n.StringAttr("auto_pad", "NOTSET") is not ("NOTSET" or "");
            pads = AutoPads(n, pads, x.Shape.AsSpan()[2..].ToArray(), kernel, strides, Enumerable.Repeat(1, kernel.Length).ToArray());
            int[] outShape = (int[])x.Shape.Clone();
            for (int d = 0; d < kernel.Length; d++)
            {
                int span = x.Shape[2 + d] + pads[d] + pads[d + kernel.Length] - kernel[d];
                int o = span / strides[d] + 1;
                // ceil_mode (explicit pads; SAME / VALID already fix the size): one more window when the
                // stride leaves a partial one, unless it would start in the end padding. The extra
                // window reads past the end pad: widen it, the kernels skip out-of-range taps
                if (ceil && !autoPad && span % strides[d] != 0)
                {
                    int oc = span / strides[d] + 2;
                    if ((oc - 1) * strides[d] >= x.Shape[2 + d] + pads[d]) oc--;
                    if (oc > o)
                    {
                        if (avg && n.IntAttr("count_include_pad", 0) != 0)
                            throw new NotSupportedException($"{n.OpType} '{n.Name}': ceil_mode with count_include_pad.");
                        pads[d + kernel.Length] += (oc - 1) * strides[d] + kernel[d] - (x.Shape[2 + d] + pads[d] + pads[d + kernel.Length]);
                        o = oc;
                    }
                }
                outShape[2 + d] = o;
            }
            Emit(avg ? ExecOp.AvgPool : ExecOp.MaxPool, [Input(0, n)], ActivationValue(n.Outputs[0], outShape),
                new PoolP { Kernel = kernel, Strides = strides, Pads = pads, CountIncludePad = avg && n.IntAttr("count_include_pad", 0) != 0 }, n);
        }

        /// <summary>Explicit pads, or the ones <c>auto_pad</c> implies (SAME_UPPER / SAME_LOWER / VALID).</summary>
        private static int[] AutoPads(OnnxNodeData n, int[] pads, int[] inSp, int[] k, int[] s, int[] d) =>
            n.StringAttr("auto_pad", "NOTSET") switch
            {
                "NOTSET" or "" => pads,
                "VALID" => new int[2 * k.Length],
                "SAME_UPPER" => SamePads(inSp, k, s, d, upper: true),
                "SAME_LOWER" => SamePads(inSp, k, s, d, upper: false),
                var a => throw new NotSupportedException($"{n.OpType} '{n.Name}': auto_pad '{a}'."),
            };

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static int[] SamePads(int[] inSp, int[] k, int[] s, int[] d, bool upper)
        {
            int r = k.Length;
            int[] pads = new int[2 * r];
            for (int i = 0; i < r; i++)
            {
                int outLen = (inSp[i] + s[i] - 1) / s[i];
                int total = Math.Max(0, (outLen - 1) * s[i] + (k[i] - 1) * d[i] + 1 - inSp[i]);
                int small = total / 2, large = total - small;
                pads[i] = upper ? small : large;        // SAME_UPPER puts the extra pad at the end
                pads[i + r] = upper ? large : small;
            }
            return pads;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGlobalAvg(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            if (n.OpType == "ReduceMean")
            {
                long[] axes = n.IntsAttr("axes");
                if (axes.Length == 0 && n.Inputs.Count > 1 && n.Inputs[1].Length > 0) axes = ConstInts(n, 1, "axes");
                int rank = x.Shape.Length;
                long[] norm = axes.Select(a => a < 0 ? a + rank : a).OrderBy(a => a).ToArray();
                if (rank != 4 || !norm.SequenceEqual([2L, 3L]) || n.IntAttr("keepdims", 1) != 1)
                    throw new NotSupportedException($"ReduceMean '{n.Name}': only axes=[2,3] keepdims=1.");
            }
            Emit(ExecOp.GlobalAvgPool, [Input(0, n)], ActivationValue(n.Outputs[0], [x.Shape[0], x.Shape[1], 1, 1]), null, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitReduceMean(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            long[] axes = n.IntsAttr("axes");
            if (axes.Length == 0 && n.Inputs.Count > 1 && n.Inputs[1].Length > 0) axes = ConstInts(n, 1, "axes");
            if (axes.Length == 0) { EmitReduce(n, ReduceKind.Mean); return; }
            int rank = x.Shape.Length;
            long[] norm = axes.Select(a => a < 0 ? a + rank : a).OrderBy(a => a).ToArray();
            bool keep = n.IntAttr("keepdims", 1) == 1;
            if (rank == 4 && norm.SequenceEqual([2L, 3L]))
            {
                if (keep) { EmitGlobalAvg(n); return; }
                // keepdims = 0: the pooled [N,C,1,1] seen as [N,C] (zero-copy view)
                int gap = Emit(ExecOp.GlobalAvgPool, [Input(0, n)],
                    ActivationValue(n.Outputs[0] + "__gap", [x.Shape[0], x.Shape[1], 1, 1]), null, n);
                AddValue(new CValue { Name = n.Outputs[0], Shape = [x.Shape[0], x.Shape[1]], DType = 1, Buf = V(gap).Buf, AliasOf = gap });
                return;
            }
            if (norm.Length != 1 || norm[0] != rank - 1)
            {
                EmitReduce(n, ReduceKind.Mean);
                return;
            }
            int[] shape = (int[])x.Shape.Clone();
            shape[^1] = 1;
            if (!keep) shape = shape.AsSpan()[..^1].ToArray();
            Emit(ExecOp.ReduceMean, [Input(0, n)], ActivationValue(n.Outputs[0], shape), null, n);
        }

        /// <summary>Inference BatchNormalization (not folded into a conv) as a per-channel affine: x·s + t.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitBatchNorm(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            float[] Const(int i) => V(Input(i, n)).Floats
                ?? throw new NotSupportedException($"BatchNormalization '{n.Name}': non-constant input {i}.");
            float[] gamma = Const(1), beta = Const(2), mean = Const(3), variance = Const(4);
            float eps = n.FloatAttr("epsilon", 1e-5f);
            if (n.IntAttr("training_mode") != 0 || n.Outputs.Skip(1).Any(o => o.Length > 0))
                throw new NotSupportedException($"BatchNormalization '{n.Name}': training mode.");
            int c = gamma.Length, rank = x.Shape.Length;
            if (rank < 2 || x.Shape[1] != c) throw new NotSupportedException($"BatchNormalization '{n.Name}': channel mismatch.");
            float[] s = new float[c], t = new float[c];
            for (int i = 0; i < c; i++)
            {
                s[i] = gamma[i] / MathF.Sqrt(variance[i] + eps);
                t[i] = beta[i] - mean[i] * s[i];
            }
            // [C, 1, ..] broadcasts over the spatial dims of [N, C, ..]
            int[] cs = new int[rank - 1];
            Array.Fill(cs, 1);
            cs[0] = c;
            int sv = AddValue(new CValue { Name = n.Name + "__bn_scale", Shape = cs, DType = 1, Floats = _m.Intern(n.Name + "__bn_scale", s) });
            int tv = AddValue(new CValue { Name = n.Name + "__bn_shift", Shape = cs, DType = 1, Floats = _m.Intern(n.Name + "__bn_shift", t) });
            int scaled = Emit(ExecOp.Elementwise, [Input(0, n), sv], ActivationValue(n.Outputs[0] + "__bn_scaled", x.Shape), new EwP { Op = EwOp.Mul }, n);
            Emit(ExecOp.Elementwise, [scaled, tv], ActivationValue(n.Outputs[0], x.Shape), new EwP { Op = EwOp.Add }, n);
        }

        /// <summary>MatMul: a constant 2-D B lowers to <see cref="ExecOp.Gemm"/>, activation × activation to <see cref="ExecOp.MatMul"/>.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitMatMul(OnnxNodeData n)
        {
            CValue a = V(Input(0, n)), b = V(Input(1, n));
            if (a.Shape.Length < 2 || b.Shape.Length < 2) throw new NotSupportedException($"MatMul '{n.Name}': rank < 2.");
            int k = a.Shape[^1];
            if (b.Shape[^2] != k) throw new InvalidDataException($"MatMul '{n.Name}': K mismatch.");
            if (b.Floats is not null && b.Shape.Length == 2)
            {
                int[] gs = (int[])a.Shape.Clone();
                gs[^1] = b.Shape[1];
                Emit(ExecOp.Gemm, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], gs), new GemmP(), n);
                return;
            }
            int[] ab = a.Shape.AsSpan()[..^2].ToArray(), bb = b.Shape.AsSpan()[..^2].ToArray();
            int[] batch = ConstFold.Broadcast(ab, bb);
            int[] shape = [.. batch, a.Shape[^2], b.Shape[^1]];
            Emit(ExecOp.MatMul, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], shape), null, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitSoftmax(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            int rank = x.Shape.Length;
            // opset < 13: default axis 1 and the input is flattened to 2-D at axis, which equals a
            // last-axis softmax only when axis is the last axis
            bool coerce = _m.Opset is > 0 and < 13;
            int axis = (int)n.IntAttr("axis", coerce ? 1 : -1);
            if (axis < 0) axis += rank;
            if (axis == rank - 1 || rank == 0)
            {
                Emit(ExecOp.Softmax, [Input(0, n)], ActivationValue(n.Outputs[0], x.Shape), null, n);
                return;
            }
            string o = n.Outputs[0];
            if (coerce)
            {
                // opset < 13: softmax over the flattened [axis, rank) block, a last-axis softmax of the 2-D view
                int outer = 1, inner = 1;
                for (int d = 0; d < rank; d++) if (d < axis) outer *= x.Shape[d]; else inner *= x.Shape[d];
                int flat = AliasOfValue(Input(0, n), [outer, inner], o + "__flat");
                int sm = Emit(ExecOp.Softmax, [flat], ActivationValue(o + "__sm", [outer, inner]), null, n);
                AliasOfValue(sm, x.Shape, o);
                return;
            }
            // one axis: move it last (the transposes dissolve into layouts), softmax, move it back
            int[] perm = Enumerable.Range(0, rank).Where(d => d != axis).Append(axis).ToArray();
            int[] inv = new int[rank];
            for (int d = 0; d < rank; d++) inv[perm[d]] = d;
            int[] ts = perm.Select(d => x.Shape[d]).ToArray();
            int t = Emit(ExecOp.Transpose, [Input(0, n)], ActivationValue(o + "__t", ts), new TransposeP { Perm = perm }, n);
            int s2 = Emit(ExecOp.Softmax, [t], ActivationValue(o + "__sm", ts), null, n);
            Emit(ExecOp.Transpose, [s2], ActivationValue(o, x.Shape), new TransposeP { Perm = inv }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitPow(OnnxNodeData n)
        {
            CValue e = V(Input(1, n));
            CValue x = V(Input(0, n));
            if (e.IsConst && e.ElementCount == 1)
            {
                float p = e.Floats is { } ef ? ef[0] : e.Ints![0];
                if (p == 2f)
                {
                    // x · x: the elementwise fast paths (and the fusions that look for it)
                    Emit(ExecOp.Elementwise, [Input(0, n), Input(0, n)], ActivationValue(n.Outputs[0], x.Shape), new EwP { Op = EwOp.Mul }, n);
                    return;
                }
                if (p == 0.5f)
                {
                    Emit(ExecOp.Sqrt, [Input(0, n)], ActivationValue(n.Outputs[0], x.Shape), null, n);
                    return;
                }
            }
            EmitElementwise(n, "Pow");
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitConvTranspose(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            CValue w = V(Input(1, n));   // [ic, oc/group, kh, kw]
            int[] k = w.Shape.AsSpan()[2..].ToArray();
            int[] strides = n.IntsAttr("strides").Select(v => (int)v).ToArray();
            if (strides.Length == 0) strides = [1, 1];
            int[] pads = n.IntsAttr("pads").Select(v => (int)v).ToArray();
            int[] dil = n.IntsAttr("dilations").Select(v => (int)v).ToArray();
            if (n.IntAttr("group", 1) != 1 || !strides.SequenceEqual(k) || pads.Any(p => p != 0)
                || dil.Any(d => d != 1) || n.IntsAttr("output_padding").Any(p => p != 0) || w.Floats is null)
                throw new NotSupportedException($"ConvTranspose '{n.Name}': only group=1, stride==kernel, no pad.");
            int[] outShape = [x.Shape[0], w.Shape[1], x.Shape[2] * k[0], x.Shape[3] * k[1]];
            int biasV = n.Inputs.Count > 2 && n.Inputs[2].Length > 0 ? Input(2, n) : -1;
            Emit(ExecOp.ConvTranspose, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], outShape),
                new ConvTP { Kernel = k, BiasValue = biasV }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitClip(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            // opset >= 11: min / max as optional const inputs; older: attributes
            float Bound(int i, string attr, float none)
            {
                if (n.Inputs.Count > i && n.Inputs[i].Length > 0)
                    return V(Input(i, n)) is { Floats: [var f] } ? f
                        : V(Input(i, n)) is { Ints: [var l] } ? l
                        : throw new NotSupportedException($"Clip '{n.Name}': non-constant {attr}.");
                return n.Attr(attr) is not null ? n.FloatAttr(attr, none) : none;
            }
            var p = new ClipP { Min = Bound(1, "min", float.NegativeInfinity), Max = Bound(2, "max", float.PositiveInfinity) };
            Emit(ExecOp.Clip, [Input(0, n)], ActivationValue(n.Outputs[0], x.Shape), p, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitDepthToSpace(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            int b = (int)n.IntAttr("blocksize");
            if (x.Shape.Length != 4 || b < 1 || x.Shape[1] % (b * b) != 0)
                throw new NotSupportedException($"DepthToSpace '{n.Name}': needs rank 4 and C divisible by blocksize².");
            string mode = n.StringAttr("mode", "DCR");
            if (mode is not ("DCR" or "CRD")) throw new NotSupportedException($"DepthToSpace mode {mode}.");
            int[] s = x.Shape;
            Emit(ExecOp.DepthToSpace, [Input(0, n)], ActivationValue(n.Outputs[0], [s[0], s[1] / (b * b), s[2] * b, s[3] * b]),
                new DepthToSpaceP { Block = b, Crd = mode == "CRD" }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitUnary(OnnxNodeData n, ExecOp op)
        {
            CValue x = V(Input(0, n));
            Emit(op, [Input(0, n)], ActivationValue(n.Outputs[0], x.Shape), null, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitLayerNorm(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            float eps = n.FloatAttr("epsilon", 1e-5f);
            int axis = (int)n.IntAttr("axis", -1);
            if (axis < 0) axis += x.Shape.Length;
            if (n.Outputs.Skip(1).Any(o => o.Length > 0 && _consumed.Contains(o)))
                throw new NotSupportedException($"LayerNorm '{n.Name}': Mean / InvStdDev outputs.");
            int rank = x.Shape.Length;
            if (axis == rank - 1)
            {
                Emit(ExecOp.LayerNorm, [Input(0, n), Input(1, n), Input(2, n)],
                    ActivationValue(n.Outputs[0], x.Shape), new LnP { Eps = eps }, n);
                return;
            }
            // normalized over [axis, rank): a last-axis layer norm of the [outer, inner] view, with the scale
            // and bias broadcast to the block and flattened
            int outer = 1, inner = 1;
            for (int d = 0; d < rank; d++) if (d < axis) outer *= x.Shape[d]; else inner *= x.Shape[d];
            int[] block = x.Shape.AsSpan()[axis..].ToArray();
            int Flat(int i, string tag, float dflt)
            {
                if (n.Inputs.Count <= i || n.Inputs[i].Length == 0)
                    return AddValue(new CValue { Name = n.Name + tag, Shape = [inner], DType = 1, Floats = Enumerable.Repeat(dflt, inner).ToArray() });
                CValue c = V(Input(i, n));
                if (c.Floats is null) throw new NotSupportedException($"LayerNorm '{n.Name}': non-constant scale / bias.");
                return AddValue(new CValue { Name = n.Name + tag, Shape = [inner], DType = 1, Floats = _m.Intern(n.Name + tag, BroadcastTo(c.Floats, c.Shape, block)) });
            }
            string o = n.Outputs[0];
            int flat = AliasOfValue(Input(0, n), [outer, inner], o + "__flat");
            int ln = Emit(ExecOp.LayerNorm, [flat, Flat(1, "__ln_scale", 1f), Flat(2, "__ln_bias", 0f)],
                ActivationValue(o + "__ln", [outer, inner]), new LnP { Eps = eps }, n);
            AliasOfValue(ln, x.Shape, o);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGemm(OnnxNodeData n)
        {
            CValue a = V(Input(0, n));
            CValue b = V(Input(1, n));
            bool transB = n.IntAttr("transB") == 1;
            float alpha = n.FloatAttr("alpha", 1f);
            if (alpha != 1f) throw new NotSupportedException($"Gemm '{n.Name}': alpha != 1.");
            if (n.IntAttr("transA") != 0) throw new NotSupportedException($"Gemm '{n.Name}': transA.");
            if (b.Shape.Length != 2) throw new InvalidDataException($"Gemm '{n.Name}': B must be rank 2.");
            int k = transB ? b.Shape[1] : b.Shape[0];
            int ncol = transB ? b.Shape[0] : b.Shape[1];
            if (a.Shape[^1] != k) throw new InvalidDataException("Gemm K mismatch.");
            int[] outShape = (int[])a.Shape.Clone();
            outShape[^1] = ncol;
            int biasV = n.Inputs.Count > 2 && n.Inputs[2].Length > 0 ? Input(2, n) : -1;
            if (biasV >= 0 && n.FloatAttr("beta", 1f) != 1f)
            {
                // beta scales C: fold it into a constant bias, otherwise refuse
                float beta = n.FloatAttr("beta", 1f);
                if (V(biasV).Floats is not { } c) throw new NotSupportedException($"Gemm '{n.Name}': beta != 1 with a non-constant C.");
                biasV = AddValue(new CValue { Name = n.Name + "__gemm_beta_c", Shape = V(biasV).Shape, DType = 1,
                    Floats = _m.Intern(n.Name + "__gemm_beta_c", c.Select(v => v * beta).ToArray()) });
            }
            // the kernels add a per-column bias ([N] / [1,N]); any other broadcastable C (scalar, [M,1],
            // [M,N]) is a separate broadcast Add
            bool perColumn = biasV < 0 || V(biasV).Shape is { Length: 1 } bs1 && bs1[0] == ncol
                || V(biasV).Shape is { Length: 2 } bs2 && bs2[0] == 1 && bs2[1] == ncol;
            if (!perColumn)
            {
                int mm = Emit(ExecOp.Gemm, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0] + "__gemm_ab", outShape),
                    new GemmP { TransB = transB, BiasValue = -1 }, n);
                Emit(ExecOp.Elementwise, [mm, biasV], ActivationValue(n.Outputs[0], outShape), new EwP { Op = EwOp.Add }, n);
                return;
            }
            Emit(ExecOp.Gemm, [Input(0, n), Input(1, n)], ActivationValue(n.Outputs[0], outShape),
                new GemmP { TransB = transB, BiasValue = biasV }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitResize(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            if (n.Inputs.Count < 3)
                throw new NotSupportedException($"Resize '{n.Name}': opset-10 form (X, scales).");
            if (n.IntAttr("antialias") != 0 || n.IntsAttr("axes").Length > 0)
                throw new NotSupportedException($"Resize '{n.Name}': antialias / axes.");
            float[] scales;
            int[]? sizesI = null;
            if (n.Inputs.Count > 3 && n.Inputs[3].Length > 0)
            {
                // sizes input (int tensor): authoritative output shape
                long[] sizes = V(Input(3, n)).Ints
                    ?? throw new NotSupportedException($"Resize '{n.Name}': non-constant sizes.");
                sizesI = sizes.Select(s => (int)s).ToArray();
                scales = sizes.Select((s, i) => (float)s / x.Shape[i]).ToArray();
            }
            else
            {
                scales = V(Input(2, n)).Floats
                    ?? throw new NotSupportedException($"Resize '{n.Name}': non-constant scales.");
            }
            if (n.StringAttr("mode") == "nearest")
            {
                if (n.StringAttr("coordinate_transformation_mode", "half_pixel") != "asymmetric"
                    || n.StringAttr("nearest_mode", "round_prefer_floor") != "floor")
                    throw new NotSupportedException("Resize nearest: only asymmetric/floor.");
                int[] os = sizesI ?? x.Shape.Select((d, i) => (int)MathF.Floor(d * scales[i])).ToArray();
                Emit(ExecOp.ResizeNearest, [Input(0, n)], ActivationValue(n.Outputs[0], os),
                    new ResizeNearestP { Scales = scales }, n);
                return;
            }
            if (n.StringAttr("mode") != "linear")
                throw new NotSupportedException($"Resize '{n.Name}': mode '{n.StringAttr("mode")}'.");
            // the kernels implement half_pixel; pytorch_half_pixel only differs on axes resized to length 1
            string ctm = n.StringAttr("coordinate_transformation_mode", "half_pixel");
            int[] probe = sizesI ?? x.Shape.Select((d, i) => (int)MathF.Floor(d * scales[i])).ToArray();
            bool halfPixel = ctm == "half_pixel"
                || (ctm == "pytorch_half_pixel" && probe.Select((d, i) => d > 1 || scales[i] == 1f).All(ok => ok));
            bool alignCorners = ctm == "align_corners";
            if (!halfPixel && !alignCorners)
                throw new NotSupportedException($"Resize '{n.Name}': linear with coordinate_transformation_mode '{ctm}'.");
            int[] outShape = sizesI ?? (int[])x.Shape.Clone();
            if (sizesI == null)
                for (int i = 0; i < outShape.Length; i++)
                    outShape[i] = (int)MathF.Floor(x.Shape[i] * scales[i]);
            if (x.Shape.Length != 4 || outShape[0] != x.Shape[0] || outShape[1] != x.Shape[1])
                throw new NotSupportedException($"Resize '{n.Name}': linear resize of non-spatial axes.");
            if (alignCorners)
            {
                // kernels take the source step per output pixel: (in − 1) / (out − 1), 0 for a length-1 output
                scales = (float[])scales.Clone();
                for (int i = 2; i < 4; i++)
                {
                    // ONNX: x_in = x_out · (len_in − 1) / (len_resized − 1), len_resized = len_in · scale
                    // unfloored when the op was given scales
                    float lenOut = sizesI is null ? x.Shape[i] * scales[i] : outShape[i];
                    scales[i] = outShape[i] > 1 && lenOut != 1f ? (x.Shape[i] - 1f) / (lenOut - 1f) : 0f;
                }
            }
            Emit(ExecOp.ResizeBilinear, [Input(0, n)], ActivationValue(n.Outputs[0], outShape),
                new ResizeP { Scales = scales, AlignCorners = alignCorners }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitTranspose(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            int[] perm = n.IntsAttr("perm").Select(v => (int)v).ToArray();
            if (perm.Length == 0) perm = Enumerable.Range(0, x.Shape.Length).Reverse().ToArray();
            int[] outShape = perm.Select(p => x.Shape[p]).ToArray();
            Emit(ExecOp.Transpose, [Input(0, n)], ActivationValue(n.Outputs[0], outShape),
                new TransposeP { Perm = perm }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitSlice(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            long[] starts = IntsArg(n, 1, "starts")!;
            long[] ends = IntsArg(n, 2, "ends")!;
            long[] axes = IntsArg(n, 3, "axes") ?? Enumerable.Range(0, starts.Length).Select(i => (long)i).ToArray();
            long[] steps = IntsArg(n, 4, "steps") ?? starts.Select(_ => 1L).ToArray();
            SliceBounds(x.Shape, starts, ends, axes, steps,
                out int[] outShape, out int[] st, out int[] en, out int[] stepI);
            Emit(ExecOp.Slice, [Input(0, n)], ActivationValue(n.Outputs[0], outShape),
                new SliceP { Starts = st, Ends = en,
                    Axes = axes.Select(a => (int)(a < 0 ? a + x.Shape.Length : a)).ToArray(), Steps = stepI }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitConcat(OnnxNodeData n)
        {
            int axis = (int)n.IntAttr("axis");
            // integer constants joined with runtime values (index tuples) become float constants
            int[] ins = Array.ConvertAll(Inputs(n), FloatOperand);
            int[] shape = (int[])V(ins[0]).Shape.Clone();
            int rank = shape.Length;
            if (axis < 0) axis += rank;
            shape[axis] = ins.Sum(id => V(id).Shape[axis]);
            Emit(ExecOp.Concat, ins, TypedValue(n.Outputs[0], shape, V(ins[0]).DType),
                new ConcatP { Axis = axis }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitSplit(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            int axis = (int)n.IntAttr("axis");
            if (axis < 0) axis += x.Shape.Length;
            int[] sizes;
            if (IntsArg(n, 1, "split") is { Length: > 0 } split)   // input (opset >= 13) or attribute (older)
                sizes = split.Select(v => (int)v).ToArray();
            else
            {
                int outputs = (int)n.IntAttr("num_outputs", n.Outputs.Count);
                // ONNX: chunks of ceil(dim / outputs), the last one smaller when uneven
                int each = (x.Shape[axis] + outputs - 1) / outputs;
                sizes = Enumerable.Range(0, outputs).Select(i => Math.Max(0, Math.Min(each, x.Shape[axis] - i * each))).ToArray();
            }
            // Split is implemented as a per-output Slice at exec time.
            int[] starts = new int[x.Shape.Length];
            for (int i = 0; i < sizes.Length; i++)
            {
                int[] shape = (int[])x.Shape.Clone();
                shape[axis] = sizes[i];
                var slice = new SliceP
                {
                    Starts = (int[])starts.Clone(),
                    Ends = (int[])x.Shape.Clone(),
                    Axes = Enumerable.Range(0, x.Shape.Length).ToArray(),
                    Steps = Enumerable.Repeat(1, x.Shape.Length).ToArray(),
                };
                slice.Ends[axis] = starts[axis] + sizes[i];
                _nodes.Add(new ExecNode { Op = ExecOp.Slice, In = [Input(0, n)], Out = [AddValue(ActivationValue(n.Outputs[i], shape))], P = slice, SrcNode = _nodes.Count, Name = n.Name });
                starts[axis] += sizes[i];
            }
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitReshape(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            long[] spec = ConstInts(n, 1, "shape");
            bool allowZero = n.IntAttr("allowzero") == 1;
            int[] shape = ResolveReshape(x.Shape, spec, allowZero, checked((int)x.ElementCount));
            // zero-copy alias (consts keep their payload so consumers see a materialized tensor)
            AddValue(new CValue { Name = n.Outputs[0], Shape = shape, DType = 1, Buf = x.Buf, Floats = x.Floats, AliasOf = x.Buf >= 0 ? Input(0, n) : -1 });
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitSqueeze(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            long[]? axes = IntsArg(n, 1, "axes");
            int[] shape;
            if (axes is null) shape = x.Shape.Where(d => d != 1).ToArray();
            else
            {
                var dims = x.Shape.ToList();
                foreach (long a in axes.OrderByDescending(v => v)) dims.RemoveAt((int)(a < 0 ? a + dims.Count : a));
                shape = dims.ToArray();
            }
            AddValue(new CValue { Name = n.Outputs[0], Shape = shape, DType = 1, Buf = x.Buf, Floats = x.Floats, AliasOf = x.Buf >= 0 ? Input(0, n) : -1 });
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitUnsqueeze(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            long[] axes = IntsArg(n, 1, "axes")!;
            var dims = x.Shape.ToList();
            foreach (long a in axes.OrderBy(v => v)) dims.Insert((int)(a < 0 ? a + dims.Count + 1 : a), 1);
            AddValue(new CValue { Name = n.Outputs[0], Shape = dims.ToArray(), DType = 1, Buf = x.Buf, Floats = x.Floats, AliasOf = x.Buf >= 0 ? Input(0, n) : -1 });
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitElementwise(OnnxNodeData n, string op)
        {
            var eop = op switch
            {
                "Add" or "Sum" => EwOp.Add, "Sub" => EwOp.Sub, "Mul" => EwOp.Mul, "Div" => EwOp.Div,
                "Max" => EwOp.Max, "Min" => EwOp.Min, "Pow" => EwOp.Pow,
                "Mod" => n.IntAttr("fmod") == 1 ? EwOp.FMod : EwOp.Mod,
                "Equal" => EwOp.Equal, "Less" => EwOp.Less, "Greater" => EwOp.Greater,
                "LessOrEqual" => EwOp.LessEq, "GreaterOrEqual" => EwOp.GreaterEq,
                "And" => EwOp.And, "Or" => EwOp.Or, "Xor" => EwOp.Xor,
                _ => throw new NotSupportedException(op),
            };
            bool logic = eop >= EwOp.Equal;
            int dtype = logic ? OnnxTensorData.TypeBool : V(Input(0, n)).DType;
            // variadic Max / Min / Sum: a chain of binary ops
            int acc = FloatOperand(Input(0, n));
            int last = n.Inputs.Count - 1;
            if (last == 0) { AddValue(new CValue { Name = n.Outputs[0], Shape = V(acc).Shape, DType = V(acc).DType, Buf = V(acc).Buf, Floats = V(acc).Floats, AliasOf = V(acc).Buf >= 0 ? acc : -1 }); return; }
            bool truncDiv = eop == EwOp.Div && !ConstFold.IsFloatType(V(Input(0, n)).DType) && V(Input(0, n)).DType != 0;
            for (int i = 1; i <= last; i++)
            {
                string name = i == last && !truncDiv ? n.Outputs[0] : $"{n.Outputs[0]}__ew{i}";
                acc = EmitBinary(eop, acc, FloatOperand(Input(i, n)), name, dtype, n);
            }
            // integer Div truncates toward zero
            if (truncDiv)
                Emit(ExecOp.Unary, [acc], TypedValue(n.Outputs[0], V(acc).Shape, dtype), new UnaryP { Kind = UnaryKind.Trunc }, n);
        }

        /// <summary>The smaller value <paramref name="v"/> is a pure broadcast of (through same-shape aliases), or -1.</summary>
        private int BroadcastSource(int v)
        {
            for (int k = 0; k < 64 && v >= 0; k++)
            {
                if (_bcastOf.TryGetValue(v, out int src)) return src;
                int a = V(v).AliasOf;
                if (a < 0 || !V(a).Shape.AsSpan().SequenceEqual(V(v).Shape)) return -1;
                v = a;
            }
            return -1;
        }

        /// <summary>Broadcast copy of <paramref name="small"/> to <paramref name="shape"/> (x + 0), recorded in
        /// <see cref="_bcastOf"/>.</summary>
        private int ExpandTo(int small, int[] shape, string name, OnnxNodeData n)
        {
            CValue x = V(small);
            int zero = AddValue(new CValue { Name = name + "__zero", Shape = [], DType = 1, Floats = [0f] });
            int outId;
            if (shape.Length > 4 && CollapseBroadcast(shape, [x.Shape, []]) is { } cs)
            {
                int ra = ViewAs(small, cs.Operands[0], name + "__ex");
                int ro = Emit(ExecOp.Elementwise, [ra, zero], TypedValue(name + "__e", cs.Out, x.DType), new EwP { Op = EwOp.Add }, n);
                outId = AddValue(new CValue { Name = name, Shape = shape, DType = x.DType, Buf = V(ro).Buf, AliasOf = ro });
            }
            else outId = Emit(ExecOp.Elementwise, [small, zero], TypedValue(name, shape, x.DType), new EwP { Op = EwOp.Add }, n);
            _bcastOf[outId] = small;
            return outId;
        }

        /// <summary>One binary elementwise node a op b → value <paramref name="name"/>; an operand that is a broadcast
        /// copy is read through its source, and the result broadcast again when that made it smaller.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int EmitBinary(EwOp eop, int a, int b, string name, int dtype, OnnxNodeData n)
        {
            int sa = BroadcastSource(a), sb = BroadcastSource(b);
            if (sa < 0 && sb < 0) return EmitBinaryCore(eop, a, b, name, dtype, n);
            int a2 = sa >= 0 ? sa : a, b2 = sb >= 0 ? sb : b;
            int[] full = ConstFold.Broadcast(V(a).Shape, V(b).Shape);
            int[] small = ConstFold.Broadcast(V(a2).Shape, V(b2).Shape);
            if (small.AsSpan().SequenceEqual(full)) return EmitBinaryCore(eop, a2, b2, name, dtype, n);
            return ExpandTo(EmitBinaryCore(eop, a2, b2, name + "__ub", dtype, n), full, name, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int EmitBinaryCore(EwOp eop, int a, int b, string name, int dtype, OnnxNodeData n)
        {
            CValue va = V(a), vb = V(b);
            int[] shape = ConstFold.Broadcast(va.Shape, vb.Shape);
            if (shape.Length > 4 && CollapseBroadcast(shape, [va.Shape, vb.Shape]) is { } cs)
            {
                // kernels (GPU ones in particular) take rank <= 4: run on views with merged dims
                int ra = ViewAs(a, cs.Operands[0], name + "__ewa");
                int rb = ViewAs(b, cs.Operands[1], name + "__ewb");
                int ro = Emit(ExecOp.Elementwise, [ra, rb], TypedValue(name + "__ew", cs.Out, dtype), new EwP { Op = eop }, n);
                return AddValue(new CValue { Name = name, Shape = shape, DType = dtype, Buf = V(ro).Buf, AliasOf = ro });
            }
            return Emit(ExecOp.Elementwise, [a, b], TypedValue(name, shape, dtype), new EwP { Op = eop }, n);
        }

        /// <summary>An activation value carrying ONNX element type <paramref name="dtype"/> (stored as float32).</summary>
        private CValue TypedValue(string name, int[] shape, int dtype)
        {
            CValue v = ActivationValue(name, shape);
            v.DType = dtype == 0 ? 1 : dtype;
            return v;
        }

        /// <summary>The operand as runtime kernels read it: an integer constant becomes a float constant (runtime
        /// integers are float32), anything else is returned as is.</summary>
        private int FloatOperand(int v)
        {
            CValue x = V(v);
            if (x.Ints is null || x.Floats is not null) return v;
            return AddValue(new CValue
            {
                Name = x.Name + "__f32", Shape = x.Shape, DType = x.DType,
                Floats = _m.Intern(x.Name + "__f32", Array.ConvertAll(x.Ints, e => (float)e)),
            });
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitUnaryMath(OnnxNodeData n)
        {
            CValue x = V(Input(0, n));
            UnaryKind k = n.OpType switch
            {
                "Not" => UnaryKind.Not, "Neg" => UnaryKind.Neg, "Abs" => UnaryKind.Abs, "Floor" => UnaryKind.Floor,
                "Ceil" => UnaryKind.Ceil, "Round" => UnaryKind.Round, "Exp" => UnaryKind.Exp, "Log" => UnaryKind.Log,
                "Reciprocal" => UnaryKind.Reciprocal, "Sign" => UnaryKind.Sign, "Sin" => UnaryKind.Sin,
                "Cos" => UnaryKind.Cos, "Softplus" => UnaryKind.Softplus,
                _ => throw new NotSupportedException(n.OpType),
            };
            int dtype = k == UnaryKind.Not ? OnnxTensorData.TypeBool : x.DType;
            if (BroadcastSource(Input(0, n)) is >= 0 and int src)
            {
                int small = Emit(ExecOp.Unary, [src], TypedValue(n.Outputs[0] + "__ub", V(src).Shape, dtype), new UnaryP { Kind = k }, n);
                ExpandTo(small, x.Shape, n.Outputs[0], n);
                return;
            }
            Emit(ExecOp.Unary, [Input(0, n)], TypedValue(n.Outputs[0], x.Shape, dtype), new UnaryP { Kind = k }, n);
        }

        /// <summary>Cast of a runtime value: floats and integers are both float32 at runtime, so only a float → integer
        /// cast (truncation) and a cast to bool (x != 0) do work; the rest are zero-copy views.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitCast(OnnxNodeData n)
        {
            int xi = Input(0, n);
            CValue x = V(xi);
            int to = (int)n.IntAttr("to");
            // a bool cast to an integer type still holds 0 / 1: keep it typed bool (exact in fp16 storage too)
            if (x.DType == OnnxTensorData.TypeBool && !ConstFold.IsFloatType(to)) to = OnnxTensorData.TypeBool;
            bool fromFloat = ConstFold.IsFloatType(x.DType) || x.DType == 0;
            UnaryKind? k = to == OnnxTensorData.TypeBool ? (x.DType == OnnxTensorData.TypeBool ? null : UnaryKind.Bool)
                : ConstFold.IsFloatType(to) ? null
                : fromFloat ? UnaryKind.Trunc : null;
            int src = BroadcastSource(xi);
            if (k is { } kind)
            {
                if (src >= 0)
                {
                    int small = Emit(ExecOp.Unary, [src], TypedValue(n.Outputs[0] + "__ub", V(src).Shape, to), new UnaryP { Kind = kind }, n);
                    ExpandTo(small, x.Shape, n.Outputs[0], n);
                    return;
                }
                Emit(ExecOp.Unary, [xi], TypedValue(n.Outputs[0], x.Shape, to), new UnaryP { Kind = kind }, n);
                return;
            }
            int view = AddValue(new CValue { Name = n.Outputs[0], Shape = x.Shape, DType = to, Buf = x.Buf, AliasOf = xi });
            if (src >= 0)
            {
                CValue sv = V(src);
                _bcastOf[view] = AddValue(new CValue
                {
                    Name = n.Outputs[0] + "__ubv", Shape = sv.Shape, DType = to, Buf = sv.Buf, Floats = sv.Floats,
                    AliasOf = sv.Buf >= 0 ? src : -1,
                });
            }
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitWhere(OnnxNodeData n)
        {
            if (TrySelectConst(n)) return;
            int c = FloatOperand(Input(0, n)), a = FloatOperand(Input(1, n)), b = FloatOperand(Input(2, n));
            int[] shape = ConstFold.Broadcast(ConstFold.Broadcast(V(c).Shape, V(a).Shape), V(b).Shape);
            int dtype = V(a).DType;
            int sc = BroadcastSource(c), sa = BroadcastSource(a), sb = BroadcastSource(b);
            if (sc >= 0 || sa >= 0 || sb >= 0)
            {
                c = sc >= 0 ? sc : c; a = sa >= 0 ? sa : a; b = sb >= 0 ? sb : b;
                int[] small = ConstFold.Broadcast(ConstFold.Broadcast(V(c).Shape, V(a).Shape), V(b).Shape);
                if (!small.AsSpan().SequenceEqual(shape))
                {
                    int r = EmitWhereCore(c, a, b, n.Outputs[0] + "__ub", small, dtype, n);
                    ExpandTo(r, shape, n.Outputs[0], n);
                    return;
                }
            }
            EmitWhereCore(c, a, b, n.Outputs[0], shape, dtype, n);
        }

        /// <summary>
        /// Where under a constant, uniformly true or false condition is its chosen operand (a view, nothing computed)
        /// when that operand already has the output shape, and always for an inlined <c>If</c> (the branch's own
        /// shape). An inlined <c>If</c> under a run-time condition needs branches of one shape: the select would
        /// broadcast them into a shape neither branch has.
        /// </summary>
        private bool TrySelectConst(OnnxNodeData n)
        {
            bool ifSelect = OnnxControlFlow.IsIfSelect(n);
            CValue c = V(Input(0, n));
            int pick = 0;
            if (!c.Host && c.IsConst && c.ElementCount > 0)
            {
                bool first = c.Ints is { } ci0 ? ci0[0] != 0 : c.Floats![0] != 0;
                bool uniform = c.Ints is { } ci ? ci.All(v => v != 0 == first) : c.Floats!.All(v => v != 0 == first);
                if (uniform) pick = first ? 1 : 2;
            }
            if (pick != 0)
            {
                int xi = Input(pick, n);
                CValue x = V(xi);
                int[]? full = ConstFold.TryBroadcast(c.Shape, V(Input(1, n)).Shape) is { } cs ? ConstFold.TryBroadcast(cs, V(Input(2, n)).Shape) : null;
                if (!x.Host && (ifSelect || (full is not null && full.AsSpan().SequenceEqual(x.Shape))))
                {
                    AddValue(new CValue
                    {
                        Name = n.Outputs[0], Shape = x.Shape, DType = x.DType, Buf = x.Buf, Floats = x.Floats, Ints = x.Ints,
                        Exact = x.Exact, AliasOf = x.Buf >= 0 ? xi : -1,
                    });
                    return true;
                }
            }
            if (ifSelect && !V(Input(1, n)).Shape.AsSpan().SequenceEqual(V(Input(2, n)).Shape))
                throw new NotSupportedException(
                    $"If '{n.Name}': under a run-time condition the branches must have one shape, got " +
                    $"[{string.Join(",", V(Input(1, n)).Shape)}] and [{string.Join(",", V(Input(2, n)).Shape)}].");
            return false;
        }

        private int EmitWhereCore(int c, int a, int b, string name, int[] shape, int dtype, OnnxNodeData n)
        {
            if (shape.Length > 4 && CollapseBroadcast(shape, [V(c).Shape, V(a).Shape, V(b).Shape]) is { } cs)
            {
                int rc = ViewAs(c, cs.Operands[0], name + "__wc"), ra = ViewAs(a, cs.Operands[1], name + "__wa"), rb = ViewAs(b, cs.Operands[2], name + "__wb");
                int ro = Emit(ExecOp.Where, [rc, ra, rb], TypedValue(name + "__w", cs.Out, dtype), null, n);
                return AddValue(new CValue { Name = name, Shape = shape, DType = dtype, Buf = V(ro).Buf, AliasOf = ro });
            }
            return Emit(ExecOp.Where, [c, a, b], TypedValue(name, shape, dtype), null, n);
        }

        /// <summary>Expand: a broadcast copy (x + 0 over the target shape); a no-op view when the shape stays.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitExpand(OnnxNodeData n)
        {
            int xi = FloatOperand(Input(0, n));
            CValue x = V(xi);
            int[] target = V(Input(1, n)).Ints?.Select(d => checked((int)d)).ToArray()
                ?? throw new NotSupportedException($"Expand '{n.Name}': non-constant shape.");
            int[] shape = ConstFold.Broadcast(x.Shape, target);
            if (shape.SequenceEqual(x.Shape))
            {
                AddValue(new CValue { Name = n.Outputs[0], Shape = shape, DType = x.DType, Buf = x.Buf, Floats = x.Floats, AliasOf = x.Buf >= 0 ? xi : -1 });
                return;
            }
            int src = BroadcastSource(xi);
            ExpandTo(src >= 0 ? src : xi, shape, n.Outputs[0], n);
        }

        /// <summary>Tile: per tiled axis, a Concat of the copies.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitTile(OnnxNodeData n)
        {
            int cur = FloatOperand(Input(0, n));
            long[] reps = V(Input(1, n)).Ints ?? throw new NotSupportedException($"Tile '{n.Name}': non-constant repeats.");
            int r = V(cur).Shape.Length;
            int[] axes = Enumerable.Range(0, r).Where(i => reps[i] != 1).ToArray();
            if (axes.Length == 0)
            {
                CValue x = V(cur);
                AddValue(new CValue { Name = n.Outputs[0], Shape = x.Shape, DType = x.DType, Buf = x.Buf, Floats = x.Floats, AliasOf = x.Buf >= 0 ? cur : -1 });
                return;
            }
            for (int k = 0; k < axes.Length; k++)
            {
                int ax = axes[k];
                int[] shape = (int[])V(cur).Shape.Clone();
                shape[ax] *= checked((int)reps[ax]);
                string name = k == axes.Length - 1 ? n.Outputs[0] : $"{n.Outputs[0]}__tile{k}";
                cur = Emit(ExecOp.Concat, Enumerable.Repeat(cur, (int)reps[ax]).ToArray(), TypedValue(name, shape, V(cur).DType),
                    new ConcatP { Axis = ax }, n);
            }
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitFlatten(OnnxNodeData n)
        {
            int xi = Input(0, n);
            CValue x = V(xi);
            AddValue(new CValue { Name = n.Outputs[0], Shape = FlattenShape(x.Shape, n.IntAttr("axis", 1)), DType = x.DType, Buf = x.Buf, AliasOf = xi });
        }

        /// <summary>A zero-copy view of value <paramref name="v"/> with <paramref name="shape"/> (same element
        /// count); constants get a const value with the new shape.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int ViewAs(int v, int[] shape, string name)
        {
            CValue x = V(v);
            if (x.Shape.SequenceEqual(shape)) return v;
            if (x.Buf < 0) return AddValue(new CValue { Name = name, Shape = shape, DType = x.DType, Floats = x.Floats, Ints = x.Ints });
            return AddValue(new CValue { Name = name, Shape = shape, DType = x.DType, Exact = x.Exact, Buf = x.Buf, AliasOf = v });
        }

        /// <summary>
        /// Broadcast operands of output <paramref name="outShape"/> recast with fewer dims: size-1 output dims
        /// drop out and neighbouring dims merge where every operand is either full or broadcast on both. Null
        /// when that does not get the rank down to 4.
        /// </summary>
        internal static (int[] Out, int[][] Operands)? CollapseBroadcast(int[] outShape, int[][] operands)
        {
            int r = outShape.Length;
            // per operand, per output dim: true = full extent, false = broadcast (size 1)
            var full = operands.Select(s => Enumerable.Range(0, r).Select(i =>
            {
                int k = i - (r - s.Length);
                return k >= 0 && s[k] != 1;
            }).ToArray()).ToArray();
            var dims = new List<int>();
            var masks = new List<bool[]>();
            for (int i = 0; i < r; i++)
            {
                if (outShape[i] == 1) continue;
                bool[] m = full.Select(f => f[i]).ToArray();
                if (dims.Count > 0 && masks[^1].SequenceEqual(m)) dims[^1] *= outShape[i];
                else { dims.Add(outShape[i]); masks.Add(m); }
            }
            if (dims.Count > 4) return null;
            if (dims.Count == 0) { dims.Add(1); masks.Add(full.Select(_ => true).ToArray()); }
            int[] o = dims.ToArray();
            int[][] ops = operands.Select((_, k) => o.Select((d, i) => masks[i][k] ? d : 1).ToArray()).ToArray();
            return (o, ops);
        }

        /// <summary>
        /// ReduceSum / Mean / Max / Min over any axes: one keepdims <see cref="ExecOp.Reduce"/> per run of
        /// consecutive axes, then (keepdims = 0) a zero-copy view without them. Axes come as the attribute
        /// (older opsets) or the second input (ReduceSum 13+, the others 18+); none reduces everything unless
        /// noop_with_empty_axes.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitReduce(OnnxNodeData n, ReduceKind kind)
        {
            CValue x = V(Input(0, n));
            int rank = x.Shape.Length;
            long[] axes = IntsArg(n, 1, "axes") ?? [];
            bool keep = n.IntAttr("keepdims", 1) != 0;
            string o = n.Outputs[0];
            if (axes.Length == 0 && n.IntAttr("noop_with_empty_axes", 0) != 0)
            {
                AliasOfValue(Input(0, n), x.Shape, o);
                return;
            }
            int[] ax = axes.Length == 0 ? Enumerable.Range(0, rank).ToArray()
                : axes.Select(a => (int)(a < 0 ? a + rank : a)).Distinct().OrderBy(a => a).ToArray();
            if (ax.Any(a => a < 0 || a >= rank)) throw new InvalidDataException($"{n.OpType} '{n.Name}': axis out of range.");
            if (x.ElementCount == 0) throw new NotSupportedException($"{n.OpType} '{n.Name}': empty input.");
            // runs of consecutive axes (size-1 dims reduce to themselves and are skipped)
            var runs = new List<(int a, int c)>();
            foreach (int a in ax.Where(a => x.Shape[a] != 1))
                if (runs.Count > 0 && runs[^1].a + runs[^1].c == a) runs[^1] = (runs[^1].a, runs[^1].c + 1);
                else runs.Add((a, 1));
            int cur = Input(0, n);
            int[] shape = (int[])x.Shape.Clone();
            if (runs.Count == 0)
                cur = Emit(ExecOp.Copy, [cur], ActivationValue(o + "__r", shape), null, n);
            // max / min of maxes / mins; a mean of equal-size means: every run can keep the kind
            for (int k = 0; k < runs.Count; k++)
            {
                for (int d = runs[k].a; d < runs[k].a + runs[k].c; d++) shape[d] = 1;
                cur = Emit(ExecOp.Reduce, [cur], ActivationValue(keep && k == runs.Count - 1 ? o : $"{o}__r{k}", (int[])shape.Clone()),
                    new ReduceP { Kind = kind, Axis = runs[k].a, Count = runs[k].c }, n);
            }
            if (!keep)
                AliasOfValue(cur, Enumerable.Range(0, rank).Where(d => Array.IndexOf(ax, d) < 0).Select(d => x.Shape[d]).ToArray(), o);
            else if (runs.Count == 0)
                AliasOfValue(cur, shape, o);
        }

        /// <summary>Inference Dropout: the identity (the mask output is not produced).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitDropout(OnnxNodeData n)
        {
            if (n.IntAttr("training_mode", 0) != 0
                || n.Inputs.Count > 2 && n.Inputs[2].Length > 0 && V(Input(2, n)).Ints is [not 0])
                throw new NotSupportedException($"Dropout '{n.Name}': training mode.");
            if (n.Outputs.Count > 1 && n.Outputs[1].Length > 0 && _consumed.Contains(n.Outputs[1]))
                throw new NotSupportedException($"Dropout '{n.Name}': mask output.");
            Alias(n);
        }

        /// <summary>
        /// Einsum with two operands that is a batched matrix product: every letter is a batch (both inputs and
        /// the output), an M / N letter (one input and the output) or a contracted K letter (both inputs, not the
        /// output). Lowered to transposes / views around one <see cref="ExecOp.MatMul"/>; the transposes dissolve
        /// into layouts. Repeated letters (diagonals), ellipses and single-input sums are refused.
        /// </summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitEinsum(OnnxNodeData n)
        {
            string eq = n.StringAttr("equation", "").Replace(" ", "");
            int arrow = eq.IndexOf("->", StringComparison.Ordinal);
            string[] lhs = (arrow < 0 ? eq : eq[..arrow]).Split(',');
            if (arrow < 0 || lhs.Length != 2 || n.Inputs.Count != 2 || eq.Contains('.'))
                throw new NotSupportedException($"Einsum '{n.Name}': '{eq}' (two operands and an explicit output only).");
            string sa = lhs[0], sb = lhs[1], so = eq[(arrow + 2)..];
            foreach (string t in (string[])[sa, sb, so])
                if (t.Distinct().Count() != t.Length) throw new NotSupportedException($"Einsum '{n.Name}': repeated index in '{eq}'.");
            int ia = Input(0, n), ib = Input(1, n);
            CValue va = V(ia), vb = V(ib);
            if (va.Shape.Length != sa.Length || vb.Shape.Length != sb.Length) throw new InvalidDataException($"Einsum '{n.Name}': rank mismatch.");
            var size = new Dictionary<char, int>();
            void Dim(char c, int d)
            {
                if (size.TryGetValue(c, out int s) && s != d && s != 1 && d != 1)
                    throw new InvalidDataException($"Einsum '{n.Name}': '{c}' is {s} and {d}.");
                size[c] = size.TryGetValue(c, out int s2) ? Math.Max(s2, d) : d;
            }
            for (int i = 0; i < sa.Length; i++) Dim(sa[i], va.Shape[i]);
            for (int i = 0; i < sb.Length; i++) Dim(sb[i], vb.Shape[i]);
            if (so.Any(c => !size.ContainsKey(c))) throw new InvalidDataException($"Einsum '{n.Name}': unknown output index.");
            string batch = new(so.Where(c => sa.Contains(c) && sb.Contains(c)).ToArray());
            string mm = new(so.Where(c => sa.Contains(c) && !sb.Contains(c)).ToArray());
            string nn = new(so.Where(c => sb.Contains(c) && !sa.Contains(c)).ToArray());
            string kk = new(sa.Where(c => sb.Contains(c) && !so.Contains(c)).ToArray());
            if (sa.Any(c => !so.Contains(c) && !sb.Contains(c)) || sb.Any(c => !so.Contains(c) && !sa.Contains(c)))
                throw new NotSupportedException($"Einsum '{n.Name}': '{eq}' sums an index of one operand.");
            // broadcast batch dims must agree (a size-1 batch dim on one side only is not lowered)
            foreach (char c in batch)
                if (va.Shape[sa.IndexOf(c)] != vb.Shape[sb.IndexOf(c)])
                    throw new NotSupportedException($"Einsum '{n.Name}': broadcast batch index '{c}'.");
            foreach (char c in kk)
                if (va.Shape[sa.IndexOf(c)] != vb.Shape[sb.IndexOf(c)])
                    throw new NotSupportedException(
                        $"Einsum '{n.Name}': contracted index '{c}' is {va.Shape[sa.IndexOf(c)]} and {vb.Shape[sb.IndexOf(c)]} (broadcast is not lowered).");
            int P(string s) => s.Aggregate(1, (acc, c) => acc * size[c]);
            int B = P(batch), M = P(mm), N = P(nn), K = P(kk);
            string o = n.Outputs[0];
            int Arrange(int v, string have, string want, int[] view, string tag)
            {
                int[] perm = want.Select(c => have.IndexOf(c)).ToArray();
                if (!perm.SequenceEqual(Enumerable.Range(0, perm.Length)))
                {
                    int[] ts = perm.Select(p => V(v).Shape[p]).ToArray();
                    v = V(v).Floats is { } cf   // a constant operand (weights) is permuted now
                        ? AddValue(new CValue { Name = $"{o}__{tag}t", Shape = ts, DType = 1, Floats = _m.Intern($"{o}__{tag}t", Permute(cf, V(v).Shape, perm)) })
                        : Emit(ExecOp.Transpose, [v], ActivationValue($"{o}__{tag}t", ts), new TransposeP { Perm = perm }, n);
                }
                return AliasOfValue(v, view, $"{o}__{tag}");
            }
            int a3 = Arrange(ia, sa, batch + mm + kk, [B, M, K], "a");
            int b3 = Arrange(ib, sb, batch + kk + nn, [B, K, N], "b");
            int prod = Emit(ExecOp.MatMul, [a3, b3], ActivationValue(o + "__mm", [B, M, N]), null, n);
            string got = batch + mm + nn;
            int[] gotShape = got.Select(c => size[c]).ToArray();
            int[] perm2 = so.Select(c => got.IndexOf(c)).ToArray();
            if (perm2.SequenceEqual(Enumerable.Range(0, perm2.Length)))
                AliasOfValue(prod, gotShape, o);
            else
            {
                int g = AliasOfValue(prod, gotShape, o + "__mmv");
                Emit(ExecOp.Transpose, [g], ActivationValue(o, so.Select(c => size[c]).ToArray()), new TransposeP { Perm = perm2 }, n);
            }
        }

        /// <summary>A zero-copy view of value <paramref name="src"/> with another shape (same element count).</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private int AliasOfValue(int src, int[] shape, string name)
        {
            CValue x = V(src);
            if (shape.Aggregate(1L, (a, b) => a * b) != x.ElementCount)
                throw new InvalidOperationException($"view '{name}': {x.ElementCount} elements as [{string.Join(',', shape)}].");
            return AddValue(new CValue { Name = name, Shape = shape, DType = x.DType, Buf = x.Buf, Floats = x.Floats, Ints = x.Ints, AliasOf = x.Buf >= 0 ? src : -1 });
        }

        /// <summary>Row-major transpose of a constant: dst dim i is src dim perm[i].</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static float[] Permute(float[] src, int[] shape, int[] perm)
        {
            int rank = shape.Length;
            int[] ss = Strides(shape), ds = Strides(perm.Select(p => shape[p]).ToArray());
            float[] dst = new float[src.Length];
            for (int e = 0; e < dst.Length; e++)
            {
                int rem = e, off = 0;
                for (int d = 0; d < rank; d++) { off += rem / ds[d] * ss[perm[d]]; rem %= ds[d]; }
                dst[e] = src[off];
            }
            return dst;
        }

        /// <summary>Constant <paramref name="src"/> broadcast (numpy, right-aligned) to <paramref name="shape"/>, row-major.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private static float[] BroadcastTo(float[] src, int[] srcShape, int[] shape)
        {
            int rank = shape.Length, n = shape.Aggregate(1, (a, b) => a * b);
            int[] st = new int[rank];
            for (int i = rank - 1, acc = 1, j = srcShape.Length - 1; i >= 0; i--, j--)
            {
                int d = j >= 0 ? srcShape[j] : 1;
                st[i] = d == 1 ? 0 : acc;
                acc *= d;
            }
            float[] dst = new float[n];
            int[] os = Strides(shape);
            for (int e = 0; e < n; e++)
            {
                int rem = e, off = 0;
                for (int d = 0; d < rank; d++) { off += rem / os[d] * st[d]; rem %= os[d]; }
                dst[e] = src[off];
            }
            return dst;
        }

        // ---------- helpers ----------

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        internal static int[] ResolveReshape(int[] inShape, long[] spec, bool allowZero, int inElems)
        {
            int[] shape = new int[spec.Length];
            int neg = -1; long prod = 1;
            for (int i = 0; i < spec.Length; i++)
            {
                long s = spec[i];
                if (s == -1) { neg = i; shape[i] = 1; }
                else if (s == 0 && !allowZero) { shape[i] = inShape[i]; prod *= shape[i]; }
                else { shape[i] = checked((int)s); prod *= shape[i]; }
            }
            if (neg >= 0) shape[neg] = checked((int)(inElems / prod));
            return shape;
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        internal static void SliceBounds(int[] inShape, long[] starts, long[] ends,
            long[] axes, long[] steps, out int[] outShape, out int[] stOut, out int[] enOut, out int[] stepOut)
        {
            int rank = inShape.Length;
            stOut = new int[starts.Length];
            enOut = new int[starts.Length];
            stepOut = new int[starts.Length];
            outShape = (int[])inShape.Clone();
            for (int i = 0; i < starts.Length; i++)
            {
                int ax = (int)(axes[i] < 0 ? axes[i] + rank : axes[i]);
                int dim = inShape[ax];
                if (steps[i] == 0) throw new InvalidDataException("Slice: a step of 0.");
                // a step beyond the axis takes one element: clamp it into int range without changing its sign
                int step = (int)Math.Clamp(steps[i], -(long)int.MaxValue, int.MaxValue);
                long s = starts[i] < 0 ? starts[i] + dim : starts[i];
                long e = ends[i] < 0 ? ends[i] + dim : ends[i];
                if (step > 0)
                {
                    s = Math.Clamp(s, 0, dim);
                    e = Math.Clamp(e, 0, dim);
                }
                else
                {
                    s = Math.Clamp(s, -1, dim - 1);
                    e = Math.Clamp(e, -1, dim - 1);
                }
                int len = step > 0 ? Math.Max(0, (int)(e - s + step - 1) / step)
                                   : Math.Max(0, (int)(s - e - step - 1) / -step);
                stOut[i] = (int)s;
                enOut[i] = (int)e;
                stepOut[i] = step;
                outShape[ax] = len;
            }
        }
    }
}
