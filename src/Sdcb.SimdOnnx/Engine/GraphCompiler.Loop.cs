using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

internal static partial class GraphCompiler
{
    private sealed partial class Compiler
    {
        // ---------- host values (loop counters and what is computed from them) ----------
        // A host value is a runtime value the host can compute from a loop's iteration alone (paddle2onnx's while
        // loops keep their step counter, write positions and the trip bound in int64 tensors). The compiler folds
        // them over a stand-in ("proxy": the first iteration's value in a body, the bound after a loop) so every
        // shape stays static, records the folding steps in a HostProgram, and the host re-evaluates them with the
        // real values: per iteration in a loop body, after the loop for values derived from its outputs. Device ops
        // that read one as data get it as a host-written buffer (a body input, or an output of the loop node); one
        // that bakes it into the plan (a Slice bound, a Reshape spec) gets a run-time check instead.

        private bool _isBody;
        private CompileOptions _loopOpt = CompileOptions.Default;
        private HostProgram? _hostProg;
        private readonly Dictionary<int, int> _hostFeeds = new();
        private readonly List<string> _hostInputNames = [];
        private readonly List<(OnnxNodeData Node, HostCheck Check)> _paramUses = [];
        private readonly Dictionary<string, DynDim> _dyn = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _dynErrors = new(StringComparer.Ordinal);
        private HashSet<string>? _outerReads;
        private int _loopCount;

        private HostProgram HostProg => _hostProg ??= new HostProgram { Opset = _m.Opset };

        private bool AnyHost(OnnxNodeData n)
        {
            foreach (string s in n.Inputs)
                if (s.Length != 0 && _byName.TryGetValue(s, out int id) && _values[id].Host) return true;
            return false;
        }

        internal static ConstTensor ToConst(CValue v) =>
            v.Floats is { } f ? new ConstTensor(v.Shape, Array.ConvertAll(f, e => (double)e), OnnxTensorData.TypeFloat)
            : v.Ints is { } i ? new ConstTensor(v.Shape, Array.ConvertAll(i, e => (double)e), v.DType == 0 ? OnnxTensorData.TypeInt64 : v.DType)
            : throw new InvalidOperationException($"Value '{v.Name}' is not a constant.");

        private static CValue HostValue(string name, ConstTensor t, ExecNode? loop) => t.IsFloat
            ? new CValue { Name = name, Shape = t.Shape, DType = 1, Floats = Array.ConvertAll(t.Data, e => (float)e), Host = true, HostLoop = loop }
            : new CValue { Name = name, Shape = t.Shape, DType = t.DType, Ints = Array.ConvertAll(t.Data, ConstTensor.ToLong), Host = true, HostLoop = loop };

        /// <summary>After <see cref="Fold"/> of a node over host operands: its outputs are host values and the host
        /// program gets the step.</summary>
        private void MarkHostFold(OnnxNodeData n)
        {
            var consts = new ConstTensor?[n.Inputs.Count];
            var hosts = new string?[n.Inputs.Count];
            ExecNode? loop = null;
            for (int i = 0; i < n.Inputs.Count; i++)
            {
                if (n.Inputs[i].Length == 0) continue;
                CValue v = V(Input(i, n));
                if (v.Host) { hosts[i] = n.Inputs[i]; loop ??= v.HostLoop; }
                else consts[i] = ToConst(v);
            }
            HostProg.Steps.Add(new HostStep { Node = n, Consts = consts, Hosts = hosts });
            foreach (string o in n.Outputs)
            {
                if (o.Length == 0 || !_byName.TryGetValue(o, out int id)) continue;
                CValue v = _values[id];
                v.Host = true;
                v.HostLoop = loop;
                HostProg.Proxies[o] = ToConst(v);
            }
        }

        /// <summary>
        /// Input positions an op reads at compile time (shapes, axes, bounds): a host value there is used through its
        /// proxy and checked at run time. Every other position reads data.
        /// </summary>
        private static int[] ParamPositions(string op) => op switch
        {
            "Slice" => [1, 2, 3, 4],
            "Reshape" or "Expand" or "Tile" or "Squeeze" or "Unsqueeze" or "Split" or "TopK"
                or "ReduceSum" or "ReduceMean" or "ReduceMax" or "ReduceMin" => [1],
            "Pad" or "Resize" => [1, 2, 3],
            "Clip" or "OneHot" => [1, 2],
            "ConstantOfShape" => [0],
            "Range" => [0, 1, 2],
            "Pow" => [1],
            _ => [],
        };

        /// <summary>A device node with host operands: data operands read host-written buffers, compile-time operands
        /// their proxies (with a run-time check).</summary>
        private void EmitHostOperands(OnnxNodeData n)
        {
            int[] pp = ParamPositions(n.OpType);
            var saved = new List<(string Name, int Id)>();
            var param = new List<int>();
            for (int i = 0; i < n.Inputs.Count; i++)
            {
                string s = n.Inputs[i];
                if (s.Length == 0) continue;
                int id = Input(i, n);
                if (!V(id).Host) continue;
                if (Array.IndexOf(pp, i) >= 0) { param.Add(i); continue; }
                if (saved.Exists(x => x.Name == s)) continue;
                saved.Add((s, id));
            }
            foreach (var (name, id) in saved) _byName[name] = HostFeed(id);
            try { EmitOp(n); }
            finally { foreach (var (name, id) in saved) _byName[name] = id; }
            if (param.Count > 0) RecordParamUse(n);
        }

        /// <summary>The runtime buffer holding host value <paramref name="id"/> for a device reader: a body input the
        /// host writes per iteration, or an output of the loop it derives from (written after the loop).</summary>
        private int HostFeed(int id)
        {
            if (_hostFeeds.TryGetValue(id, out int r)) return r;
            CValue h = V(id);
            int dtype = h.DType == 0 ? 1 : h.DType;
            int vid;
            if (h.Buf >= 0)
            {
                // a loop output the executor writes: a payload-free view of it
                vid = AddValue(new CValue { Name = h.Name + "@host", Shape = h.Shape, DType = dtype, Buf = h.Buf, AliasOf = id });
            }
            else
            {
                int elems = 1;
                foreach (int d in h.Shape) elems *= d;
                vid = AddValue(new CValue { Name = h.Name + "@host", Shape = h.Shape, DType = dtype, Buf = NewBuf(Math.Max(elems, 1)) });
                if (_isBody)
                {
                    _inputValues.Add(vid);
                    _hostInputNames.Add(h.Name);
                }
                else
                {
                    ExecNode loop = h.HostLoop ?? throw new InvalidOperationException($"Host value '{h.Name}' has no loop.");
                    var lp = (LoopP)loop.P!;
                    loop.Out = [.. loop.Out, vid];
                    lp.Outs = [.. lp.Outs, new LoopOut(LoopOutKind.PostFeed, -1, h.Name)];
                }
            }
            _hostFeeds[id] = vid;
            return vid;
        }

        private (ConstTensor? C, string? H, ConstTensor? P) Operand(OnnxNodeData n, int i)
        {
            if (i >= n.Inputs.Count || n.Inputs[i].Length == 0) return (null, null, null);
            CValue v = V(Input(i, n));
            if (!v.IsConst) return (null, null, null);
            return v.Host ? (null, n.Inputs[i], ToConst(v)) : (ToConst(v), null, null);
        }

        private void RecordParamUse(OnnxNodeData n)
        {
            var chk = new HostCheck { Node = n.Name.Length > 0 ? n.Name : n.Outputs[0] };
            bool slice = n.OpType == "Slice" && n.Inputs.Count >= 3;
            int first = slice ? 1 : 0, count = slice ? 4 : n.Inputs.Count;
            chk.Consts = new ConstTensor?[count];
            chk.Hosts = new string?[count];
            chk.Proxies = new ConstTensor?[count];
            for (int k = 0; k < count; k++)
                (chk.Consts[k], chk.Hosts[k], chk.Proxies[k]) = Operand(n, first + k);
            if (slice)
            {
                chk.SliceShape = true;
                chk.InShape = V(Input(0, n)).Shape;
                chk.OutShape = V(_byName[n.Outputs[0]]).Shape;
            }
            _paramUses.Add((n, chk));
            if (_isBody || !slice) return;
            // after a loop: the slice's extent along a host-bounded axis is decided at run time
            var env = new Dictionary<string, ConstTensor>(StringComparer.Ordinal);
            for (int k = 0; k < count; k++) if (chk.Hosts[k] is { } h) env[h] = chk.Proxies[k]!;
            int[] shape = chk.SliceOut(env, out int[] st, out int[] sp);
            long[] axes = chk.Arg(2, env) ?? Enumerable.Range(0, st.Length).Select(i => (long)i).ToArray();
            int[] entries = chk.Hosts[0] is not null || chk.Hosts[1] is not null ? Enumerable.Range(0, st.Length).ToArray() : [];
            if (chk.Hosts[2] is not null || chk.Hosts[3] is not null || entries.Length != 1)
            {
                _dynErrors[n.Outputs[0]] = $"Slice '{chk.Node}': only one run-time bounded axis (constant axes / steps) is supported.";
                return;
            }
            int entry = entries[0];
            int axis = (int)(axes[entry] < 0 ? axes[entry] + chk.InShape.Length : axes[entry]);
            _dyn[n.Outputs[0]] = new DynDim
            {
                Axis = axis, Slice = chk, SliceAxis = axis, SliceEntry = entry, Bound = shape[axis],
                ProxyStart = st[entry], ProxyStep = sp[entry],
            };
        }

        private static readonly HashSet<string> s_dynSameAxis = new(StringComparer.Ordinal)
        {
            "Identity", "Dropout", "Cast", "Relu", "Sigmoid", "Tanh", "Exp", "Log", "Abs", "Neg", "Floor", "Ceil", "Round",
            "Sqrt", "Reciprocal", "Sign", "Not", "Erf", "HardSigmoid", "HardSwish", "LeakyRelu", "Clip", "Softplus", "Gelu",
        };

        private static readonly HashSet<string> s_dynBroadcast = new(StringComparer.Ordinal)
        {
            "Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Sum", "Mod", "Equal", "Less", "Greater", "LessOrEqual",
            "GreaterOrEqual", "And", "Or", "Xor", "Where",
        };

        /// <summary>A value whose extent is decided at run time flows into node <paramref name="n"/>: its outputs
        /// inherit the run-time extent when the op computes every index independently along that axis.</summary>
        private void PropagateDyn(OnnxNodeData n)
        {
            if (_dyn.Count == 0 && _dynErrors.Count == 0) return;
            DynDim? d = null;
            string? src = null;
            foreach (string s in n.Inputs)
            {
                if (s.Length == 0) continue;
                if (_dynErrors.TryGetValue(s, out string? err)) { foreach (string o in n.Outputs) if (o.Length > 0) _dynErrors[o] = err; return; }
                if (_dyn.TryGetValue(s, out DynDim? dd)) { d = dd; src = s; break; }
            }
            if (d is null) return;
            string op = n.OpType;
            int inRank = V(_byName[src!]).Shape.Length;
            string? why = null;
            int outAxis = d.Axis;
            if (s_dynSameAxis.Contains(op)) { }
            else if (op is "Softmax" or "LogSoftmax")
            {
                long a = n.IntAttr("axis", _m.Opset >= 13 ? -1 : 1);
                int ax = (int)(a < 0 ? a + inRank : a);
                bool ok = _m.Opset >= 13 ? ax != d.Axis : d.Axis < ax;
                if (!ok) why = $"{op} '{n.Name}' normalizes along the run-time sized axis";
            }
            else if (s_dynBroadcast.Contains(op))
            {
                int outRank = n.Inputs.Where(s => s.Length > 0).Max(s => V(_byName[s]).Shape.Length);
                outAxis = d.Axis + outRank - inRank;
                foreach (string s in n.Inputs)
                {
                    if (s.Length == 0 || s == src) continue;
                    if (_dyn.TryGetValue(s, out DynDim? other) && ReferenceEquals(other.Slice, d.Slice) && other.Loop == d.Loop) continue;
                    int[] sh = V(_byName[s]).Shape;
                    int ai = outAxis - (outRank - sh.Length);
                    if (ai >= 0 && sh[ai] != 1) { why = $"{op} '{n.Name}' combines the run-time sized axis with a full operand"; break; }
                }
            }
            else why = $"{op} '{n.Name}' reads a tensor whose extent is decided at run time";
            foreach (string o in n.Outputs)
            {
                if (o.Length == 0) continue;
                if (why is not null) _dynErrors[o] = why;
                else _dyn[o] = new DynDim
                {
                    Axis = outAxis, Slice = d.Slice, SliceAxis = d.SliceAxis, SliceEntry = d.SliceEntry, Loop = d.Loop,
                    Bound = d.Bound, ProxyStart = d.ProxyStart, ProxyStep = d.ProxyStep,
                };
            }
        }

        /// <summary>A Shape / Size of a run-time sized value pins its extent to the compiled one (checked after the loop).</summary>
        private void PinDynShape(string input)
        {
            if (_dynErrors.ContainsKey(input))
                throw new NotSupportedException($"The shape of '{input}' is decided at run time and cannot be read.");
            if (!_dyn.TryGetValue(input, out DynDim? d)) return;
            if (d.Slice is null)
                throw new NotSupportedException($"The shape of '{input}' depends on a loop's trip count and cannot be read.");
            HostProg.Checks.Add(new HostCheck
            {
                SliceShape = true, Node = d.Slice.Node, InShape = d.Slice.InShape, OutShape = d.Slice.OutShape,
                Consts = d.Slice.Consts, Hosts = d.Slice.Hosts, Proxies = d.Slice.Proxies,
            });
        }

        /// <summary>Values the given outputs depend on (through node inputs, params and views).</summary>
        private HashSet<int> LiveValues(IEnumerable<int> roots)
        {
            var live = new HashSet<int>();
            void Mark(int v) { while (v >= 0 && live.Add(v)) v = _values[v].AliasOf; }
            foreach (int r in roots) Mark(r);
            for (int i = _nodes.Count - 1; i >= 0; i--)
            {
                ExecNode nd = _nodes[i];
                bool on = false;
                foreach (int o in nd.Out) if (live.Contains(o)) { on = true; break; }
                if (!on) continue;
                foreach (int v in nd.In) Mark(v);
                foreach (int v in nd.ParamRefs()) Mark(v);
            }
            return live;
        }

        /// <summary>Turns the recorded compile-time uses of host values into run-time checks once the outputs are known.</summary>
        private void FinishHost(int[] outputValues)
        {
            if (_paramUses.Count == 0 && _dynErrors.Count == 0) return;
            HashSet<int> live = LiveValues(outputValues);
            bool Live(string name) => name.Length > 0 && _byName.TryGetValue(name, out int id) && live.Contains(id);
            foreach (var (n, chk) in _paramUses)
            {
                bool isLive = n.Outputs.Any(Live);
                if (chk.SliceShape && (_isBody ? !isLive : true))
                {
                    // a body slice nobody reads (paddle2onnx takes its Shape for a set_value): its shape must hold;
                    // after a loop a read slice is a run-time extent (DynDim), an unread one needs nothing
                    if (_isBody) HostProg.Checks.Add(chk);
                    continue;
                }
                HostProg.Checks.Add(new HostCheck { Node = chk.Node, Consts = chk.Consts, Hosts = chk.Hosts, Proxies = chk.Proxies });
            }
            foreach (KeyValuePair<string, string> e in _dynErrors)
                if (Live(e.Key) && !_dyn.ContainsKey(e.Key))
                    throw new NotSupportedException(e.Value);
        }

        private HashSet<string> ComputeOuterReads()
        {
            OnnxGraphData g = _m.Graph;
            var r = new HashSet<string>(StringComparer.Ordinal);
            foreach (OnnxNodeData n in g.Nodes) foreach (string s in n.Inputs) if (s.Length > 0) r.Add(s);
            r.UnionWith(OnnxControlFlow.OuterReads(g));
            foreach (OnnxValueInfoData o in g.Outputs) r.Add(o.Name);
            return r;
        }

        // ---------- Loop ----------

        private sealed class BodySpec
        {
            public required (string Name, CValue Init, bool Host)[] Carried;
            public required string[] CarriedOut;
            public required (string Name, CValue Value)[] OuterRefs;
            public required string IterName, CondInName, CondOut;
            public required int[] IterShape;
            public required string[] ScanOut;
        }

        private sealed class BodyResult
        {
            public ExecPlan? Plan;
            public required HostProgram Host;
            public string[] HostInputs = [];
            public bool[] OutIsHost = [];
            public int CondOutput = -1;
            public string? HostCond, HostBound;
            public int DeviceCarried;
            public int[][] ScanShapes = [];
            public int[][] CarriedOutShapes = [];
        }

        private static readonly ConditionalWeakTable<OnnxNodeData, OnnxModel> s_bodyModels = new();

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitLoop(OnnxNodeData n)
        {
            CompileOptions opt = _loopOpt;
            if (_isBody) throw new NotSupportedException($"Loop '{n.Name}': nested loops are not supported.");
            OnnxGraphData body = n.Attr("body")?.Graph ?? throw new InvalidDataException($"Loop '{n.Name}' has no body.");
            int nc = n.Inputs.Count - 2;
            if (nc < 0 || body.Inputs.Count != nc + 2 || body.Outputs.Count < nc + 1)
                throw new InvalidDataException($"Loop '{n.Name}': body signature does not match the node.");
            int ns = body.Outputs.Count - 1 - nc;
            string tag = $"loop{_loopCount++}";

            long tripCount = -1;
            if (n.Inputs[0].Length > 0)
            {
                CValue mv = V(Input(0, n));
                if (mv.Host || mv.Ints is not [var m]) throw new NotSupportedException($"Loop '{n.Name}': the trip count must be a constant.");
                tripCount = Math.Max(0, m);
            }
            bool condInit = true;
            if (n.Inputs[1].Length > 0)
            {
                CValue cv = V(Input(1, n));
                if (cv.Host || !cv.IsConst) throw new NotSupportedException($"Loop '{n.Name}': the initial condition must be a constant.");
                condInit = (cv.Ints is { } ci ? ci[0] : cv.Floats![0]) != 0;
            }
            _outerReads ??= ComputeOuterReads();

            // ---- loop-invariant nodes move out of the body (computed once before the loop) ----
            var bodyDefined = new HashSet<string>(StringComparer.Ordinal);
            foreach (OnnxValueInfoData i in body.Inputs) bodyDefined.Add(i.Name);
            var bodyInits = new Dictionary<string, OnnxTensorData>(StringComparer.Ordinal);
            foreach (OnnxTensorData t in body.Initializers) { bodyDefined.Add(t.Name); bodyInits[t.Name] = t; }
            foreach (OnnxNodeData m in body.Nodes) foreach (string o in m.Outputs) if (o.Length > 0) bodyDefined.Add(o);
            var invariant = new HashSet<string>(StringComparer.Ordinal);
            var hoist = new List<OnnxNodeData>();
            var rest = new List<OnnxNodeData>();
            foreach (OnnxNodeData m in body.Nodes)
            {
                bool sub = m.Attributes.Any(a => a.Graph is not null || a.Graphs.Count > 0);
                bool inv = !sub && !m.OpType.StartsWith("Random", StringComparison.Ordinal)
                    && m.Inputs.All(s => s.Length == 0 || !bodyDefined.Contains(s) || bodyInits.ContainsKey(s) || invariant.Contains(s));
                if (inv) { hoist.Add(m); foreach (string o in m.Outputs) if (o.Length > 0) invariant.Add(o); }
                else rest.Add(m);
            }
            var ren = new Dictionary<string, string>(StringComparer.Ordinal);
            string Ren(string s) => s.Length > 0 && ren.TryGetValue(s, out string? r) ? r : s;
            foreach (OnnxNodeData m in hoist)
            {
                foreach (string s in m.Inputs)
                    if (s.Length > 0 && bodyInits.TryGetValue(s, out OnnxTensorData? t) && !ren.ContainsKey(s))
                    {
                        string nn = $"{tag}/{s}";
                        ren[s] = nn;
                        int[] dims = t.DimsArray();
                        AddValue(ConstFold.IsFloatType(t.DataType)
                            ? new CValue { Name = nn, Shape = dims, DType = 1, Floats = t.AsFloats() }
                            : new CValue { Name = nn, Shape = dims, DType = t.DataType, Ints = t.AsInt64s() });
                    }
                foreach (string o in m.Outputs)
                    if (o.Length > 0 && _byName.ContainsKey(o)) ren[o] = $"{tag}/{o}";
            }
            foreach (OnnxNodeData m in hoist)
            {
                var c = new OnnxNodeData { OpType = m.OpType, Name = $"{tag}/{m.Name}", Domain = m.Domain };
                c.Inputs.AddRange(m.Inputs.Select(Ren));
                c.Outputs.AddRange(m.Outputs.Select(Ren));
                c.Attributes.AddRange(m.Attributes);
                EmitNode(c);
            }

            // ---- the body graph that stays (renamed references to hoisted values) ----
            var bg = new OnnxGraphData();
            foreach (OnnxNodeData m in rest)
            {
                var c = new OnnxNodeData { OpType = m.OpType, Name = m.Name, Domain = m.Domain };
                c.Inputs.AddRange(m.Inputs.Select(Ren));
                c.Outputs.AddRange(m.Outputs);
                c.Attributes.AddRange(m.Attributes);
                bg.Nodes.Add(c);
            }
            bg.Initializers.AddRange(body.Initializers);
            bg.Inputs.AddRange(body.Inputs);
            foreach (OnnxValueInfoData o in body.Outputs)
                bg.Outputs.Add(new OnnxValueInfoData { Name = Ren(o.Name), ElementType = o.ElementType, Shape = o.Shape });
            // free names: loop-invariant outer values (activations: body inputs; constants: body initializers)
            var outerRefs = new List<(string Name, int Id)>();
            var outerConsts = new List<CValue>();
            foreach (string f in OnnxControlFlow.FreeNames(bg))
            {
                if (!_byName.TryGetValue(f, out int id))
                    throw new InvalidDataException($"Loop '{n.Name}': body reads '{f}', which is not defined.");
                CValue v = V(id);
                if (v.Host) throw new NotSupportedException($"Loop '{n.Name}': body reads '{f}', a counter of another loop.");
                if (v.IsConst)
                {
                    var t = new OnnxTensorData { Name = f, DataType = v.Floats is not null ? OnnxTensorData.TypeFloat : (v.DType == 0 ? OnnxTensorData.TypeInt64 : v.DType) };
                    t.Dims.AddRange(v.Shape.Select(d => (long)d));
                    if (v.Floats is { } fl) t.SetFloats(fl); else t.Int64Data.AddRange(v.Ints!);
                    bg.Initializers.Add(t);
                    outerConsts.Add(v);
                }
                else outerRefs.Add((f, id));
            }
            OnnxModel bodyModel;
            if (outerConsts.Count == 0 && s_bodyModels.TryGetValue(n, out OnnxModel? cached)) bodyModel = cached;
            else
            {
                bodyModel = OnnxModel.FromGraph(_m.Opset, bg);
                if (outerConsts.Count == 0) { s_bodyModels.Remove(n); s_bodyModels.Add(n, bodyModel); }
            }

            // ---- carried values: dropped when nothing reads them, host-side when the body computes them from the iteration ----
            var bodyReads = new HashSet<string>(rest.SelectMany(m => m.Inputs), StringComparer.Ordinal);
            bodyReads.UnionWith(OnnxControlFlow.OuterReads(bg));
            bodyReads.UnionWith(bg.Outputs.Select(o => o.Name));
            var kept = new List<int>();
            for (int j = 0; j < nc; j++)
            {
                bool readInBody = bodyReads.Contains(body.Inputs[2 + j].Name);
                bool readOutside = j < n.Outputs.Count && n.Outputs[j].Length > 0 && _outerReads.Contains(n.Outputs[j]);
                if (readInBody || readOutside) kept.Add(j);
            }
            CValue[] init = kept.Select(j =>
            {
                if (n.Inputs[2 + j].Length == 0) throw new InvalidDataException($"Loop '{n.Name}': carried value {j} has no initial value.");
                return V(Input(2 + j, n));
            }).ToArray();
            for (int k = 0; k < init.Length; k++)
                if (init[k].Host) throw new NotSupportedException($"Loop '{n.Name}': a carried value starts at another loop's counter.");
            var hostCand = new HashSet<int>(Enumerable.Range(0, kept.Count).Where(k => init[k].IsConst));
            int[] iterShape = body.Inputs[0].Shape is { } ish && ish.All(d => d >= 0) ? ish : [];
            BodyResult br;
            BodySpec spec;
            var bodyOpt = opt with { PhysicalIo = false, OutputName = null, InputShapes = null, LogicalOutput = false, ReleaseInputs = false };
            while (true)
            {
                spec = new BodySpec
                {
                    Carried = kept.Select((j, k) => (body.Inputs[2 + j].Name, init[k], hostCand.Contains(k))).ToArray(),
                    CarriedOut = kept.Select(j => bg.Outputs[1 + j].Name).ToArray(),
                    OuterRefs = outerRefs.Select(o => (o.Name, V(o.Id))).ToArray(),
                    IterName = body.Inputs[0].Name, CondInName = body.Inputs[1].Name, CondOut = bg.Outputs[0].Name,
                    IterShape = iterShape,
                    ScanOut = Enumerable.Range(0, ns).Select(k => bg.Outputs[1 + nc + k].Name).ToArray(),
                };
                br = new Compiler(bodyModel).RunBody(spec, bodyOpt);
                var bad = hostCand.Where(k => !br.OutIsHost[k]).ToList();
                if (bad.Count == 0) break;
                hostCand.ExceptWith(bad);
            }

            var p = new LoopP
            {
                Body = br.Plan, Host = br.Host, IterName = spec.IterName, CondInName = spec.CondInName, IterShape = iterShape,
                HostCarried = Enumerable.Range(0, kept.Count).Where(hostCand.Contains)
                    .Select(k => (spec.Carried[k].Name, spec.CarriedOut[k], ToConst(init[k]))).ToArray(),
                DeviceCarried = br.DeviceCarried, OuterRefs = outerRefs.Count, HostInputs = br.HostInputs,
                CondOutput = br.CondOutput, HostCond = br.HostCond, HostBound = br.HostBound, Scans = ns,
                TripCount = tripCount, TripsKey = tag + "#trips",
                Batch = int.TryParse(Env.Flag("LOOP_BATCH"), out int lb) && lb > 0 ? lb : 16,
            };
            foreach (var (hin, hout, hinit) in p.HostCarried)
                if (br.Host.Proxies.TryGetValue(hout, out ConstTensor? po) && po.Count != hinit.Count)
                    throw new NotSupportedException($"Loop '{n.Name}': carried '{hin}' changes shape across iterations.");

            // ---- trip bound: the host simulates its side of the condition (counters) ----
            // The simulation also gives the post-loop proxies of host carried values. It runs at most Cap trips: a
            // large M (torch exports while loops with M = INT64_MAX) bounds the loop without being simulated.
            ConstTensor[] hostFinal = p.InitialCarried();
            long maxTrips = tripCount;
            if (!condInit) maxTrips = 0;
            else if (p.HostCond is not null || p.HostBound is not null || p.HostCarried.Length > 0)
            {
                const long Cap = LoopP.MaxScheduledTrips;
                long cap = tripCount >= 0 ? Math.Min(tripCount, Cap) : Cap, t = 0;
                bool ended = false;
                while (t < cap)
                {
                    var env = p.IterationEnv(t, hostFinal);
                    hostFinal = p.Next(env);
                    t++;
                    if (!p.HostContinues(env)) { ended = true; break; }
                }
                maxTrips = ended ? t : tripCount;   // tripCount: M, or -1 when absent (unbounded)
            }
            p.MaxTrips = maxTrips;

            // ---- the loop node ----
            var ins = new List<int>();
            for (int k = 0; k < kept.Count; k++)
                if (!hostCand.Contains(k)) ins.Add(FloatOperand(Input(2 + kept[k], n)));
            foreach (var (_, id) in outerRefs) ins.Add(id);
            var node = new ExecNode { Op = ExecOp.Loop, In = ins.ToArray(), Out = [], P = p, SrcNode = _curNi, Name = n.Name };
            var outs = new List<int>();
            var louts = new List<LoopOut>();
            int dev = 0, hostIdx = 0;
            for (int k = 0; k < kept.Count; k++)
            {
                int j = kept[k];
                bool isHost = hostCand.Contains(k);
                int myIdx = isHost ? hostIdx++ : dev++;
                string on = j < n.Outputs.Count ? n.Outputs[j] : "";
                if (on.Length == 0 || !_outerReads.Contains(on)) continue;
                CValue iv = init[k];
                int elems = Math.Max(1, (int)iv.ElementCount);
                if (isHost)
                {
                    CValue hv = HostValue(on, hostFinal[myIdx], node);
                    hv.Buf = NewBuf(elems);
                    outs.Add(AddValue(hv));
                    louts.Add(new LoopOut(LoopOutKind.HostCarried, myIdx, on));
                }
                else
                {
                    outs.Add(AddValue(new CValue { Name = on, Shape = iv.Shape, DType = iv.DType == 0 ? 1 : iv.DType, Buf = NewBuf(elems) }));
                    louts.Add(new LoopOut(LoopOutKind.DeviceCarried, myIdx, on));
                }
            }
            for (int k = 0; k < ns; k++)
            {
                string on = nc + k < n.Outputs.Count ? n.Outputs[nc + k] : "";
                if (on.Length == 0 || !_outerReads.Contains(on)) continue;
                if (maxTrips < 0) throw new NotSupportedException($"Loop '{n.Name}': scan outputs need a bounded trip count.");
                long rowElems = br.ScanShapes[k].Aggregate(1L, (a, b) => a * b);
                if (maxTrips > int.MaxValue || maxTrips * rowElems > int.MaxValue)
                    throw new NotSupportedException(
                        $"Loop '{n.Name}': scan output '{on}' needs {maxTrips} rows; the trip bound is too large to preallocate.");
                int[] shape = [(int)maxTrips, .. br.ScanShapes[k]];
                int elems = Math.Max(1, shape.Aggregate(1, (a, b) => a * b));
                outs.Add(AddValue(new CValue { Name = on, Shape = shape, DType = 1, Buf = NewBuf(elems) }));
                louts.Add(new LoopOut(LoopOutKind.Scan, k, on));
                _dyn[on] = new DynDim { Axis = 0, Loop = p, Bound = (int)maxTrips };
            }
            node.Out = outs.ToArray();
            p.Outs = louts.ToArray();
            _nodes.Add(node);
            _hostProg ??= new HostProgram { Opset = _m.Opset };
        }

        /// <summary>Compiles a loop body (this compiler's model) for the outer shapes in <paramref name="s"/>.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private BodyResult RunBody(BodySpec s, CompileOptions opt)
        {
            _isBody = true;
            _loopOpt = opt;
            _hostProg = new HostProgram { Opset = _m.Opset };
            OnnxGraphData g = _m.Graph;
            foreach (OnnxTensorData t in g.Initializers)
            {
                int[] dims = t.DimsArray();
                if (ConstFold.IsFloatType(t.DataType))
                    AddValue(new CValue { Name = t.Name, Shape = dims, DType = 1, Floats = t.AsFloats() });
                else
                    AddValue(new CValue { Name = t.Name, Shape = dims, DType = t.DataType, Ints = t.AsInt64s() });
            }
            var iter = new ConstTensor(s.IterShape, new double[Math.Max(1, s.IterShape.Aggregate(1, (a, b) => a * b))], OnnxTensorData.TypeInt64);
            AddValue(HostValue(s.IterName, iter, null));
            _hostProg.Proxies[s.IterName] = iter;
            var cond = new ConstTensor([], [1], OnnxTensorData.TypeBool);
            AddValue(HostValue(s.CondInName, cond, null));
            _hostProg.Proxies[s.CondInName] = cond;
            int dev = 0;
            foreach (var (name, init, host) in s.Carried)
            {
                if (host)
                {
                    ConstTensor c = ToConst(init);
                    AddValue(HostValue(name, c, null));
                    _hostProg.Proxies[name] = c;
                    continue;
                }
                int elems = Math.Max(1, (int)init.ElementCount);
                _inputValues.Add(AddValue(new CValue { Name = name, Shape = init.Shape, DType = init.DType == 0 ? 1 : init.DType, Buf = NewBuf(elems) }));
                dev++;
            }
            foreach (var (name, v) in s.OuterRefs)
            {
                int elems = Math.Max(1, (int)v.ElementCount);
                _inputValues.Add(AddValue(new CValue { Name = name, Shape = v.Shape, DType = v.DType == 0 ? 1 : v.DType, Buf = NewBuf(elems) }));
            }
            for (int ni = 0; ni < g.Nodes.Count; ni++)
            {
                _curNi = ni;
                EmitNode(g.Nodes[ni]);
            }

            var r = new BodyResult { Host = _hostProg, DeviceCarried = dev };
            var outs = new List<int>();
            int Out(string name) => _byName.TryGetValue(name, out int id) ? id
                : throw new InvalidDataException($"Loop body output '{name}' is not produced.");
            int c0 = Out(s.CondOut);
            if (V(c0).Host) r.HostCond = s.CondOut;
            else
            {
                r.CondOutput = 0;
                outs.Add(c0);
                // cond = And(host bound, device part): the host knows when the bound ends the loop
                OnnxNodeData? and = g.Nodes.LastOrDefault(m => m.OpType == "And" && m.Outputs.Contains(s.CondOut));
                if (and is not null)
                    foreach (string i in and.Inputs)
                        if (i.Length > 0 && V(Out(i)).Host) { r.HostBound = i; break; }
            }
            r.OutIsHost = new bool[s.Carried.Length];
            var carriedShapes = new List<int[]>();
            for (int k = 0; k < s.Carried.Length; k++)
            {
                int id = Out(s.CarriedOut[k]);
                r.OutIsHost[k] = V(id).Host;
                if (s.Carried[k].Host) continue;
                int[] want = s.Carried[k].Init.Shape;
                if (!V(id).Shape.AsSpan().SequenceEqual(want))
                {
                    // the same elements under other size-1 dims ([] -> [1]: paddle2onnx's scalar flags): a view
                    if (V(id).ElementCount != s.Carried[k].Init.ElementCount)
                        throw new NotSupportedException(
                            $"Loop: carried '{s.Carried[k].Name}' changes shape ([{string.Join(',', want)}] -> [{string.Join(',', V(id).Shape)}]).");
                    if (!V(id).Host) id = ViewAs(id, want, s.CarriedOut[k] + "@carried");
                }
                outs.Add(V(id).Host ? HostFeed(id) : id);
            }
            if (s.Carried.Where((c, k) => c.Host && !r.OutIsHost[k]).Any()) return r;   // the caller retries
            r.ScanShapes = new int[s.ScanOut.Length][];
            for (int k = 0; k < s.ScanOut.Length; k++)
            {
                int id = Out(s.ScanOut[k]);
                r.ScanShapes[k] = V(id).Shape;
                outs.Add(V(id).Host ? HostFeed(id) : id);
            }
            FinishHost(outs.ToArray());
            r.HostInputs = _hostInputNames.ToArray();
            if (outs.Count == 0) return r;
            if (_inputValues.Count == 0)
                _inputValues.Add(AddValue(new CValue { Name = "__loop_unused", Shape = [1], DType = 1, Buf = NewBuf(1) }));
            _inputValue = _inputValues[0];
            int[] outputValues = new int[outs.Count];
            for (int k = 0; k < outs.Count; k++)
                outputValues[k] = MaterializeOutput(outs[k], $"__body_out{k}", outputValues.AsSpan(0, k));
            r.Plan = FuseAndPlan(_m, _nodes, _values, _bufSize, [.. _inputValues], outputValues, opt);
            return r;
        }
    }
}
