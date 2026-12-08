using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

/// <summary>
/// One node of a <see cref="HostProgram"/>: an ONNX node evaluated on the host (<see cref="ConstFold.Eval"/>) over
/// constants (<see cref="Consts"/>) and host values (<see cref="Hosts"/>, by name).
/// </summary>
internal sealed class HostStep
{
    public required OnnxNodeData Node;
    /// <summary>Per input: the constant operand, or null when the input is a host value (or absent).</summary>
    public required ConstTensor?[] Consts;
    /// <summary>Per input: the host value's name, or null.</summary>
    public required string?[] Hosts;
}

/// <summary>
/// Scalar side computations of a loop that only depend on the iteration (counters, positions, the trip bound):
/// the compiler folds them over stand-in values ("proxies") to get static shapes, and the host re-evaluates them
/// with the real values per iteration (loop bodies) or after the loop (values derived from its outputs).
/// Every host value must keep its proxy's shape; shape checks (<see cref="HostCheck"/>) guard the rest.
/// </summary>
internal sealed class HostProgram
{
    public readonly List<HostStep> Steps = [];
    /// <summary>Proxy (compile-time stand-in) of every host value, by name.</summary>
    public readonly Dictionary<string, ConstTensor> Proxies = new(StringComparer.Ordinal);
    public readonly List<HostCheck> Checks = [];
    public int Opset;

    /// <summary>Evaluates every step whose host inputs are in <paramref name="env"/> (in program order), then the
    /// checks whose values are known.</summary>
    public void Run(Dictionary<string, ConstTensor> env)
    {
        foreach (HostStep s in Steps)
        {
            var ins = new ConstTensor?[s.Consts.Length];
            bool ready = true;
            for (int i = 0; i < ins.Length; i++)
            {
                if (s.Hosts[i] is { } h)
                {
                    if (!env.TryGetValue(h, out ConstTensor? t)) { ready = false; break; }
                    ins[i] = t;
                }
                else ins[i] = s.Consts[i];
            }
            if (!ready) continue;
            ConstTensor[] outs = ConstFold.Eval(s.Node, ins, Opset);
            for (int k = 0; k < outs.Length && k < s.Node.Outputs.Count; k++)
            {
                string name = s.Node.Outputs[k];
                if (name.Length == 0) continue;
                if (Proxies.TryGetValue(name, out ConstTensor? px) && !px.Shape.AsSpan().SequenceEqual(outs[k].Shape))
                    throw new NotSupportedException(
                        $"Loop: '{name}' changes shape at run time ([{string.Join(',', px.Shape)}] at compile time, " +
                        $"[{string.Join(',', outs[k].Shape)}] now); the engine needs iteration-invariant shapes.");
                env[name] = outs[k];
            }
        }
        foreach (HostCheck c in Checks) c.Verify(env);
    }
}

/// <summary>A compile-time assumption about host values that the host verifies at run time.</summary>
internal sealed class HostCheck
{
    /// <summary>True: the node is a Slice whose output shape must stay the compiled one; false: every host
    /// operand must keep its proxy value (it was baked into the plan).</summary>
    public bool SliceShape;
    public string Node = "";
    public int[] InShape = [];
    public int[] OutShape = [];
    /// <summary>Slice operands 1..4 (starts, ends, axes, steps) or the node's operands: constant or host name.</summary>
    public ConstTensor?[] Consts = [];
    public string?[] Hosts = [];
    public ConstTensor?[] Proxies = [];

    internal long[]? Arg(int i, Dictionary<string, ConstTensor> env) =>
        i < Hosts.Length && Hosts[i] is { } h ? env[h].Longs : i < Consts.Length ? Consts[i]?.Longs : null;

    internal bool Ready(Dictionary<string, ConstTensor> env)
    {
        foreach (string? h in Hosts) if (h is not null && !env.ContainsKey(h)) return false;
        return true;
    }

    public void Verify(Dictionary<string, ConstTensor> env)
    {
        if (!Ready(env)) return;
        if (SliceShape)
        {
            int[] shape = SliceOut(env, out _, out _);
            if (!shape.AsSpan().SequenceEqual(OutShape))
                throw new NotSupportedException(
                    $"Loop: Slice '{Node}' changes shape at run time ([{string.Join(',', OutShape)}] at compile time, " +
                    $"[{string.Join(',', shape)}] now).");
            return;
        }
        for (int i = 0; i < Hosts.Length; i++)
        {
            if (Hosts[i] is not { } h) continue;
            ConstTensor a = env[h], p = Proxies[i]!;
            if (!a.Shape.AsSpan().SequenceEqual(p.Shape) || !a.Data.AsSpan().SequenceEqual(p.Data))
                throw new NotSupportedException(
                    $"Loop: '{Node}' was compiled for a constant '{h}' that changes at run time " +
                    "(the engine bakes this operand into the plan).");
        }
    }

    /// <summary>The slice's output shape for the real operand values (+ the resolved starts / steps per axis).</summary>
    internal int[] SliceOut(Dictionary<string, ConstTensor> env, out int[] starts, out int[] steps)
    {
        long[] st = Arg(0, env)!, en = Arg(1, env)!;
        long[] ax = Arg(2, env) ?? Enumerable.Range(0, st.Length).Select(i => (long)i).ToArray();
        long[] sp = Arg(3, env) ?? st.Select(_ => 1L).ToArray();
        GraphCompiler.SliceRange(InShape, st, en, ax, sp, out int[] shape, out starts, out _, out steps);
        return shape;
    }
}

/// <summary>An output dim whose extent is decided at run time; the plan computes the compile-time upper bound
/// and the output is that buffer's prefix.</summary>
internal sealed class DynDim
{
    /// <summary>Logical axis of the output.</summary>
    public int Axis;
    /// <summary>The bounding slice (host operands), or null for a scan output (its extent is the trip count).</summary>
    public HostCheck? Slice;
    /// <summary>Slice axis that carries the extent (logical, in the slice's input), and its entry in the slice's
    /// starts / ends lists.</summary>
    public int SliceAxis, SliceEntry;
    /// <summary>Scan output: the loop whose trip count it is.</summary>
    public LoopP? Loop;
    /// <summary>The extent the plan was compiled for (upper bound).</summary>
    public int Bound;

    /// <summary>The run's extent (&lt;= <see cref="Bound"/>).</summary>
    public int Extent(Dictionary<string, ConstTensor> env)
    {
        int e;
        if (Loop is { } lp)
            e = env.TryGetValue(lp.TripsKey, out ConstTensor? t) ? (int)t.Data[0] : Bound;
        else
        {
            if (!Slice!.Ready(env)) return Bound;
            int[] shape = Slice.SliceOut(env, out int[] st, out int[] sp);
            e = shape[SliceAxis];
            for (int d = 0; d < shape.Length; d++)
                if (d != SliceAxis && shape[d] != Slice.OutShape[d])
                    throw new NotSupportedException($"Slice '{Slice.Node}': dim {d} differs from the compiled one at run time.");
            if (e > 0 && (sp[SliceEntry] != ProxyStep || st[SliceEntry] != ProxyStart))
                throw new NotSupportedException($"Slice '{Slice.Node}': run-time start / step differ from the compiled ones.");
        }
        if (e > Bound)
            throw new NotSupportedException($"A run-time extent ({e}) exceeds the compiled bound ({Bound}).");
        return e;
    }

    /// <summary>Start / step the bounding slice was compiled with along <see cref="SliceAxis"/>.</summary>
    public int ProxyStart, ProxyStep = 1;
}

/// <summary>
/// Params of <see cref="ExecOp.Loop"/>. The body is a plan of its own whose inputs are, in order: the device
/// loop-carried values, the loop-invariant outer values it reads, then the host inputs (host values the body reads
/// as data, written per iteration). Its outputs are: the condition (when computed on the device), the device
/// carried values (same order as the inputs) and the scan outputs. Carried values the body computes from the
/// iteration alone (counters) live on the host (<see cref="HostCarried"/>).
/// </summary>
internal sealed class LoopP
{
    /// <summary>Body plan (null when the body has no device work).</summary>
    public ExecPlan? Body;
    public required HostProgram Host;
    public string IterName = "", CondInName = "";
    public int[] IterShape = [];
    /// <summary>Host carried values: body input name, body output name, initial value, and the outer output name
    /// ("" when unused).</summary>
    public (string In, string Out, ConstTensor Init)[] HostCarried = [];
    /// <summary>Device carried count (body inputs 0..DeviceCarried-1).</summary>
    public int DeviceCarried;
    /// <summary>Loop-invariant outer values the body reads (body inputs after the carried ones; ExecNode.In after the
    /// carried inits).</summary>
    public int OuterRefs;
    /// <summary>Host values the body reads as data, by body input index (after carried + outer refs).</summary>
    public string[] HostInputs = [];
    /// <summary>Body output index of the condition, or -1 when it is a host value (<see cref="HostCond"/>) or
    /// absent (loop on the trip count only).</summary>
    public int CondOutput = -1;
    public string? HostCond;
    /// <summary>A host factor of a device condition (cond = And(bound, ...)): the loop surely ends when it is false.</summary>
    public string? HostBound;
    /// <summary>Scan output count (body outputs after the carried ones).</summary>
    public int Scans;
    /// <summary>Trip count input (M), -1 when absent.</summary>
    public long TripCount = -1;
    /// <summary>Upper bound of the trip count (M, or simulated over the host condition / bound); -1 unbounded.</summary>
    public long MaxTrips = -1;
    /// <summary>Per ExecNode.Out: what the executor writes there.</summary>
    public LoopOut[] Outs = [];
    /// <summary>Unique key of this loop's trip count in a run's host environment.</summary>
    public string TripsKey = "";
    /// <summary>Iterations a GPU records per submit (one condition readback per batch).</summary>
    public int Batch = 16;

    /// <summary>The host environment of iteration <paramref name="trip"/> (counters at <paramref name="carried"/>).</summary>
    public Dictionary<string, ConstTensor> IterationEnv(long trip, ConstTensor[] carried)
    {
        var env = new Dictionary<string, ConstTensor>(StringComparer.Ordinal);
        if (IterName.Length > 0)
            env[IterName] = new ConstTensor(IterShape, [trip], OnnxTensorData.TypeInt64);
        if (CondInName.Length > 0)
            env[CondInName] = new ConstTensor([], [1], OnnxTensorData.TypeBool);
        for (int j = 0; j < HostCarried.Length; j++) env[HostCarried[j].In] = carried[j];
        Host.Run(env);
        return env;
    }

    /// <summary>The host side of one trip as the CPU executor needs it: the host inputs (in <see cref="HostInputs"/>
    /// order), whether the host lets the loop go on, and the host carried values after the trip.</summary>
    internal sealed class HostTrip(ConstTensor[] inputs, bool continues, ConstTensor[] next)
    {
        public readonly ConstTensor[] Inputs = inputs;
        public readonly bool Continues = continues;
        public readonly ConstTensor[] Next = next;
    }

    /// <summary>Trips whose host side is kept (<see cref="Trip"/>); later trips are evaluated every time.</summary>
    internal const int CachedTrips = 4096;
    private HostTrip?[] _trips = [];
    private readonly object _tripLock = new();

    /// <summary>
    /// The host side of trip <paramref name="trip"/> (<paramref name="carried"/>: the host carried values after the
    /// trips before it). The host program reads only constants, the trip index and the host carried values, which
    /// start from constants: every run sees the same values per trip, so each trip is evaluated once per plan
    /// (the PP-Structure table decoder spent ~75 µs per trip in the host program) and its checks verified then.
    /// </summary>
    public HostTrip Trip(long trip, ConstTensor[] carried)
    {
        HostTrip?[] cache = Volatile.Read(ref _trips);
        if (trip < cache.Length && Volatile.Read(ref cache[trip]) is { } hit) return hit;
        Dictionary<string, ConstTensor> env = IterationEnv(trip, carried);
        var ins = new ConstTensor[HostInputs.Length];
        for (int k = 0; k < ins.Length; k++) ins[k] = env[HostInputs[k]];
        var r = new HostTrip(ins, HostContinues(env), Next(env));
        if (trip < CachedTrips)
            lock (_tripLock)
            {
                cache = _trips;
                if (trip >= cache.Length)
                {
                    Array.Resize(ref cache, (int)Math.Min(CachedTrips, Math.Max(trip + 1, cache.Length * 2L)));
                    Volatile.Write(ref _trips, cache);
                }
                if (cache[trip] is null) Volatile.Write(ref cache[trip], r);
            }
        return r;
    }

    /// <summary>The host carried values after an iteration evaluated in <paramref name="env"/>.</summary>
    public ConstTensor[] Next(Dictionary<string, ConstTensor> env)
    {
        var r = new ConstTensor[HostCarried.Length];
        for (int j = 0; j < r.Length; j++)
        {
            // carried values keep their initial shape (the body may add or drop size-1 dims)
            ConstTensor t = env[HostCarried[j].Out], init = HostCarried[j].Init;
            r[j] = t.Shape.AsSpan().SequenceEqual(init.Shape) ? t : new ConstTensor(init.Shape, t.Data, t.DType);
        }
        return r;
    }

    /// <summary>False when the host knows the loop stops after the iteration evaluated in <paramref name="env"/>.</summary>
    public bool HostContinues(Dictionary<string, ConstTensor> env)
    {
        if (HostCond is { } c && env[c].Data[0] == 0) return false;
        if (HostBound is { } b && env[b].Data[0] == 0) return false;
        return true;
    }

    public ConstTensor[] InitialCarried() => HostCarried.Select(h => h.Init).ToArray();

    /// <summary>Elements of one trip's host inputs (<see cref="HostInputs"/> back to back).</summary>
    public int HostInputElems()
    {
        int n = 0;
        foreach (string h in HostInputs) n += checked((int)Host.Proxies[h].Count);
        return n;
    }

    /// <summary>
    /// The host side of every trip, for a GPU executor that writes it before the first submit: the host carried
    /// state after t iterations (<c>After[0]</c> = initial), each trip's flattened host inputs, each host input's
    /// element offset inside a trip, and the host trip bound (the trips before the host condition / bound ends the
    /// loop, at most <see cref="MaxTrips"/>).
    /// </summary>
    public LoopSchedule Schedule(string backend, string loopName)
    {
        if (MaxTrips < 0) throw new NotSupportedException($"{backend}: Loop '{loopName}' has an unbounded trip count.");
        if (MaxTrips > MaxScheduledTrips)
            throw new NotSupportedException(
                $"{backend}: Loop '{loopName}' may run {MaxTrips} times; a GPU loop needs a bound of at most {MaxScheduledTrips} trips.");
        int bound = (int)MaxTrips;
        var after = new List<ConstTensor[]>(Math.Min(bound, 1024) + 1) { InitialCarried() };
        var perTrip = new List<float[]>(Math.Min(bound, 1024));
        int perTripElems = HostInputElems();
        for (int t = 0; t < bound; t++)
        {
            Dictionary<string, ConstTensor> env = IterationEnv(t, after[t]);
            float[] row = new float[perTripElems];
            int o = 0;
            foreach (string h in HostInputs)
            {
                ConstTensor v = env[h];
                for (int i = 0; i < v.Data.Length; i++) row[o++] = (float)v.Data[i];
            }
            perTrip.Add(row);
            after.Add(Next(env));
            if (!HostContinues(env)) break;
        }
        var offsets = new int[HostInputs.Length];
        for (int k = 0, off = 0; k < HostInputs.Length; k++)
        {
            offsets[k] = off;
            off += (int)Host.Proxies[HostInputs[k]].Count;
        }
        return new LoopSchedule(after.ToArray(), perTrip.ToArray(), offsets, perTripElems, perTrip.Count);
    }

    /// <summary>Largest trip bound a GPU executor schedules up front (every trip's host inputs are staged).</summary>
    public const int MaxScheduledTrips = 1 << 20;
}

/// <summary>The host side of a loop's trips (see <see cref="LoopP.Schedule"/>).</summary>
internal sealed record LoopSchedule(ConstTensor[][] After, float[][] HostInPerTrip, int[] HostOffsets, int HostPerTrip, int Trips);

/// <summary>What an output of a <see cref="ExecOp.Loop"/> node holds.</summary>
internal readonly record struct LoopOut(LoopOutKind Kind, int Index, string Name);

internal enum LoopOutKind
{
    /// <summary>Final value of device carried value <c>Index</c>.</summary>
    DeviceCarried,
    /// <summary>Final value of host carried value <c>Index</c>.</summary>
    HostCarried,
    /// <summary>Scan output <c>Index</c> ([MaxTrips, ...], the first TripCount rows valid).</summary>
    Scan,
    /// <summary>A host value derived after the loop (<see cref="ExecPlan.PostHost"/>), named <c>Name</c>.</summary>
    PostFeed,
}

/// <summary>Host side of running a plan with loops: the run's host environment and the run-time output shapes.</summary>
internal sealed class LoopRunState
{
    public readonly Dictionary<string, ConstTensor> Env = new(StringComparer.Ordinal);

    /// <summary>Records a finished loop: its trip count and final host carried values, then evaluates whatever of
    /// the plan's post-loop host program they unlock.</summary>
    public void Finish(ExecPlan plan, ExecNode node, long trips, ConstTensor[] hostCarried)
    {
        var p = (LoopP)node.P!;
        Env[p.TripsKey] = new ConstTensor([], [trips], OnnxTensorData.TypeInt64);
        for (int k = 0; k < p.Outs.Length; k++)
            if (p.Outs[k].Kind == LoopOutKind.HostCarried)
                Env[p.Outs[k].Name] = hostCarried[p.Outs[k].Index];
        plan.PostHost?.Run(Env);
    }

    /// <summary>Values of the loop node's outputs that the host writes (host carried finals, post feeds), by output index.</summary>
    public IEnumerable<(int Out, float[] Data)> HostWrites(ExecNode node)
    {
        var p = (LoopP)node.P!;
        for (int k = 0; k < p.Outs.Length; k++)
        {
            LoopOut o = p.Outs[k];
            if (o.Kind is LoopOutKind.HostCarried or LoopOutKind.PostFeed)
                yield return (k, Env[o.Name].Data.Select(d => (float)d).ToArray());
        }
    }

    /// <summary>Run-time shape of graph output <paramref name="index"/> (the compiled shape when static).</summary>
    public int[] OutputShape(ExecPlan plan, int index)
    {
        int[] s = plan.Values[plan.Outputs[index]].Shape;
        if (plan.OutputDyn is not { } dyn || dyn[index] is not { } d) return s;
        int[] r = (int[])s.Clone();
        r[d.Axis] = d.Extent(Env);
        return r;
    }

    public void Clear() => Env.Clear();
}
