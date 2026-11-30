using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Backends.Metal;

/// <summary>
/// GPU counterpart of <see cref="InferenceSession"/>: one activation arena in
/// shared (CPU+GPU-visible) memory; Run() writes the input window straight
/// into the arena, records the graph's dispatches into one command buffer and
/// waits once — no staging copies (unified memory). Not thread-safe.
/// </summary>
internal sealed unsafe class MtlInferenceSession : IDisposable
{
    private readonly MtlDevice _dev;
    private readonly MtlGraphModel _graph;
    private readonly ExecPlan _plan;

    private readonly MtlBuffer? _ownArena; // shared-memory activation arena (when not pooled)
    private readonly MtlArena? _pool;      // grow-only arena shared with the consumer's other sessions
    private readonly ulong _arenaBytes;
    /// <summary>The activation arena (a pooled one is resolved per use: it may have been regrown).</summary>
    internal MtlBuffer Arena => _pool is null ? _ownArena! : _pool.Ensure(_arenaBytes);
    private readonly float[]? _ownIn, _ownOut;
    private float[] _inHost => _pool is null ? _ownIn! : _pool.HostIn(_inFloats);
    private float[] _outHost => _pool is null ? _ownOut! : _pool.HostOut(_outFloats);
    private readonly ulong _inOff, _outOff;
    private readonly int _inFloats, _outFloats;
    private readonly long[] _inSub;       // each input's element offset into the staged region
    private readonly long[] _outSub;      // each output's element offset into the output region
    internal int Es => _graph.Es;         // bytes per stored element (2 = fp16)
    internal MtlDevice Dev => _dev;
    internal ExecPlan ThePlan => _plan;
    internal MtlGraphModel Graph => _graph;
    private List<(int From, int To, MtlLoopExec? Loop)>? _segs;   // plans with loops: segments around the loops

    internal MtlInferenceSession(MtlDevice dev, ExecPlan plan, MtlGraphModel graph, MtlArena? pool = null)
    {
        _dev = dev;
        _plan = plan;
        _graph = graph;
        _graph.Acquire();

        _arenaBytes = graph.ArenaBytes + 64;
        _pool = pool;
        if (pool is null)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            _ownArena = dev.NewBuffer((nuint)_arenaBytes);
            if (EngineProfile.Enabled) EngineProfile.AddOp("MtlNewArena", System.Diagnostics.Stopwatch.GetTimestamp() - t0);
        }
        // every graph input is staged as one region (inputs are planned back to back)
        (long inFirst, long inCount, _inSub) = plan.InputRegion();
        _inFloats = checked((int)inCount);
        // every graph output is read back as one region (several outputs are planned back to back)
        (long outFirst, long outCount, _outSub) = plan.OutputRegion();
        _outFloats = checked((int)outCount);
        _inOff = (ulong)inFirst * (ulong)Es;
        _outOff = (ulong)outFirst * (ulong)Es;
        if (pool is null)
        {
            _ownIn = new float[_inFloats];
            _ownOut = new float[_outFloats];
        }
        if (plan.Nodes.Any(n => n.Op == ExecOp.Loop)) BuildSegments();
    }

    internal MtlBuffer ResolveBuf(MtlBind b) => Resolve(b).buf;
    internal ulong ResolveOff(MtlBind b) => b.Offset;
    internal (MtlBuffer buf, ulong off, ulong size) Resolve(MtlBind b) => b.Slot switch
    {
        MtlSlot.Arena => (Arena, b.Offset, b.Size),
        MtlSlot.Consts => (_graph.Consts, b.Offset, b.Size),
        MtlSlot.Direct => (b.Buf!, b.Offset, b.Size),
        _ => (_graph.Dummy, b.Offset, b.Size),
    };

    /// <summary>Input tensor shape (e.g. [1,3,H,W]).</summary>
    public int[] InputShape => _plan.Values[_plan.InputValue].Shape;
    public int[] OutputShape => GetOutputShape(0);

    /// <summary>The writable input window (staged into the arena on <see cref="Run"/>).</summary>
    public Span<float> Input => GetInput(0);
    /// <summary>Number of graph inputs.</summary>
    public int InputCount => _inSub.Length;
    /// <summary>The writable window of graph input <paramref name="index"/> (graph order).</summary>
    public Span<float> GetInput(int index) =>
        _inHost.AsSpan(checked((int)_inSub[index]), checked((int)_plan.Values[_plan.Inputs[index]].ElementCount));
    /// <summary>Logical shape of graph input <paramref name="index"/>.</summary>
    public int[] GetInputShape(int index) => _plan.Values[_plan.Inputs[index]].Shape;
    /// <summary>The output tensor after <see cref="Run"/>.</summary>
    public ReadOnlySpan<float> Output => GetOutput(0);
    /// <summary>Number of graph outputs.</summary>
    public int OutputCount => _outSub.Length;
    /// <summary>Graph output <paramref name="index"/> (graph order) after <see cref="Run"/>.</summary>
    public ReadOnlySpan<float> GetOutput(int index)
    {
        Span<float> s = _outHost.AsSpan(checked((int)_outSub[index]), checked((int)_plan.Values[_plan.Outputs[index]].ElementCount));
        if (_plan.OutputDyn is null || _segs is null) return s;
        long n = 1;
        foreach (int d in GetOutputShape(index)) n *= d;
        return s[..checked((int)n)];
    }
    /// <summary>Logical shape of graph output <paramref name="index"/> (a loop may decide its extent).</summary>
    public int[] GetOutputShape(int index) =>
        _plan.OutputDyn is not null && _segs?.FirstOrDefault(x => x.Loop is not null).Loop is { } le
            ? le.State.OutputShape(_plan, index) : _plan.Values[_plan.Outputs[index]].Shape;
    /// <summary>Name of graph output <paramref name="index"/>.</summary>
    public string GetOutputName(int index) => _plan.OutputName(index);

    internal ulong InputOffset => _inOff;
    internal ulong OutputOffset => _outOff;
    internal ulong InputBytes => (ulong)_inFloats * (ulong)Es;
    internal ulong OutputBytes => (ulong)_outFloats * (ulong)Es;

    /// <summary>Host float -> stored elements (fp16 narrowing; <paramref name="es"/> = 4 is a plain copy).</summary>
    internal static void ToStorage(ReadOnlySpan<float> src, void* dst, int es)
    {
        if (es == 4) { src.CopyTo(new Span<float>(dst, src.Length)); return; }
        var d = new Span<Half>(dst, src.Length);
        for (int i = 0; i < src.Length; i++) d[i] = (Half)src[i];
    }

    /// <summary>Stored elements -> host float (fp16 widening; <paramref name="es"/> = 4 is a plain copy).</summary>
    internal static void FromStorage(void* src, Span<float> dst, int es)
    {
        if (es == 4) { new ReadOnlySpan<float>(src, dst.Length).CopyTo(dst); return; }
        var sp = new ReadOnlySpan<Half>(src, dst.Length);
        for (int i = 0; i < dst.Length; i++) dst[i] = (float)sp[i];
    }

    /// <summary>Downloads dst.Length stored elements at byte offset <paramref name="off"/>.</summary>
    internal void DownloadElems(MtlBuffer buf, ulong off, Span<float> dst)
        => FromStorage((byte*)buf.Contents + off, dst, Es);

    /// <summary>Record one dispatch on an open encoder.</summary>
    internal static void RecordOne(MtlEncoder enc, MtlGraphModel g,
        MtlDispatch d, MtlBuffer arena, ulong arenaBase = 0)
    {
        enc.SetPipeline(d.Pipe);
        for (int b = 0; b < d.Binds.Length; b++)
        {
            MtlBind mb = d.Binds[b];
            (MtlBuffer buf, ulong off, _) = mb.Slot switch
            {
                MtlSlot.Arena => (arena, arenaBase + mb.Offset, mb.Size),
                MtlSlot.Consts => (g.Consts, mb.Offset, mb.Size),
                MtlSlot.Direct => (mb.Buf!, mb.Offset, mb.Size),
                _ => (g.Dummy, mb.Offset, mb.Size),
            };
            enc.SetBuffer(buf, off, b);
        }
        if (d.Pc.Length > 0)
            fixed (byte* pc = d.Pc)
                enc.SetPc(pc, (nuint)d.Pc.Length, d.Binds.Length);
        enc.Dispatch(d.Gx, d.Gy, d.Gz, 256, 1, 1);
    }

    /// <summary>Record all dispatches on an open encoder (serial dispatch order).</summary>
    internal void RecordCompute(MtlEncoder enc)
    {
        foreach (var d in _graph.Dispatches)
            RecordOne(enc, _graph, d, Arena);
    }

    /// <summary>Debug/test: run the dispatches of ExecNode i (sequential state persists).</summary>
    internal void DebugRunNode(int i)
    {
        var (start, count) = _graph.NodeRanges[i];
        if (count > 0) DebugRunRange(start, count);
    }

    /// <summary>Debug/test: a value's arena window as host floats.</summary>
    internal float[] DebugValue(int valueId)
    {
        var dst = new float[checked((int)_plan.Values[valueId].ElementCount)];
        DebugDownload(valueId, dst);
        return dst;
    }

    /// <summary>Debug/test: run a single dispatch-list slice on its own command buffer.</summary>
    internal void DebugRunRange(int dStart, int dCount)
    {
        using var pool = AutoReleasePool.Create();
        var enc = _dev.BeginCommands();
        for (int i = dStart; i < dStart + dCount; i++)
            RecordOne(enc, _graph, _graph.Dispatches[i], Arena);
        enc.End();
        enc.CommitAndWait();
    }

    /// <summary>
    /// Debug/test: time each dispatch by running it alone (commit + wait) and
    /// wall-timing; includes ~45us launch overhead per dispatch — rank only.
    /// Returns name→best-of-2 ms.
    /// </summary>
    internal Dictionary<string, double> DebugProfile()
    {
        int n = _graph.Dispatches.Length;
        var best = new double[n];
        Array.Fill(best, double.MaxValue);
        // warm pass to keep state identical to production (input already in arena)
        using (var pool = AutoReleasePool.Create())
        {
            var enc = _dev.BeginCommands();
            foreach (var d in _graph.Dispatches) RecordOne(enc, _graph, d, Arena);
            enc.End();
            enc.CommitAndWait();
        }
        var sw = new System.Diagnostics.Stopwatch();
        for (int rep = 0; rep < 2; rep++)
            for (int i = 0; i < n; i++)
            {
                var d = _graph.Dispatches[i];
                using var pool = AutoReleasePool.Create();
                var enc = _dev.BeginCommands();
                RecordOne(enc, _graph, d, Arena);
                enc.End();
                sw.Restart();
                enc.CommitAndWait();
                double ms = sw.Elapsed.TotalMilliseconds;
                if (ms < best[i]) best[i] = ms;
            }
        var agg = new Dictionary<string, double>();
        PerDispatch = new (string, double)[n];
        for (int i = 0; i < n; i++)
        {
            string name = _graph.Dispatches[i].Name ?? $"d{i}";
            PerDispatch[i] = (name, best[i]);
            name = name[..(name.IndexOf('(') is int cut && cut > 0 ? cut : name.Length)];
            agg[name] = agg.TryGetValue(name, out double v) ? v + best[i] : best[i];
        }
        return agg;
    }

    /// <summary>Per-dispatch timings from the last <see cref="DebugProfile"/> call.</summary>
    internal (string Name, double Ms)[]? PerDispatch;

    /// <summary>Debug: the compiled plan backing this session.</summary>
    internal ExecPlan DebugPlan => _plan;

    /// <summary>Debug/test: const offset (ulong.MaxValue when not packed).</summary>
    internal ulong DebugConstOff(int valueId, Engine.ConstKind kind) => _graph.DebugConst(valueId, kind).off;

    /// <summary>Debug/test: const storage of a value in the given packing.</summary>
    internal float[] DebugConst(int valueId, Engine.ConstKind kind, int len)
    {
        var (buf, off, half) = _graph.DebugConst(valueId, kind);
        var dst = new float[len];
        if (half)
        {
            var h = new ReadOnlySpan<Half>((byte*)buf.Contents + off, len);
            for (int i = 0; i < len; i++) dst[i] = (float)h[i];
        }
        else
            new ReadOnlySpan<float>((byte*)buf.Contents + off, len).CopyTo(dst);
        return dst;
    }

    /// <summary>Debug/test: dispatch names for ExecNode i.</summary>
    internal string[] DebugNodeDispatches(int i)
    {
        var (st, cnt) = _graph.NodeRanges[i];
        return _graph.Dispatches.Skip(st).Take(cnt).Select(d => d.Name ?? "").ToArray();
    }

    /// <summary>Debug: read the whole arena (ArenaFloats floats) into dst.</summary>
    internal void DebugArena(Span<float> dst)
        => FromStorage(Arena.Contents.ToPointer(), dst.Slice(0, _plan.ArenaFloats), Es);

    /// <summary>Debug: graph consts buffer + the session's arena buffer.</summary>
    internal (MtlBuffer consts, MtlBuffer arena) DebugBuffers => (_graph.Consts, Arena);

    /// <summary>Debug/test: download an activation value's region into dst.</summary>
    internal void DebugDownload(int valueId, float[] dst)
    {
        CValue v = _plan.Values[valueId];
        FromStorage((byte*)Arena.Contents + (ulong)_plan.BufOffset[v.Buf] * (ulong)Es,
            dst.AsSpan(0, checked((int)v.ElementCount)), Es);
    }

    /// <summary>Debug/test: copy host input into the arena's input region.</summary>
    internal void DebugUploadInput()
        => ToStorage(_inHost.AsSpan(0, _inFloats), (byte*)Arena.Contents + _inOff, Es);

    private void BuildSegments()
    {
        _segs = [];
        int[] loopNodes = _plan.Nodes.Select((n, i) => (n, i)).Where(x => x.n.Op == ExecOp.Loop).Select(x => x.i).ToArray();
        int from = 0;
        foreach (int li in loopNodes)
        {
            _segs.Add((from, _graph.NodeRanges[li].start, null));
            _segs.Add((0, 0, new MtlLoopExec(this, _plan.Nodes[li])));
            from = _graph.NodeRanges[li].start + _graph.NodeRanges[li].count;
        }
        _segs.Add((from, _graph.Dispatches.Length, null));
    }

    /// <summary>Plans with loops: dispatch segments around the loops, each committed before the next step.</summary>
    private void RunSegments()
    {
        MtlBuffer arena = Arena;
        ToStorage(_inHost.AsSpan(0, _inFloats), (byte*)arena.Contents + _inOff, Es);
        using var pool = AutoReleasePool.Create();
        foreach (var (from, to, loop) in _segs!)
        {
            if (loop is not null) { loop.Run(); continue; }
            if (from >= to) continue;
            var enc = _dev.BeginCommands();
            for (int i = from; i < to; i++) RecordOne(enc, _graph, _graph.Dispatches[i], arena);
            enc.End();
            enc.CommitAndWait();
        }
        FromStorage((byte*)arena.Contents + _outOff, _outHost.AsSpan(0, _outFloats), Es);
    }

    /// <summary>Write input into the arena and run all dispatches.</summary>
    public void Run()
    {
        if (_segs is not null) { RunSegments(); return; }
        bool prof = EngineProfile.Enabled;
        long t0 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        MtlBuffer arena = Arena;
        ToStorage(_inHost.AsSpan(0, _inFloats), (byte*)arena.Contents + _inOff, Es);
        long t1 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        using var pool = AutoReleasePool.Create();
        var enc = _dev.BeginCommands();
        foreach (var d in _graph.Dispatches)
            RecordOne(enc, _graph, d, arena);
        enc.End();
        long t2 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        enc.CommitAndWait();
        long t3 = prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        FromStorage((byte*)arena.Contents + _outOff, _outHost.AsSpan(0, _outFloats), Es);
        if (prof)
        {
            EngineProfile.AddOp("MtlToStorage", t1 - t0);
            EngineProfile.AddOp("MtlRecord", t2 - t1);
            EngineProfile.AddOp("MtlGpuWait", t3 - t2);
            EngineProfile.AddOp("MtlFromStorage", System.Diagnostics.Stopwatch.GetTimestamp() - t3);
        }
    }

    public void Dispose()
    {
        _ownArena?.Dispose();
        _graph.Release();
    }
}
