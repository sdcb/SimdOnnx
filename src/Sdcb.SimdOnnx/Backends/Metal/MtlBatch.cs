using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Backends.Metal;

/// <summary>
/// Grow-only shared-memory arena. Sessions that never run concurrently (one consumer worker) share
/// it instead of each owning a buffer per shape. Not thread-safe.
/// </summary>
internal sealed class MtlArena : IDisposable
{
    private readonly MtlDevice _dev;
    private MtlBuffer? _buf;
    private ulong _bytes;

    internal MtlArena(MtlDevice dev) => _dev = dev;

    /// <summary>The arena, regrown (contents lost) when <paramref name="bytes"/> exceeds it.</summary>
    internal MtlBuffer Ensure(ulong bytes)
    {
        if (_buf is null || bytes > _bytes)
        {
            ulong alloc = Math.Max(bytes, _bytes + _bytes / 2);
            _buf?.Dispose();
            _buf = null;
            _buf = _dev.NewBuffer((nuint)alloc);
            _bytes = alloc;
        }
        return _buf;
    }

    public void Dispose()
    {
        _buf?.Dispose();
        _buf = null;
        _bytes = 0;
    }
}

/// <summary>
/// Many graph runs (units) of possibly different shapes in few command buffers: every unit gets its own
/// region of one grow-only arena, its input is staged straight into it, all units of a wave are recorded
/// on one serial encoder and the waves are committed back to back, so the host consumes the first wave's
/// outputs while later waves still run. Metal counterpart of <see cref="Vulkan.VkBatch"/>. Not thread-safe.
/// </summary>
internal sealed unsafe class MtlBatch : IDisposable
{
    private sealed class Unit
    {
        public required MtlGraphModel G;
        public required ulong Base, InOff, OutOff;
        public required float[] In, Out;
        public required int[] OutShape;
        public int Wave;
    }

    private readonly MetalBackend _be;
    private readonly MtlArena _arena;
    private readonly List<Unit> _units = [];
    private readonly List<int> _waveStart = [0];
    private readonly List<IntPtr> _cmds = [];
    private ulong _total;

    internal MtlBatch(MetalBackend be)
    {
        _be = be;
        _arena = new MtlArena(be.Dev);
    }

    public int Count => _units.Count;
    public int Waves => _waveStart.Count;
    public int WaveOf(int unit) => _units[unit].Wave;

    /// <summary>Drops the units (keeps the arena).</summary>
    public void Clear()
    {
        WaitAll();
        foreach (Unit u in _units) u.G.Release();
        _units.Clear();
        _waveStart.Clear();
        _waveStart.Add(0);
        _total = 0;
    }

    /// <summary>Adds a unit; returns its index.</summary>
    public int Add(OnnxModel m, int[] shape, CompileOptions opt)
    {
        MtlGraphModel g = _be.GraphFor(m, shape, opt);
        ExecPlan plan = g.Plan;
        (long inFirst, long inCount, _) = plan.InputRegion();
        ulong es = (ulong)g.Es;
        ulong bas = (_total + 255) & ~255UL;
        _total = bas + g.ArenaBytes + 64;
        CValue o = plan.Values[plan.OutputValue];
        _units.Add(new Unit
        {
            G = g, Base = bas,
            InOff = (ulong)inFirst * es,
            OutOff = (ulong)plan.BufOffset[o.Buf] * es,
            In = new float[checked((int)inCount)],
            Out = new float[checked((int)o.ElementCount)],
            OutShape = o.Shape,
            Wave = _waveStart.Count - 1,
        });
        return _units.Count - 1;
    }

    /// <summary>Closes the current wave: later units go into a new command buffer.</summary>
    public void EndWave()
    {
        if (_waveStart[^1] < _units.Count) _waveStart.Add(_units.Count);
    }

    public Span<float> Input(int unit) => _units[unit].In;
    public ReadOnlySpan<float> Output(int unit) => _units[unit].Out;
    public int[] OutputShape(int unit) => _units[unit].OutShape;

    /// <summary>Stages every input and commits every wave (does not wait).</summary>
    public void Submit()
    {
        WaitAll();
        if (_waveStart[^1] == _units.Count && _waveStart.Count > 1) _waveStart.RemoveAt(_waveStart.Count - 1);
        MtlBuffer arena = _arena.Ensure(_total);
        byte* basePtr = (byte*)arena.Contents;
        foreach (Unit u in _units)
            MtlInferenceSession.ToStorage(u.In, basePtr + u.Base + u.InOff);
        using var pool = AutoReleasePool.Create();
        for (int w = 0; w < _waveStart.Count; w++)
        {
            int s0 = _waveStart[w], s1 = w + 1 < _waveStart.Count ? _waveStart[w + 1] : _units.Count;
            MtlEncoder enc = _be.Dev.BeginCommands();
            for (int i = s0; i < s1; i++)
            {
                Unit u = _units[i];
                foreach (MtlDispatch d in u.G.Dispatches)
                    MtlInferenceSession.RecordOne(enc, u.G, d, arena, u.Base);
            }
            enc.End();
            // +1 so the command buffer outlives the pool until Wait
            ObjC.Retain(enc.Cmd);
            enc.Commit();
            _cmds.Add(enc.Cmd);
        }
    }

    /// <summary>Waits for wave <paramref name="wave"/> and reads its units' outputs.</summary>
    public void Wait(int wave)
    {
        IntPtr cmd = _cmds[wave];
        if (cmd == IntPtr.Zero) return;
        ObjC.Send0(cmd, ObjC.S.WaitUntilCompleted);
        long status = (long)ObjC.SendLong(cmd, ObjC.S.Status);
        IntPtr err = status != 4 ? ObjC.Send0(cmd, ObjC.S.Error) : IntPtr.Zero;
        string? msg = status != 4 ? MtlDevice.DescribeError(err) : null;
        ObjC.Release(cmd);
        _cmds[wave] = IntPtr.Zero;
        if (msg is not null) throw new InvalidOperationException($"Metal command buffer failed (status={status}): {msg}");
        byte* basePtr = (byte*)_arena.Ensure(_total).Contents;
        int s0 = _waveStart[wave], s1 = wave + 1 < _waveStart.Count ? _waveStart[wave + 1] : _units.Count;
        for (int i = s0; i < s1; i++)
            MtlInferenceSession.FromStorage(basePtr + _units[i].Base + _units[i].OutOff, _units[i].Out);
    }

    /// <summary>Waits for every submitted wave (outputs of unwaited waves are read too).</summary>
    public void WaitAll()
    {
        for (int w = 0; w < _cmds.Count; w++)
            if (_cmds[w] != IntPtr.Zero)
                try { Wait(w); } catch { /* reported by the caller's own Wait */ }
        _cmds.Clear();
    }

    public void Dispose()
    {
        Clear();
        _arena.Dispose();
    }
}
