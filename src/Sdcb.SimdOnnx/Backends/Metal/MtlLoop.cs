using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Backends.Metal;

/// <summary>
/// Runs a plan that contains <see cref="ExecOp.Loop"/> nodes on Metal (see docs/decisions.md, "Loop and If"). The outer
/// graph is encoded as segments around the loops. Loop entry and exit are host copies (Metal buffers are shared), so
/// only the per-iteration host inputs and the gated commits of an iteration need kernels: a batch of
/// <see cref="LoopP.Batch"/> iterations is encoded into one command buffer, committed, and the gate's state read back
/// on the host. Iterations past the loop's end stay in the batch but write nothing.
/// </summary>
internal sealed unsafe class MtlLoopExec
{
    private readonly MtlDevice _dev;
    private readonly MtlInferenceSession _s;
    private readonly ExecNode _node;
    private readonly LoopP _p;
    private readonly ExecPlan _plan;      // outer plan
    private readonly ExecPlan _body;      // body plan
    private readonly MtlGraphModel _bodyGraph;
    private readonly MtlBuffer _arena;    // body activation arena
    private readonly MtlBuffer _state;    // [alive, trips]
    private readonly MtlBuffer _hostIn;   // every trip's host inputs, back to back
    private readonly int _es;
    private readonly int[] _hostOff;
    private readonly int _hostPerTrip;
    private readonly ConstTensor[][] _after;
    private readonly float[][] _hostInPerTrip;
    private readonly int _trips;
    private readonly int[] _entryConst;
    private readonly MtlBuffer _entryStage;
    private readonly int _batch;

    internal readonly LoopRunState State = new();

    internal MtlLoopExec(MtlInferenceSession session, ExecNode node)
    {
        _s = session;
        _dev = session.Dev;
        _node = node;
        _p = (LoopP)node.P!;
        _plan = session.ThePlan;
        _body = _p.Body ?? throw new NotSupportedException("Metal: a loop without device work is not supported here.");
        if (_p.MaxTrips < 0) throw new NotSupportedException($"Loop '{node.Name}': unbounded trip count.");
        _bodyGraph = session.Graph.BodyGraph(node, _p);
        _es = _bodyGraph.Es;
        _batch = Math.Max(1, _p.Batch);

        int bound = (int)_p.MaxTrips;
        _after = new ConstTensor[bound + 1][];
        _hostInPerTrip = new float[bound][];
        _after[0] = _p.InitialCarried();
        _trips = 0;
        for (int t = 0; t < bound; t++)
        {
            var env = _p.IterationEnv(t, _after[t]);
            _hostInPerTrip[t] = Flatten(env);
            _after[t + 1] = _p.Next(env);
            _trips = t + 1;
            if (!_p.HostContinues(env)) break;
        }
        _hostOff = new int[_p.HostInputs.Length];
        int off = 0;
        for (int k = 0; k < _p.HostInputs.Length; k++)
        {
            _hostOff[k] = off;
            off += (int)_p.Host.Proxies[_p.HostInputs[k]].Count;
        }
        _hostPerTrip = off;

        _arena = _dev.NewBuffer((nuint)(_bodyGraph.ArenaBytes + 64));
        _state = _dev.NewBuffer(16);
        _hostIn = _dev.NewBuffer((nuint)(Math.Max(1, _trips * _hostPerTrip) * _es + 64));
        _entryConst = new int[_node.In.Length];
        int constElems = 0;
        for (int k = 0; k < _node.In.Length; k++)
        {
            CValue ov = _plan.Values[_node.In[k]];
            _entryConst[k] = ov.Buf >= 0 ? -1 : constElems;
            if (ov.Buf < 0) constElems += (int)ov.ElementCount;
        }
        _entryStage = _dev.NewBuffer((nuint)(Math.Max(1, constElems) * _es + 64));
        if (constElems > 0)
        {
            byte* mb = (byte*)_entryStage.Contents;
            int at = 0;
            for (int k = 0; k < _node.In.Length; k++)
            {
                if (_entryConst[k] < 0) continue;
                CValue ov = _plan.Values[_node.In[k]];
                float[] data = ov.Floats ?? Array.ConvertAll(ov.Ints!, i => (float)i);
                WriteStored(mb + at * _es, data);
                at += data.Length;
            }
        }
    }

    private float[] Flatten(Dictionary<string, ConstTensor> env)
    {
        int n = 0;
        foreach (string h in _p.HostInputs) n += (int)_p.Host.Proxies[h].Count;
        float[] r = new float[n];
        int o = 0;
        foreach (string h in _p.HostInputs)
        {
            ConstTensor t = env[h];
            for (int i = 0; i < t.Data.Length; i++) r[o++] = (float)t.Data[i];
        }
        return r;
    }

    private void WriteStored(byte* dst, float[] data)
    {
        if (_es == 2) { Span<Half> h = new(dst, data.Length); for (int i = 0; i < data.Length; i++) h[i] = (Half)data[i]; }
        else data.CopyTo(new Span<float>(dst, data.Length));
    }

    private ulong BodyElem(int v) => (ulong)_body.BufOffset[_body.Values[v].Buf];
    private ulong OuterElem(int v) => (ulong)_plan.BufOffset[_plan.Values[v].Buf];

    /// <summary>Loop entry: the carried inits and loop-invariant outer values into the body's input slots (host copy:
    /// both arenas are shared memory and the GPU is idle here).</summary>
    private void Enter()
    {
        byte* body = (byte*)_arena.Contents;
        byte* outer = (byte*)_s.Arena.Contents;
        int[] bodyIns = _body.Inputs;
        for (int k = 0; k < _node.In.Length && k < bodyIns.Length; k++)
        {
            long n = (long)_body.Values[bodyIns[k]].ElementCount * _es;
            byte* src = _entryConst[k] >= 0
                ? (byte*)_entryStage.Contents + _entryConst[k] * _es
                : outer + (long)OuterElem(_node.In[k]) * _es;
            Buffer.MemoryCopy(src, body + (long)BodyElem(bodyIns[k]) * _es, n, n);
        }
    }

    /// <summary>Loop exit: carried finals back into the outer arena, host carried finals written from the host.</summary>
    private void Exit(int trips)
    {
        byte* body = (byte*)_arena.Contents;
        byte* outer = (byte*)_s.Arena.Contents;
        ConstTensor[] hc = _after[Math.Min(trips, _after.Length - 1)];
        State.Finish(_plan, _node, trips, hc);
        int carriedBase = _p.CondOutput >= 0 ? 1 : 0;
        for (int k = 0; k < _p.Outs.Length; k++)
        {
            LoopOut o = _p.Outs[k];
            int ov = _node.Out[k];
            long n = (long)_plan.Values[ov].ElementCount;
            byte* dst = outer + (long)OuterElem(ov) * _es;
            switch (o.Kind)
            {
                case LoopOutKind.DeviceCarried:
                    Buffer.MemoryCopy(body + (long)BodyElem(_body.Outputs[carriedBase + o.Index]) * _es, dst, n * _es, n * _es);
                    break;
                case LoopOutKind.HostCarried:
                    WriteStored(dst, hc[o.Index].Data.Select(d => (float)d).ToArray());
                    break;
                case LoopOutKind.PostFeed:
                    WriteStored(dst, State.Env[o.Name].Data.Select(d => (float)d).ToArray());
                    break;
            }
        }
    }

    /// <summary>Encodes and runs the loop (batches of iterations), then writes the finals into the outer arena.</summary>
    internal void Run()
    {
        EnterT();
        float* st = (float*)_state.Contents;
        st[0] = 1f; st[1] = 0f;
        int trips = 0;
        using var pool = AutoReleasePool.Create();
        for (int b = 0; b * _batch < _trips; b++)
        {
            int t0 = b * _batch, t1 = Math.Min(_trips, t0 + _batch);
            var enc = _dev.BeginCommands();
            EncodeBatch(enc, t0, t1);
            enc.End();
            enc.CommitAndWait();
            trips = (int)st[1];   // the gate's counter is cumulative over the batches
            if (st[0] == 0f) break;
        }
        Exit(trips);
    }

    private void EnterT()
    {
        // host inputs of every trip, then the body inputs (both shared memory, GPU idle)
        byte* hb = (byte*)_hostIn.Contents;
        for (int t = 0; t < _trips; t++) WriteStored(hb + (long)t * _hostPerTrip * _es, _hostInPerTrip[t]);
        Enter();
    }

    private void EncodeBatch(MtlEncoder enc, int t0, int t1)
    {
        int[] bodyIns = _body.Inputs;
        int hostBase = _p.DeviceCarried + _p.OuterRefs;
        int carriedBase = _p.CondOutput >= 0 ? 1 : 0;
        for (int t = t0; t < t1; t++)
        {
            for (int k = 0; k < _p.HostInputs.Length; k++)
            {
                int dst = bodyIns[hostBase + k];
                MtlBind src = new(_hostIn, (ulong)(t * _hostPerTrip + _hostOff[k]) * (ulong)_es, (ulong)_hostIn.Length);
                MtlBind to = new(_arena, BodyElem(dst) * (ulong)_es, (ulong)_arena.Length);
                ulong n = (ulong)_body.Values[dst].ElementCount;
                MtlInferenceSession.RecordOne(enc, _bodyGraph, CopyDispatch(src, to, _state, n, always: true), _arena);
            }
            foreach (MtlDispatch d in _bodyGraph.Dispatches) MtlInferenceSession.RecordOne(enc, _bodyGraph, d, _arena);
            for (int j = 0; j < _p.DeviceCarried; j++)
            {
                int src = _body.Outputs[carriedBase + j], dst = bodyIns[j];
                MtlBind from = new(_arena, BodyElem(src) * (ulong)_es, (ulong)_arena.Length);
                MtlBind to = new(_arena, BodyElem(dst) * (ulong)_es, (ulong)_arena.Length);
                MtlInferenceSession.RecordOne(enc, _bodyGraph,
                    CopyDispatch(from, to, _state, (ulong)_body.Values[dst].ElementCount, always: false), _arena);
            }
            for (int k = 0; k < _p.Outs.Length; k++)
            {
                LoopOut o = _p.Outs[k];
                if (o.Kind != LoopOutKind.Scan) continue;
                int src = _body.Outputs[carriedBase + _p.DeviceCarried + o.Index];
                ulong row = (ulong)_body.Values[src].ElementCount;
                MtlBind from = new(_arena, BodyElem(src) * (ulong)_es, (ulong)_arena.Length);
                MtlBind to = new(_s.Arena, (OuterElem(_node.Out[k]) + (ulong)(t * (long)row)) * (ulong)_es, (ulong)_s.Arena.Length);
                MtlInferenceSession.RecordOne(enc, _bodyGraph, CopyDispatch(from, to, _state, row, always: false), _arena);
            }
            // gate
            ulong condElem = _p.CondOutput >= 0 ? BodyElem(_body.Outputs[_p.CondOutput]) : 0;
            MtlBind cond = _p.CondOutput >= 0
                ? new MtlBind(_arena, condElem * (ulong)_es, (ulong)_arena.Length)
                : new MtlBind(_bodyGraph.Dummy, 0, 64);
            MtlBind state = new(_state, 0, (ulong)_state.Length);
            var pc = new byte[8];
            BitConverter.TryWriteBytes(pc.AsSpan(0), (uint)0);   // the condition sits at the bind's start
            BitConverter.TryWriteBytes(pc.AsSpan(4), _p.CondOutput >= 0 ? 1u : 0u);
            var gate = new MtlDispatch
            {
                Pipe = _dev.Pipe("loopgate", null, f32: !_bodyGraph.F16),
                Binds = [cond, state], Pc = pc, Gx = 1, Gy = 1, Gz = 1, Name = "loopgate",
            };
            MtlInferenceSession.RecordOne(enc, _bodyGraph, gate, _arena);
        }
    }

    private MtlDispatch CopyDispatch(MtlBind src, MtlBind dst, MtlBuffer state, ulong n, bool always)
    {
        var pc = new byte[16];
        BitConverter.TryWriteBytes(pc.AsSpan(0), (uint)n);
        BitConverter.TryWriteBytes(pc.AsSpan(4), (uint)0);
        BitConverter.TryWriteBytes(pc.AsSpan(8), (uint)0);
        BitConverter.TryWriteBytes(pc.AsSpan(12), always ? 1u : 0u);
        return new MtlDispatch
        {
            Pipe = _dev.Pipe("loopcopy", null, f32: !_bodyGraph.F16),
            Binds = [src, dst, new MtlBind(state, 0, (ulong)state.Length)],
            Pc = pc, Gx = (uint)((n + 255) / 256), Gy = 1, Gz = 1, Name = "loopcopy",
        };
    }
}
