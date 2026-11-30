using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Backends.Vulkan;

/// <summary>
/// Runs a plan that contains <see cref="ExecOp.Loop"/> nodes (see docs/decisions.md, "Loop and If"). The outer graph is
/// recorded as segments around the loops; a loop runs its body graph once per iteration into a command buffer of
/// <see cref="LoopP.Batch"/> iterations, followed by a gated commit of the carried values and of the iteration's scan
/// row, then a gate that ends the loop when the body's condition turns false. Iterations past the end stay in the
/// command buffer but write nothing. The host side of the loop (counters, write positions, the trip bound) is
/// iteration-only, so it is computed here for every trip before the first submit.
///
/// Command buffers are submitted one batch at a time and the gate's state is read back between batches, so an early
/// stop costs at most one batch of no-op dispatches.
/// </summary>
internal sealed unsafe class VkLoopExec
{
    private readonly VkDevice _dev;
    private readonly VkInferenceSession _s;
    private readonly ExecNode _node;
    private readonly LoopP _p;
    private readonly ExecPlan _plan;        // outer plan
    private readonly ExecPlan _body;        // body plan
    private readonly VkGraphModel _bodyGraph;
    private readonly VkBuffer _arena;       // body activation arena
    private readonly VkBuffer _state;       // [alive, trips]
    private readonly float* _stateMap;
    private readonly VkBuffer _hostIn;      // every trip's host inputs, back to back
    private readonly VkBuffer _hostFinal;   // final host-carried values / host values derived after the loop
    private readonly VkBuffer _entryStage;  // constant loop inputs (carried inits / outer values that are constants)
    private readonly int[] _entryConst;     // per _node.In: element offset into _entryStage, or -1 for an activation
    private readonly int _es;
    private readonly int[] _hostOff;        // per host input: element offset inside one trip's region
    private readonly int _hostPerTrip;
    private readonly ConstTensor[][] _after;   // host carried state after t iterations ([0] = initial)
    private readonly float[][] _hostInPerTrip;
    private readonly int _trips;            // host-side trip bound
    private readonly IntPtr _entry, _exit;
    private readonly IntPtr?[] _batches;
    private readonly VkPipeline _copyPipe, _gatePipe;
    private readonly VkBind[][]? _bodyBinds;
    private int _batch = 16;

    /// <summary>The plan's run-time state (host values after the loops; output extents).</summary>
    internal readonly LoopRunState State = new();

    internal VkLoopExec(VkInferenceSession session, ExecNode node)
    {
        _s = session;
        _dev = session.Device;
        _node = node;
        _p = (LoopP)node.P!;
        _plan = session.ThePlan;
        if (_p.Body is not { } body) throw new NotSupportedException("Vulkan: a loop without device work is not supported here.");
        _body = body;
        if (!_dev.PushDescriptors) throw new NotSupportedException("Vulkan: loops need VK_KHR_push_descriptor.");
        if (_p.DeviceCarried > 0) { }
        if (_p.MaxTrips < 0) throw new NotSupportedException($"Loop '{node.Name}': unbounded trip count.");
        _bodyGraph = session.Graph.BodyGraph(node, _p);
        _es = _bodyGraph.Es;
        _batch = Math.Max(1, _p.Batch);

        // ---- host schedule: the counter side of every trip (independent of the device) ----
        int bound = (int)_p.MaxTrips;
        _after = new ConstTensor[bound + 1][];
        _hostInPerTrip = new float[bound][];
        _after[0] = _p.InitialCarried();
        _trips = 0;
        for (int t = 0; t < bound; t++)
        {
            var env = _p.IterationEnv(t, _after[t]);
            _hostInPerTrip[t] = p_Flatten(env);
            _after[t + 1] = _p.Next(env);
            _trips = t + 1;
            if (!_p.HostContinues(env)) break;
        }
        _hostOff = new int[_p.HostInputs.Length];
        int off = 0;
        for (int k = 0; k < _p.HostInputs.Length; k++)
        {
            _hostOff[k] = off;
            off += _hostInPerTrip.Length > 0 && _hostInPerTrip[0] is { } f0 && k < _p.HostInputs.Length
                ? (int)_p.Host.Proxies[_p.HostInputs[k]].Count : 1;
            if (_hostInPerTrip.Length == 0) break;
        }
        _hostPerTrip = off;
        for (int k = 0; k < _p.HostInputs.Length; k++)
            Dbg($"host input {k} '{_p.HostInputs[k]}' proxy={_p.Host.Proxies[_p.HostInputs[k]].Count} slot={_hostOff[k]} bodyIn=[{string.Join(',', _body.Values[_body.Inputs[_p.DeviceCarried + _p.OuterRefs + k]].Shape)}]");

        // ---- device buffers ----
        _arena = _dev.NewStorageBuffer(_bodyGraph.ArenaBytes + 64, hostVisible: false);
        _state = _dev.NewStorageBuffer(64, hostVisible: true, preferHost: true);
        _stateMap = (float*)_state.Map();
        _hostIn = _dev.NewStorageBuffer((ulong)Math.Max(1, _trips * _hostPerTrip) * (ulong)_es + 64, hostVisible: true, preferHost: true);
        _hostFinal = _dev.NewStorageBuffer((ulong)Math.Max(1, HostFinalElems()) * (ulong)_es + 64, hostVisible: true, preferHost: true);
        // loop inputs that are constants in the outer plan (carried inits, invariant values) are staged once
        _entryConst = new int[_node.In.Length];
        int constElems = 0;
        for (int k = 0; k < _node.In.Length; k++)
        {
            CValue ov = _plan.Values[_node.In[k]];
            _entryConst[k] = ov.Buf >= 0 ? -1 : constElems;
            if (ov.Buf < 0) constElems += (int)ov.ElementCount;
        }
        _entryStage = _dev.NewStorageBuffer((ulong)Math.Max(1, constElems) * (ulong)_es + 64, hostVisible: true, preferHost: true);
        if (constElems > 0)
        {
            float* m = (float*)_entryStage.Map();
            byte* mb = (byte*)m;
            int at = 0;
            for (int k = 0; k < _node.In.Length; k++)
            {
                if (_entryConst[k] < 0) continue;
                CValue ov = _plan.Values[_node.In[k]];
                float[] data = ov.Floats ?? Array.ConvertAll(ov.Ints!, i => (float)i);
                if (_es == 2) { Span<Half> h = new(mb + at * 2, data.Length); for (int i = 0; i < data.Length; i++) h[i] = (Half)data[i]; }
                else data.CopyTo(new Span<float>(mb + at * 4, data.Length));
                at += data.Length;
            }
            _entryStage.Unmap();
            _entryStage.Flush(0, (ulong)constElems * (ulong)_es);
        }
        _copyPipe = _dev.GetPipeline(_bodyGraph.F16 ? "loopcopy_h" : "loopcopy", 3, 16);
        _gatePipe = _dev.GetPipeline(_bodyGraph.F16 ? "loopgate_h" : "loopgate", 2, 8);
        // body bindings resolved against the body arena / the body graph's consts
        _bodyBinds = new VkBind[_bodyGraph.Dispatches.Length][];
        for (int i = 0; i < _bodyBinds.Length; i++)
            _bodyBinds[i] = _bodyGraph.Dispatches[i].Binds.Select(ResolveBody).ToArray();
        _batches = new IntPtr?[(_trips + _batch - 1) / _batch];
        Dbg("ctor buffers ready");
        Monitor.Enter(_dev.Sync);
        try
        {
            _entry = RecordEntry();
            Dbg("entry recorded");
            _exit = RecordExit();
            Dbg("exit recorded");
        }
        finally { Monitor.Exit(_dev.Sync); }
    }

    private static void Dbg(string s)
    {
        if (Environment.GetEnvironmentVariable("SIMDONNX_LOOP_DEBUG") == "1") { Console.Error.WriteLine("[loop] " + s); Console.Error.Flush(); }
    }

    private float[] p_Flatten(Dictionary<string, ConstTensor> env)
    {
        if (_p.HostInputs.Length == 0) return [];
        float[] r = new float[HostInputElems()];
        int o = 0;
        foreach (string h in _p.HostInputs)
        {
            ConstTensor t = env[h];
            for (int i = 0; i < t.Data.Length; i++) r[o++] = (float)t.Data[i];
        }
        return r;
    }

    private int HostInputElems()
    {
        int n = 0;
        foreach (string h in _p.HostInputs) n += (int)_p.Host.Proxies[h].Count;
        return n;
    }

    private int HostFinalElems()
    {
        int n = 0;
        foreach (LoopOut o in _p.Outs)
            if (o.Kind is LoopOutKind.HostCarried or LoopOutKind.PostFeed) n += (int)_plan.Values[_node.Out[Array.IndexOf(_p.Outs, o)]].ElementCount;
        return n;
    }

    // ---------- recording ----------
    private static void Begin(VkDevice dev, IntPtr cmd)
    {
        if (cmd == IntPtr.Zero) throw new InvalidOperationException("VkLoop: a command buffer was not allocated.");
        var begin = new Vk.VkCommandBufferBeginInfo { SType = VkConst.StCommandBufferBeginInfo };
        Vk.Check(Vk.vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
        // order against whatever the queue ran before this submit
        Vk.VkMemoryBarrier mb = new()
        {
            SType = VkConst.StMemoryBarrier,
            SrcAccessMask = VkConst.AccessShaderWrite | VkConst.AccessTransferWrite, DstAccessMask = VkConst.AccessShaderRead,
        };
        Vk.vkCmdPipelineBarrier(cmd, VkConst.PipelineStageComputeShader, VkConst.PipelineStageComputeShader, 0, 1, &mb, 0, null, 0, null);
    }

    private static ulong baseOf(ulong elem, int es, out uint rel)
    {
        ulong b = elem * (ulong)es;
        ulong baseOff = b & ~63UL;
        rel = (uint)((b - baseOff) / (ulong)es);
        return baseOff;
    }

    private static VkBind Slice(VkBuffer buf, ulong elem, int es, out uint rel)
    {
        ulong baseOff = baseOf(elem, es, out rel);
        return new VkBind(buf, baseOff, buf.Size - baseOff);
    }

    private void Dispatch(IntPtr cmd, VkPipeline pipe, ReadOnlySpan<VkBind> binds, byte[] pc, uint gx, uint gy = 1, uint gz = 1)
    {
        if (cmd == IntPtr.Zero) throw new InvalidOperationException($"VkLoop: dispatch '{pipe.Name}' on a null command buffer.");
        Vk.vkCmdBindPipeline(cmd, VkConst.BindPointCompute, pipe.Pipeline);
        var writes = stackalloc Vk.VkWriteDescriptorSet[8];
        var infos = stackalloc Vk.VkDescriptorBufferInfo[8];
        for (int b = 0; b < binds.Length; b++)
        {
            infos[b] = new Vk.VkDescriptorBufferInfo { Buffer = binds[b].Buf!.Buffer, Offset = binds[b].Offset, Range = binds[b].Size };
            writes[b] = new Vk.VkWriteDescriptorSet
            {
                SType = VkConst.StWriteDescriptorSet, DstBinding = (uint)b,
                DescriptorCount = 1, DescriptorType = VkConst.DescStorageBuffer,
                PBufferInfo = infos + b,
            };
        }
        _dev.CmdPushDescriptors(cmd, pipe.Layout, writes, (uint)binds.Length);
        if (pc.Length > 0)
            fixed (byte* p = pc)
                Vk.vkCmdPushConstants(cmd, pipe.Layout, VkConst.StageComputeShader, 0, (uint)pc.Length, p);
        Vk.vkCmdDispatch(cmd, gx, gy, gz);
    }

    /// <summary>dst[dOff + i] = src[sOff + i] (gated on the loop's alive flag unless <paramref name="always"/>).</summary>
    private void Copy(IntPtr cmd, VkBuffer src, ulong srcElem, VkBuffer dst, ulong dstElem, long n, bool always)
    {
        if (n <= 0) return;
        _dev.CmdComputeBarrier(cmd);
        VkBind sb = Slice(src, srcElem, _es, out uint sOff);
        VkBind db = Slice(dst, dstElem, _es, out uint dOff);
        var pc = new byte[16];
        BitConverter.TryWriteBytes(pc.AsSpan(0), (uint)n);
        BitConverter.TryWriteBytes(pc.AsSpan(4), sOff);
        BitConverter.TryWriteBytes(pc.AsSpan(8), dOff);
        BitConverter.TryWriteBytes(pc.AsSpan(12), always ? 1u : 0u);
        Dispatch(cmd, _copyPipe, [sb, db, new VkBind(_state, 0, _state.Size)], pc, (uint)((n + 255) / 256));
    }

    /// <summary>alive/trips update after an iteration's commit.</summary>
    private void Gate(IntPtr cmd, VkBind cond, uint condRel)
    {
        _dev.CmdComputeBarrier(cmd);
        var pc = new byte[8];
        BitConverter.TryWriteBytes(pc.AsSpan(0), condRel);
        BitConverter.TryWriteBytes(pc.AsSpan(4), _p.CondOutput >= 0 ? 1u : 0u);
        Dispatch(cmd, _gatePipe, [cond, new VkBind(_state, 0, _state.Size)], pc, 1);
    }

    /// <summary>Body value <paramref name="v"/>'s element offset inside the body arena.</summary>
    private ulong BodyElem(int v) => (ulong)_body.BufOffset[_body.Values[v].Buf];

    private VkBind ResolveBody(VkBind b) => b.Slot switch
    {
        VkSlot.Arena => new VkBind(_arena, b.Offset, b.Size),
        VkSlot.Consts => new VkBind(_bodyGraph.Consts, b.Offset, b.Size),
        VkSlot.Direct => b,
        _ => new VkBind(_bodyGraph.Dummy, b.Offset, b.Size),
    };

    private ulong OuterElem(int v) => (ulong)_plan.BufOffset[_plan.Values[v].Buf];

    private IntPtr RecordEntry()
    {
        IntPtr cmd = _dev.NewCommandBuffer();
        Begin(_dev, cmd);
        // carried inits, then the loop-invariant outer values, into the body's input slots
        int[] bodyIns = _body.Inputs;
        for (int k = 0; k < _node.In.Length && k < bodyIns.Length; k++)
        {
            int iv = _node.In[k];
            long n = _body.Values[bodyIns[k]].ElementCount;
            if (_entryConst[k] >= 0) Copy(cmd, _entryStage, (ulong)_entryConst[k], _arena, BodyElem(bodyIns[k]), n, always: true);
            else Copy(cmd, _s.Arena, OuterElem(iv), _arena, BodyElem(bodyIns[k]), n, always: true);
        }
        End(cmd);
        return cmd;
    }

    private IntPtr RecordExit()
    {
        IntPtr cmd = _dev.NewCommandBuffer();
        Begin(_dev, cmd);
        int fi = 0;
        int carriedBase = _p.CondOutput >= 0 ? 1 : 0;
        for (int k = 0; k < _p.Outs.Length; k++)
        {
            LoopOut o = _p.Outs[k];
            int ov = _node.Out[k];
            long n = _plan.Values[ov].ElementCount;
            switch (o.Kind)
            {
                case LoopOutKind.DeviceCarried:
                    Copy(cmd, _arena, BodyElem(_body.Outputs[carriedBase + o.Index]), _s.Arena, OuterElem(ov), n, always: true);
                    break;
                case LoopOutKind.HostCarried:
                case LoopOutKind.PostFeed:
                    Copy(cmd, _hostFinal, (ulong)fi, _s.Arena, OuterElem(ov), n, always: true);
                    fi += (int)n;
                    break;
            }
        }
        End(cmd);
        return cmd;
    }

    private IntPtr RecordBatch(int b)
    {
        IntPtr cmd = _dev.NewCommandBuffer();
        Begin(_dev, cmd);
        int t0 = b * _batch, t1 = Math.Min(_trips, t0 + _batch);
        uint condRel = 0;
        VkBind cond = _p.CondOutput >= 0
            ? Slice(_arena, BodyElem(_body.Outputs[_p.CondOutput]), _es, out condRel)
            : new VkBind(_bodyGraph.Dummy, 0, 64);
        int[] bodyIns = _body.Inputs;
        int hostBase = _p.DeviceCarried + _p.OuterRefs;
        // body outputs: cond (optional), carried, scans
        int carriedBase = _p.CondOutput >= 0 ? 1 : 0;
        for (int t = t0; t < t1; t++)
        {
            for (int k = 0; k < _p.HostInputs.Length; k++)
            {
                int dst = bodyIns[hostBase + k];
                Copy(cmd, _hostIn, (ulong)(t * _hostPerTrip + _hostOff[k]), _arena, BodyElem(dst), _body.Values[dst].ElementCount, always: true);
            }
            // the body (binds resolved once: the arena and the body's consts never move)
            for (int i = 0; i < _bodyGraph.Dispatches.Length; i++)
            {
                VkDispatch d = _bodyGraph.Dispatches[i];
                _dev.CmdComputeBarrier(cmd);
                Dispatch(cmd, d.Pipe, _bodyBinds![i], d.Pc, d.Gx, d.Gy, d.Gz);
            }
            // commit: carried outputs back into the carried inputs, the scan row into the outer scan buffer
            for (int j = 0; j < _p.DeviceCarried; j++)
            {
                int src = _body.Outputs[carriedBase + j], dst = bodyIns[j];
                Copy(cmd, _arena, BodyElem(src), _arena, BodyElem(dst), _body.Values[dst].ElementCount, always: false);
            }
            for (int k = 0; k < _p.Outs.Length; k++)
            {
                LoopOut o = _p.Outs[k];
                if (o.Kind != LoopOutKind.Scan) continue;
                int src = _body.Outputs[carriedBase + _p.DeviceCarried + o.Index];
                long row = _body.Values[src].ElementCount;
                Copy(cmd, _arena, BodyElem(src), _s.Arena, OuterElem(_node.Out[k]) + (ulong)(t * row), row, always: false);
            }
            Gate(cmd, cond, condRel);
        }
        End(cmd);
        return cmd;
    }

    private static void End(IntPtr cmd) => Vk.Check(Vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    // ---------- execution ----------
    /// <summary>Runs the loop (entry, batches, exit) and leaves the trip count / host values in <see cref="State"/>.</summary>
    internal void Run()
    {
        // fresh state, host inputs of every trip (host-visible, written before the first submit)
        _stateMap[0] = 1f;
        _stateMap[1] = 0f;
        _state.Flush(0, 8);
        if (_trips > 0 && _hostPerTrip > 0)
        {
            ulong bytes = (ulong)_trips * (ulong)_hostPerTrip * (ulong)_es;
            float* map = (float*)_hostIn.Map();
            byte* dst = (byte*)map;
            for (int t = 0; t < _trips; t++)
            {
                float[] row = _hostInPerTrip[t];
                if (_es == 2)
                {
                    Span<Half> h = new(dst + t * _hostPerTrip * 2, row.Length);
                    for (int i = 0; i < row.Length; i++) h[i] = (Half)row[i];
                }
                else row.CopyTo(new Span<float>(dst + t * _hostPerTrip * 4, row.Length));
            }
            _hostIn.Unmap();
            _hostIn.Flush(0, bytes);
        }
        Dbg($"run: {_trips} trips, {_hostPerTrip} host elems/trip");
        _dev.Submit(_entry, _s.Fence);
        _dev.WaitFence(_s.Fence);
        Dbg("entry done");
        int trips = 0;
        for (int b = 0; b < _batches.Length; b++)
        {
            IntPtr cmd = _batches[b] ??= RecordBatch(b);
            Dbg($"batch {b} recorded ({_bodyGraph.Dispatches.Length} dispatches x{Math.Min(_batch, _trips - b * _batch)})");
            _dev.Submit(cmd, _s.Fence);
            _dev.WaitFence(_s.Fence);
            _state.Invalidate(0, 8);
            trips = (int)_stateMap[1];   // the gate's counter is cumulative over the batches
            if (_stateMap[0] == 0f) break;
        }
        // the host side of the finished loop: carried finals and post-loop values, then the exit copies
        ConstTensor[] hc = _after[Math.Min(trips, _after.Length - 1)];
        State.Finish(_plan, _node, trips, hc);
        float* fin = (float*)_hostFinal.Map();
        byte* fb = (byte*)fin;
        int fo = 0;
        for (int k = 0; k < _p.Outs.Length; k++)
        {
            LoopOut o = _p.Outs[k];
            float[]? data = o.Kind switch
            {
                LoopOutKind.HostCarried => hc[o.Index].Data.Select(d => (float)d).ToArray(),
                LoopOutKind.PostFeed => State.Env[o.Name].Data.Select(d => (float)d).ToArray(),
                _ => null,
            };
            if (data is null) continue;
            if (_es == 2) { Span<Half> h = new(fb + fo * 2, data.Length); for (int i = 0; i < data.Length; i++) h[i] = (Half)data[i]; }
            else data.CopyTo(new Span<float>(fb + fo * 4, data.Length));
            fo += data.Length;
        }
        _hostFinal.Unmap();
        _hostFinal.Flush(0, (ulong)Math.Max(1, fo) * (ulong)_es);
        _dev.Submit(_exit, _s.Fence);
        _dev.WaitFence(_s.Fence);
    }

    internal void Dispose()
    {
        for (int b = 0; b < _batches.Length; b++)
            if (_batches[b] is { } c) _dev.FreeCommandBuffer(c);
        _dev.FreeCommandBuffer(_entry);
        _dev.FreeCommandBuffer(_exit);
        _state.Unmap();
        _arena.Free();
        _state.Free();
        _hostIn.Free();
        _hostFinal.Free();
        _entryStage.Unmap();
        _entryStage.Free();
        _bodyGraph.Release();
    }
}
