// Loop bookkeeping kernels (see docs/decisions.md, "Loop and If"). Storage is half by default (fp32 math); the
// fp32-storage library build redefines half as float.

// dst[dOff + i] = src[sOff + i] for i < n, only while the loop is alive (state[0] != 0); always = 1 copies regardless
// (loop entry, host-written values).
struct PcLoopCopy { uint n, sOff, dOff, always; };
kernel void loopcopy(device const half* src [[buffer(0)]],
                     device half* dst [[buffer(1)]],
                     device const float* state [[buffer(2)]],
                     constant PcLoopCopy& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    if (p.always == 0u && state[0] == 0.0f) return;
    dst[p.dOff + gid] = src[p.sOff + gid];
}

// state = [alive, trips]: an executed iteration counts, and the loop stays alive while the body's condition holds
// (hasCond = 0: a counted loop, the host decides).
struct PcLoopGate { uint condOff, hasCond; };
kernel void loopgate(device const half* cond [[buffer(0)]],
                     device float* state [[buffer(1)]],
                     constant PcLoopGate& p [[buffer(2)]],
                     uint gid [[thread_position_in_grid]])
{
    if (gid != 0) return;
    if (state[0] == 0.0f) return;
    state[1] += 1.0f;
    if (p.hasCond != 0u && float(cond[p.condOff]) == 0.0f) state[0] = 0.0f;
}
