// Runtime index ops: topk, gather_el (GatherElements / ScatterElements), gather_ax (Gather), gathernd
// (GatherND / ScatterND), argmax, onehot. Every operand is in the logical layout; indices are integers carried as
// float32 (docs/decisions.md), so index buffers are always fp32. Each kernel is instantiated for half (_h) and
// float (_f) data; plans holding runtime integers run on the fp32-storage library (this MSL with half -> float),
// fp16 being exact only up to 2048. Negative indices count from the end, out-of-range ones are clamped (as the CPU
// kernels do).

static inline int ix_wrap(float v, int len)
{
    int i = int(v);
    if (i < 0) i += len;
    return clamp(i, 0, len - 1);
}

// ---- topk: indices of the k best of each row, best first, ties by the lower index ----
// One 256-thread threadgroup per row: radix select (4 x 8-bit passes) for the k-th key, compaction (keys above
// it, then the first `need` equal ones in index order), bitonic sort of kp (power of two >= k, <= 1024).
struct PcTopK { uint n, k, inner, kp, largest; };

static inline uint ix_key(float v, uint largest)
{
    if (isnan(v)) return 0u;
    uint b = as_type<uint>(v);
    uint k = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
    return largest != 0u ? k : ~k;
}

static inline bool ix_better(uint ka, uint ia, uint kb, uint ib) { return ka > kb || (ka == kb && ia < ib); }

template <typename T>
static inline void ix_topk(device const T* x, device float* o, constant PcTopK& p, uint tid, uint row,
    threadgroup atomic_uint* hist, threadgroup uint* sk, threadgroup uint* si, threadgroup uint* scan,
    threadgroup uint* st)
{
    // st[0] prefix, st[1] need, st[2] gt counter (atomic via hist reuse is avoided: a separate slot)
    uint outerI = row / p.inner, innerI = row % p.inner;
    uint base = outerI * p.n * p.inner + innerI;
    uint obase = outerI * p.k * p.inner + innerI;
    if (tid == 0u) { st[0] = 0u; st[1] = p.k; }
    uint mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = st[0];
        for (uint j = tid; j < p.n; j += 256u)
        {
            uint key = ix_key(float(x[base + j * p.inner]), p.largest);
            if ((key & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u)
        {
            uint need = st[1], cum = 0u;
            int b = 255;
            for (; b > 0; b--)
            {
                uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (cum + h >= need) break;
                cum += h;
            }
            st[1] = need - cum;
            st[0] = prefix | (uint(b) << uint(shift));
        }
        mask |= 255u << uint(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint T0 = st[0], need = st[1];

    uint chunk = (p.n + 255u) / 256u;
    uint j0 = min(tid * chunk, p.n), j1 = min(j0 + chunk, p.n);
    uint eq = 0u;
    for (uint j = j0; j < j1; j++)
        if (ix_key(float(x[base + j * p.inner]), p.largest) == T0) eq++;
    scan[tid] = eq;
    // the histogram slots are free now: slot 0 counts the keys above T0
    atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u)
    {
        uint acc = 0u;
        for (uint t = 0u; t < 256u; t++) { uint c = scan[t]; scan[t] = acc; acc += c; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eqRank = scan[tid];
    uint gtTotal = p.k - need;
    for (uint j = j0; j < j1; j++)
    {
        uint key = ix_key(float(x[base + j * p.inner]), p.largest);
        if (key > T0)
        {
            uint slot = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
            sk[slot] = key; si[slot] = j;
        }
        else if (key == T0)
        {
            if (eqRank < need) { sk[gtTotal + eqRank] = key; si[gtTotal + eqRank] = j; }
            eqRank++;
        }
    }
    for (uint t = p.k + tid; t < p.kp; t += 256u) { sk[t] = 0u; si[t] = 0xFFFFFFFFu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= p.kp; size <<= 1u)
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u)
        {
            for (uint i = tid; i < p.kp; i += 256u)
            {
                uint l = i ^ stride;
                if (l > i)
                {
                    bool desc = (i & size) == 0u;
                    uint ka = sk[i], ia = si[i], kb = sk[l], ib = si[l];
                    bool swp = desc ? ix_better(kb, ib, ka, ia) : ix_better(ka, ia, kb, ib);
                    if (swp) { sk[i] = kb; si[i] = ib; sk[l] = ka; si[l] = ia; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    for (uint t = tid; t < p.k; t += 256u) o[obase + t * p.inner] = float(si[t]);
}

#define IX_TOPK(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device float* o [[buffer(1)]], constant PcTopK& p [[buffer(2)]], \
    uint tid [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) \
{ \
    threadgroup atomic_uint hist[256]; \
    threadgroup uint sk[1024]; \
    threadgroup uint si[1024]; \
    threadgroup uint scan[256]; \
    threadgroup uint st[4]; \
    ix_topk<T>(x, o, p, tid, row, hist, sk, si, scan, st); \
}
IX_TOPK(topk_h, half)
IX_TOPK(topk_f, float)

// ---- gather_el: GatherElements (scatter = 0) / ScatterElements' scatter pass (scatter = 1, x = updates) ----
struct PcGatherEl { uint total, rank, axis, axisLen; uint sh[6]; uint st[6]; uint scatter; };

template <typename T>
static inline void ix_gather_el(device const T* x, device const float* idx, device T* o, constant PcGatherEl& p, uint i)
{
    if (i >= p.total) return;
    uint rem = i, off = 0u;
    for (int d = int(p.rank) - 1; d >= 0; d--)
    {
        uint c = rem % p.sh[d];
        rem /= p.sh[d];
        if (uint(d) == p.axis) c = uint(ix_wrap(idx[i], int(p.axisLen)));
        off += c * p.st[d];
    }
    if (p.scatter != 0u) o[off] = x[i];
    else o[i] = x[off];
}

#define IX_GATHER_EL(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device const float* idx [[buffer(1)]], device T* o [[buffer(2)]], \
    constant PcGatherEl& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) { ix_gather_el<T>(x, idx, o, p, gid); }
IX_GATHER_EL(gather_el_h, half)
IX_GATHER_EL(gather_el_f, float)

// ---- gather_ax: Gather along an axis ----
struct PcGatherAx { uint total, ni, inner, len; };

#define IX_GATHER_AX(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device const float* idx [[buffer(1)]], device T* o [[buffer(2)]], \
    constant PcGatherAx& p [[buffer(3)]], uint i [[thread_position_in_grid]]) \
{ \
    if (i >= p.total) return; \
    uint in_ = i % p.inner, t = i / p.inner; \
    uint j = t % p.ni, outer = t / p.ni; \
    o[i] = x[(outer * p.len + uint(ix_wrap(idx[j], int(p.len)))) * p.inner + in_]; \
}
IX_GATHER_AX(gather_ax_h, half)
IX_GATHER_AX(gather_ax_f, float)

// ---- gathernd: GatherND (scatter = 0) / ScatterND's scatter pass (scatter = 1, x = updates) ----
struct PcGatherNd { uint total, slice, m, perBatch, batchStride, scatter; uint z[6]; uint s[6]; };

template <typename T>
static inline void ix_gathernd(device const T* x, device const float* idx, device T* o, constant PcGatherNd& p, uint i)
{
    if (i >= p.total) return;
    uint t = i / p.slice, r = i % p.slice;
    uint off = (t / p.perBatch) * p.batchStride;
    for (uint k = 0u; k < p.m; k++) off += uint(ix_wrap(idx[t * p.m + k], int(p.z[k]))) * p.s[k];
    if (p.scatter != 0u) o[off + r] = x[i];
    else o[i] = x[off + r];
}

#define IX_GATHERND(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device const float* idx [[buffer(1)]], device T* o [[buffer(2)]], \
    constant PcGatherNd& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) { ix_gathernd<T>(x, idx, o, p, gid); }
IX_GATHERND(gathernd_h, half)
IX_GATHERND(gathernd_f, float)

// ---- argmax: ArgMax / ArgMin along an axis, one thread per output row ----
struct PcArgMax { uint rows, n, inner, isMax, selectLast; };

#define IX_ARGMAX(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device float* o [[buffer(1)]], constant PcArgMax& p [[buffer(2)]], \
    uint r [[thread_position_in_grid]]) \
{ \
    if (r >= p.rows) return; \
    uint outer = r / p.inner, in_ = r % p.inner; \
    uint b = outer * p.n * p.inner + in_; \
    float best = float(x[b]); \
    uint bi = 0u; \
    for (uint j = 1u; j < p.n; j++) \
    { \
        float v = float(x[b + j * p.inner]); \
        bool bt = p.isMax != 0u ? (p.selectLast != 0u ? v >= best : v > best) \
                                : (p.selectLast != 0u ? v <= best : v < best); \
        if (bt || (isnan(best) && !isnan(v))) { best = v; bi = j; } \
    } \
    o[r] = float(bi); \
}
IX_ARGMAX(argmax_h, half)
IX_ARGMAX(argmax_f, float)

// ---- onehot: o[outer, d, inner] = idx[outer, inner] (wrapped) == d ? on : off ----
struct PcOneHot { uint total, depth, inner; float off, on; };

#define IX_ONEHOT(NAME, T) \
kernel void NAME(device const float* idx [[buffer(0)]], device T* o [[buffer(1)]], constant PcOneHot& p [[buffer(2)]], \
    uint i [[thread_position_in_grid]]) \
{ \
    if (i >= p.total) return; \
    uint in_ = i % p.inner, t = i / p.inner; \
    uint d = t % p.depth, outer = t / p.depth; \
    int v = int(idx[outer * p.inner + in_]); \
    if (v < 0) v += int(p.depth); \
    o[i] = T(v == int(d) ? p.on : p.off); \
}
IX_ONEHOT(onehot_h, half)
IX_ONEHOT(onehot_f, float)
