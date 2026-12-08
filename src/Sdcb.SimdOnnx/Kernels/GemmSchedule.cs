using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>Per-call operands of a dense GEMM through the NHWC conv micro-kernels:
/// dst[M,N] = act(A[M,K]·W + bias (+ add)), A rows contiguous (stride K), dst / add rows stride N,
/// W packed [N/16][K][16] (<see cref="Nhwc.Pack"/> of a 1x1 conv, <see cref="Nhwc.PackGemm"/>).
/// Segmented A (<see cref="Segs"/> &gt; 0, <see cref="A"/> null): A = [A_0 | A_1 | ...] along K, segment s
/// dense [M, SegK[s]] at SegA[s] — a channel concat read in place (<see cref="ConvP.ConcatIn"/>).</summary>
internal readonly unsafe struct GemmArgs(float* a, int m, int k, float* w, float* bias, int nb,
    float* dst, int n, float* add, ActivationKind act, float** segA = null, int* segK = null, int segs = 0, float* post = null,
    ConvGather* conv = null)
{
    /// <summary>Null, or the implicit im2col of a KxK conv (<see cref="A"/> null): row m = output pixel m, k = (tap, channel).</summary>
    public readonly ConvGather* Conv = conv;
    public readonly float* A = a, W = w, Bias = bias, Dst = dst, Add = add;
    /// <summary>Null, or [M, N] summed after the activation (<see cref="ConvP.PostAdd"/>), per finished M sub-block.</summary>
    public readonly float* Post = post;
    public readonly int M = m, K = k, Nb = nb, N = n;
    public readonly ActivationKind Act = act;
    public readonly float** SegA = segA;
    public readonly int* SegK = segK;
    public readonly int Segs = segs;

    /// <summary>ptrs[i] = full-K row m0 + min(i, rows - 1) of A (tail tiles); a segmented A gathers the rows
    /// into thread-local scratch first.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public void TailRows(float** ptrs, int mr, long m0, int rows)
    {
        if (Conv != null)
        {
            float* c = Nhwc.Pinned(ref GemmSchedule.t_rows, rows * K);
            for (int r = 0; r < rows; r++) Conv->Row(m0 + r, 0, K, c + (long)r * K);
            for (int i = 0; i < mr; i++) ptrs[i] = c + (long)Math.Min(i, rows - 1) * K;
            return;
        }
        if (Segs == 0)
        {
            for (int i = 0; i < mr; i++) ptrs[i] = A + (m0 + Math.Min(i, rows - 1)) * K;
            return;
        }
        float* s = Nhwc.Pinned(ref GemmSchedule.t_rows, rows * K);
        for (int r = 0; r < rows; r++)
        {
            float* d = s + (long)r * K;
            for (int j = 0; j < Segs; j++)
            {
                int kj = SegK[j];
                Buffer.MemoryCopy(SegA[j] + (m0 + r) * kj, d, kj * 4L, kj * 4L);
                d += kj;
            }
        }
        for (int i = 0; i < mr; i++) ptrs[i] = s + (long)Math.Min(i, rows - 1) * K;
    }
}

/// <summary>
/// Implicit im2col of a dense KxK NHWC conv for <see cref="GemmSchedule"/>: GEMM row m = output pixel m of
/// [batch, oh, ow], column k = tap (ky, kx) · ic + channel — the order of the packed weights
/// ([nb][kh·kw·ic][16], <see cref="Nhwc.Pack"/>) and of the direct conv's k loop. Rm / Cm are the
/// conv's tap maps (<see cref="Nhwc.Map"/>: source row / column or -1 for constant pad).
/// </summary>
internal readonly unsafe struct ConvGather(float* src, int* rm, int* cm, float* padVec, int iw, int ic, int kh, int kw,
    int oh, int ow, long inImg)
{
    public readonly float* Src = src, PadVec = padVec;
    public readonly int* Rm = rm, Cm = cm;
    public readonly int Iw = iw, Ic = ic, Kh = kh, Kw = kw, Oh = oh, Ow = ow;
    public readonly long InImg = inImg;

    /// <summary>d[0..kl) = columns [k0, k0 + kl) of row m.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public void Row(long m, int k0, int kl, float* d)
    {
        int ic = Ic, kw = Kw, plane = Oh * Ow;
        int b = (int)(m / plane), r = (int)(m - (long)b * plane), y = r / Ow, x = r - y * Ow;
        float* img = Src + b * InImg;
        int* rm = Rm + y * Kh, cm = Cm + x * kw;
        int t = k0 / ic, c = k0 - t * ic;
        while (kl > 0)
        {
            int ky = t / kw, kx = t - ky * kw, sr = rm[ky], sc = cm[kx];
            int len = Math.Min(ic - c, kl);
            float* s = sr < 0 || sc < 0 ? PadVec + c : img + ((long)sr * Iw + sc) * ic + c;
            if (len >= 16) Buffer.MemoryCopy(s, d, len * 4L, len * 4L);
            else for (int i = 0; i < len; i++) d[i] = s[i];
            d += len;
            kl -= len;
            t++;
            c = 0;
        }
    }
}

/// <summary>
/// Shared scheduler of the dense 1x1 conv (stride 1, pad 0, batch folded into M) and constant-B
/// Gemm for every SIMD tier: a GotoBLAS-style blocking of M = pixels, N = output channels and K.
/// <list type="bullet">
/// <item>Task grid: gm × gn tasks over (M tiles, N units), gm·gn ≤ the thread budget, picked per call
/// from cheap arithmetic: least critical-path work (tiles × units of the largest task), then least
/// L3 traffic (each task streams its K × N-slice of weights and its M-slice × K of activations, so
/// large-N / small-M shapes split N — every thread then reads mostly its own slice of the weights —
/// and large-M shapes split M).</item>
/// <item>Inside a task: M sub-blocks of <c>mcs</c> tiles whose activations (mcs·MR × kc floats) and,
/// when K is blocked, partial sums (mcs·MR × the task's N slice) fit <see cref="ABytes"/> and stay in
/// L2 across the task's N units and K blocks; per (K block, unit) the weight micro-panel (kc × 16·U
/// floats, ≤ <see cref="PanelBytes"/>) stays in L1 across the sub-block's tiles. Loop order per task:
/// M sub-block, K block, N unit, tile.</item>
/// <item>K blocking: K is cut into ⌈K / kcMax⌉ near-equal blocks; full tiles accumulate into dst
/// (bias-initialized on the first block, residual + activation on the last). An fp32 partial sum
/// stored and reloaded is the same value the register held, and every element still sums bias, then
/// k ascending, one FMA each — so results are bit-identical to the unblocked kernels. Tiles with a
/// row or lane tail run the whole K once (old kernels, scratch epilogue).</item>
/// </list>
/// Cache sizes are not queryable portably in .NET: the budgets are conservative constants that fit
/// the smallest per-core caches of the targets (32 KiB L1d, 256-512 KiB L2, both possibly shared by
/// two SMT threads) rather than tuned to one machine. SIMDONNX_NOGEMMSCHED=1 restores the old
/// per-row / row-group scheduling (<see cref="Nhwc.GemmSched"/>, A/B only).
/// </summary>
internal static unsafe class GemmSchedule
{
    internal enum Tier { None, Avx512, Avx2, Sse, Neon, Packed }

    /// <summary>Weight micro-panel budget (kc × 16·U floats): half of a 32 KiB L1d.</summary>
    internal const int PanelBytes = 16 << 10;

    /// <summary>L2 budget of one M sub-block: mcs·MR pixels × (kc activations + the task's N slice of
    /// partial sums when K is blocked). 64 KiB measured best on a Zen 3 (32 / 64 / 96 / 128 KiB swept,
    /// 16 threads, cold caches): two SMT threads share one 512 KiB L2 with their weight streams; 256 KiB
    /// L2 cores still fit it.</summary>
    internal const int ABytes = 64 << 10;

    /// <summary>The tier the NHWC kernels run on (same precedence as their own dispatch), None = Vector fallback.</summary>
    internal static Tier Current =>
        Nhwc.UseAvx512 ? Tier.Avx512 : Nhwc.UseAvx ? Tier.Avx2 : Nhwc.UseNeon ? Tier.Neon
        : Nhwc.UsePacked ? Tier.Packed : Nhwc.UseSse ? Tier.Sse : Tier.None;

    /// <summary>Block sizes and task grid of one call.</summary>
    internal readonly struct Plan
    {
        public readonly Tier Tier;
        public readonly int Mr, U, Mt, Nu, Kc, Nk, Mcs, Gm, Gn, KcMax;
        /// <summary>Slices per grid M range (≤ <see cref="MSplit"/>, each at least one M sub-block).</summary>
        public readonly int Ms;

        /// <summary><paramref name="segK"/> (segmented A): every segment is cut into K blocks of its own.</summary>
        public Plan(Tier tier, int m, int k, int nb, int n, int threads, int* segK = null, int segs = 0)
        {
            Tier = tier;
            Mr = tier switch { Tier.Avx512 => Nhwc.Tile5, Tier.Packed => Nhwc.PkTile, _ => Nhwc.Tile };
            U = tier == Tier.Avx512 ? 2 : 1;
            Mt = (m + Mr - 1) / Mr;
            Nu = (nb + U - 1) / U;
            // the WASM tier has no accumulate kernel: K stays whole
            int kcMax = KcMax = tier == Tier.Packed ? int.MaxValue : PanelBytes / (U * Nhwc.Ob * 4);
            if (segs == 0)
            {
                Nk = (k + kcMax - 1) / kcMax;
                if (Nk < 1) Nk = 1;
                Kc = (k + Nk - 1) / Nk;
            }
            else
            {
                Nk = Kc = 0;
                for (int s = 0; s < segs; s++)
                {
                    (int nks, int kcs) = SegBlocks(segK[s], kcMax);
                    Nk += nks;
                    Kc = Math.Max(Kc, kcs);
                }
            }
            long work = (long)m * n * k / 64;
            int p = work < 32768 ? 1 : threads;
            (Gm, Gn) = Grid(Mt, Nu, Mr, U * Nhwc.Ob, m, n, p);
            // per sub-block pixel: kc activations, plus (when K is blocked) the task's N slice of partial
            // sums that every K block reloads
            long perPx = Kc + (Nk > 1 ? (long)((Nu + Gn - 1) / Gn) * U * Nhwc.Ob : 0);
            Mcs = (int)Math.Max(1, ABytes / (Mr * perPx * 4));
            Ms = Gm * Gn > 1 ? Math.Max(1, Math.Min(MSplit, Mt / Gm / Mcs)) : 1;
        }

        /// <summary>Tasks: the gm × gn grid with every M range cut into <see cref="Ms"/> slices, claimed one at a time.</summary>
        public int Tasks => Gm * Gn * Ms;

        /// <summary>K blocks of one A segment: ⌈ks / kcMax⌉ near-equal blocks.</summary>
        internal static (int nk, int kc) SegBlocks(int ks, int kcMax)
        {
            int nk = Math.Max(1, (ks + kcMax - 1) / kcMax);
            return (nk, (ks + nk - 1) / nk);
        }

        /// <summary>gm × gn ≤ p tasks minimizing the largest task's work (⌈Mt/gm⌉·MR px × ⌈Nu/gn⌉·NR oc
        /// MACs per k; idle threads show up as a larger task) plus 2 MAC-equivalents per float each
        /// thread streams per k (its share of gm·N weights + gn·M activations).</summary>
        internal static (int, int) Grid(int mt, int nu, int mr, int nr, int m, int n, int p)
        {
            if (p <= 1) return (1, 1);
            int bm = 1, bn = 1;
            long best = long.MaxValue;
            for (int gn = 1, gnMax = Math.Min(nu, p); gn <= gnMax; gn++)
            {
                int gm = Math.Min(mt, p / gn);
                long crit = (long)((mt + gm - 1) / gm) * mr * ((nu + gn - 1) / gn) * nr;
                long cost = crit + 2 * ((long)gm * n + (long)gn * m) / (gm * gn);
                if (cost < best) { best = cost; bm = gm; bn = gn; }
            }
            return (bm, bn);
        }
    }

    /// <summary>
    /// Each grid M range is cut into up to this many slices that threads claim on demand (<see cref="ForkJoin"/>). With
    /// exactly one task per thread a thread sharing its core with another busy one (Windows readily pairs SMT siblings
    /// below the full thread count), or one preempted, finishes last and the call waits for it: 16-thread 1x1 convs on
    /// a 5800X measured 650-800 GF/s that way, 850-920 with 8 slices (4: a little less, 16: no better).
    /// A slice still spans whole M sub-blocks, so the blocking inside it is unchanged; its cost is one more pass over
    /// the task's weight slice per slice (from L2 / L3).
    /// </summary>
    internal const int MSplit = 8;

    /// <summary>GEMMs of a <see cref="RunBatch"/> each get a grid for about this many threads per thread / count.</summary>
    private const int BatchOversubscribe = 4;
    [ThreadStatic] internal static float[]? t_rows, t_pack;

    /// <summary>A segmented A (<see cref="TryRunSegments"/>) runs on this tier: every tier with an accumulate
    /// kernel (the WASM tier keeps K whole, the Vector fallback has no schedule).</summary>
    internal static bool SegmentsSupported => Nhwc.GemmSched && Current is Tier.Avx512 or Tier.Avx2 or Tier.Sse or Tier.Neon;

    /// <summary>
    /// dst = act([A_0 | A_1 | ...]·W + bias (+ add)) with A_s dense [m, segK[s]] at segA[s]: the K blocks follow
    /// the segments, so a channel concat feeding a 1x1 conv is read in place. Bit-identical to
    /// <see cref="TryRun"/> over the materialized A (same per-element op order). False = caller's fallback.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static bool TryRunSegments(float** segA, int* segK, int segs, int m, Span<float> dst, int n,
        NhwcConvPlan kp, ReadOnlySpan<float> add, ActivationKind act, ReadOnlySpan<float> post = default)
    {
        if (!SegmentsSupported || m <= 0 || segs <= 0) return false;
        int k = 0;
        for (int s = 0; s < segs; s++)
        {
            if (segK[s] <= 0) return false;
            k += segK[s];
        }
        if (!post.IsEmpty && post.Length < (long)m * n) return false;
        fixed (float* dp = dst, adp = add, wp = kp.W, bp = kp.Bias, pp = post)
        {
            for (int s = 0; s < segs; s++) if (segA[s] == dp) return false;
            if (!post.IsEmpty && pp == dp) return false;
            var g = new GemmArgs(null, m, k, wp, bp, kp.Blocks, dp, n, add.IsEmpty ? null : adp, act, segA, segK, segs,
                post.IsEmpty ? null : pp);
            var plan = new Plan(Current, m, k, kp.Blocks, n, Par.Threads, segK, segs);
            if (plan.Tasks == 1) RunTask(g, plan, 0, 0);
            else Par.For(0, plan.Tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) => RunTask(g, plan, t / plan.Gn, t % plan.Gn));
        }
        return true;
    }

    /// <summary>The implicit-GEMM KxK conv (<see cref="RunConv"/>) runs on this tier: AVX2 (SSE measured no gain over
    /// its row kernels; AVX-512 keeps Dense512, NEON its own). SIMDONNX_NOCONVGEMM=1 = direct row kernels (A/B; mutable for tests).</summary>
    internal static bool ConvSupported => Nhwc.GemmSched && ConvGemm && Current == Tier.Avx2;
    internal static bool ConvGemm = Env.Flag("NOCONVGEMM") != "1";

    /// <summary>
    /// dst = act(conv(src) + bias (+ add)) for a dense KxK conv as a GEMM over the implicit im2col <paramref name="cg"/>:
    /// M = batch·oh·ow pixels, K = kh·kw·ic, weights the direct conv's panels. Same per-element op order as the direct
    /// conv (bias, then k ascending, one FMA each; constant-pad taps read the pad vector): bit-identical.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void RunConv(ConvGather cg, int m, int k, float* w, float* bias, int nb, float* dst, int n, float* add, ActivationKind act)
    {
        ConvGather* cp = &cg;
        var g = new GemmArgs(null, m, k, w, bias, nb, dst, n, add, act, conv: cp);
        var plan = new Plan(Current, m, k, nb, n, Par.Threads);
        if (plan.Tasks == 1) RunTask(g, plan, 0, 0);
        else Par.For(0, plan.Tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) => RunTask(g, plan, t / plan.Gn, t % plan.Gn));
    }

    /// <summary>Runs dst = act(a·W + bias (+ add)) when a SIMD tier is active; false = caller's fallback.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static bool TryRun(ReadOnlySpan<float> a, int m, int k, Span<float> dst, int n,
        NhwcConvPlan kp, ReadOnlySpan<float> add, ActivationKind act, ReadOnlySpan<float> post = default)
    {
        if (Current == Tier.None || m <= 0) return false;
        if (!post.IsEmpty && post.Length < (long)m * n) return false;
        fixed (float* ap = a, dp = dst, adp = add, wp = kp.W, bp = kp.Bias, pp = post)
            return TryRunRaw(ap, m, k, wp, bp, kp.Blocks, dp, n, add.IsEmpty ? null : adp, act, post.IsEmpty ? null : pp);
    }

    /// <summary><see cref="TryRun"/> over raw operands: <paramref name="w"/> packed [nb][K][16], <paramref name="bias"/> nb·16 floats,
    /// <paramref name="add"/> null or [M, N].</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static bool TryRunRaw(float* a, int m, int k, float* w, float* bias, int nb, float* dst, int n, float* add, ActivationKind act,
        float* post = null)
    {
        Tier tier = Current;
        if (tier == Tier.None || m <= 0) return false;
        if (a == dst || (post != null && post == dst)) return false;   // never in place (inputs of other N units would be overwritten)
        var g = new GemmArgs(a, m, k, w, bias, nb, dst, n, add, act, post: post);
        var plan = new Plan(tier, m, k, nb, n, Par.Threads);
        if (plan.Tasks == 1) RunTask(g, plan, 0, 0);
        else Par.For(0, plan.Tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) => RunTask(g, plan, t / plan.Gn, t % plan.Gn));
        return true;
    }

    /// <summary>
    /// <paramref name="count"/> independent GEMMs dst_b = a_b·W_b + bias (no activation): a_b = a + b·strideA ([m, k],
    /// rows k apart), W_b = w + b·strideW (packed [nb][k][16]), dst_b = dst + b·strideD ([m, n]). One task list over
    /// all of them: each GEMM gets a grid for about 4·threads / count threads, so the batch keeps every thread
    /// busy without splitting the small GEMMs finer than the blocking needs. Caller guarantees a tier with an
    /// accumulate kernel (<see cref="SegmentsSupported"/>).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void RunBatch(float* a, long strideA, int m, int k, float* w, long strideW, float* bias, int nb,
        float* dst, long strideD, int n, int count)
    {
        int threads = Par.Threads;
        var plan = new Plan(Current, m, k, nb, n, Math.Max(1, (BatchOversubscribe * threads + count - 1) / count));
        int per = plan.Tasks;
        Par.For(0, count * per, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
        {
            int b = t / per, r = t % per;
            var g = new GemmArgs(a + b * strideA, m, k, w + b * strideW, bias, nb, dst + b * strideD, n, null, ActivationKind.None);
            RunTask(g, plan, r / plan.Gn, r % plan.Gn);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void RunTask(in GemmArgs g, in Plan p, int q, int jn)
    {
        int im = q / p.Ms, sub = q % p.Ms;
        int a0 = (int)((long)p.Mt * im / p.Gm), a1 = (int)((long)p.Mt * (im + 1) / p.Gm);
        int t0 = a0 + (int)((long)(a1 - a0) * sub / p.Ms), t1 = a0 + (int)((long)(a1 - a0) * (sub + 1) / p.Ms);
        int u0 = (int)((long)p.Nu * jn / p.Gn), u1 = (int)((long)p.Nu * (jn + 1) / p.Gn);
        for (int ms = t0; ms < t1; ms += p.Mcs)
        {
            int me = Math.Min(t1, ms + p.Mcs);
            if (g.Conv != null)
            {
                // pack the sub-block's rows of each K block once (L2-sized by Mcs), shared by the task's N units
                int r0 = ms * p.Mr, r1 = Math.Min(g.M, me * p.Mr);
                float* pk = Nhwc.Pinned(ref t_pack, (r1 - r0) * p.Kc);
                for (int kb = 0; kb < p.Nk; kb++)
                {
                    int k0 = kb * p.Kc, kl = Math.Min(p.Kc, g.K - k0);
                    for (int r = r0; r < r1; r++) g.Conv->Row(r, k0, kl, pk + (long)(r - r0) * kl);
                    Units(g, p, ms, me, u0, u1, k0, kl, kb == 0, kb == p.Nk - 1, pk - (long)r0 * kl, kl);
                }
                if (g.Post != null) PostBlock(g, p, ms, me, u0, u1);
                continue;
            }
            if (g.Segs == 0)
            {
                for (int kb = 0; kb < p.Nk; kb++)
                {
                    int k0 = kb * p.Kc, kl = Math.Min(p.Kc, g.K - k0);
                    Units(g, p, ms, me, u0, u1, k0, kl, kb == 0, kb == p.Nk - 1, g.A + k0, g.K);
                }
                if (g.Post != null) PostBlock(g, p, ms, me, u0, u1);
                continue;
            }
            // segmented A: K blocks within each segment (row stride = the segment's width)
            for (int s = 0, kb = 0, ks0 = 0; s < g.Segs; ks0 += g.SegK[s], s++)
            {
                int ks = g.SegK[s];
                (int nks, int kcs) = Plan.SegBlocks(ks, p.KcMax);
                for (int j = 0; j < nks; j++, kb++)
                {
                    int c0 = j * kcs, kl = Math.Min(kcs, ks - c0);
                    Units(g, p, ms, me, u0, u1, ks0 + c0, kl, kb == 0, kb == p.Nk - 1, g.SegA[s] + c0, ks);
                }
            }
            if (g.Post != null) PostBlock(g, p, ms, me, u0, u1);
        }
    }

    /// <summary>
    /// dst += post over the finished block: tiles [ms, me) × units [u0, u1) (every K block done, activation applied).
    /// The block was just written (L2-resident by construction), so the residual costs one read of post instead of
    /// a separate pass over dst. The same single fp32 add per element as a separate Add node: bit-identical.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void PostBlock(in GemmArgs g, in Plan p, int ms, int me, int u0, int u1)
    {
        int r0 = ms * p.Mr, r1 = Math.Min(g.M, me * p.Mr);
        int c0 = u0 * p.U * Nhwc.Ob, c1 = Math.Min(g.N, u1 * p.U * Nhwc.Ob), w = c1 - c0, vl = System.Numerics.Vector<float>.Count;
        for (int r = r0; r < r1; r++)
        {
            float* d = g.Dst + (long)r * g.N + c0, s = g.Post + (long)r * g.N + c0;
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
                for (; i + vl <= w; i += vl)
                    Unsafe.WriteUnaligned(d + i, Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(d + i)
                        + Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(s + i));
            for (; i < w; i++) d[i] += s[i];
        }
    }

    /// <summary>N units [u0, u1) of M sub-block [ms, me) for K block [k0, k0 + kl), its A columns at
    /// <paramref name="ak"/> (row 0) with row stride <paramref name="lda"/>.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Units(in GemmArgs g, in Plan p, int ms, int me, int u0, int u1, int k0, int kl, bool first, bool last,
        float* ak, long lda)
    {
        for (int u = u0; u < u1; u++)
        {
            int blk = u * p.U;
            switch (p.Tier)
            {
                case Tier.Avx2: Nhwc.GStripAvx(g, ms, me, blk, k0, kl, first, last, ak, lda); break;
                case Tier.Avx512: Nhwc.GStrip512(g, ms, me, blk, k0, kl, first, last, ak, lda); break;
                case Tier.Sse: Nhwc.GStripSse(g, ms, me, blk, k0, kl, first, last, ak, lda); break;
                case Tier.Neon: Nhwc.GStripNeon(g, ms, me, blk, k0, kl, first, last, ak, lda); break;
                case Tier.Packed: Nhwc.GStripPk(g, ms, me, blk); break;
            }
        }
    }
}
