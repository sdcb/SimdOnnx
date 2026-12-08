using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>Per-call operands of a dense GEMM through the NHWC conv micro-kernels:
/// dst[M,N] = act(A[M,K]·W + bias (+ add)), A rows contiguous (stride K), dst / add rows stride N,
/// W packed [N/16][K][16] (<see cref="Nhwc.Pack"/> of a 1x1 conv, <see cref="Nhwc.PackGemm"/>).</summary>
internal readonly unsafe struct GemmArgs(float* a, int m, int k, float* w, float* bias, int nb,
    float* dst, int n, float* add, ActivationKind act)
{
    public readonly float* A = a, W = w, Bias = bias, Dst = dst, Add = add;
    public readonly int M = m, K = k, Nb = nb, N = n;
    public readonly ActivationKind Act = act;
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
        public readonly int Mr, U, Mt, Nu, Kc, Nk, Mcs, Gm, Gn;

        public Plan(Tier tier, int m, int k, int nb, int n, int threads)
        {
            Tier = tier;
            Mr = tier switch { Tier.Avx512 => Nhwc.Tile5, Tier.Packed => Nhwc.PkTile, _ => Nhwc.Tile };
            U = tier == Tier.Avx512 ? 2 : 1;
            Mt = (m + Mr - 1) / Mr;
            Nu = (nb + U - 1) / U;
            // the WASM tier has no accumulate kernel: K stays whole
            int kcMax = tier == Tier.Packed ? int.MaxValue : PanelBytes / (U * Nhwc.Ob * 4);
            Nk = (k + kcMax - 1) / kcMax;
            if (Nk < 1) Nk = 1;
            Kc = (k + Nk - 1) / Nk;
            long work = (long)m * n * k / 64;
            int p = work < 32768 ? 1 : threads;
            (Gm, Gn) = Grid(Mt, Nu, Mr, U * Nhwc.Ob, m, n, p);
            // per sub-block pixel: kc activations, plus (when K is blocked) the task's N slice of partial
            // sums that every K block reloads
            long perPx = Kc + (Nk > 1 ? (long)((Nu + Gn - 1) / Gn) * U * Nhwc.Ob : 0);
            Mcs = (int)Math.Max(1, ABytes / (Mr * perPx * 4));
        }

        public int Tasks => Gm * Gn;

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

    /// <summary>Runs dst = act(a·W + bias (+ add)) when a SIMD tier is active; false = caller's fallback.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static bool TryRun(ReadOnlySpan<float> a, int m, int k, Span<float> dst, int n,
        NhwcConvPlan kp, ReadOnlySpan<float> add, ActivationKind act)
    {
        Tier tier = Current;
        if (tier == Tier.None || m <= 0) return false;
        fixed (float* ap = a, dp = dst, adp = add, wp = kp.W, bp = kp.Bias)
        {
            if (ap == dp) return false;   // never in place (inputs of other N units would be overwritten)
            var g = new GemmArgs(ap, m, k, wp, bp, kp.Blocks, dp, n, add.IsEmpty ? null : adp, act);
            var plan = new Plan(tier, m, k, kp.Blocks, n, Par.Threads);
            if (plan.Tasks == 1) RunTask(g, plan, 0, 0);
            else Par.For(0, plan.Tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) => RunTask(g, plan, t / plan.Gn, t % plan.Gn));
        }
        return true;
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void RunTask(in GemmArgs g, in Plan p, int im, int jn)
    {
        int t0 = (int)((long)p.Mt * im / p.Gm), t1 = (int)((long)p.Mt * (im + 1) / p.Gm);
        int u0 = (int)((long)p.Nu * jn / p.Gn), u1 = (int)((long)p.Nu * (jn + 1) / p.Gn);
        for (int ms = t0; ms < t1; ms += p.Mcs)
        {
            int me = Math.Min(t1, ms + p.Mcs);
            for (int kb = 0; kb < p.Nk; kb++)
            {
                int k0 = kb * p.Kc, kl = Math.Min(p.Kc, g.K - k0);
                bool first = kb == 0, last = kb == p.Nk - 1;
                for (int u = u0; u < u1; u++)
                {
                    int blk = u * p.U;
                    switch (p.Tier)
                    {
                        case Tier.Avx2: Nhwc.GStripAvx(g, ms, me, blk, k0, kl, first, last); break;
                        case Tier.Avx512: Nhwc.GStrip512(g, ms, me, blk, k0, kl, first, last); break;
                        case Tier.Sse: Nhwc.GStripSse(g, ms, me, blk, k0, kl, first, last); break;
                        case Tier.Neon: Nhwc.GStripNeon(g, ms, me, blk, k0, kl, first, last); break;
                        case Tier.Packed: Nhwc.GStripPk(g, ms, me, blk); break;
                    }
                }
            }
        }
    }
}
