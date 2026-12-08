using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// AVX2 Winograd schedule for layers with large transformed weights: tiles are taken in groups and each group
/// runs three parallel phases — input transforms into V[36][Tg][ic], the 36 GEMMs V[xi]·U[xi] through
/// <see cref="GemmSchedule.RunBatch"/> into M[36][Tg][oc16], then the output transforms with the usual epilogue.
/// <see cref="WinoTiles"/> keeps a block of T tiles in L2 and streams all of U (36·ic·oc floats) once per
/// block: at 256 → 256 channels a 6-tile block does 3 FLOP per byte of U and the GEMMs run from L3 at about half
/// the 1x1 conv rate. Here every U panel serves a whole group (Tg ≈ 100+ tiles) from L1 / L2 under the
/// cache-blocked GEMM schedule; V and M stay in L3. Same transforms and the same per-element k loop
/// (bias 0, k ascending, one FMA each) as <see cref="WinoTiles"/>: bit-identical outputs.
/// </summary>
internal static unsafe partial class Nhwc
{
    /// <summary>V + M of one group (floats): at least 2 M (8 MB, a share of the L3 the group's U also streams through)
    /// or U's own size, so a layer whose U outgrows the L3 streams it once per group of as many tiles as that buys;
    /// at most 4 M (16 MB of thread-local scratch).</summary>
    private const long WinoGroupMin = 2 << 20, WinoGroupMax = 4 << 20;

    /// <summary>Minimum U (36·ic·oc16 floats, 1 MB) for <see cref="WinogradBatched"/>: smaller U stays in L2 on the fused path.</summary>
    private const long WinoBatchedMinU = 1 << 18;

    /// <summary>SIMDONNX_NOWINOBATCH=1 = always the fused <see cref="WinoTiles"/> path (A/B; mutable for tests and the micro bench).</summary>
    internal static bool WinoBatch = Env.Flag("NOWINOBATCH") != "1";

    [ThreadStatic] internal static float[]? t_wbV, t_wbM, t_wbZero;

    /// <summary>
    /// The batched schedule applies: AVX2 (SSE measured 5-8% slower than its fused path; AVX-512 on a Zen 5 laptop mixed,
    /// -30% to +30% — its fused path keeps 64 KB blocks tuned there; NEON has its own <see cref="WinogradGrouped"/>), a thread budget to spread the phases over, U of at least 1 MB, oc at least
    /// ic / 2 (narrow outputs: the 9x-expanded V of a wide input costs more L3 traffic than U saves — 256 → 64 at
    /// 240x216 measured 2300 → 1960 GF/s) and at least 64 tiles. Measured on a 5800X (16 threads, direct-conv
    /// FLOPs, L3 evicted): 256 → 256 at 100x100 1965 → 2231 GF/s, 50x50 1563 → 1745, 25x25 918 → 1587,
    /// 512 → 512 at 50x50 1078 → 1982, 96 → 96 at 100x100 1242 → 1393; per phase at 100x100x256 (warm):
    /// input transform 0.53 ms, GEMMs 3.1 ms (≈ 950 GF/s), output transform 0.46 ms.
    /// Lone callers only (<see cref="Par.Shared"/>): with concurrent sessions the group's 8-16 MB of V / M per caller
    /// compete for the shared L3 and the fused path, whose blocks stay in L2, wins — layout-v4 at 4 concurrent callers
    /// measured 6.5 calls/s batched, 6.9 fused (base 6.9-7.0).
    /// </summary>
    internal static bool WinoBatchedFor(in WinoArgs a) =>
        WinoBatch && GemmSched && GemmSchedule.Current == GemmSchedule.Tier.Avx2
        && Par.Threads > 1 && !Par.Shared && 36L * a.Ic * a.Nb * Ob >= WinoBatchedMinU && 2 * a.Nb * Ob >= a.Ic && (a.Oh + 3) / 4 * a.Tw >= 64;

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void WinogradBatched(in WinoArgs a, float* dp, float* ap)
    {
        int ic = a.Ic, nb = a.Nb, tw = a.Tw, oh = a.Oh, ow = a.Ow, oc = a.Oc, n = nb * Ob;
        int nt = (oh + 3) / 4 * tw;
        long budget = Math.Min(WinoGroupMax, Math.Max(WinoGroupMin, 36L * ic * n));
        int tg = (int)Math.Min(nt, Math.Max(16, budget / (36L * (ic + n))));
        // near-equal groups
        int groups = (nt + tg - 1) / tg;
        tg = (nt + groups - 1) / groups;
        float* V = Pinned(ref t_wbV, 36 * tg * ic), M = Pinned(ref t_wbM, 36 * tg * n), zero = Pinned(ref t_wbZero, n + Ob);
        new Span<float>(zero, n + Ob).Clear();
        int threads = Par.Threads;
        WinoArgs ca = a;
        for (int g0 = 0; g0 < nt; g0 += tg)
        {
            int tn = Math.Min(tg, nt - g0), gBase = g0;
            int inChunk = Math.Max(1, tn / (threads * 4));
            Par.For(0, (tn + inChunk - 1) / inChunk, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (k) =>
            {
                float** dp6 = stackalloc float*[36];
                for (int t = k * inChunk, te = Math.Min(tn, t + inChunk); t < te; t++)
                {
                    int ty = (gBase + t) / tw, tx = (gBase + t) % tw;
                    int iy0 = ty * 4 - ca.PadT, ix0 = tx * 4 - ca.PadL;
                    for (int i = 0; i < 6; i++)
                    {
                        int r = SrcIdx(iy0 + i, ca.Ih, ca.Reflect);
                        for (int j = 0; j < 6; j++)
                        {
                            int c = SrcIdx(ix0 + j, ca.Iw, ca.Reflect);
                            dp6[i * 6 + j] = r < 0 || c < 0 ? ca.PadVec : ca.Src + ((long)r * ca.Iw + c) * ic;
                        }
                    }
                    InputTransform(dp6, ic, V + (long)t * ic, (long)tg * ic);
                }
            });
            GemmSchedule.RunBatch(V, (long)tg * ic, tn, ic, ca.U, (long)nb * ic * Ob, zero, nb, M, (long)tg * n, n, 36);
            int outChunk = Math.Max(1, tn / (threads * 4));
            Par.For(0, (tn + outChunk - 1) / outChunk, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (k) =>
            {
                float* tmp = stackalloc float[16 * Ob];
                int t0 = k * outChunk, cnt = Math.Min(outChunk, tn - t0);
                for (int blk = 0; blk < nb; blk++)
                    WinoOutput(M + (long)t0 * n + blk * Ob, (long)tg * n, n, cnt, gBase + t0, tw, oh, ow, oc, blk * Ob,
                        ca.Bias + blk * Ob, dp, ap, 0, ca.Act, tmp, true, false, ca.Ldo);
            });
        }
    }
}
