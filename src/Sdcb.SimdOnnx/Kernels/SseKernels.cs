using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

using V4 = System.Runtime.Intrinsics.Vector128<float>;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>x64 SSE / SSE4.2 versions of non-conv ops that have AVX2 / NEON / PackedSimd kernels.</summary>
internal static unsafe class SseKernels
{
    /// <summary>Row-wise LayerNorm over the last axis (c); rows split across threads in groups.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void LayerNorm(ReadOnlySpan<float> x, int rows, int c,
        ReadOnlySpan<float> w, ReadOnlySpan<float> b, Span<float> dst, float eps)
    {
        int per = Math.Max(1, 16384 / c), tasks = (rows + per - 1) / per;
        fixed (float* xp0 = x, wp0 = w, bp0 = b, dp0 = dst)
        {
            float* xp = xp0, wp = wp0, bp = bp0, dp = dp0;
            Par.For(0, tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
            {
                for (int r = t * per, re = Math.Min(rows, r + per); r < re; r++)
                    LayerNormRow(xp + (long)r * c, dp + (long)r * c, c, wp, bp, eps);
            });
        }
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void LayerNormRow(float* xr, float* dr, int c, float* wp, float* bp, float eps)
    {
        V4 sum = V4.Zero, sq = V4.Zero;
        int i = 0;
        for (; i + 4 <= c; i += 4)
        {
            V4 v = Sse.LoadVector128(xr + i);
            sum = Sse.Add(sum, v);
            sq = Sse.Add(sq, Sse.Multiply(v, v));
        }
        float s = Vector128.Sum(sum), ss = Vector128.Sum(sq);
        for (; i < c; i++) { float v = xr[i]; s += v; ss += v * v; }
        float mean = s / c;
        float inv = 1f / MathF.Sqrt(MathF.Max(ss / c - mean * mean, 0f) + eps);
        V4 vm = Vector128.Create(mean), vi = Vector128.Create(inv);
        for (i = 0; i + 4 <= c; i += 4)
        {
            V4 t = Sse.Subtract(Sse.LoadVector128(xr + i), vm);
            V4 g = Sse.Multiply(vi, Sse.LoadVector128(wp + i));
            Sse.Store(dr + i, Sse.Add(Sse.LoadVector128(bp + i), Sse.Multiply(t, g)));
        }
        for (; i < c; i++) dr[i] = (xr[i] - mean) * inv * wp[i] + bp[i];
    }

    /// <summary>
    /// Row-major GEMM dst[M, N] = A[M, K] · B[K, N] (+ bias[N]) on x64 SSE: 4 rows × 8 cols
    /// register-blocked (8 accumulators, zero bounds checks, 2× B reuse over 4×4).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void GemmKN(ReadOnlySpan<float> a, int M, int K,
        ReadOnlySpan<float> b, int N, ReadOnlySpan<float> bias, Span<float> dst)
    {
        bool hasBias = !bias.IsEmpty;
        fixed (float* ap = a, bp = b, bip = bias, dp = dst)
        {
            int m0 = 0;
            for (; m0 + 4 <= M; m0 += 4)
            {
                float* a0 = ap + (long)m0 * K;
                float* a1 = a0 + K, a2 = a1 + K, a3 = a2 + K;
                float* d0 = dp + (long)m0 * N;
                float* d1 = d0 + N, d2 = d1 + N, d3 = d2 + N;
                int n0 = 0;
                for (; n0 + 8 <= N; n0 += 8)
                {
                    V4 c00 = hasBias ? Sse.LoadVector128(bip + n0) : V4.Zero;
                    V4 c01 = hasBias ? Sse.LoadVector128(bip + n0 + 4) : V4.Zero;
                    V4 c10 = c00, c20 = c00, c30 = c00;
                    V4 c11 = c01, c21 = c01, c31 = c01;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N)
                    {
                        V4 b0 = Sse.LoadVector128(bk), b1 = Sse.LoadVector128(bk + 4);
                        V4 v = Vector128.Create(a0[k]);
                        c00 = Sse.Add(c00, Sse.Multiply(v, b0)); c01 = Sse.Add(c01, Sse.Multiply(v, b1));
                        v = Vector128.Create(a1[k]);
                        c10 = Sse.Add(c10, Sse.Multiply(v, b0)); c11 = Sse.Add(c11, Sse.Multiply(v, b1));
                        v = Vector128.Create(a2[k]);
                        c20 = Sse.Add(c20, Sse.Multiply(v, b0)); c21 = Sse.Add(c21, Sse.Multiply(v, b1));
                        v = Vector128.Create(a3[k]);
                        c30 = Sse.Add(c30, Sse.Multiply(v, b0)); c31 = Sse.Add(c31, Sse.Multiply(v, b1));
                    }
                    Sse.Store(d0 + n0, c00); Sse.Store(d0 + n0 + 4, c01);
                    Sse.Store(d1 + n0, c10); Sse.Store(d1 + n0 + 4, c11);
                    Sse.Store(d2 + n0, c20); Sse.Store(d2 + n0 + 4, c21);
                    Sse.Store(d3 + n0, c30); Sse.Store(d3 + n0 + 4, c31);
                }
                for (; n0 + 4 <= N; n0 += 4)
                {
                    V4 c0 = hasBias ? Sse.LoadVector128(bip + n0) : V4.Zero;
                    V4 c1 = c0, c2 = c0, c3 = c0;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N)
                    {
                        V4 bv = Sse.LoadVector128(bk);
                        c0 = Sse.Add(c0, Sse.Multiply(Vector128.Create(a0[k]), bv));
                        c1 = Sse.Add(c1, Sse.Multiply(Vector128.Create(a1[k]), bv));
                        c2 = Sse.Add(c2, Sse.Multiply(Vector128.Create(a2[k]), bv));
                        c3 = Sse.Add(c3, Sse.Multiply(Vector128.Create(a3[k]), bv));
                    }
                    Sse.Store(d0 + n0, c0); Sse.Store(d1 + n0, c1);
                    Sse.Store(d2 + n0, c2); Sse.Store(d3 + n0, c3);
                }
                for (; n0 < N; n0++)
                {
                    float s0 = hasBias ? bip[n0] : 0f, s1 = s0, s2 = s0, s3 = s0;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N)
                    {
                        float bv = *bk;
                        s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
                    }
                    d0[n0] = s0; d1[n0] = s1; d2[n0] = s2; d3[n0] = s3;
                }
            }
            for (; m0 < M; m0++)
            {
                float* ar = ap + (long)m0 * K;
                float* dr = dp + (long)m0 * N;
                int n0 = 0;
                for (; n0 + 8 <= N; n0 += 8)
                {
                    V4 c0 = hasBias ? Sse.LoadVector128(bip + n0) : V4.Zero;
                    V4 c1 = hasBias ? Sse.LoadVector128(bip + n0 + 4) : V4.Zero;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N)
                    {
                        V4 v = Vector128.Create(ar[k]);
                        c0 = Sse.Add(c0, Sse.Multiply(v, Sse.LoadVector128(bk)));
                        c1 = Sse.Add(c1, Sse.Multiply(v, Sse.LoadVector128(bk + 4)));
                    }
                    Sse.Store(dr + n0, c0); Sse.Store(dr + n0 + 4, c1);
                }
                for (; n0 + 4 <= N; n0 += 4)
                {
                    V4 c0 = hasBias ? Sse.LoadVector128(bip + n0) : V4.Zero;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N)
                        c0 = Sse.Add(c0, Sse.Multiply(Vector128.Create(ar[k]), Sse.LoadVector128(bk)));
                    Sse.Store(dr + n0, c0);
                }
                for (; n0 < N; n0++)
                {
                    float s = hasBias ? bip[n0] : 0f;
                    float* bk = bp + n0;
                    for (int k = 0; k < K; k++, bk += N) s += ar[k] * *bk;
                    dr[n0] = s;
                }
            }
        }
    }
}
