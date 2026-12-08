using System.Numerics;
using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Plain elementwise math (<see cref="ExecOp.Unary"/>) and axis reductions (<see cref="ExecOp.Reduce"/>).
/// These ops sit on small tensors in the models that need them (box decoding, score heads, loop
/// bookkeeping), so the kernels use the portable <see cref="Vector{T}"/> tier (AVX2 / AVX-512 / SSE /
/// NEON / WASM SIMD alike, and netstandard2.0) and go parallel only for large inputs.
/// </summary>
internal static unsafe class MathOps
{
    private const long ParallelMin = 1 << 15;

    /// <summary>d = f(s) elementwise (s and d may alias).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Unary(float* s, float* d, long n, UnaryKind kind, float arg)
    {
        int k = n < ParallelMin ? 1 : (int)Math.Min(Par.Threads, Math.Max(1, n / (ParallelMin / 2)));
        if (k == 1) { UnaryRun(s, d, n, kind, arg); return; }
        nint ps = (nint)s, pd = (nint)d;
        long step = ((n + k - 1) / k + 15) & ~15L;   // ceil: every element lands in a chunk
        Par.For(0, k, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
        {
            long i0 = t * step, len = Math.Min(n - i0, step);
            if (len > 0) UnaryRun((float*)ps + i0, (float*)pd + i0, len, kind, arg);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void UnaryRun(float* s, float* d, long n, UnaryKind kind, float arg)
    {
        long i = 0;
        int vl = Vector<float>.Count;
        bool vec = Vector.IsHardwareAccelerated;
        switch (kind)
        {
            case UnaryKind.Exp:
                if (vec) for (; i + vl <= n; i += vl) St(d + i, SimdMath.Exp(Ld(s + i)));
                for (; i < n; i++) d[i] = MathF.Exp(s[i]);
                break;
            case UnaryKind.Neg:
                if (vec) for (; i + vl <= n; i += vl) St(d + i, -Ld(s + i));
                for (; i < n; i++) d[i] = -s[i];
                break;
            case UnaryKind.Abs:
                if (vec) for (; i + vl <= n; i += vl) St(d + i, Vector.Abs(Ld(s + i)));
                for (; i < n; i++) d[i] = MathF.Abs(s[i]);
                break;
            case UnaryKind.Reciprocal:
                if (vec) for (; i + vl <= n; i += vl) St(d + i, Vector<float>.One / Ld(s + i));
                for (; i < n; i++) d[i] = 1f / s[i];
                break;
            case UnaryKind.Sqrt:
                if (vec) for (; i + vl <= n; i += vl) St(d + i, Vector.SquareRoot(Ld(s + i)));
                for (; i < n; i++) d[i] = MathF.Sqrt(s[i]);
                break;
            case UnaryKind.Floor:
#if NET
                if (vec) for (; i + vl <= n; i += vl) St(d + i, Vector.Floor(Ld(s + i)));
#endif
                for (; i < n; i++) d[i] = MathF.Floor(s[i]);
                break;
            case UnaryKind.Ceil:
#if NET
                if (vec) for (; i + vl <= n; i += vl) St(d + i, Vector.Ceiling(Ld(s + i)));
#endif
                for (; i < n; i++) d[i] = MathF.Ceiling(s[i]);
                break;
            case UnaryKind.Round:   // half to even, like ONNX Round
                for (; i < n; i++) d[i] = MathF.Round(s[i], MidpointRounding.ToEven);
                break;
            case UnaryKind.Sign:
                for (; i < n; i++) { float v = s[i]; d[i] = v > 0f ? 1f : v < 0f ? -1f : v; }
                break;
            case UnaryKind.Log:
                for (; i < n; i++) d[i] = MathF.Log(s[i]);
                break;
            case UnaryKind.Pow:
                for (; i < n; i++) d[i] = MathF.Pow(s[i], arg);
                break;
            default:
                throw new NotSupportedException($"unary {kind}");
        }
    }

    /// <summary>
    /// Reduce the middle axis of a row-major [outer, r, inner] block into [outer, inner].
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Reduce(float* s, float* d, long outer, long r, long inner, ReduceKind kind)
    {
        long work = outer * r * inner;
        int threads = work < 2 * ParallelMin ? 1 : Par.Threads;
        if (inner == 1)
        {
            // contiguous rows: one horizontal reduction per output
            int k = (int)Math.Min(threads, outer);
            if (k <= 1) { for (long o = 0; o < outer; o++) d[o] = Row(s + o * r, r, kind); return; }
            nint ps = (nint)s, pd = (nint)d;
            long step = (outer + k - 1) / k;
            Par.For(0, k, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
            {
                long o0 = t * step, o1 = Math.Min(outer, o0 + step);
                for (long o = o0; o < o1; o++) ((float*)pd)[o] = Row((float*)ps + o * r, r, kind);
            });
            return;
        }
        // strided: accumulate whole [inner] rows (vector over inner), split over outer then inner
        if (threads <= 1 || outer * inner < 2048)
        {
            for (long o = 0; o < outer; o++) Cols(s + o * r * inner, d + o * inner, r, inner, inner, kind);
            return;
        }
        long chunk = Math.Max(256, (inner + threads - 1) / threads);
        long ic = (inner + chunk - 1) / chunk;
        nint ps2 = (nint)s, pd2 = (nint)d;
        Par.For(0, checked((int)(outer * ic)), [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
        {
            long o = t / ic, c0 = t % ic * chunk, len = Math.Min(inner - c0, chunk);
            Cols((float*)ps2 + o * r * inner + c0, (float*)pd2 + o * inner + c0, r, len, inner, kind);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static float Row(float* p, long r, ReduceKind kind)
    {
        int vl = Vector<float>.Count;
        long i = 0;
        float acc;
        if (kind is ReduceKind.Sum or ReduceKind.Mean)
        {
            acc = 0f;
            if (Vector.IsHardwareAccelerated && r >= vl)
            {
                Vector<float> a = Vector<float>.Zero;
                for (; i + vl <= r; i += vl) a += Ld(p + i);
                acc = Vector.Dot(a, Vector<float>.One);
            }
            for (; i < r; i++) acc += p[i];
            return kind == ReduceKind.Mean ? acc / r : acc;
        }
        bool max = kind == ReduceKind.Max;
        acc = p[0];
        if (Vector.IsHardwareAccelerated && r >= vl)
        {
            Vector<float> a = Ld(p);
            for (i = vl; i + vl <= r; i += vl) a = max ? Vector.Max(a, Ld(p + i)) : Vector.Min(a, Ld(p + i));
            acc = a[0];
            for (int j = 1; j < vl; j++) acc = max ? MathF.Max(acc, a[j]) : MathF.Min(acc, a[j]);
        }
        for (; i < r; i++) acc = max ? MathF.Max(acc, p[i]) : MathF.Min(acc, p[i]);
        return acc;
    }

    /// <summary>d[c] = reduce_j s[j·stride + c] for c &lt; len.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Cols(float* s, float* d, long r, long len, long stride, ReduceKind kind)
    {
        int vl = Vector<float>.Count;
        bool max = kind == ReduceKind.Max, sum = kind is ReduceKind.Sum or ReduceKind.Mean;
        float scale = kind == ReduceKind.Mean ? 1f / r : 1f;
        long c = 0;
        if (Vector.IsHardwareAccelerated)
            for (; c + vl <= len; c += vl)
            {
                Vector<float> a = Ld(s + c);
                for (long j = 1; j < r; j++)
                {
                    Vector<float> v = Ld(s + j * stride + c);
                    a = sum ? a + v : max ? Vector.Max(a, v) : Vector.Min(a, v);
                }
                St(d + c, sum && scale != 1f ? a * scale : a);
            }
        for (; c < len; c++)
        {
            float a = s[c];
            for (long j = 1; j < r; j++)
            {
                float v = s[j * stride + c];
                a = sum ? a + v : max ? MathF.Max(a, v) : MathF.Min(a, v);
            }
            d[c] = sum ? a * scale : a;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Ld(float* p) => Unsafe.ReadUnaligned<Vector<float>>(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void St(float* p, Vector<float> v) => Unsafe.WriteUnaligned(p, v);
}
