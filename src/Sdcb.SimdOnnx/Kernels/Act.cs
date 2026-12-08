using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Elementwise activations d = f(s) (s and d may alias) with f specialized at JIT time. 256-bit
/// vectors where hardware accelerated, else 128-bit, then scalar; parallel only for large tensors.
/// </summary>
internal static unsafe class Act
{
    private const long ParallelMin = 1 << 15;

    internal interface IAct
    {
        Vector256<float> V(Vector256<float> x);
        Vector128<float> V(Vector128<float> x);
        Vector<float> V(Vector<float> x);
        float S(float x);
    }

    private struct Relu : IAct
    {
        public Vector<float> V(Vector<float> x) => Vector.Max(x, Vector<float>.Zero);
        public Vector256<float> V(Vector256<float> x) => Vector256.Max(x, Vector256<float>.Zero);
        public Vector128<float> V(Vector128<float> x) => Vector128.Max(x, Vector128<float>.Zero);
        public float S(float x) => MathF.Max(x, 0f);
    }
    private struct Sigmoid : IAct
    {
        public Vector<float> V(Vector<float> x) => SimdMath.SigmoidV(x);
        public Vector256<float> V(Vector256<float> x) => SimdMath.SigmoidCore(x);
        public Vector128<float> V(Vector128<float> x) => PackedSimd.IsSupported ? SimdMath.SigmoidPk(x) : SimdMath.SigmoidCore(x);
        public float S(float x) => 1f / (1f + MathF.Exp(-x));
    }
    private struct Gelu : IAct
    {
        public Vector<float> V(Vector<float> x) => SimdMath.GeluV(x);
        public Vector256<float> V(Vector256<float> x) => SimdMath.GeluCore(x);
        public Vector128<float> V(Vector128<float> x) => PackedSimd.IsSupported ? SimdMath.GeluPk(x) : SimdMath.GeluCore(x);
        public float S(float x) => 0.5f * x * (1f + SimdMath.ErfScalar(x * 0.70710678118654752f));
    }
    private struct Erf : IAct
    {
        public Vector<float> V(Vector<float> x) => SimdMath.ErfV(x);
        public Vector256<float> V(Vector256<float> x) => SimdMath.ErfCore(x);
        public Vector128<float> V(Vector128<float> x) => PackedSimd.IsSupported ? SimdMath.ErfPk(x) : SimdMath.ErfCore(x);
        public float S(float x) => SimdMath.ErfScalar(x);
    }
    private struct HardSwish : IAct
    {
        public Vector<float> V(Vector<float> x) => x * Vector.Min(Vector.Max(x * new Vector<float>(1f / 6f) + new Vector<float>(0.5f), Vector<float>.Zero), Vector<float>.One);
        public Vector256<float> V(Vector256<float> x) =>
            x * Vector256.Min(Vector256.Max(x * Vector256.Create(1f / 6f) + Vector256.Create(0.5f), Vector256<float>.Zero), Vector256<float>.One);
        public Vector128<float> V(Vector128<float> x) =>
            x * Vector128.Min(Vector128.Max(x * Vector128.Create(1f / 6f) + Vector128.Create(0.5f), Vector128<float>.Zero), Vector128<float>.One);
        public float S(float x) => x * Math.Clamp(x * (1f / 6f) + 0.5f, 0f, 1f);
    }
    private struct Swish : IAct
    {
        public Vector<float> V(Vector<float> x) => x * SimdMath.SigmoidV(x);
        public Vector256<float> V(Vector256<float> x) => x * SimdMath.SigmoidCore(x);
        public Vector128<float> V(Vector128<float> x) => x * (PackedSimd.IsSupported ? SimdMath.SigmoidPk(x) : SimdMath.SigmoidCore(x));
        public float S(float x) => x / (1f + MathF.Exp(-x));
    }

    public static void Apply(float* s, float* d, long n, ActivationKind act)
    {
        switch (act)
        {
            case ActivationKind.Relu: Split<Relu>(s, d, n); break;
            case ActivationKind.Sigmoid: Split<Sigmoid>(s, d, n); break;
            case ActivationKind.Gelu: Split<Gelu>(s, d, n); break;
            case ActivationKind.HardSwish: Split<HardSwish>(s, d, n); break;
            case ActivationKind.Swish: Split<Swish>(s, d, n); break;
            default: if (s != d) Buffer.MemoryCopy(s, d, n * 4, n * 4); break;
        }
    }

    public static void ApplyErf(float* s, float* d, long n) => Split<Erf>(s, d, n);

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Split<T>(float* s, float* d, long n, T op = default) where T : struct, IAct
    {
        int k = n < ParallelMin ? 1 : (int)Math.Min(Par.Threads, Math.Max(1, n / (ParallelMin / 2)));
        if (k == 1) { Run(s, d, n, op); return; }
        nint ps = (nint)s, pd = (nint)d;
        long step = ((n + k - 1) / k + 15) & ~15L;   // ceil: every element lands in a chunk
        Par.For(0, k, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
        {
            long i0 = t * step, len = Math.Min(n - i0, step);
            if (len > 0) Run((float*)ps + i0, (float*)pd + i0, len, op);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Run<T>(float* s, float* d, long n, T op) where T : struct, IAct
    {
        long i = 0;
        if (Vector256.IsHardwareAccelerated)
            for (; i + 8 <= n; i += 8) op.V(Vector256.Load(s + i)).Store(d + i);
        else if (Vector128.IsHardwareAccelerated)
            for (; i + 4 <= n; i += 4) op.V(Vector128.Load(s + i)).Store(d + i);
        else if (Vector.IsHardwareAccelerated)
            for (int vl = Vector<float>.Count; i + vl <= n; i += vl)
                Unsafe.WriteUnaligned(d + i, op.V(Unsafe.ReadUnaligned<Vector<float>>(s + i)));
        for (; i < n; i++) d[i] = op.S(s[i]);
    }

    /// <summary>x &gt;= 0 ? x : alpha·x.</summary>
    public static void ApplyLeakyRelu(float* s, float* d, long n, float alpha) => Split(s, d, n, new Leaky(alpha));
    /// <summary>d = outScale · tanh(inScale · s).</summary>
    public static void ApplyTanh(float* s, float* d, long n, float inScale = 1f, float outScale = 1f) =>
        Split(s, d, n, new Tanh(inScale, outScale));
    public static void ApplyClip(float* s, float* d, long n, float min, float max) => Split(s, d, n, new Clip(min, max));

    private readonly struct Leaky(float alpha) : IAct
    {
        private readonly float _a = alpha;
        private readonly bool _max = alpha <= 1f;   // x >= 0 ? x : a·x == max(x, a·x) when a <= 1, min(x, a·x) when a > 1
        public Vector<float> V(Vector<float> x) => _max ? Vector.Max(x, x * new Vector<float>(_a)) : Vector.Min(x, x * new Vector<float>(_a));
        public Vector256<float> V(Vector256<float> x) => _max ? Vector256.Max(x, x * Vector256.Create(_a)) : Vector256.Min(x, x * Vector256.Create(_a));
        public Vector128<float> V(Vector128<float> x) => _max ? Vector128.Max(x, x * Vector128.Create(_a)) : Vector128.Min(x, x * Vector128.Create(_a));
        public float S(float x) => x < 0f ? x * _a : x;
    }
    // o · tanh(i · x) = 2o · sigmoid(2i · x) - o
    private readonly struct Tanh(float inScale, float outScale) : IAct
    {
        private readonly float _i2 = 2f * inScale, _o = outScale;
        public Vector<float> V(Vector<float> x) => SimdMath.SigmoidV(x * new Vector<float>(_i2)) * new Vector<float>(2f * _o) - new Vector<float>(_o);
        public Vector256<float> V(Vector256<float> x) => SimdMath.SigmoidCore(x * Vector256.Create(_i2)) * Vector256.Create(2f * _o) - Vector256.Create(_o);
        public Vector128<float> V(Vector128<float> x)
        {
            Vector128<float> y = x * Vector128.Create(_i2);
            return (PackedSimd.IsSupported ? SimdMath.SigmoidPk(y) : SimdMath.SigmoidCore(y)) * Vector128.Create(2f * _o) - Vector128.Create(_o);
        }
        public float S(float x) => _o * MathF.Tanh(x * _i2 * 0.5f);
    }
    private readonly struct Clip(float min, float max) : IAct
    {
        private readonly float _lo = min, _hi = max;
        public Vector<float> V(Vector<float> x) => Vector.Min(Vector.Max(x, new Vector<float>(_lo)), new Vector<float>(_hi));
        public Vector256<float> V(Vector256<float> x) => Vector256.Min(Vector256.Max(x, Vector256.Create(_lo)), Vector256.Create(_hi));
        public Vector128<float> V(Vector128<float> x) => Vector128.Min(Vector128.Max(x, Vector128.Create(_lo)), Vector128.Create(_hi));
        public float S(float x) => MathF.Min(MathF.Max(x, _lo), _hi);
    }
}
