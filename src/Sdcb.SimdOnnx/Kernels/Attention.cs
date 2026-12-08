using System.Numerics;
using System.Runtime.CompilerServices;
#if NET
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

#endif

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>Strided [N,H,T,D] view of one attention operand: element (n,h,t,d) at P + n·N + h·H + t·T + d·D.</summary>
internal readonly unsafe struct AttnView(float* p, long n, long h, long t, long d)
{
    public readonly float* P = p;
    public readonly long N = n, H = h, T = t, D = d;
}

/// <summary>
/// CPU scaled dot-product attention (<see cref="Engine.ExecOp.Attention"/>):
/// out[n,h,t,:] = Σ_s softmax_s(scale · q[n,h,t,:]·k[n,h,s,:]) v[n,h,s,:], q / k / v / out read and written through
/// strides (the transposes and slices around an unfused attention never run).
/// <list type="number">
/// <item>Per head: kᵀ packed [D][Sp] (S zero-padded to the 2-vector column tile) and v packed [S][DVp]
/// (DV zero-padded to the vector width), shared by every query block of the head.</item>
/// <item>Parallel over (head, query block of Tb rows): scaled q rows packed, the block's scores
/// S = q·kᵀ (Tb × S, ≤ 64 KiB thread-local scratch, 4-row × 2-vector FMA tiles), row softmax in place
/// (max, exp, sum: two passes over the materialized rows), O = P·v (4-row × 2-vector tiles), 1/sum applied
/// on the store.</item>
/// </list>
/// Vector&lt;float&gt; throughout (8 lanes on AVX2 / AVX-512 machines, 4 on NEON / SSE / WASM), FMA where the
/// hardware has it. Results differ from the unfused MatMul / Softmax / MatMul only by fp summation order
/// (and the scale applied to q instead of the scores).
/// </summary>
internal static unsafe class Attn
{
    /// <summary>Query rows per register tile (12 accumulators + 2 panel vectors + 1 broadcast: 15 of AVX2's 16
    /// registers); 4-row and 1-row tiles take the block's tail.</summary>
    private const int MR = 6;

    /// <summary>Score block budget per task (Tb × Sp floats): a quarter of a 256 KiB L2.</summary>
    private const int ScoreFloats = 16 << 10;

    [ThreadStatic] private static float[]? t_pack;
    [ThreadStatic] private static float[]? t_q;
    [ThreadStatic] private static float[]? t_s;

    private static int W => Vector<float>.Count;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> MulAdd(Vector<float> a, Vector<float> b, Vector<float> c)
    {
#if NET
        if (Fma.IsSupported || AdvSimd.IsSupported) return Vector.FusedMultiplyAdd(a, b, c);
#endif
        return a * b + c;
    }

    /// <summary>exp through the FMA cores of the AVX2 / NEON tiers (the Vector&lt;float&gt; fallback elsewhere).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Exp(Vector<float> x)
    {
#if NET
        if (Vector<float>.Count == 8 && Avx2.IsSupported && Fma.IsSupported) return SimdMath.ExpCore(x.AsVector256()).AsVector();
        if (Vector<float>.Count == 4 && AdvSimd.IsSupported) return SimdMath.ExpCore(x.AsVector128()).AsVector();
#endif
        return SimdMath.Exp(x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Ld(float* p) => Unsafe.ReadUnaligned<Vector<float>>(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void St(float* p, Vector<float> v) => Unsafe.WriteUnaligned(p, v);

    /// <summary>Runs attention over <paramref name="nb"/> × <paramref name="nh"/> heads (query length t, key length
    /// s, head sizes d / dv).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Run(AttnView q, AttnView k, AttnView v, AttnView o, int nb, int nh, int t, int s, int d, int dv, float scale)
    {
        int w = W, heads = nb * nh;
        if (heads == 0 || t == 0) return;
        int sp = (s + 2 * w - 1) / (2 * w) * (2 * w), dvp = (dv + w - 1) / w * w;
        long kSize = (long)d * sp, vSize = (long)s * dvp, perHead = kSize + vSize;
        float* pack = Nhwc.Pinned(ref t_pack, checked((int)(heads * perHead)));
        int threads = Par.Threads;
        // 1. per-head kᵀ / v panels
        long packWork = heads * perHead;
        if (packWork >= 1 << 16 && threads > 1)
            Par.For(0, heads, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (hi) => PackHead(k, v, nh, hi, s, d, dv, sp, dvp, pack + hi * perHead));
        else
            for (int hi = 0; hi < heads; hi++) PackHead(k, v, nh, hi, s, d, dv, sp, dvp, pack + hi * perHead);
        // 2. query blocks
        int tb = Math.Max(MR, Math.Min(64, ScoreFloats / sp / MR * MR));
        tb = Math.Min(tb, (t + MR - 1) / MR * MR);
        long flops = (long)heads * t * s * (d + dv) * 2;
        while (tb > 8 && (long)heads * ((t + tb - 1) / tb) < 2L * threads) tb = Math.Max(8, tb / 2 / MR * MR);
        int blocks = (t + tb - 1) / tb, tasks = heads * blocks;
        if (flops < 1 << 18 || threads == 1 || tasks == 1)
        {
            for (int i = 0; i < tasks; i++) Block(q, o, nh, i / blocks, i % blocks * tb, Math.Min(tb, t - i % blocks * tb), s, d, dv, sp, dvp, scale, pack + i / blocks * perHead, kSize);
            return;
        }
        Par.For(0, tasks, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (i) =>
        {
            int hi = i / blocks, t0 = i % blocks * tb;
            Block(q, o, nh, hi, t0, Math.Min(tb, t - t0), s, d, dv, sp, dvp, scale, pack + hi * perHead, kSize);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void PackHead(AttnView k, AttnView v, int nh, int hi, int s, int d, int dv, int sp, int dvp, float* dst)
    {
        long n = hi / nh, h = hi % nh;
        float* kb = k.P + n * k.N + h * k.H;
        // kt[dd][ss]
        for (int ss = 0; ss < s; ss++)
        {
            float* kr = kb + ss * k.T;
            for (int dd = 0; dd < d; dd++) dst[(long)dd * sp + ss] = kr[dd * k.D];
        }
        for (int dd = 0; dd < d; dd++)
            for (int ss = s; ss < sp; ss++) dst[(long)dd * sp + ss] = 0f;
        float* vp = dst + (long)d * sp, vb = v.P + n * v.N + h * v.H;
        for (int ss = 0; ss < s; ss++)
        {
            float* vr = vb + ss * v.T, pr = vp + (long)ss * dvp;
            if (v.D == 1) Buffer.MemoryCopy(vr, pr, dv * 4L, dv * 4L);
            else for (int j = 0; j < dv; j++) pr[j] = vr[j * v.D];
            for (int j = dv; j < dvp; j++) pr[j] = 0f;
        }
    }

    /// <summary>Query rows [t0, t0 + rows) of head <paramref name="hi"/>.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Block(AttnView q, AttnView o, int nh, int hi, int t0, int rows, int s, int d, int dv, int sp, int dvp,
        float scale, float* kt, long kSize)
    {
        int w = W;
        long n = hi / nh, h = hi % nh;
        float* qs = Nhwc.Pinned(ref t_q, rows * d);
        float* sc = Nhwc.Pinned(ref t_s, rows * sp + rows);
        float* inv = sc + (long)rows * sp;
        float* vp = kt + kSize;
        float* qb = q.P + n * q.N + h * q.H + t0 * q.T;
        for (int r = 0; r < rows; r++)
        {
            float* qr = qb + r * q.T, dr = qs + r * d;
            for (int dd = 0; dd < d; dd++) dr[dd] = qr[dd * q.D] * scale;
        }
        // scores
        int r0 = 0;
        for (; r0 + 6 <= rows; r0 += 6) Scores6(qs + r0 * d, d, kt, sp, sc + (long)r0 * sp);
        for (; r0 + 4 <= rows; r0 += 4) Scores4(qs + r0 * d, d, kt, sp, sc + (long)r0 * sp);
        for (; r0 < rows; r0++) Scores1(qs + r0 * d, d, kt, sp, sc + (long)r0 * sp);
        // row softmax (unnormalized: 1/sum applied on the output)
        for (int r = 0; r < rows; r++) inv[r] = ExpRow(sc + (long)r * sp, s);
        // O = P·v
        float* ob = o.P + n * o.N + h * o.H + t0 * o.T;
        r0 = 0;
        for (; r0 + 6 <= rows; r0 += 6) Out6(sc + (long)r0 * sp, sp, s, vp, dvp, dv, inv + r0, ob + r0 * o.T, o.T, o.D);
        for (; r0 + 4 <= rows; r0 += 4) Out4(sc + (long)r0 * sp, sp, s, vp, dvp, dv, inv + r0, ob + r0 * o.T, o.T, o.D);
        for (; r0 < rows; r0++) Out1(sc + (long)r0 * sp, s, vp, dvp, dv, inv[r0], ob + r0 * o.T, o.D);
    }

    /// <summary>6 rows of scores: s[r][c] = Σ_d q[r][d]·kt[d][c] over all sp columns.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Scores6(float* q, int d, float* kt, int sp, float* dst)
    {
        int w = W;
        float* q0 = q, q1 = q + d, q2 = q + 2 * d, q3 = q + 3 * d, q4 = q + 4 * d, q5 = q + 5 * d;
        for (int c = 0; c < sp; c += 2 * w)
        {
            Vector<float> a0 = Vector<float>.Zero, b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0, a4 = a0, b4 = a0, a5 = a0, b5 = a0;
            float* kp = kt + c;
            for (int dd = 0; dd < d; dd++, kp += sp)
            {
                Vector<float> k0 = Ld(kp), k1 = Ld(kp + w), x;
                x = new Vector<float>(q0[dd]); a0 = MulAdd(x, k0, a0); b0 = MulAdd(x, k1, b0);
                x = new Vector<float>(q1[dd]); a1 = MulAdd(x, k0, a1); b1 = MulAdd(x, k1, b1);
                x = new Vector<float>(q2[dd]); a2 = MulAdd(x, k0, a2); b2 = MulAdd(x, k1, b2);
                x = new Vector<float>(q3[dd]); a3 = MulAdd(x, k0, a3); b3 = MulAdd(x, k1, b3);
                x = new Vector<float>(q4[dd]); a4 = MulAdd(x, k0, a4); b4 = MulAdd(x, k1, b4);
                x = new Vector<float>(q5[dd]); a5 = MulAdd(x, k0, a5); b5 = MulAdd(x, k1, b5);
            }
            float* o = dst + c;
            St(o, a0); St(o + w, b0); o += sp;
            St(o, a1); St(o + w, b1); o += sp;
            St(o, a2); St(o + w, b2); o += sp;
            St(o, a3); St(o + w, b3); o += sp;
            St(o, a4); St(o + w, b4); o += sp;
            St(o, a5); St(o + w, b5);
        }
    }

    /// <summary>4 rows of scores: s[r][c] = Σ_d q[r][d]·kt[d][c] over all sp columns.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Scores4(float* q, int d, float* kt, int sp, float* dst)
    {
        int w = W;
        float* q0 = q, q1 = q + d, q2 = q + 2 * d, q3 = q + 3 * d;
        for (int c = 0; c < sp; c += 2 * w)
        {
            Vector<float> a0 = Vector<float>.Zero, b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
            float* kp = kt + c;
            for (int dd = 0; dd < d; dd++, kp += sp)
            {
                Vector<float> k0 = Ld(kp), k1 = Ld(kp + w), x;
                x = new Vector<float>(q0[dd]); a0 = MulAdd(x, k0, a0); b0 = MulAdd(x, k1, b0);
                x = new Vector<float>(q1[dd]); a1 = MulAdd(x, k0, a1); b1 = MulAdd(x, k1, b1);
                x = new Vector<float>(q2[dd]); a2 = MulAdd(x, k0, a2); b2 = MulAdd(x, k1, b2);
                x = new Vector<float>(q3[dd]); a3 = MulAdd(x, k0, a3); b3 = MulAdd(x, k1, b3);
            }
            float* o = dst + c;
            St(o, a0); St(o + w, b0); o += sp;
            St(o, a1); St(o + w, b1); o += sp;
            St(o, a2); St(o + w, b2); o += sp;
            St(o, a3); St(o + w, b3);
        }
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Scores1(float* q, int d, float* kt, int sp, float* dst)
    {
        int w = W;
        for (int c = 0; c < sp; c += 2 * w)
        {
            Vector<float> a = Vector<float>.Zero, b = a;
            float* kp = kt + c;
            for (int dd = 0; dd < d; dd++, kp += sp)
            {
                var x = new Vector<float>(q[dd]);
                a = MulAdd(x, Ld(kp), a);
                b = MulAdd(x, Ld(kp + w), b);
            }
            St(dst + c, a); St(dst + c + w, b);
        }
    }

    /// <summary>row[i] = exp(row[i] - max) over [0, s); returns 1 / Σ.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static float ExpRow(float* row, int s)
    {
        int w = W, i = 0;
        float max = float.NegativeInfinity;
        if (s >= w)
        {
            var vm = Ld(row);
            for (i = w; i + w <= s; i += w) vm = Vector.Max(vm, Ld(row + i));
            for (int j = 0; j < w; j++) max = MathF.Max(max, vm[j]);
        }
        for (; i < s; i++) max = MathF.Max(max, row[i]);
        var vmax = new Vector<float>(max);
        var acc = Vector<float>.Zero;
        i = 0;
        for (; i + w <= s; i += w)
        {
            var e = Exp(Ld(row + i) - vmax);
            St(row + i, e);
            acc += e;
        }
        float sum = Vector.Dot(acc, Vector<float>.One);
        for (; i < s; i++) { float e = MathF.Exp(row[i] - max); row[i] = e; sum += e; }
        return 1f / sum;
    }

    /// <summary>6 output rows: o[r][j] = inv[r] · Σ_s p[r][s]·v[s][j], j &lt; dv.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Out6(float* p, int sp, int s, float* vp, int dvp, int dv, float* inv, float* o, long ot, long od)
    {
        int w = W;
        float* p0 = p, p1 = p + sp, p2 = p + 2 * sp, p3 = p + 3 * sp, p4 = p + 4 * sp, p5 = p + 5 * sp;
        float* tmp = stackalloc float[2 * Vector<float>.Count];
        for (int j = 0; j < dvp; j += 2 * w)
        {
            bool two = j + w < dvp;
            Vector<float> a0 = Vector<float>.Zero, b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0, a4 = a0, b4 = a0, a5 = a0, b5 = a0;
            float* vr = vp + j;
            if (two)
                for (int ss = 0; ss < s; ss++, vr += dvp)
                {
                    Vector<float> v0 = Ld(vr), v1 = Ld(vr + w), x;
                    x = new Vector<float>(p0[ss]); a0 = MulAdd(x, v0, a0); b0 = MulAdd(x, v1, b0);
                    x = new Vector<float>(p1[ss]); a1 = MulAdd(x, v0, a1); b1 = MulAdd(x, v1, b1);
                    x = new Vector<float>(p2[ss]); a2 = MulAdd(x, v0, a2); b2 = MulAdd(x, v1, b2);
                    x = new Vector<float>(p3[ss]); a3 = MulAdd(x, v0, a3); b3 = MulAdd(x, v1, b3);
                    x = new Vector<float>(p4[ss]); a4 = MulAdd(x, v0, a4); b4 = MulAdd(x, v1, b4);
                    x = new Vector<float>(p5[ss]); a5 = MulAdd(x, v0, a5); b5 = MulAdd(x, v1, b5);
                }
            else
                for (int ss = 0; ss < s; ss++, vr += dvp)
                {
                    Vector<float> v0 = Ld(vr);
                    a0 = MulAdd(new Vector<float>(p0[ss]), v0, a0);
                    a1 = MulAdd(new Vector<float>(p1[ss]), v0, a1);
                    a2 = MulAdd(new Vector<float>(p2[ss]), v0, a2);
                    a3 = MulAdd(new Vector<float>(p3[ss]), v0, a3);
                    a4 = MulAdd(new Vector<float>(p4[ss]), v0, a4);
                    a5 = MulAdd(new Vector<float>(p5[ss]), v0, a5);
                }
            int cols = Math.Min(2 * w, dv - j);
            Vector<float> i0 = new(inv[0]), i1 = new(inv[1]), i2 = new(inv[2]), i3 = new(inv[3]), i4 = new(inv[4]), i5 = new(inv[5]);
            Put(o, od, j, cols, a0 * i0, b0 * i0, tmp);
            Put(o + ot, od, j, cols, a1 * i1, b1 * i1, tmp);
            Put(o + 2 * ot, od, j, cols, a2 * i2, b2 * i2, tmp);
            Put(o + 3 * ot, od, j, cols, a3 * i3, b3 * i3, tmp);
            Put(o + 4 * ot, od, j, cols, a4 * i4, b4 * i4, tmp);
            Put(o + 5 * ot, od, j, cols, a5 * i5, b5 * i5, tmp);
        }
    }

    /// <summary>4 output rows: o[r][j] = inv[r] · Σ_s p[r][s]·v[s][j], j &lt; dv.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Out4(float* p, int sp, int s, float* vp, int dvp, int dv, float* inv, float* o, long ot, long od)
    {
        int w = W;
        float* p0 = p, p1 = p + sp, p2 = p + 2 * sp, p3 = p + 3 * sp;
        float* tmp = stackalloc float[4 * 2 * Vector<float>.Count];
        for (int j = 0; j < dvp; j += 2 * w)
        {
            bool two = j + w < dvp;
            Vector<float> a0 = Vector<float>.Zero, b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
            float* vr = vp + j;
            if (two)
                for (int ss = 0; ss < s; ss++, vr += dvp)
                {
                    Vector<float> v0 = Ld(vr), v1 = Ld(vr + w), x;
                    x = new Vector<float>(p0[ss]); a0 = MulAdd(x, v0, a0); b0 = MulAdd(x, v1, b0);
                    x = new Vector<float>(p1[ss]); a1 = MulAdd(x, v0, a1); b1 = MulAdd(x, v1, b1);
                    x = new Vector<float>(p2[ss]); a2 = MulAdd(x, v0, a2); b2 = MulAdd(x, v1, b2);
                    x = new Vector<float>(p3[ss]); a3 = MulAdd(x, v0, a3); b3 = MulAdd(x, v1, b3);
                }
            else
                for (int ss = 0; ss < s; ss++, vr += dvp)
                {
                    Vector<float> v0 = Ld(vr);
                    a0 = MulAdd(new Vector<float>(p0[ss]), v0, a0);
                    a1 = MulAdd(new Vector<float>(p1[ss]), v0, a1);
                    a2 = MulAdd(new Vector<float>(p2[ss]), v0, a2);
                    a3 = MulAdd(new Vector<float>(p3[ss]), v0, a3);
                }
            int cols = Math.Min(2 * w, dv - j);
            Put(o, od, j, cols, a0 * new Vector<float>(inv[0]), b0 * new Vector<float>(inv[0]), tmp);
            Put(o + ot, od, j, cols, a1 * new Vector<float>(inv[1]), b1 * new Vector<float>(inv[1]), tmp);
            Put(o + 2 * ot, od, j, cols, a2 * new Vector<float>(inv[2]), b2 * new Vector<float>(inv[2]), tmp);
            Put(o + 3 * ot, od, j, cols, a3 * new Vector<float>(inv[3]), b3 * new Vector<float>(inv[3]), tmp);
        }
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Out1(float* p, int s, float* vp, int dvp, int dv, float inv, float* o, long od)
    {
        int w = W;
        float* tmp = stackalloc float[2 * Vector<float>.Count];
        for (int j = 0; j < dvp; j += 2 * w)
        {
            bool two = j + w < dvp;
            Vector<float> a = Vector<float>.Zero, b = a;
            float* vr = vp + j;
            for (int ss = 0; ss < s; ss++, vr += dvp)
            {
                var x = new Vector<float>(p[ss]);
                a = MulAdd(x, Ld(vr), a);
                if (two) b = MulAdd(x, Ld(vr + w), b);
            }
            var vi = new Vector<float>(inv);
            Put(o, od, j, Math.Min(2 * w, dv - j), a * vi, b * vi, tmp);
        }
    }

    /// <summary>Stores columns [j, j + cols) of one output row (cols ≤ 2 vectors) at stride od.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put(float* row, long od, int j, int cols, Vector<float> a, Vector<float> b, float* tmp)
    {
        int w = W;
        if (od == 1 && cols == 2 * w) { St(row + j, a); St(row + j + w, b); return; }
        if (od == 1 && cols == w) { St(row + j, a); return; }
        St(tmp, a); St(tmp + w, b);
        float* d = row + j * od;
        for (int c = 0; c < cols; c++) d[c * od] = tmp[c];
    }
}
