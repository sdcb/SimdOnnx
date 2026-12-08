using System.Numerics;
using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Generic strided gather (transpose / slice) and broadcast binary over a contiguous output: dims are
/// coalesced where every operand's strides allow, size-1 dims dropped, then the innermost run is a
/// block copy / vector op (stride 1), a broadcast scalar (stride 0) or a short gather, and the outer
/// rows are split over threads. Replaces the per-element div / mod index loops.
/// </summary>
internal static unsafe class Strided
{
    /// <summary>dst[i] = src[off + Σ idx_d · str_d] over <paramref name="shape"/> (row-major dst).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Gather(float* src, long off, long[] str, int[] shape, float* dst)
    {
        Coalesce(shape, [str], out int[] dims, out long[][] strides);
        long[] s = strides[0];
        int rank = dims.Length;
        long total = 1;
        foreach (int d in dims) total *= d;
        if (total == 0) return;
        int inner = dims[^1];
        long istr = s[^1];
        // a short innermost dim walked with a long stride (NCHW <-> NHWC with few channels): run the
        // next dim innermost instead, as a 2D transpose of 16-row tiles (dst writes stay sequential per tile)
        if (rank >= 2 && inner <= 8 && istr != 1)
        {
            int rows = dims[^2];
            long rstr = s[^2];
            long outer = total / ((long)inner * rows);
            int[] od = Head(dims, 2);
            long[] os = Head(s, 2);
            int tile = 16, tiles = (rows + tile - 1) / tile;
            long work = outer * tiles;
            ForChunks(work, total, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (w0, w1) =>
            {
                for (long w = w0; w < w1; w++)
                {
                    long o = w / tiles;
                    int r0 = (int)(w % tiles) * tile, r1 = Math.Min(rows, r0 + tile);
                    long sb = off + Offset(o, od, os);
                    float* db = dst + o * rows * inner;
                    for (int c = 0; c < inner; c++)
                    {
                        float* sc = src + sb + c * istr;
                        for (int r = r0; r < r1; r++) db[(long)r * inner + c] = sc[r * rstr];
                    }
                }
            });
            return;
        }
        long nrows = total / inner;
        int[] odims = Head(dims, 1);
        long[] ostr = Head(s, 1);
        ForChunks(nrows, total, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (r0, r1) =>
        {
            for (long r = r0; r < r1; r++)
            {
                float* sp = src + off + Offset(r, odims, ostr), dp = dst + r * inner;
                if (istr == 1) Buffer.MemoryCopy(sp, dp, (long)inner * 4, (long)inner * 4);
                else for (int i = 0; i < inner; i++) dp[i] = sp[i * istr];
            }
        });
    }

    /// <summary>d[i] = a[Σ idx·aStr] op b[Σ idx·bStr] over <paramref name="shape"/> (row-major d), then relu.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Binary(float* a, long[] aStr, float* b, long[] bStr, int[] shape, float* d, EwOp op, bool relu)
    {
        Coalesce(shape, [aStr, bStr], out int[] dims, out long[][] strides);
        long[] sa = strides[0], sb = strides[1];
        long total = 1;
        foreach (int x in dims) total *= x;
        if (total == 0) return;
        int inner = dims[^1];
        long ia = sa[^1], ib = sb[^1];
        long nrows = total / inner;
        int[] odims = Head(dims, 1);
        long[] oa = Head(sa, 1), ob = Head(sb, 1);
        ForChunks(nrows, total, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (r0, r1) =>
        {
            for (long r = r0; r < r1; r++)
            {
                float* pa = a + Offset(r, odims, oa), pb = b + Offset(r, odims, ob), pd = d + r * inner;
                if (ia == 0 && ib == 0)
                {
                    float x = *pa, y = *pb;
                    float v = op switch { EwOp.Add => x + y, EwOp.Sub => x - y, EwOp.Mul => x * y, EwOp.Min => MathF.Min(x, y), EwOp.Max => MathF.Max(x, y), _ => x / y };
                    Fill(pd, inner, relu && v < 0f ? 0f : v);
                }
                else if (inner >= 16 && ia == 1 && ib == 1) Ew.BinarySerial(pa, pb, pd, inner, op, relu);
                else if (inner >= 16 && ia == 1 && ib == 0) Ew.ScalarSerial(pa, *pb, pd, inner, op, rev: false, relu);
                else if (inner >= 16 && ia == 0 && ib == 1) Ew.ScalarSerial(pb, *pa, pd, inner, op, rev: true, relu);
                else
                    for (int i = 0; i < inner; i++)
                    {
                        float x = pa[i * ia], y = pb[i * ib];
                        float v = op switch { EwOp.Add => x + y, EwOp.Sub => x - y, EwOp.Mul => x * y, EwOp.Min => MathF.Min(x, y), EwOp.Max => MathF.Max(x, y), _ => x / y };
                        pd[i] = relu && v < 0f ? 0f : v;
                    }
            }
        });
    }

    /// <summary>
    /// d = a op b for every <see cref="EwOp"/> (comparisons, logic, min / max, mod, pow included) over any
    /// broadcast: coalesced dims, outer rows over the threads, the op picked once per row. The comparison and
    /// select ops run on mask-sized tensors in detection heads ([N, 300, 200, 200] in PP-DocLayoutV3).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void BinaryAny(float* a, long[] aStr, float* b, long[] bStr, int[] shape, float* d, EwOp op, ActivationKind act)
    {
        Coalesce(shape, [aStr, bStr], out int[] dims, out long[][] strides);
        long[] sa = strides[0], sb = strides[1];
        long total = 1;
        foreach (int x in dims) total *= x;
        if (total == 0) return;
        int inner = dims[^1];
        long ia = sa[^1], ib = sb[^1];
        long nrows = total / inner;
        int[] odims = Head(dims, 1);
        long[] oa = Head(sa, 1), ob = Head(sb, 1);
        ForChunks(nrows, total, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (r0, r1) =>
        {
            for (long r = r0; r < r1; r++)
                Row(a + Offset(r, odims, oa), ia, b + Offset(r, odims, ob), ib, d + r * inner, inner, op, act);
        });
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Row(float* a, long ia, float* b, long ib, float* d, int n, EwOp op, ActivationKind act)
    {
        if (act == ActivationKind.None)
        {
            switch (op)
            {
                case EwOp.Equal: Loop<EqOp>(a, ia, b, ib, d, n); return;
                case EwOp.NotEqual: Loop<NeOp>(a, ia, b, ib, d, n); return;
                case EwOp.Less: Loop<LtOp>(a, ia, b, ib, d, n); return;
                case EwOp.Greater: Loop<GtOp>(a, ia, b, ib, d, n); return;
                case EwOp.LessEq: Loop<LeOp>(a, ia, b, ib, d, n); return;
                case EwOp.GreaterEq: Loop<GeOp>(a, ia, b, ib, d, n); return;
                case EwOp.And: Loop<AndOp>(a, ia, b, ib, d, n); return;
                case EwOp.Or: Loop<OrOp>(a, ia, b, ib, d, n); return;
                case EwOp.Min: Loop<MinOp>(a, ia, b, ib, d, n); return;
                case EwOp.Max: Loop<MaxOp>(a, ia, b, ib, d, n); return;
            }
        }
        for (int i = 0; i < n; i++)
        {
            float v = GenericOps.Binary(op, a[i * ia], b[i * ib]);
            d[i] = act switch
            {
                ActivationKind.None => v,
                ActivationKind.Relu => MathF.Max(v, 0f),
                ActivationKind.Sigmoid => 1f / (1f + MathF.Exp(-v)),
                _ => throw new NotSupportedException($"activation {act} on a generic elementwise op"),
            };
        }
    }

    private interface IScalar
    {
        float S(float a, float b);
        Vector<float> V(Vector<float> a, Vector<float> b);
    }
    private static Vector<float> B(Vector<int> m) => Vector.ConditionalSelect(m, Vector<float>.One, Vector<float>.Zero);
    private static Vector<int> Nz(Vector<float> a) => ~Vector.Equals(a, Vector<float>.Zero);
    private struct EqOp : IScalar { public float S(float a, float b) => a == b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Vector.Equals(a, b)); }
    private struct NeOp : IScalar { public float S(float a, float b) => a != b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(~Vector.Equals(a, b)); }
    private struct LtOp : IScalar { public float S(float a, float b) => a < b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Vector.LessThan(a, b)); }
    private struct GtOp : IScalar { public float S(float a, float b) => a > b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Vector.GreaterThan(a, b)); }
    private struct LeOp : IScalar { public float S(float a, float b) => a <= b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Vector.LessThanOrEqual(a, b)); }
    private struct GeOp : IScalar { public float S(float a, float b) => a >= b ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Vector.GreaterThanOrEqual(a, b)); }
    private struct AndOp : IScalar { public float S(float a, float b) => a != 0f && b != 0f ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Nz(a) & Nz(b)); }
    private struct OrOp : IScalar { public float S(float a, float b) => a != 0f || b != 0f ? 1f : 0f; public Vector<float> V(Vector<float> a, Vector<float> b) => B(Nz(a) | Nz(b)); }
    private struct MinOp : IScalar { public float S(float a, float b) => MathF.Min(a, b); public Vector<float> V(Vector<float> a, Vector<float> b) => Vector.Min(a, b); }
    private struct MaxOp : IScalar { public float S(float a, float b) => MathF.Max(a, b); public Vector<float> V(Vector<float> a, Vector<float> b) => Vector.Max(a, b); }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Loop<T>(float* a, long ia, float* b, long ib, float* d, int n) where T : struct, IScalar
    {
        T op = default;
        int w = Vector<float>.Count, i = 0;
        bool vec = Vector.IsHardwareAccelerated;
        if (ia == 1 && ib == 1)
        {
            if (vec) for (; i + w <= n; i += w) Unsafe.WriteUnaligned(d + i, op.V(Unsafe.ReadUnaligned<Vector<float>>(a + i), Unsafe.ReadUnaligned<Vector<float>>(b + i)));
            for (; i < n; i++) d[i] = op.S(a[i], b[i]);
        }
        else if (ia == 1 && ib == 0)
        {
            float y = *b;
            var vy = new Vector<float>(y);
            if (vec) for (; i + w <= n; i += w) Unsafe.WriteUnaligned(d + i, op.V(Unsafe.ReadUnaligned<Vector<float>>(a + i), vy));
            for (; i < n; i++) d[i] = op.S(a[i], y);
        }
        else if (ia == 0 && ib == 1)
        {
            float x = *a;
            var vx = new Vector<float>(x);
            if (vec) for (; i + w <= n; i += w) Unsafe.WriteUnaligned(d + i, op.V(vx, Unsafe.ReadUnaligned<Vector<float>>(b + i)));
            for (; i < n; i++) d[i] = op.S(x, b[i]);
        }
        else if (ia == 0 && ib == 0) Fill(d, n, op.S(*a, *b));
        else for (; i < n; i++) d[i] = op.S(a[i * ia], b[i * ib]);
    }

    private static void Fill(float* d, int n, float v) => new Span<float>(d, n).Fill(v);

    /// <summary>d = c != 0 ? x : y over any broadcast (coalesced, rows over the threads).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Where(float* c, long[] cStr, float* x, long[] xStr, float* y, long[] yStr, int[] shape, float* d)
    {
        Coalesce(shape, [cStr, xStr, yStr], out int[] dims, out long[][] strides);
        long[] sc = strides[0], sx = strides[1], sy = strides[2];
        long total = 1;
        foreach (int v in dims) total *= v;
        if (total == 0) return;
        int inner = dims[^1];
        long ic = sc[^1], ix = sx[^1], iy = sy[^1];
        long nrows = total / inner;
        int[] odims = Head(dims, 1);
        long[] oc = Head(sc, 1), ox = Head(sx, 1), oy = Head(sy, 1);
        ForChunks(nrows, total, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (r0, r1) =>
        {
            for (long r = r0; r < r1; r++)
            {
                float* pc = c + Offset(r, odims, oc), px = x + Offset(r, odims, ox), py = y + Offset(r, odims, oy);
                float* pd = d + r * inner;
                if (ic == 1 && ix is 0 or 1 && iy is 0 or 1)
                {
                    int w = Vector<float>.Count, i = 0;
                    if (Vector.IsHardwareAccelerated)
                    {
                        var sx0 = new Vector<float>(*px);
                        var sy0 = new Vector<float>(*py);
                        for (; i + w <= inner; i += w)
                        {
                            var vc = Unsafe.ReadUnaligned<Vector<float>>(pc + i);
                            var vx = ix == 1 ? Unsafe.ReadUnaligned<Vector<float>>(px + i) : sx0;
                            var vy = iy == 1 ? Unsafe.ReadUnaligned<Vector<float>>(py + i) : sy0;
                            Unsafe.WriteUnaligned(pd + i, Vector.ConditionalSelect(Vector.Equals(vc, Vector<float>.Zero), vy, vx));
                        }
                    }
                    for (; i < inner; i++) pd[i] = pc[i] != 0f ? px[i * ix] : py[i * iy];
                }
                else if (ic == 0)
                {
                    // one condition per row (a [.., 1] mask over the channels): the row is x's or y's
                    bool t = *pc != 0f;
                    float* ps = t ? px : py;
                    long st = t ? ix : iy;
                    if (st == 0) Fill(pd, inner, *ps);
                    else if (st == 1) Buffer.MemoryCopy(ps, pd, inner * 4L, inner * 4L);
                    else for (int i = 0; i < inner; i++) pd[i] = ps[i * st];
                }
                else
                    for (int i = 0; i < inner; i++) pd[i] = pc[i * ic] != 0f ? px[i * ix] : py[i * iy];
            }
        });
    }

    /// <summary>The scalar elementwise math kinds (Trunc, Not, Bool, ...) in chunks over the threads.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void Unary(float* s, float* d, long n, UnaryKind k, float arg)
    {
        ForChunks(n, n, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (i0, i1) =>
        {
            switch (k)
            {
                case UnaryKind.Trunc or UnaryKind.Not or UnaryKind.Bool:
                {
                    long i = i0;
                    int w = Vector<float>.Count;
                    if (Vector.IsHardwareAccelerated)
                    {
                        var big = new Vector<float>(8388608f);
                        for (; i + w <= i1; i += w)
                        {
                            var x = Unsafe.ReadUnaligned<Vector<float>>(s + i);
                            Vector<float> r = k switch
                            {
                                // |x| >= 2^23 is already an integer (and may not fit an int32)
                                UnaryKind.Trunc => Vector.ConditionalSelect(Vector.LessThan(Vector.Abs(x), big),
                                    Vector.ConvertToSingle(Vector.ConvertToInt32(x)), x),
                                UnaryKind.Not => B(Vector.Equals(x, Vector<float>.Zero)),
                                _ => B(Nz(x)),
                            };
                            Unsafe.WriteUnaligned(d + i, r);
                        }
                    }
                    for (; i < i1; i++) d[i] = GenericOps.Unary(k, s[i], arg);
                    break;
                }
                default: for (long i = i0; i < i1; i++) d[i] = GenericOps.Unary(k, s[i], arg); break;
            }
        });
    }

    /// <summary>Row-major strides of <paramref name="shape"/>, 0 on size-1 dims (numpy broadcast) when right-aligned onto rank.</summary>
    public static long[] BroadcastStrides(int[] shape, int rank)
    {
        long[] s = new long[rank];
        long acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            s[i + rank - shape.Length] = shape[i] == 1 ? 0 : acc;
            acc *= shape[i];
        }
        return s;
    }

    // drops size-1 dims and merges dim i into i+1 when every operand steps through them as one
    private static void Coalesce(int[] shape, long[][] strs, out int[] dims, out long[][] strides)
    {
        var d = new List<int>(shape.Length);
        var s = new List<long>[strs.Length];
        for (int k = 0; k < strs.Length; k++) s[k] = new List<long>(shape.Length);
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] == 1) continue;
            if (d.Count > 0)
            {
                bool merge = true;
                for (int k = 0; k < strs.Length && merge; k++) merge = s[k][^1] == strs[k][i] * shape[i];
                if (merge)
                {
                    d[^1] *= shape[i];
                    for (int k = 0; k < strs.Length; k++) s[k][^1] = strs[k][i];
                    continue;
                }
            }
            d.Add(shape[i]);
            for (int k = 0; k < strs.Length; k++) s[k].Add(strs[k][i]);
        }
        if (d.Count == 0) { d.Add(1); foreach (var l in s) l.Add(0); }
        dims = [.. d];
        strides = new long[strs.Length][];
        for (int k = 0; k < strs.Length; k++) strides[k] = [.. s[k]];
    }

    // all but the last k elements (no range operator: netstandard2.0 lacks RuntimeHelpers.GetSubArray)
    private static T[] Head<T>(T[] a, int k)
    {
        var r = new T[a.Length - k];
        Array.Copy(a, r, r.Length);
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Offset(long idx, int[] dims, long[] str)
    {
        long o = 0;
        for (int i = dims.Length - 1; i >= 0; i--)
        {
            long q = idx / dims[i];
            o += (idx - q * dims[i]) * str[i];
            idx = q;
        }
        return o;
    }

    // [0, n) in contiguous chunks over the intra-op threads (serial for small work)
    private static void ForChunks(long n, long work, Action<long, long> body)
    {
        int threads = Par.Threads;
        if (work < 65536 || n < 2 || threads == 1) { body(0, n); return; }
        int shards = (int)Math.Min(threads * 4L, n);
        Par.For(0, shards, w => body(n * w / shards, n * (w + 1) / shards));
    }
}
