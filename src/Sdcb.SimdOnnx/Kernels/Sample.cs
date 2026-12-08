using System.Numerics;
using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>GridSample and per-channel PRelu (CPU).</summary>
internal static unsafe class Sample
{
    /// <summary>ONNX GridSample unnormalisation of one grid coordinate in [-1, 1] to a source index.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Unnormalize(float g, int size, bool alignCorners) =>
        alignCorners ? (g + 1f) * 0.5f * (size - 1) : ((g + 1f) * size - 1f) * 0.5f;

    /// <summary>
    /// The (up to) four source taps of one sample: offsets into an [H, W] plane (pixel units) and weights;
    /// a tap outside the image gets weight 0 and offset 0 (zeros padding) or is clamped (border).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Taps(float gx, float gy, int h, int w, GridSampleP p,
        out int o00, out int o01, out int o10, out int o11,
        out float w00, out float w01, out float w10, out float w11)
    {
        float ix = Unnormalize(gx, w, p.AlignCorners), iy = Unnormalize(gy, h, p.AlignCorners);
        if (p.Border)
        {
            ix = ix < 0f ? 0f : ix > w - 1 ? w - 1 : ix;
            iy = iy < 0f ? 0f : iy > h - 1 ? h - 1 : iy;
        }
        if (p.Nearest)
        {
            // ONNX: std::nearbyint (round half to even)
            float rx = (float)Math.Round(ix, MidpointRounding.ToEven), ry = (float)Math.Round(iy, MidpointRounding.ToEven);
            bool inside = rx >= 0f && rx <= w - 1 && ry >= 0f && ry <= h - 1;
            o00 = inside ? (int)ry * w + (int)rx : 0;
            w00 = inside ? 1f : 0f;
            o01 = o10 = o11 = 0;
            w01 = w10 = w11 = 0f;
            return;
        }
        if (!(ix > -2f && ix < w + 1f) || !(iy > -2f && iy < h + 1f))
        {
            // far outside (or NaN): every tap is padding
            o00 = o01 = o10 = o11 = 0;
            w00 = w01 = w10 = w11 = 0f;
            return;
        }
        int x0 = (int)MathF.Floor(ix), y0 = (int)MathF.Floor(iy);
        float dx = ix - x0, dy = iy - y0;
        int x1 = x0 + 1, y1 = y0 + 1;
        bool vx0 = (uint)x0 < (uint)w, vx1 = (uint)x1 < (uint)w, vy0 = (uint)y0 < (uint)h, vy1 = (uint)y1 < (uint)h;
        if (p.Border)
        {
            // clamped coordinates: an out-of-range neighbour carries weight 0 (dx or dy == 0), read it clamped
            int cx1 = vx1 ? x1 : x0, cy1 = vy1 ? y1 : y0;
            o00 = y0 * w + x0; o01 = y0 * w + cx1; o10 = cy1 * w + x0; o11 = cy1 * w + cx1;
            w00 = (1f - dx) * (1f - dy); w01 = dx * (1f - dy); w10 = (1f - dx) * dy; w11 = dx * dy;
            return;
        }
        w00 = vy0 && vx0 ? (1f - dx) * (1f - dy) : 0f;
        w01 = vy0 && vx1 ? dx * (1f - dy) : 0f;
        w10 = vy1 && vx0 ? (1f - dx) * dy : 0f;
        w11 = vy1 && vx1 ? dx * dy : 0f;
        o00 = w00 != 0f ? y0 * w + x0 : 0;
        o01 = w01 != 0f ? y0 * w + x1 : 0;
        o10 = w10 != 0f ? y1 * w + x0 : 0;
        o11 = w11 != 0f ? y1 * w + x1 : 0;
    }

    /// <summary>
    /// GridSample: x [N, C, H, W] (channels-last storage when <paramref name="nhwc"/>), grid [N, Ho, Wo, 2],
    /// dst [N, C, Ho, Wo] in the same storage order as x.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void GridSample(ReadOnlySpan<float> x, int n, int c, int h, int w, ReadOnlySpan<float> grid,
        Span<float> dst, int ho, int wo, GridSampleP p, bool nhwc)
    {
        if (x.Length < (long)n * c * h * w || grid.Length < (long)n * ho * wo * 2 || dst.Length < (long)n * c * ho * wo)
            throw new ArgumentException("GridSample: buffer too small.");
        fixed (float* xp0 = x, gp0 = grid, dp0 = dst)
        {
            if (nhwc)
            {
                GridSampleNhwc(xp0, (long)h * w * c, c, n, c, h, w, gp0, (long)ho * wo * 2, (long)wo * 2, dp0, ho, wo, p);
                return;
            }
            float* xp = xp0, gp = gp0, dp = dp0;
            long plane = (long)h * w, oplane = (long)ho * wo;
            Nhwc.For(n * ho, (long)n * ho * wo * c * 4, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (row) =>
            {
                int b = row / ho, oy = row % ho;
                float* gr = gp + ((long)b * ho + oy) * wo * 2;
                float* xb = xp + b * plane * c;
                float* ob = dp + (long)b * oplane * c + (long)oy * wo;
                for (int ox = 0; ox < wo; ox++)
                {
                    Taps(gr[2 * ox], gr[2 * ox + 1], h, w, p, out int o00, out int o01, out int o10, out int o11,
                        out float w00, out float w01, out float w10, out float w11);
                    float* src = xb;
                    float* o = ob + ox;
                    for (int ch = 0; ch < c; ch++, src += plane, o += oplane)
                        *o = w00 * src[o00] + w01 * src[o01] + w10 * src[o10] + w11 * src[o11];
                }
            });
        }
    }

    /// <summary>
    /// GridSample with channels-contiguous taps read through strides, dense channels-last dst [N, Ho, Wo, C].
    /// Source pixel (b, y, x) starts at x + b·<paramref name="sb"/> + (y·w + x)·<paramref name="sp"/> (rows are
    /// w pixels apart: NHWC, or any storage with H right outside W and C innermost, e.g. the [H, W, N, C] value
    /// slices of deformable attention); grid row (b, oy) starts at g + b·<paramref name="gsb"/> + oy·<paramref name="gsr"/>
    /// with (x, y) pairs contiguous along Wo.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void GridSampleNhwc(float* xp, long sb, long sp, int n, int c, int h, int w,
        float* gp, long gsb, long gsr, float* dp, int ho, int wo, GridSampleP p)
    {
        Nhwc.For(n * ho, (long)n * ho * wo * c * 4, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (row) =>
        {
            int b = row / ho, oy = row % ho;
            float* gr = gp + b * gsb + oy * gsr;
            float* xb = xp + b * sb;
            float* orow = dp + ((long)b * ho + oy) * wo * c;
            for (int ox = 0; ox < wo; ox++)
            {
                Taps(gr[2 * ox], gr[2 * ox + 1], h, w, p, out int o00, out int o01, out int o10, out int o11,
                    out float w00, out float w01, out float w10, out float w11);
                float* o = orow + (long)ox * c;
                float* a0 = xb + o00 * sp, a1 = xb + o01 * sp, a2 = xb + o10 * sp, a3 = xb + o11 * sp;
                if (c < 8)
                    for (int ch = 0; ch < c; ch++) o[ch] = w00 * a0[ch] + w01 * a1[ch] + w10 * a2[ch] + w11 * a3[ch];
                else Blend4(a0, a1, a2, a3, w00, w01, w10, w11, o, c);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Blend4(float* a, float* b, float* e, float* f, float wa, float wb, float we, float wf, float* o, int c)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && c >= Vector<float>.Count)
        {
            var va = new Vector<float>(wa);
            var vb = new Vector<float>(wb);
            var ve = new Vector<float>(we);
            var vf = new Vector<float>(wf);
            for (; i + Vector<float>.Count <= c; i += Vector<float>.Count)
            {
                Vector<float> s = Unsafe.ReadUnaligned<Vector<float>>(a + i) * va
                    + Unsafe.ReadUnaligned<Vector<float>>(b + i) * vb
                    + Unsafe.ReadUnaligned<Vector<float>>(e + i) * ve
                    + Unsafe.ReadUnaligned<Vector<float>>(f + i) * vf;
                Unsafe.WriteUnaligned(o + i, s);
            }
        }
        for (; i < c; i++) o[i] = wa * a[i] + wb * b[i] + we * e[i] + wf * f[i];
    }

    /// <summary>
    /// PRelu with one slope per logical channel: storage is [outer, C, inner] (inner = the product of the
    /// physical dims after the channel axis; 1 for channels-last).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void PRelu(ReadOnlySpan<float> src, Span<float> dst, float[] slope, int inner)
    {
        int c = slope.Length;
        long block = (long)c * inner;
        if (src.Length % block != 0 || dst.Length != src.Length)
            throw new ArgumentException("PRelu: shape mismatch.");
        int outer = checked((int)(src.Length / block));
        fixed (float* sp0 = src, dp0 = dst, wp0 = slope)
        {
            float* sp = sp0, dp = dp0, wp = wp0;
            if (inner == 1)
            {
                Nhwc.For(outer, src.Length, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (r) =>
                {
                    float* s = sp + (long)r * c, d = dp + (long)r * c;
                    int i = 0;
                    if (Vector.IsHardwareAccelerated)
                        for (; i + Vector<float>.Count <= c; i += Vector<float>.Count)
                        {
                            Vector<float> v = Unsafe.ReadUnaligned<Vector<float>>(s + i);
                            Vector<float> a = Unsafe.ReadUnaligned<Vector<float>>(wp + i);
                            Unsafe.WriteUnaligned(d + i, Vector.Max(v, Vector<float>.Zero) + a * Vector.Min(v, Vector<float>.Zero));
                        }
                    for (; i < c; i++) d[i] = s[i] < 0f ? s[i] * wp[i] : s[i];
                });
                return;
            }
            // channel planes (NCHW): each plane is one LeakyRelu (parallel inside when large)
            for (long k = 0; k < (long)outer * c; k++)
                Act.ApplyLeakyRelu(sp + k * inner, dp + k * inner, inner, wp[k % c]);
        }
    }

    /// <summary>
    /// SpaceToBatch (<paramref name="toBatch"/>) or BatchToSpace between space [n, c, h, w] and batch
    /// [n·b², c, hs, ws] (batch index (n·b + i)·b + j holds pixels (a·b + i, x·b + j)); storage
    /// channels-last when <paramref name="nhwc"/>. Space pixels past h / w read as zeros / are dropped.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    public static void SpaceBatch(ReadOnlySpan<float> src, Span<float> dst, int n, int c, int h, int w, int b, bool nhwc, bool toBatch)
    {
        int hs = (h + b - 1) / b, ws = (w + b - 1) / b;
        long space = (long)n * c * h * w, batch = (long)n * b * b * c * hs * ws;
        if (src.Length != (toBatch ? space : batch) || dst.Length != (toBatch ? batch : space))
            throw new ArgumentException("SpaceToBatch: shape mismatch.");
        fixed (float* sp0 = src, dp0 = dst)
        {
            float* sp = sp0, dp = dp0;
            // one task per (image, space row): it touches row y of the space tensor and row y / b of
            // sub-image (y % b, *) — disjoint writes in both directions
            int rows = n * hs * b;
            Nhwc.For(rows, space, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
            {
                int img = t / (hs * b), y = t % (hs * b), i = y % b, a = y / b;
                bool inside = y < h;
                if (!inside && !toBatch) return;
                for (int x = 0; x < ws * b; x++)
                {
                    int j = x % b, bx = x / b;
                    long bi = ((long)img * b + i) * b + j;
                    if (nhwc)
                    {
                        long boff = ((bi * hs + a) * ws + bx) * c;
                        long soff = (((long)img * h + y) * w + x) * c;
                        if (toBatch)
                        {
                            if (inside && x < w) Buffer.MemoryCopy(sp + soff, dp + boff, c * 4L, c * 4L);
                            else new Span<float>(dp + boff, c).Clear();
                        }
                        else if (x < w) Buffer.MemoryCopy(sp + boff, dp + soff, c * 4L, c * 4L);
                    }
                    else
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            long boff = ((bi * c + ch) * hs + a) * ws + bx;
                            long soff = (((long)img * c + ch) * h + y) * w + x;
                            if (toBatch) dp[boff] = inside && x < w ? sp[soff] : 0f;
                            else if (x < w) dp[soff] = sp[boff];
                        }
                    }
                }
            });
        }
    }
}
