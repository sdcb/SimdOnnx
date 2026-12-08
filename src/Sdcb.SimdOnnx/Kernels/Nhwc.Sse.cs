using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Sdcb.SimdOnnx.Engine;

using V4 = System.Runtime.Intrinsics.Vector128<float>;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// x64 SSE / SSE4.2 (128-bit, no FMA) tier for NHWC conv, Gemm, Winograd, ConvTranspose and
/// depthwise conv. x64 has 16 XMM registers and 2-operand destructive SSE mulps/addps, so an
/// isolated 6-row × 8-oc micro-kernel (12 accumulators + 2 weight vectors + 1 broadcast +
/// 1 scratch = 16 XMM registers) fits with zero spills and 1.5× fewer weight loads than 4×8
/// (and 3× better weight reuse than <see cref="TileVec4"/>). Large-<c>ic</c> 1×1 convs also
/// K-block (<c>Kc = 128</c>, 8 KB weight slice) across 48-pixel strips so weights stay L1d-resident.
/// Every reduction keeps the Vector&lt;float&gt; tier's exact per-lane op order.
/// </summary>
internal static unsafe partial class Nhwc
{
    /// <summary>x64 SSE tier switch: active only when AVX2+FMA / AVX-512 / NEON / WASM SIMD are absent.</summary>
    internal static bool UseSse => !UseAvx && !UseAvx512 && !UseNeon && !UsePacked && Sse.IsSupported;

    internal const int SseTile = 6;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V4 LdSse(float* p) => Sse.LoadVector128(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V4 MadSse(V4 acc, V4 a, V4 b) => Sse.Add(acc, Sse.Multiply(a, b));

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static V4 ActSlowSse(V4 v, ActivationKind act) => act switch
    {
        ActivationKind.Sigmoid => SimdMath.SigmoidCore(v),
        ActivationKind.Gelu => SimdMath.GeluCore(v),
        ActivationKind.Swish => Sse.Multiply(v, SimdMath.SigmoidCore(v)),
        _ => v,
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V4 ActSse(V4 v, ActivationKind act) => act switch
    {
        ActivationKind.None => v,
        ActivationKind.Relu => Sse.Max(v, V4.Zero),
        ActivationKind.HardSwish => Sse.Multiply(v, Sse.Min(Sse.Max(
            Sse.Add(Sse.Multiply(v, Vector128.Create(1f / 6f)), Vector128.Create(0.5f)),
            V4.Zero), Vector128.Create(1f))),
        _ => ActSlowSse(v, act),
    };

    /// <summary>
    /// <see cref="SseTile"/> rows × 16 oc: dst[r*ds + 0..15] = bias + Σ x·w, where ptrs[tap*ps + r]
    /// are row r's ic inputs of tap and wb + tap·wTap its [ic][16] weights. Runs both 8-oc halves
    /// in a single call (one callee-saved XMM prologue per 6-row tile, zero spills).
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    internal static void TileSseK(float** ptrs, int ps, int taps, int ic, long wTap, float* wb, float* bb, float* dst, int ds)
    {
        for (int h = 0; h < Ob; h += 8)
        {
            V4 a0 = LdSse(bb + h), b0 = LdSse(bb + h + 4);
            V4 a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
            V4 b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0;
            for (int tap = 0; tap < taps; tap++)
            {
                float** pp = ptrs + tap * ps;
                float* p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3], p4 = pp[4], p5 = pp[5];
                float* w = wb + tap * wTap + h;
                int c = 0;
                for (; c + 2 <= ic; c += 2, w += 2 * Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);

                    w0 = LdSse(w + Ob); w1 = LdSse(w + Ob + 4);
                    v = Vector128.Create(p0[c + 1]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c + 1]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c + 1]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c + 1]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c + 1]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c + 1]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
                for (; c < ic; c++, w += Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
            }
            float* d = dst + h;
            Sse.Store(d, a0); Sse.Store(d + 4, b0); d += ds;
            Sse.Store(d, a1); Sse.Store(d + 4, b1); d += ds;
            Sse.Store(d, a2); Sse.Store(d + 4, b2); d += ds;
            Sse.Store(d, a3); Sse.Store(d + 4, b3); d += ds;
            Sse.Store(d, a4); Sse.Store(d + 4, b4); d += ds;
            Sse.Store(d, a5); Sse.Store(d + 4, b5);
        }
    }

    /// <summary>1 or 2 tail rows × 16 oc in a single weight walk (zero wasted rows, half the weight traffic).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void TileSseTail12(float** ptrs, int ps, int rows, int taps, int ic, long wTap, float* wb, float* bb, float* dst, int ds)
    {
        if (rows == 1)
        {
            V4 a0 = LdSse(bb), a1 = LdSse(bb + 4), a2 = LdSse(bb + 8), a3 = LdSse(bb + 12);
            for (int tap = 0; tap < taps; tap++)
            {
                float* p0 = ptrs[tap * ps];
                float* w = wb + tap * wTap;
                for (int c = 0; c < ic; c++, w += Ob)
                {
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, LdSse(w));
                    a1 = MadSse(a1, v, LdSse(w + 4));
                    a2 = MadSse(a2, v, LdSse(w + 8));
                    a3 = MadSse(a3, v, LdSse(w + 12));
                }
            }
            Sse.Store(dst, a0); Sse.Store(dst + 4, a1); Sse.Store(dst + 8, a2); Sse.Store(dst + 12, a3);
            return;
        }
        // rows == 2: single pass over 16 oc, 8 accumulators + 2 broadcasts + 1 weight = 11 XMM regs
        V4 r00 = LdSse(bb), r01 = LdSse(bb + 4), r02 = LdSse(bb + 8), r03 = LdSse(bb + 12);
        V4 r10 = r00, r11 = r01, r12 = r02, r13 = r03;
        for (int tap = 0; tap < taps; tap++)
        {
            float** pp = ptrs + tap * ps;
            float* p0 = pp[0], p1 = pp[1];
            float* w = wb + tap * wTap;
            for (int c = 0; c < ic; c++, w += Ob)
            {
                V4 v0 = Vector128.Create(p0[c]), v1 = Vector128.Create(p1[c]);
                V4 wv = LdSse(w);
                r00 = MadSse(r00, v0, wv); r10 = MadSse(r10, v1, wv);
                wv = LdSse(w + 4);
                r01 = MadSse(r01, v0, wv); r11 = MadSse(r11, v1, wv);
                wv = LdSse(w + 8);
                r02 = MadSse(r02, v0, wv); r12 = MadSse(r12, v1, wv);
                wv = LdSse(w + 12);
                r03 = MadSse(r03, v0, wv); r13 = MadSse(r13, v1, wv);
            }
        }
        Sse.Store(dst, r00); Sse.Store(dst + 4, r01); Sse.Store(dst + 8, r02); Sse.Store(dst + 12, r03);
        float* d1 = dst + ds;
        Sse.Store(d1, r10); Sse.Store(d1 + 4, r11); Sse.Store(d1 + 8, r12); Sse.Store(d1 + 12, r13);
    }

    /// <summary>Residual / activation epilogue of a finished [rows][16] scratch tile (row stride
    /// <paramref name="ps"/>; part == outp with ps == oc runs it in place).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void StoreSse(float* part, int rows, float* outp, float* addp, int oc, int lanes, ActivationKind act, int ps = Ob)
    {
        if (lanes == Ob)
        {
            if (act == ActivationKind.None)
            {
                for (int r = 0; r < rows; r++, part += ps)
                {
                    float* o = outp + (long)r * oc;
                    V4 v0 = LdSse(part), v1 = LdSse(part + 4), v2 = LdSse(part + 8), v3 = LdSse(part + 12);
                    if (addp != null)
                    {
                        float* ad = addp + (long)r * oc;
                        v0 = Sse.Add(v0, LdSse(ad)); v1 = Sse.Add(v1, LdSse(ad + 4));
                        v2 = Sse.Add(v2, LdSse(ad + 8)); v3 = Sse.Add(v3, LdSse(ad + 12));
                    }
                    Sse.Store(o, v0); Sse.Store(o + 4, v1); Sse.Store(o + 8, v2); Sse.Store(o + 12, v3);
                }
                return;
            }
            if (act == ActivationKind.Relu)
            {
                V4 z = V4.Zero;
                for (int r = 0; r < rows; r++, part += ps)
                {
                    float* o = outp + (long)r * oc;
                    V4 v0 = LdSse(part), v1 = LdSse(part + 4), v2 = LdSse(part + 8), v3 = LdSse(part + 12);
                    if (addp != null)
                    {
                        float* ad = addp + (long)r * oc;
                        v0 = Sse.Add(v0, LdSse(ad)); v1 = Sse.Add(v1, LdSse(ad + 4));
                        v2 = Sse.Add(v2, LdSse(ad + 8)); v3 = Sse.Add(v3, LdSse(ad + 12));
                    }
                    Sse.Store(o, Sse.Max(v0, z)); Sse.Store(o + 4, Sse.Max(v1, z));
                    Sse.Store(o + 8, Sse.Max(v2, z)); Sse.Store(o + 12, Sse.Max(v3, z));
                }
                return;
            }
            if (act == ActivationKind.HardSwish)
            {
                V4 c6 = Vector128.Create(1f / 6f), half = Vector128.Create(0.5f), z = V4.Zero, one = Vector128.Create(1f);
                for (int r = 0; r < rows; r++, part += ps)
                {
                    float* o = outp + (long)r * oc;
                    V4 v0 = LdSse(part), v1 = LdSse(part + 4), v2 = LdSse(part + 8), v3 = LdSse(part + 12);
                    if (addp != null)
                    {
                        float* ad = addp + (long)r * oc;
                        v0 = Sse.Add(v0, LdSse(ad)); v1 = Sse.Add(v1, LdSse(ad + 4));
                        v2 = Sse.Add(v2, LdSse(ad + 8)); v3 = Sse.Add(v3, LdSse(ad + 12));
                    }
                    Sse.Store(o, Sse.Multiply(v0, Sse.Min(Sse.Max(Sse.Add(Sse.Multiply(v0, c6), half), z), one)));
                    Sse.Store(o + 4, Sse.Multiply(v1, Sse.Min(Sse.Max(Sse.Add(Sse.Multiply(v1, c6), half), z), one)));
                    Sse.Store(o + 8, Sse.Multiply(v2, Sse.Min(Sse.Max(Sse.Add(Sse.Multiply(v2, c6), half), z), one)));
                    Sse.Store(o + 12, Sse.Multiply(v3, Sse.Min(Sse.Max(Sse.Add(Sse.Multiply(v3, c6), half), z), one)));
                }
                return;
            }
            for (int r = 0; r < rows; r++, part += ps)
            {
                float* o = outp + (long)r * oc;
                V4 v0 = LdSse(part), v1 = LdSse(part + 4), v2 = LdSse(part + 8), v3 = LdSse(part + 12);
                if (addp != null)
                {
                    float* ad = addp + (long)r * oc;
                    v0 = Sse.Add(v0, LdSse(ad)); v1 = Sse.Add(v1, LdSse(ad + 4));
                    v2 = Sse.Add(v2, LdSse(ad + 8)); v3 = Sse.Add(v3, LdSse(ad + 12));
                }
                Sse.Store(o, ActSlowSse(v0, act)); Sse.Store(o + 4, ActSlowSse(v1, act));
                Sse.Store(o + 8, ActSlowSse(v2, act)); Sse.Store(o + 12, ActSlowSse(v3, act));
            }
            return;
        }
        for (int r = 0; r < rows; r++, part += ps)
        {
            float* o = outp + (long)r * oc;
            float* ad = addp == null ? null : addp + (long)r * oc;
            int l4 = 0;
            for (; l4 + 4 <= lanes; l4 += 4)
            {
                V4 v = LdSse(part + l4);
                if (ad != null) v = Sse.Add(v, LdSse(ad + l4));
                Sse.Store(o + l4, ActSse(v, act));
            }
            for (int l = l4; l < lanes; l++)
                o[l] = ActS(ad != null ? part[l] + ad[l] : part[l], act);
        }
    }

    /// <summary>
    /// Strip-level 6-row × 16-oc pointwise / Gemm driver: saves callee-saved XMM6..XMM15 ONCE per
    /// strip (up to 48 pixels), keeps all 16 XMM registers in the 6×8 k-loop with zero spills, and
    /// hands finished 6-row tiles to <see cref="StoreSse"/> (or stores directly when <c>act</c> is
    /// <see cref="ActivationKind.None"/> or <see cref="ActivationKind.Relu"/>). Caller supplies
    /// <paramref name="part"/> so this method stays frame-pointer-free with zero stackalloc overhead.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static void Pointwise6x16StripSse(float* sp, int fullRows, int ic, float* wb, float* bb,
        float* outp, float* addp, int oc, int lanes, ActivationKind act, float* part)
    {
        bool directNone = lanes == Ob && addp == null && act == ActivationKind.None;
        bool directRelu = lanes == Ob && addp == null && act == ActivationKind.Relu;
        for (int off = 0; off < fullRows; off += SseTile)
        {
            float* p0 = sp + (long)off * ic;
            float* p1 = p0 + ic, p2 = p1 + ic, p3 = p2 + ic, p4 = p3 + ic, p5 = p4 + ic;
            float* oBase = outp + (long)off * oc;
            for (int h = 0; h < Ob; h += 8)
            {
                V4 a0 = LdSse(bb + h), b0 = LdSse(bb + h + 4);
                V4 a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
                V4 b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0;
                float* w = wb + h;
                int c = 0;
                for (; c + 2 <= ic; c += 2, w += 2 * Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);

                    w0 = LdSse(w + Ob); w1 = LdSse(w + Ob + 4);
                    v = Vector128.Create(p0[c + 1]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c + 1]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c + 1]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c + 1]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c + 1]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c + 1]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
                for (; c < ic; c++, w += Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
                if (directNone)
                {
                    float* d = oBase + h;
                    Sse.Store(d, a0); Sse.Store(d + 4, b0); d += oc;
                    Sse.Store(d, a1); Sse.Store(d + 4, b1); d += oc;
                    Sse.Store(d, a2); Sse.Store(d + 4, b2); d += oc;
                    Sse.Store(d, a3); Sse.Store(d + 4, b3); d += oc;
                    Sse.Store(d, a4); Sse.Store(d + 4, b4); d += oc;
                    Sse.Store(d, a5); Sse.Store(d + 4, b5);
                }
                else if (directRelu)
                {
                    V4 z = V4.Zero;
                    float* d = oBase + h;
                    Sse.Store(d, Sse.Max(a0, z)); Sse.Store(d + 4, Sse.Max(b0, z)); d += oc;
                    Sse.Store(d, Sse.Max(a1, z)); Sse.Store(d + 4, Sse.Max(b1, z)); d += oc;
                    Sse.Store(d, Sse.Max(a2, z)); Sse.Store(d + 4, Sse.Max(b2, z)); d += oc;
                    Sse.Store(d, Sse.Max(a3, z)); Sse.Store(d + 4, Sse.Max(b3, z)); d += oc;
                    Sse.Store(d, Sse.Max(a4, z)); Sse.Store(d + 4, Sse.Max(b4, z)); d += oc;
                    Sse.Store(d, Sse.Max(a5, z)); Sse.Store(d + 4, Sse.Max(b5, z));
                }
                else
                {
                    float* d = part + h;
                    Sse.Store(d, a0); Sse.Store(d + 4, b0); d += Ob;
                    Sse.Store(d, a1); Sse.Store(d + 4, b1); d += Ob;
                    Sse.Store(d, a2); Sse.Store(d + 4, b2); d += Ob;
                    Sse.Store(d, a3); Sse.Store(d + 4, b3); d += Ob;
                    Sse.Store(d, a4); Sse.Store(d + 4, b4); d += Ob;
                    Sse.Store(d, a5); Sse.Store(d + 4, b5);
                }
            }
            if (!directNone && !directRelu)
                StoreSse(part, SseTile, oBase, addp == null ? null : addp + (long)off * oc, oc, lanes, act);
        }
    }

    /// <summary>
    /// Flattened 1×1 stride-1 pad-0 conv on SSE: treats [batch*oh*ow, ic] × [ic, oc] as a flat GEMM
    /// with 48-pixel strips (8 × 6-row tiles) sharing one weight-panel walk in L2 and one callee-saved
    /// XMM prologue per strip.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void Conv1x1Sse(ReadOnlySpan<float> src, int m, int ic, Span<float> dst, int oc,
        NhwcConvPlan kp, ReadOnlySpan<float> add, ActivationKind act)
    {
        const int G = 8;                  // 8 tiles × 6 rows = 48 pixels per strip
        const int StripRows = G * SseTile;
        int nb = kp.Blocks, tiles = (m + SseTile - 1) / SseTile, groups = (tiles + G - 1) / G;
        bool hasAdd = !add.IsEmpty;
        fixed (float* sp0 = src, dp0 = dst, ap0 = add, wp0 = kp.W, bp0 = kp.Bias)
        {
            float* sp = sp0, dp = dp0, ap = hasAdd ? ap0 : null, wp = wp0, bp = bp0;
            bool direct = sp != dp;
            For(groups * nb, (long)m * oc * ic / 64, [MethodImpl(MethodImplCompat.AggressiveOptimization)] (t) =>
            {
                int g = t / nb, blk = t % nb;
                float* wb = wp + (long)blk * ic * Ob, bb = bp + blk * Ob;
                int lanes = Math.Min(Ob, oc - blk * Ob);
                int mStart = g * StripRows;
                int stripRows = Math.Min(StripRows, m - mStart);
                if (stripRows <= 0) return;

                int fullRows = (stripRows / SseTile) * SseTile;
                int tailRows = stripRows - fullRows;
                float* part = stackalloc float[SseTile * Ob];
                if (fullRows > 0 && direct)
                {
                    Pointwise6x16StripSse(sp + (long)mStart * ic, fullRows, ic, wb, bb,
                        dp + (long)mStart * oc + blk * Ob,
                        ap == null ? null : ap + (long)mStart * oc + blk * Ob, oc, lanes, act, part);
                }
                else if (fullRows > 0)
                {
                    float** ptrs = stackalloc float*[SseTile];
                    for (int off = 0; off < fullRows; off += SseTile)
                    {
                        int m0 = mStart + off;
                        for (int i = 0; i < SseTile; i++) ptrs[i] = sp + (long)(m0 + i) * ic;
                        TileSseK(ptrs, SseTile, 1, ic, (long)ic * Ob, wb, bb, part, Ob);
                        StoreSse(part, SseTile, dp + (long)m0 * oc + blk * Ob,
                            ap == null ? null : ap + (long)m0 * oc + blk * Ob, oc, lanes, act);
                    }
                }
                if (tailRows > 0)
                {
                    int m0 = mStart + fullRows;
                    float** ptrs = stackalloc float*[SseTile];
                    for (int i = 0; i < SseTile; i++) ptrs[i] = sp + (long)(m0 + Math.Min(i, tailRows - 1)) * ic;
                    if (tailRows <= 2)
                        TileSseTail12(ptrs, SseTile, tailRows, 1, ic, (long)ic * Ob, wb, bb, part, Ob);
                    else
                        TileSseK(ptrs, SseTile, 1, ic, (long)ic * Ob, wb, bb, part, Ob);
                    StoreSse(part, tailRows, dp + (long)m0 * oc + blk * Ob,
                        ap == null ? null : ap + (long)m0 * oc + blk * Ob, oc, lanes, act);
                }
            });
        }
    }

    /// <summary>
    /// <see cref="GemmSchedule"/> K-block kernel on SSE: <paramref name="tiles"/> full 6-row × 16-oc
    /// tiles (rows a + r·lda, k = 0..kc-1, weights wb [kc][16]) in one call — one callee-saved XMM
    /// prologue per strip, as <see cref="Pointwise6x16StripSse"/>, same op order. Init = bias, or
    /// (bb == null) the partial sums in dst; optional Relu; stored to dst + r·ds.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    internal static void GStripSseK(float* a, long lda, int tiles, int kc, float* wb, float* bb, float* dst, int ds, bool relu)
    {
        for (int t = 0; t < tiles; t++)
        {
            float* p0 = a + (long)t * SseTile * lda;
            float* p1 = p0 + lda, p2 = p1 + lda, p3 = p2 + lda, p4 = p3 + lda, p5 = p4 + lda;
            float* oBase = dst + (long)t * SseTile * ds;
            for (int h = 0; h < Ob; h += 8)
            {
                V4 a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5;
                if (bb != null)
                {
                    a0 = LdSse(bb + h); b0 = LdSse(bb + h + 4);
                    a1 = a2 = a3 = a4 = a5 = a0;
                    b1 = b2 = b3 = b4 = b5 = b0;
                }
                else
                {
                    float* s = oBase + h;
                    a0 = LdSse(s); b0 = LdSse(s + 4); s += ds;
                    a1 = LdSse(s); b1 = LdSse(s + 4); s += ds;
                    a2 = LdSse(s); b2 = LdSse(s + 4); s += ds;
                    a3 = LdSse(s); b3 = LdSse(s + 4); s += ds;
                    a4 = LdSse(s); b4 = LdSse(s + 4); s += ds;
                    a5 = LdSse(s); b5 = LdSse(s + 4);
                }
                float* w = wb + h;
                int c = 0;
                for (; c + 2 <= kc; c += 2, w += 2 * Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);

                    w0 = LdSse(w + Ob); w1 = LdSse(w + Ob + 4);
                    v = Vector128.Create(p0[c + 1]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c + 1]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c + 1]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c + 1]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c + 1]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c + 1]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
                for (; c < kc; c++, w += Ob)
                {
                    V4 w0 = LdSse(w), w1 = LdSse(w + 4);
                    V4 v = Vector128.Create(p0[c]);
                    a0 = MadSse(a0, v, w0); b0 = MadSse(b0, v, w1);
                    v = Vector128.Create(p1[c]);
                    a1 = MadSse(a1, v, w0); b1 = MadSse(b1, v, w1);
                    v = Vector128.Create(p2[c]);
                    a2 = MadSse(a2, v, w0); b2 = MadSse(b2, v, w1);
                    v = Vector128.Create(p3[c]);
                    a3 = MadSse(a3, v, w0); b3 = MadSse(b3, v, w1);
                    v = Vector128.Create(p4[c]);
                    a4 = MadSse(a4, v, w0); b4 = MadSse(b4, v, w1);
                    v = Vector128.Create(p5[c]);
                    a5 = MadSse(a5, v, w0); b5 = MadSse(b5, v, w1);
                }
                if (relu)
                {
                    V4 z = V4.Zero;
                    a0 = Sse.Max(a0, z); b0 = Sse.Max(b0, z); a1 = Sse.Max(a1, z); b1 = Sse.Max(b1, z);
                    a2 = Sse.Max(a2, z); b2 = Sse.Max(b2, z); a3 = Sse.Max(a3, z); b3 = Sse.Max(b3, z);
                    a4 = Sse.Max(a4, z); b4 = Sse.Max(b4, z); a5 = Sse.Max(a5, z); b5 = Sse.Max(b5, z);
                }
                float* d = oBase + h;
                Sse.Store(d, a0); Sse.Store(d + 4, b0); d += ds;
                Sse.Store(d, a1); Sse.Store(d + 4, b1); d += ds;
                Sse.Store(d, a2); Sse.Store(d + 4, b2); d += ds;
                Sse.Store(d, a3); Sse.Store(d + 4, b3); d += ds;
                Sse.Store(d, a4); Sse.Store(d + 4, b4); d += ds;
                Sse.Store(d, a5); Sse.Store(d + 4, b5);
            }
        }
    }

    /// <summary>
    /// SSE <see cref="GemmSchedule"/> strip (see <see cref="GStripAvx"/>): full tiles through
    /// <see cref="GStripSseK"/> accumulating in dst, the residual / activation epilogue on the last K
    /// block (Relu without residual in the kernel, else <see cref="StoreSse"/> in place); row / lane
    /// tail tiles run the whole K on the first block (<see cref="TileSseK"/> / <see cref="TileSseTail12"/>).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void GStripSse(in GemmArgs g, int t0, int t1, int blk, int k0, int kl, bool first, bool last)
    {
        int m = g.M, k = g.K, n = g.N, lanes = Math.Min(Ob, n - blk * Ob);
        float* wfull = g.W + (long)blk * k * Ob, bb = g.Bias + blk * Ob;
        ActivationKind act = g.Act;
        int fullEnd = lanes < Ob ? t0 : Math.Min(t1, m / SseTile);
        if (fullEnd > t0)
        {
            long m0 = (long)t0 * SseTile, o = m0 * n + blk * Ob;
            bool relu = last && act == ActivationKind.Relu && g.Add == null;
            GStripSseK(g.A + m0 * k + k0, k, fullEnd - t0, kl, wfull + (long)k0 * Ob, first ? bb : null, g.Dst + o, n, relu);
            if (last && !relu && (act != ActivationKind.None || g.Add != null))
                StoreSse(g.Dst + o, (fullEnd - t0) * SseTile, g.Dst + o, g.Add == null ? null : g.Add + o, n, Ob, act, n);
        }
        if (!first || fullEnd >= t1) return;
        float** ptrs = stackalloc float*[SseTile];
        float* part = stackalloc float[SseTile * Ob];
        for (int tile = fullEnd; tile < t1; tile++)
        {
            int m0 = tile * SseTile, rows = Math.Min(SseTile, m - m0);
            for (int i = 0; i < SseTile; i++) ptrs[i] = g.A + (long)(m0 + Math.Min(i, rows - 1)) * k;
            if (rows <= 2) TileSseTail12(ptrs, SseTile, rows, 1, k, (long)k * Ob, wfull, bb, part, Ob);
            else TileSseK(ptrs, SseTile, 1, k, (long)k * Ob, wfull, bb, part, Ob);
            long o = (long)m0 * n + blk * Ob;
            StoreSse(part, rows, g.Dst + o, g.Add == null ? null : g.Add + o, n, lanes, act);
        }
    }

    /// <summary><see cref="DenseRow"/> on x64 SSE: kh taps over NHWC kernel-row runs (kw·ic contiguous floats).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void DenseRowSse(in DenseArgs a, int y, int blk, float* orow, float* arow)
    {
        int kh = a.Kh, kw = a.Kw, ic = a.Ic, ow = a.Ow, oc = a.Oc, run = kw * ic;
        float** ptrs = stackalloc float*[SseTile * kh];
        float* part = stackalloc float[SseTile * Ob];
        float* wb = a.W + (long)blk * kh * run * Ob;
        float* bb = a.Bias + blk * Ob;
        int lanes = Math.Min(Ob, oc - blk * Ob);
        float* gather = null;
        for (int x0 = 0; x0 < ow; x0 += SseTile)
        {
            int rows = Math.Min(SseTile, ow - x0);
            for (int ky = 0; ky < kh; ky++)
            {
                int r = a.Rm[y * kh + ky];
                for (int i = 0; i < SseTile; i++)
                {
                    int* cmx = a.Cm + (x0 + Math.Min(i, rows - 1)) * kw;
                    int cx = cmx[0];
                    float* p;
                    if (r < 0) p = a.PadVec;
                    else if (cx >= 0 && cmx[kw - 1] == cx + kw - 1) p = a.Src + ((long)r * a.Iw + cx) * ic;
                    else
                    {
                        if (gather == null) gather = Pinned(ref t_runs, SseTile * kh * run);
                        p = gather + (ky * SseTile + i) * run;
                        for (int kx = 0; kx < kw; kx++)
                        {
                            int c = cmx[kx];
                            Buffer.MemoryCopy(c < 0 ? a.PadVec : a.Src + ((long)r * a.Iw + c) * ic, p + kx * ic, ic * 4L, ic * 4L);
                        }
                    }
                    ptrs[ky * SseTile + i] = p;
                }
            }
            long o = (long)x0 * oc + blk * Ob;
            if (rows <= 2)
                TileSseTail12(ptrs, SseTile, rows, kh, run, (long)run * Ob, wb, bb, part, Ob);
            else
                TileSseK(ptrs, SseTile, kh, run, (long)run * Ob, wb, bb, part, Ob);
            StoreSse(part, rows, orow + o, arow != null ? arow + o : null, oc, lanes, a.Act);
        }
    }

    /// <summary><see cref="Gemm"/> on x64 SSE.</summary>
    internal static void GemmSse(ReadOnlySpan<float> a, int m, int k, Span<float> dst, int n, NhwcConvPlan kp, ActivationKind act) =>
        Conv1x1Sse(a, m, k, dst, n, kp, default, act);

    // ======================== Depthwise (SSE) ========================
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DwStore4Sse(float* o, float* ad, int off, V4 acc, ActivationKind act)
    {
        if (ad != null) acc = Sse.Add(acc, LdSse(ad + off));
        Sse.Store(o + off, ActSse(acc, act));
    }

    /// <summary>Interior 4-pixel depthwise run on x64 SSE (2×16 full cache-line reads + 4×4 tail).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void DwRunSse(float** rows, int kh, int kw, int c, int ps, float* w, float* b, float* o, float* ad, ActivationKind act)
    {
        int ch = 0;
        for (; ch + 16 <= c; ch += 16)
        {
            DwRun2x16Sse(rows, kh, kw, c, ps, ch, w, b, o, ad, act);
            for (int ky = 0; ky < kh; ky++) rows[ky] += 2 * ps;
            DwRun2x16Sse(rows, kh, kw, c, ps, ch, w, b, o + 2 * c, ad == null ? null : ad + 2 * c, act);
            for (int ky = 0; ky < kh; ky++) rows[ky] -= 2 * ps;
        }
        for (; ch + 4 <= c; ch += 4)
            DwRun4x4Sse(rows, kh, kw, c, ps, ch, w, b, o, ad, act);
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void DwRun2x16Sse(float** rows, int kh, int kw, int c, int ps, int ch, float* w, float* b, float* o, float* ad, ActivationKind act)
    {
        V4 a0 = LdSse(b + ch), a1 = LdSse(b + ch + 4), a2 = LdSse(b + ch + 8), a3 = LdSse(b + ch + 12);
        V4 b0 = a0, b1 = a1, b2 = a2, b3 = a3;
        if (kw == 3)
        {
            for (int ky = 0; ky < kh; ky++)
            {
                float* sa = rows[ky] + ch, sb = sa + ps, wt = w + (long)ky * 3 * c + ch;
                V4 wv = LdSse(wt); a0 = MadSse(a0, LdSse(sa), wv); b0 = MadSse(b0, LdSse(sb), wv);
                wv = LdSse(wt + 4); a1 = MadSse(a1, LdSse(sa + 4), wv); b1 = MadSse(b1, LdSse(sb + 4), wv);
                wv = LdSse(wt + 8); a2 = MadSse(a2, LdSse(sa + 8), wv); b2 = MadSse(b2, LdSse(sb + 8), wv);
                wv = LdSse(wt + 12); a3 = MadSse(a3, LdSse(sa + 12), wv); b3 = MadSse(b3, LdSse(sb + 12), wv);

                sa += c; sb += c; wt += c;
                wv = LdSse(wt); a0 = MadSse(a0, LdSse(sa), wv); b0 = MadSse(b0, LdSse(sb), wv);
                wv = LdSse(wt + 4); a1 = MadSse(a1, LdSse(sa + 4), wv); b1 = MadSse(b1, LdSse(sb + 4), wv);
                wv = LdSse(wt + 8); a2 = MadSse(a2, LdSse(sa + 8), wv); b2 = MadSse(b2, LdSse(sb + 8), wv);
                wv = LdSse(wt + 12); a3 = MadSse(a3, LdSse(sa + 12), wv); b3 = MadSse(b3, LdSse(sb + 12), wv);

                sa += c; sb += c; wt += c;
                wv = LdSse(wt); a0 = MadSse(a0, LdSse(sa), wv); b0 = MadSse(b0, LdSse(sb), wv);
                wv = LdSse(wt + 4); a1 = MadSse(a1, LdSse(sa + 4), wv); b1 = MadSse(b1, LdSse(sb + 4), wv);
                wv = LdSse(wt + 8); a2 = MadSse(a2, LdSse(sa + 8), wv); b2 = MadSse(b2, LdSse(sb + 8), wv);
                wv = LdSse(wt + 12); a3 = MadSse(a3, LdSse(sa + 12), wv); b3 = MadSse(b3, LdSse(sb + 12), wv);
            }
        }
        else
        {
            for (int ky = 0; ky < kh; ky++)
            {
                float* sa = rows[ky] + ch, sb = sa + ps, wt = w + (long)ky * kw * c + ch;
                for (int kx = 0; kx < kw; kx++, sa += c, sb += c, wt += c)
                {
                    V4 wv = LdSse(wt); a0 = MadSse(a0, LdSse(sa), wv); b0 = MadSse(b0, LdSse(sb), wv);
                    wv = LdSse(wt + 4); a1 = MadSse(a1, LdSse(sa + 4), wv); b1 = MadSse(b1, LdSse(sb + 4), wv);
                    wv = LdSse(wt + 8); a2 = MadSse(a2, LdSse(sa + 8), wv); b2 = MadSse(b2, LdSse(sb + 8), wv);
                    wv = LdSse(wt + 12); a3 = MadSse(a3, LdSse(sa + 12), wv); b3 = MadSse(b3, LdSse(sb + 12), wv);
                }
            }
        }
        DwStore4Sse(o, ad, ch, a0, act); DwStore4Sse(o, ad, ch + 4, a1, act);
        DwStore4Sse(o, ad, ch + 8, a2, act); DwStore4Sse(o, ad, ch + 12, a3, act);
        o += c;
        if (ad != null) ad += c;
        DwStore4Sse(o, ad, ch, b0, act); DwStore4Sse(o, ad, ch + 4, b1, act);
        DwStore4Sse(o, ad, ch + 8, b2, act); DwStore4Sse(o, ad, ch + 12, b3, act);
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void DwRun4x4Sse(float** rows, int kh, int kw, int c, int ps, int ch, float* w, float* b, float* o, float* ad, ActivationKind act)
    {
        V4 a0 = LdSse(b + ch), a1 = a0, a2 = a0, a3 = a0;
        for (int ky = 0; ky < kh; ky++)
        {
            float* s = rows[ky] + ch, wt = w + (long)ky * kw * c + ch;
            for (int kx = 0; kx < kw; kx++, s += c, wt += c)
            {
                V4 wv = LdSse(wt);
                a0 = MadSse(a0, LdSse(s), wv);
                a1 = MadSse(a1, LdSse(s + ps), wv);
                a2 = MadSse(a2, LdSse(s + 2 * ps), wv);
                a3 = MadSse(a3, LdSse(s + 3 * ps), wv);
            }
        }
        DwStore4Sse(o, ad, ch, a0, act);
        DwStore4Sse(o, ad, c + ch, a1, act);
        DwStore4Sse(o, ad, 2 * c + ch, a2, act);
        DwStore4Sse(o, ad, 3 * c + ch, a3, act);
    }

    /// <summary>Border/tail 1..4-pixel depthwise block on x64 SSE (returns first scalar-tail channel).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static int DwBlockSse(float** ptrs, int taps, int c, float* w, float* b, float* o, float* ad, int np, ActivationKind act)
    {
        int ch = 0;
        for (; ch + 16 <= c; ch += 16)
        {
            Dw2x16Sse(ptrs, ptrs + taps, taps, c, ch, w, b, o, ad, np >= 2, act);
            if (np > 2)
                Dw2x16Sse(ptrs + 2 * taps, ptrs + 3 * taps, taps, c, ch, w, b, o + 2 * c, ad == null ? null : ad + 2 * c, np >= 4, act);
        }
        for (; ch + 4 <= c; ch += 4)
            Dw4x4Sse(ptrs, taps, c, ch, w, b, o, ad, np, act);
        return ch;
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Dw2x16Sse(float** pa, float** pb, int taps, int c, int ch, float* w, float* b, float* o, float* ad, bool second, ActivationKind act)
    {
        V4 a0 = LdSse(b + ch), a1 = LdSse(b + ch + 4), a2 = LdSse(b + ch + 8), a3 = LdSse(b + ch + 12);
        V4 b0 = a0, b1 = a1, b2 = a2, b3 = a3;
        for (int t = 0; t < taps; t++)
        {
            float* wt = w + (long)t * c + ch, sa = pa[t] + ch, sb = pb[t] + ch;
            V4 w0 = LdSse(wt);
            a0 = MadSse(a0, LdSse(sa), w0); b0 = MadSse(b0, LdSse(sb), w0);
            V4 w1 = LdSse(wt + 4);
            a1 = MadSse(a1, LdSse(sa + 4), w1); b1 = MadSse(b1, LdSse(sb + 4), w1);
            V4 w2 = LdSse(wt + 8);
            a2 = MadSse(a2, LdSse(sa + 8), w2); b2 = MadSse(b2, LdSse(sb + 8), w2);
            V4 w3 = LdSse(wt + 12);
            a3 = MadSse(a3, LdSse(sa + 12), w3); b3 = MadSse(b3, LdSse(sb + 12), w3);
        }
        DwStore4Sse(o, ad, ch, a0, act); DwStore4Sse(o, ad, ch + 4, a1, act);
        DwStore4Sse(o, ad, ch + 8, a2, act); DwStore4Sse(o, ad, ch + 12, a3, act);
        if (!second) return;
        o += c;
        if (ad != null) ad += c;
        DwStore4Sse(o, ad, ch, b0, act); DwStore4Sse(o, ad, ch + 4, b1, act);
        DwStore4Sse(o, ad, ch + 8, b2, act); DwStore4Sse(o, ad, ch + 12, b3, act);
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static void Dw4x4Sse(float** p, int taps, int c, int ch, float* w, float* b, float* o, float* ad, int np, ActivationKind act)
    {
        V4 a0 = LdSse(b + ch), a1 = a0, a2 = a0, a3 = a0;
        float** p1 = p + taps, p2 = p + 2 * taps, p3 = p + 3 * taps;
        for (int t = 0; t < taps; t++)
        {
            V4 wv = LdSse(w + (long)t * c + ch);
            a0 = MadSse(a0, LdSse(p[t] + ch), wv);
            a1 = MadSse(a1, LdSse(p1[t] + ch), wv);
            a2 = MadSse(a2, LdSse(p2[t] + ch), wv);
            a3 = MadSse(a3, LdSse(p3[t] + ch), wv);
        }
        DwStore4Sse(o, ad, ch, a0, act);
        if (np > 1) DwStore4Sse(o, ad, c + ch, a1, act);
        if (np > 2) DwStore4Sse(o, ad, 2 * c + ch, a2, act);
        if (np > 3) DwStore4Sse(o, ad, 3 * c + ch, a3, act);
    }
}
