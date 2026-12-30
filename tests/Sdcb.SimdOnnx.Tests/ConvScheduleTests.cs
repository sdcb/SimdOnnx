using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// The x86 conv schedules on top of <see cref="GemmSchedule"/>: the batched Winograd path
/// (<see cref="Nhwc.WinogradBatched"/>) and the implicit-GEMM KxK conv (<see cref="GemmSchedule.RunConv"/>)
/// are bit-identical to the paths they replace (fused <see cref="Nhwc.WinoTiles"/>, direct row kernels) and close
/// to a double-precision reference. Shapes cover output tails (oh / ow % 4, oc % 16), residuals, activations,
/// reflect padding, dilation, stride 2, 2x2 kernels and batches; 3 / 8 thread budgets. On tiers without the
/// schedules both runs take the same path and the tests only check the reference.
/// </summary>
[Collection(TierToggle.Name)]
public class ConvScheduleTests
{
    [Theory]
    [InlineData(34, 30, 96, 96, false, 1, false)]
    [InlineData(33, 37, 128, 72, true, 0, false)]    // oc tail (80-lane U), residual
    [InlineData(40, 41, 112, 112, false, 4, true)]   // reflect pad, HardSwish
    [InlineData(64, 64, 64, 256, true, 2, false)]    // several groups? (tiles 256), sigmoid + residual
    public void WinogradBatched_MatchesFused_AndReference(int h, int w, int ic, int oc, bool residual, int act, bool reflect)
    {
        var rng = new Random(h * 977 + w * 31 + ic * 7 + oc);
        float[] x = rng.Array(h * w * ic), wt = rng.Array(oc * ic * 9), bias = rng.Array(oc);
        for (int i = 0; i < wt.Length; i++) wt[i] *= 0.1f;
        float[]? res = residual ? rng.Array(h * w * oc) : null;
        var p = new ConvP
        {
            Pads = [1, 1, 1, 1], Strides = [1, 1], Dilations = [1, 1], Kernel = [3, 3], Act = (ActivationKind)act,
            PadMode = reflect ? PadMode.Reflect : PadMode.Constant,
        };
        bool winograd = Nhwc.WinogradEligible(p, [oc, ic, 3, 3], ic);
        Assert.Equal(Nhwc.s_winograd && System.Numerics.Vector.IsHardwareAccelerated, winograd);
        NhwcConvPlan kp = Nhwc.Pack(wt, [oc, ic, 3, 3], bias, 1, ic, denseW: !winograd);
        if (winograd) kp.WinoU = Nhwc.PackWinograd(wt, oc, ic);
        float[] want = Reference(x, 1, h, w, ic, wt, bias, res, oc, 3, 3, 1, 1, 1, h, w, reflect, (ActivationKind)act);
        bool keep = Nhwc.WinoBatch;
        try
        {
            foreach (int threads in new[] { 3, 8 })
                Compare(on => Nhwc.WinoBatch = on, dst => Nhwc.Conv(x, h, w, ic, dst, h, w, oc, p, kp, res ?? []),
                    h * w * oc, threads, want, ic * 9, 2e-3f);
        }
        finally { Nhwc.WinoBatch = keep; }
    }

    [Theory]
    [InlineData(1, 21, 19, 32, 40, 3, 2, 1, 1, false, 1, false)]   // stride 2, oc tail
    [InlineData(1, 30, 26, 16, 32, 2, 1, 0, 1, true, 0, false)]    // 2x2 s1 pad 0, residual
    [InlineData(1, 25, 23, 24, 48, 3, 1, 2, 2, false, 4, false)]   // dilation 2, HardSwish
    [InlineData(2, 17, 15, 8, 33, 3, 1, 1, 1, true, 5, true)]      // batch 2, reflect, swish, K = 72
    [InlineData(1, 12, 50, 258, 128, 3, 1, 1, 1, false, 1, false)] // ic not a multiple of 8, K blocked
    [InlineData(1, 9, 11, 64, 96, 5, 2, 2, 1, true, 2, false)]     // 5x5 s2
    public void ConvGemm_MatchesDirect_AndReference(int batch, int h, int w, int ic, int oc, int k, int s, int pad, int dil,
        bool residual, int act, bool reflect)
    {
        var rng = new Random(batch * 13 + h * 977 + w * 31 + ic * 7 + oc + k);
        int oh = (h + 2 * pad - dil * (k - 1) - 1) / s + 1, ow = (w + 2 * pad - dil * (k - 1) - 1) / s + 1;
        float[] x = rng.Array(batch * h * w * ic), wt = rng.Array(oc * ic * k * k), bias = rng.Array(oc);
        float[]? res = residual ? rng.Array(batch * oh * ow * oc) : null;
        var p = new ConvP
        {
            Pads = [pad, pad, pad, pad], Strides = [s, s], Dilations = [dil, dil], Kernel = [k, k], Act = (ActivationKind)act,
            PadMode = reflect ? PadMode.Reflect : PadMode.Constant,
        };
        NhwcConvPlan kp = Nhwc.Pack(wt, [oc, ic, k, k], bias, 1, ic);
        float[] want = Reference(x, batch, h, w, ic, wt, bias, res, oc, k, k, s, pad, dil, oh, ow, reflect, (ActivationKind)act);
        bool keep = GemmSchedule.ConvGemm;
        try
        {
            foreach (int threads in new[] { 3, 8 })
                Compare(on => GemmSchedule.ConvGemm = on,
                    dst => Nhwc.Conv(x, h, w, ic, dst, oh, ow, oc, p, kp, res ?? [], batch),
                    batch * oh * ow * oc, threads, want, ic * k * k, 1e-4f);
        }
        finally { GemmSchedule.ConvGemm = keep; }
    }

    private static void Compare(Action<bool> toggle, Action<float[]> run, int len, int threads, float[] want, int k, float rel)
    {
        float[] old = new float[len], got = new float[len];
        using (Par.Use(threads))
        {
            toggle(false);
            run(old);
            toggle(true);
            run(got);
        }
        for (int i = 0; i < len; i++)
        {
            if (BitConverter.SingleToInt32Bits(old[i]) != BitConverter.SingleToInt32Bits(got[i]))
                Assert.Fail($"threads {threads}, element {i}: old path {old[i]:R} vs new {got[i]:R}");
            float tol = 1e-5f * k + rel * Math.Abs(want[i]) + rel;
            if (!(Math.Abs(got[i] - want[i]) <= tol))
                Assert.Fail($"threads {threads}, element {i}: {got[i]:R} vs reference {want[i]:R}");
        }
    }

    private static int Src(int i, int n, bool reflect)
    {
        if ((uint)i < (uint)n) return i;
        if (!reflect) return -1;
        return Nhwc.Reflect(i, n);
    }

    /// <summary>NHWC conv in double: x [batch, h, w, ic], weights ONNX [oc][ic][kh][kw].</summary>
    private static float[] Reference(float[] x, int batch, int h, int w, int ic, float[] wt, float[] bias, float[]? add, int oc,
        int kh, int kw, int s, int pad, int dil, int oh, int ow, bool reflect, ActivationKind act)
    {
        float[] r = new float[batch * oh * ow * oc];
        for (int b = 0; b < batch; b++)
            for (int y = 0; y < oh; y++)
                for (int xo = 0; xo < ow; xo++)
                    for (int o = 0; o < oc; o++)
                    {
                        double acc = bias[o];
                        for (int ky = 0; ky < kh; ky++)
                        {
                            int sy = Src(y * s - pad + ky * dil, h, reflect);
                            if (sy < 0) continue;
                            for (int kx = 0; kx < kw; kx++)
                            {
                                int sx = Src(xo * s - pad + kx * dil, w, reflect);
                                if (sx < 0) continue;
                                long px = ((long)(b * h + sy) * w + sx) * ic;
                                for (int c = 0; c < ic; c++)
                                    acc += (double)x[px + c] * wt[((o * ic + c) * kh + ky) * kw + kx];
                            }
                        }
                        long oi = ((long)(b * oh + y) * ow + xo) * oc + o;
                        if (add != null) acc += add[oi];
                        r[oi] = Nhwc.ActS((float)acc, act);
                    }
        return r;
    }
}
