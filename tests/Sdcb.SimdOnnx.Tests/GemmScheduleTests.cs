using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// <see cref="GemmSchedule"/> (2-D task grid, K blocking with accumulation into dst) on the active
/// SIMD tier: bit-identical to the old scheduling (<see cref="Nhwc.GemmSched"/> off) — K blocking keeps
/// every element's summation order — and close to a double-precision reference. Shapes cover row
/// tails (M % tile), lane tails (N % 16), odd 16-oc block counts (AVX-512 pairs), K around and well
/// above the K block, several M sub-blocks per task, and 1 / 3 / 8 thread budgets.
/// </summary>
[Collection(TierToggle.Name)]
public class GemmScheduleTests
{
    public static TheoryData<int, int, int, int> GemmShapes()
    {
        var d = new TheoryData<int, int, int, int>();
        int[][] s =
        [
            [1, 3, 16], [5, 7, 3], [6, 256, 16], [7, 257, 24], [61, 300, 33], [13, 1030, 48],
            [300, 700, 80], [250, 129, 64], [1000, 513, 40], [97, 4, 512], [12, 3328, 32],
        ];
        int act = 0;
        foreach (int[] x in s) d.Add(x[0], x[1], x[2], act++ % 6);
        return d;
    }

    [Theory]
    [MemberData(nameof(GemmShapes))]
    public void Gemm_MatchesOldScheduling_AndReference(int m, int k, int n, int act)
    {
        var rng = new Random(m * 7919 + k * 31 + n);
        float[] a = rng.Array(m * k), b = rng.Array(k * n), bias = rng.Array(n);
        NhwcConvPlan kp = Nhwc.PackGemm(b, k, n, false, bias);
        float[] want = Reference(a, b, bias, null, m, k, n, (ActivationKind)act);
        foreach (int threads in new[] { 1, 3, 8 })
            Check(dst => Nhwc.Gemm(a, m, k, dst, n, kp, (ActivationKind)act), m * n, threads, want, k);
    }

    [Theory]
    [InlineData(9, 11, 40, 36, false, 1, 1)]
    [InlineData(5, 7, 300, 24, true, 0, 1)]      // K blocked, lane tail, residual
    [InlineData(13, 17, 520, 64, true, 1, 1)]    // residual + Relu in the last K block
    [InlineData(4, 25, 700, 48, true, 4, 1)]     // residual + HardSwish (in-place epilogue)
    [InlineData(6, 10, 257, 80, false, 2, 3)]    // batch folded into M, sigmoid
    [InlineData(3, 40, 1100, 33, true, 5, 2)]    // swish, row and lane tails
    public void Conv1x1_MatchesOldScheduling_AndReference(int h, int w, int ic, int oc, bool residual, int act, int batch)
    {
        var rng = new Random(h * 131 + w * 17 + ic + oc);
        int m = batch * h * w;
        float[] x = rng.Array(m * ic), wt = rng.Array(oc * ic), bias = rng.Array(oc);
        float[]? res = residual ? rng.Array(m * oc) : null;
        var p = new ConvP { Pads = [0, 0, 0, 0], Strides = [1, 1], Dilations = [1, 1], Kernel = [1, 1], Act = (ActivationKind)act };
        NhwcConvPlan kp = Nhwc.Pack(wt, [oc, ic, 1, 1], bias, 1, ic);
        // conv weights [oc][ic] = Gemm B [K,N] transposed
        float[] bt = new float[ic * oc];
        for (int o = 0; o < oc; o++)
            for (int c = 0; c < ic; c++) bt[c * oc + o] = wt[o * ic + c];
        float[] want = Reference(x, bt, bias, res, m, ic, oc, (ActivationKind)act);
        foreach (int threads in new[] { 1, 3, 8 })
            Check(dst => Nhwc.Conv(x, h, w, ic, dst, h, w, oc, p, kp, res ?? [], batch), m * oc, threads, want, ic);
    }

    [Theory]
    [InlineData(105, 64, 6, 1024, 625, 16)]
    [InlineData(1667, 16, 6, 256, 10000, 16)]
    [InlineData(7, 30, 6, 480, 40, 4)]
    [InlineData(3, 1, 10, 16, 25, 8)]
    public void Grid_StaysWithinBudgetAndShape(int mt, int nu, int mr, int n, int m, int p)
    {
        (int gm, int gn) = GemmSchedule.Plan.Grid(mt, nu, mr, 16, m, n, p);
        Assert.InRange(gm, 1, mt);
        Assert.InRange(gn, 1, nu);
        Assert.True(gm * gn <= p, $"{gm}x{gn} tasks > {p} threads");
    }

    private static void Check(Action<float[]> run, int len, int threads, float[] want, int k)
    {
        bool keep = Nhwc.GemmSched;
        float[] old = new float[len], got = new float[len];
        try
        {
            using (Par.Use(threads))
            {
                Nhwc.GemmSched = false;
                run(old);
                Nhwc.GemmSched = true;
                run(got);
            }
        }
        finally { Nhwc.GemmSched = keep; }
        for (int i = 0; i < len; i++)
        {
            if (BitConverter.SingleToInt32Bits(old[i]) != BitConverter.SingleToInt32Bits(got[i]))
                Assert.Fail($"threads {threads}, element {i}: old scheduling {old[i]:R} vs new {got[i]:R}");
            float tol = 1e-5f * k + 1e-4f * Math.Abs(want[i]);
            if (!(Math.Abs(got[i] - want[i]) <= tol))
                Assert.Fail($"threads {threads}, element {i}: {got[i]:R} vs reference {want[i]:R}");
        }
    }

    private static float[] Reference(float[] a, float[] b, float[] bias, float[]? add, int m, int k, int n, ActivationKind act)
    {
        float[] r = new float[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double s = bias[j];
                for (int c = 0; c < k; c++) s += (double)a[i * k + c] * b[c * n + j];
                if (add != null) s += add[i * n + j];
                r[i * n + j] = Nhwc.ActS((float)s, act);
            }
        return r;
    }
}
