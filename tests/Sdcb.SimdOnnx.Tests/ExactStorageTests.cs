using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// fp32 storage on the GPUs (<see cref="ExecPlan.ExactStorage"/>): runtime integers above fp16's 2048, GridSample
/// grids (fp16 quantizes a coordinate to ~0.12 px on a 500 px axis) and <see cref="CompileOptions.ExactStorage"/>
/// must match the CPU to fp32 rounding, on Vulkan here and Metal on the macOS runners.
/// </summary>
public class ExactStorageTests
{
    public static TheoryData<string> Backends() => new() { "vulkan", "metal" };

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void IntegersAbove2048_AreExact(string backend)
    {
        // x · 3 → int64 → float + x: indices / counters up to ~24000, odd ones unrepresentable in fp16
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", 1, 4, 16, 40)
            .Init("k", [3f])
            .Node("Mul", ["x", "k"], ["s"]).Node("Cast", ["s"], ["i"], ("to", 7)).Node("Cast", ["i"], ["f"], ("to", 1))
            .Node("Add", ["f", "x"], ["y"])
            .Output("y").Build());
        int[] shape = [1, 4, 16, 40];
        Assert.True(GraphCompiler.Compile(m, shape).ExactStorage);
        var rng = new Random(3);
        float[] x = new float[4 * 16 * 40];
        for (int i = 0; i < x.Length; i++) x[i] = 2049 + rng.Next(6000);
        float[]? got = Run(backend, m, shape, x, null);
        Skip.If(got is null, $"no {backend} device");
        for (int i = 0; i < x.Length; i++) Assert.Equal(x[i] * 4f, got![i]);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void GridSample_GridKeepsFp32(string backend)
    {
        // UVDoc-shaped: a full-resolution image resampled at a grid computed in the graph (clipped input
        // channels); fp16 grid storage misplaces samples by up to ~0.12 px, i.e. large errors on a noisy image
        int h = 48, w = 512;
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(16).Input("x", 1, 3, h, w)
            .InitI64("st", [0], 1).InitI64("en", [2], 1).InitI64("ax", [1], 1)
            .Node("Slice", ["x", "st", "en", "ax"], ["g2"])
            .Node("Transpose", ["g2"], ["gt"], ("perm", new[] { 0, 2, 3, 1 }))
            .Node("Clip", ["gt"], ["g"], ("min", -1f), ("max", 1f))
            .Node("GridSample", ["x", "g"], ["y"], ("mode", "bilinear"), ("padding_mode", "zeros"), ("align_corners", 0))
            .Output("y").Build());
        int[] shape = [1, 3, h, w];
        Assert.True(GraphCompiler.Compile(m, shape).ExactStorage);
        var rng = new Random(9);
        float[] x = new float[3 * h * w];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        float[] want = Cpu(m, shape, x);
        float[]? got = Run(backend, m, shape, x, null);
        Skip.If(got is null, $"no {backend} device");
        float maxd = 0;
        for (int i = 0; i < want.Length; i++) maxd = Math.Max(maxd, Math.Abs(got![i] - want[i]));
        Assert.True(maxd < 1e-3f, $"{backend}: max |gpu-cpu| {maxd}");
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void CompileOption_ForcesFp32(string backend)
    {
        // large-magnitude activations (a neck in the thousands) whose small differences decide the output
        var rng = new Random(4);
        int c = 8;
        float[] wts = new float[c * c * 9];
        for (int i = 0; i < wts.Length; i++) wts[i] = (float)(rng.NextDouble() * 2 - 1);
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Input("x", 1, c, 20, 24)
            .Init("W", wts, c, c, 3, 3).Init("big", [4000f]).Init("sub", [-4000f])
            .Node("Add", ["x", "big"], ["xb"])
            .Node("Conv", ["xb", "W"], ["cv"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }))
            .Node("Conv", ["xb", "W"], ["cv2"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }))
            .Node("Sub", ["cv", "cv2"], ["d"]).Node("Add", ["xb", "sub"], ["back"]).Node("Add", ["d", "back"], ["y"])
            .Output("y").Build());
        int[] shape = [1, c, 20, 24];
        var opt = new CompileOptions(true) { ExactStorage = true };
        float[] x = new float[c * 20 * 24];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        float[]? got = Run(backend, m, shape, x, opt);
        Skip.If(got is null, $"no {backend} device");
        // back = x exactly in fp32 (4000 + x - 4000), off by up to 2 in fp16 storage
        float maxd = 0;
        for (int i = 0; i < x.Length; i++) maxd = Math.Max(maxd, Math.Abs(got![i] - x[i]));
        Assert.True(maxd < 0.01f, $"{backend}: max |gpu-x| {maxd}");
    }

    private static float[] Cpu(OnnxModel m, int[] shape, float[] x)
    {
        using var s = new InferenceSession(GraphCompiler.Compile(m, shape));
        x.CopyTo(s.Input);
        s.Run();
        return s.Output.ToArray();
    }

    private static float[]? Run(string backend, OnnxModel m, int[] shape, float[] x, CompileOptions? opt)
    {
        if (backend == "vulkan")
        {
            VkBackend be;
            try { be = VkBackend.Default; _ = be.DeviceName; }
            catch { return null; }
            using VkInferenceSession s = opt is null ? be.NewSession(m, shape) : be.NewSession(m, shape, opt);
            x.CopyTo(s.Input);
            s.Run();
            return s.Output.ToArray();
        }
        if (!OperatingSystem.IsMacOS()) return null;
        MetalBackend mb;
        try { mb = MetalBackend.Default; _ = mb.DeviceName; }
        catch { return null; }
        using MtlInferenceSession ms = opt is null ? mb.NewSession(m, shape) : mb.NewSession(m, shape, opt);
        x.CopyTo(ms.Input);
        ms.Run();
        return ms.Output.ToArray();
    }
}
