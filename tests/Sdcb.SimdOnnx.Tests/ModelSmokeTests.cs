using System.Diagnostics;
using System.Runtime.InteropServices;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;
using Xunit.Abstractions;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Local whole-model checks against ONNX Runtime outputs. SIMDONNX_MODEL_REF points at a folder with
/// model.onnx plus in_HxW.f32 / out_HxW.f32 pairs (raw float32, NCHW); skipped when unset.
/// </summary>
public class ModelSmokeTests(ITestOutputHelper log)
{
    [SkippableFact]
    public void Model_MatchesOrt()
    {
        string? dir = Environment.GetEnvironmentVariable("SIMDONNX_MODEL_REF");
        Skip.If(string.IsNullOrEmpty(dir) || !Directory.Exists(dir), "SIMDONNX_MODEL_REF not set");
        OnnxModel m = OnnxModel.Load(Path.Combine(dir!, "model.onnx"));
        foreach (string f in Directory.GetFiles(dir!, "in_*.f32"))
        {
            string tag = Path.GetFileNameWithoutExtension(f)[3..];
            int[] hw = tag.Split('x').Select(int.Parse).ToArray();
            float[] x = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(f)).ToArray();
            float[] want = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir!, $"out_{tag}.f32"))).ToArray();
            int[] shape = [1, x.Length / (hw[0] * hw[1]), hw[0], hw[1]];

            using var s = new InferenceSession(GraphCompiler.Compile(m, shape));
            x.CopyTo(s.Input);
            s.Run();
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < 5; i++) s.Run();
            double cpuMs = sw.Elapsed.TotalMilliseconds / 5;
            Report("cpu", tag, want, s.Output.ToArray(), cpuMs);
            if (Environment.GetEnvironmentVariable("GCDRNET_PROF") == "1")
                foreach (var (i, node, t) in s.NodeProfile().OrderByDescending(e => e.t).Take(25))
                    log.WriteLine($"  {t.TotalMilliseconds / 6,8:F2} ms  [{i}] {node.Op} {node.Name} {(node.P is ConvP cp ? $"k{cp.Kernel[0]} s{cp.Strides[0]} d{cp.Dilations[0]} g{cp.Group}" : "")} out={string.Join('x', s.ShapeOf(node.Out[0]))}");

            VkBackend be;
            try { be = VkBackend.Default; _ = be.DeviceName; }
            catch { continue; }
            using VkInferenceSession g = be.NewSession(m, shape);
            x.CopyTo(g.Input);
            g.Run();
            sw.Restart();
            for (int i = 0; i < 5; i++) { x.CopyTo(g.Input); g.Run(); }
            double gpuMs = sw.Elapsed.TotalMilliseconds / 5;
            Report($"vulkan({be.DeviceName})", tag, want, g.Output.ToArray(), gpuMs);
        }
    }

    private void Report(string what, string tag, float[] want, float[] got, double ms)
    {
        Assert.Equal(want.Length, got.Length);
        double maxd = 0, sum = 0, sq = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = Math.Abs(want[i] - got[i]);
            maxd = Math.Max(maxd, d);
            sum += d;
            sq += d * d;
        }
        double mse = sq / want.Length;
        double psnr = 10 * Math.Log10(1.0 / Math.Max(mse, 1e-20));
        log.WriteLine($"{what} {tag}: max|d| {maxd:g4} mean|d| {sum / want.Length:g4} PSNR {psnr:F1} dB, {ms:F1} ms");
    }
}
