using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Imaging;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Many threads sharing the process-wide Vulkan device: each builds its own models (graph compile +
/// const upload), creates / runs / disposes sessions (plain, multi-output loop, image) and keeps a
/// long-lived session, all at once, every result checked against the CPU. Duration and thread count:
/// SIMDONNX_VK_STRESS_SECONDS (default 2), SIMDONNX_VK_STRESS_THREADS (default 8).
/// </summary>
public class VkConcurrencyTests
{
    private sealed record Case(string Name, Func<OnnxModel> Model, int[] Shape, float[][] Inputs, float[][] Want);

    [SkippableFact]
    public void ConcurrentSessions_MatchCpu()
    {
        Skip.IfNot(VkBackend.TryGetDefault(out VkBackend? vk), "no Vulkan device");
        double seconds = double.TryParse(Environment.GetEnvironmentVariable("SIMDONNX_VK_STRESS_SECONDS"), out double s) ? s : 2;
        int threads = int.TryParse(Environment.GetEnvironmentVariable("SIMDONNX_VK_STRESS_THREADS"), out int t) ? t : 8;
        Case[] cases = Cases();
        var failures = new System.Collections.Concurrent.ConcurrentQueue<string>();
        long runs = 0;
        var stop = DateTime.UtcNow.AddSeconds(seconds);
        var workers = Enumerable.Range(0, threads).Select(ti => new Thread(() =>
        {
            try
            {
                // a long-lived session per thread, re-run between the short-lived ones
                Case keep = cases[ti % cases.Length];
                using VkInferenceSession kept = vk!.NewSession(keep.Model(), keep.Shape);
                for (int it = 0; DateTime.UtcNow < stop && failures.Count < 8; it++)
                {
                    if ((ti + it) % 5 == 4) { RunImage(vk, ti, it, failures); Interlocked.Increment(ref runs); continue; }
                    Case c = cases[(ti + it) % cases.Length];
                    // fresh model object every other time: graph build + const upload race the other threads
                    using (VkInferenceSession fresh = vk.NewSession(c.Model(), c.Shape))
                        Verify(fresh, c, $"t{ti} it{it} {c.Name}", failures);
                    Verify(kept, keep, $"t{ti} it{it} kept {keep.Name}", failures);
                    Interlocked.Add(ref runs, 2);
                }
            }
            catch (Exception ex) { failures.Enqueue($"t{ti}: {ex.GetType().Name}: {ex.Message}"); }
        })).ToArray();
        foreach (Thread w in workers) w.Start();
        foreach (Thread w in workers) w.Join();
        Assert.True(failures.IsEmpty, $"{failures.Count} failure(s) in {runs} runs on {vk!.DeviceName}:\n" + string.Join("\n", failures.Take(8)));
    }

    private static void Verify(VkInferenceSession s, Case c, string what, System.Collections.Concurrent.ConcurrentQueue<string> failures)
    {
        for (int k = 0; k < c.Inputs.Length; k++) c.Inputs[k].CopyTo(s.GetInput(k));
        s.Run();
        for (int k = 0; k < c.Want.Length; k++)
        {
            ReadOnlySpan<float> got = s.GetOutput(k);
            float[] want = c.Want[k];
            if (got.Length != want.Length) { failures.Enqueue($"{what}: output {k} length {got.Length} vs {want.Length}"); return; }
            float tol = 0.01f * want.Max(Math.Abs) + 0.02f;   // fp16 storage
            for (int i = 0; i < want.Length; i++)
                if (!(Math.Abs(got[i] - want[i]) <= tol))
                {
                    int zeros = 0;
                    foreach (float v in got) zeros += v == 0 ? 1 : 0;
                    failures.Enqueue($"{what}: output {k}[{i}] gpu={got[i]} cpu={want[i]} ({zeros}/{got.Length} zeros)");
                    return;
                }
        }
    }

    private static void RunImage(VkBackend vk, int ti, int it, System.Collections.Concurrent.ConcurrentQueue<string> failures)
    {
        float[] k = [1f, 0.5f, 0.25f];
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(18).Input("x", 1, 3, -1, -1)
            .Init("k", k, 1, 3, 1, 1).Node("Mul", ["x", "k"], ["y"]).Output("y").Build());
        using VkImageSession s = vk.CreateImageSession(m, new ImageSessionOptions { Normalization = PixelNormalization.Unit(ChannelOrder.Bgr) });
        int w = 40 + ti, h = 24 + it % 7, stride = w * 3;
        byte[] src = new byte[stride * h], dst = new byte[src.Length];
        new Random(ti * 1000 + it).NextBytes(src);
        s.Run(src, w, h, stride, dst, stride, PixelFormat.Bgr24);
        for (int i = 0; i < src.Length; i++)
        {
            int want = (int)Math.Round(src[i] * k[i % 3]);
            if (Math.Abs(dst[i] - want) > 1)
            {
                failures.Enqueue($"t{ti} it{it} image: [{i}] gpu={dst[i]} want={want}");
                return;
            }
        }
    }

    private static Case[] Cases()
    {
        var list = new List<Case>();
        void Add(string name, Func<byte[]> build, int[] shape, int inputs = 1)
        {
            byte[] bytes = build();
            OnnxModel m = OnnxModel.Load(bytes);
            using var cpu = new InferenceSession(GraphCompiler.Compile(m, shape));
            var rng = new Random(name.Length * 31 + shape.Sum());
            float[][] ins = new float[inputs][];
            for (int k = 0; k < inputs; k++)
            {
                ins[k] = Rand(rng, cpu.GetInput(k).Length, 1.5f);
                ins[k].CopyTo(cpu.GetInput(k));
            }
            cpu.Run();
            float[][] want = Enumerable.Range(0, cpu.OutputCount).Select(k => cpu.GetOutput(k).ToArray()).ToArray();
            list.Add(new Case(name, () => OnnxModel.Load(bytes), shape, ins, want));
        }

        // a deeper conv stack: hundreds of microseconds of device work per run
        Add("convs", () =>
        {
            var rng = new Random(1);
            var b = new OnnxBuilder().Input("x", 1, 16, 64, 96);
            string cur = "x";
            for (int l = 0; l < 6; l++)
            {
                b.Init($"W{l}", Rand(rng, 16 * 16 * 9, 0.15f), 16, 16, 3, 3).Init($"B{l}", Rand(rng, 16, 0.2f), 16)
                 .Node("Conv", [cur, $"W{l}", $"B{l}"], [$"c{l}"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }))
                 .Node("Relu", [$"c{l}"], [$"r{l}"]);
                cur = $"r{l}";
            }
            return b.Node("AveragePool", [cur], ["y"], ("kernel_shape", new[] { 2, 2 }), ("strides", new[] { 2, 2 })).Output("y").Build();
        }, [1, 16, 64, 96]);

        Add("softmax-matmul", () =>
        {
            var rng = new Random(5);
            return new OnnxBuilder().Input("x", 2, 3, 10, 8)
                .Init("W", Rand(rng, 8 * 37, 0.5f), 8, 37)
                .Init("V", Rand(rng, 2 * 3 * 37 * 12, 0.5f), 2, 3, 37, 12)
                .Node("MatMul", ["x", "W"], ["s"])
                .Node("Softmax", ["s"], ["a"], ("axis", -1))
                .Node("MatMul", ["a", "V"], ["y"])
                .Output("y").Build();
        }, [2, 3, 10, 8]);

        Add("depthwise-gemm", () =>
        {
            var rng = new Random(3);
            return new OnnxBuilder().Input("x", 1, 24, 20, 30)
                .Init("Wd", Rand(rng, 24 * 9, 0.4f), 24, 1, 3, 3).Init("Bd", Rand(rng, 24, 0.3f), 24)
                .Init("Wg", Rand(rng, 24 * 40, 0.3f), 24, 40)
                .Node("Conv", ["x", "Wd", "Bd"], ["d"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }), ("group", 24))
                .Node("Sigmoid", ["d"], ["g"]).Node("Mul", ["d", "g"], ["a"])
                .Node("Transpose", ["a"], ["t"], ("perm", new[] { 0, 2, 3, 1 }))
                .Node("MatMul", ["t", "Wg"], ["y"])
                .Output("y").Build();
        }, [1, 24, 20, 30]);

        // device Loop (entry / batch / exit command buffers, host-fed trip values), two outputs
        Add("loop", () =>
        {
            var body = new OnnxBuilder()
                .InputT("i", 7).InputT("c", 9).Input("acc", 2, 3)
                .Init("half", [0.5f]).Init("two", [2f])
                .Node("MatMul", ["x", "W"], ["xw"])
                .Node("Cast", ["i"], ["fi"], ("to", 1))
                .Node("Mul", ["acc", "half"], ["t"])
                .Node("Add", ["t", "xw"], ["t2"])
                .Node("Add", ["t2", "fi"], ["acc2"])
                .Node("Identity", ["c"], ["c2"])
                .Node("Mul", ["acc2", "two"], ["scan"])
                .Output("c2").Output("acc2").Output("scan");
            return new OnnxBuilder().Opset(13).Input("x", 2, 3)
                .Init("W", Enumerable.Range(0, 9).Select(v => (v - 4) * 0.25f).ToArray(), 3, 3)
                .InitI64("M", [20]).InitBool("cond", [true])
                .Node("Loop", ["M", "cond", "x"], ["accF", "scans"], ("body", body))
                .Output("accF").Output("scans").Build();
        }, [2, 3]);

        return list.ToArray();
    }

    private static float[] Rand(Random rng, int n, float scale) =>
        Enumerable.Range(0, n).Select(_ => ((float)rng.NextDouble() * 2 - 1) * scale).ToArray();
}
