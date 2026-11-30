using System.Text.Json;
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Raw PaddlePaddle exports (official ONNX, no onnxsim, dynamic dims) against ONNX Runtime goldens
/// (tools/make-raw-golden.py), on the CPU and on the GPU backends. The models come from
/// tools/fetch-paddle-models.* (artifacts/cache/paddle-raw); without them the tests skip.
/// </summary>
public class RawModelTests
{
    private sealed record Case(string Model, int[] Input, int[] Output, int Stride, float[] Values, int[]? Argmax);

    private static readonly Lazy<Case[]> s_cases = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "RawModels", "golden.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.EnumerateArray().Select(e => new Case(
            e.GetProperty("model").GetString()!,
            e.GetProperty("input").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            e.GetProperty("output").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            e.GetProperty("stride").GetInt32(),
            e.GetProperty("values").EnumerateArray().Select(x => x.GetSingle()).ToArray(),
            e.TryGetProperty("argmax", out var a) ? a.EnumerateArray().Select(x => x.GetInt32()).ToArray() : null)).ToArray();
    });

    public static TheoryData<int> CaseIndexes()
    {
        var d = new TheoryData<int>();
        for (int i = 0; i < 7; i++) d.Add(i);
        return d;
    }

    /// <summary>artifacts/cache/paddle-raw (or SIMDONNX_PADDLE_RAW), null when not fetched.</summary>
    internal static string? CacheDir()
    {
        if (Environment.GetEnvironmentVariable("SIMDONNX_PADDLE_RAW") is { Length: > 0 } env) return Directory.Exists(env) ? env : null;
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d is not null; d = d.Parent)
            if (File.Exists(Path.Combine(d.FullName, "Sdcb.SimdOnnx.slnx")))
            {
                string p = Path.Combine(d.FullName, "artifacts", "cache", "paddle-raw");
                return File.Exists(Path.Combine(p, ".complete")) ? p : null;
            }
        return null;
    }

    /// <summary>The deterministic input tools/make-raw-golden.py uses.</summary>
    internal static float[] Input(int[] shape)
    {
        int n = shape.Aggregate(1, (a, b) => a * b);
        var x = new float[n];
        for (long i = 0; i < n; i++)
            x[i] = (float)(Math.Sin(i * 0.013) * 0.6 + ((i * 7919) % 1000 / 1000.0 - 0.5) * 0.8);
        return x;
    }

    private static OnnxModel Load(string name)
    {
        string? dir = CacheDir();
        Skip.If(dir is null, "raw Paddle models not fetched (tools/fetch-paddle-models.*)");
        return OnnxModel.Load(Path.Combine(dir!, name + ".onnx"));
    }

    private static void Verify(Case c, int[] shape, ReadOnlySpan<float> got, float atol, float rtol, string what)
    {
        Assert.Equal(c.Output, shape);
        for (int k = 0; k < c.Values.Length; k++)
        {
            float want = c.Values[k], g = got[k * c.Stride];
            Assert.True(Math.Abs(g - want) <= atol + rtol * Math.Abs(want), $"{what} {c.Model}: [{k * c.Stride}] {g} vs onnxruntime {want}");
        }
        if (c.Argmax is { } am)
        {
            int cls = c.Output[^1];
            int diff = 0;
            for (int r = 0; r < am.Length; r++)
            {
                int best = 0;
                for (int j = 1; j < cls; j++) if (got[r * cls + j] > got[r * cls + best]) best = j;
                if (best != am[r]) diff++;
            }
            Assert.True(diff == 0, $"{what} {c.Model}: {diff}/{am.Length} rows argmax differ from onnxruntime");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(CaseIndexes))]
    public void Cpu_MatchesOnnxRuntime(int index)
    {
        Case c = s_cases.Value[index];
        OnnxModel m = Load(c.Model);
        // the production (NHWC) plan; the NCHW oracle plan does not cover batches > 1 / nearest resize of these graphs
        foreach (bool nhwc in new[] { true })
        {
            ExecPlan plan = GraphCompiler.Compile(m, c.Input, new CompileOptions(nhwc));
            Assert.False(plan.RuntimeIntegers, "shape math of a raw export must fold away");
            using var s = new InferenceSession(plan);
            Input(c.Input).CopyTo(s.Input);
            s.Run();
            Verify(c, s.OutputShape, s.Output, 1e-4f, 1e-3f, nhwc ? "cpu nhwc" : "cpu nchw");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(CaseIndexes))]
    public void Gpu_MatchesOnnxRuntime(int index)
    {
        Case c = s_cases.Value[index];
        OnnxModel m = Load(c.Model);
        float[] input = Input(c.Input);
        bool ran = false;
        VkBackend? be = null;
        try { be = VkBackend.Default; _ = be.DeviceName; } catch { be = null; }
        if (be is not null)
        {
            using VkInferenceSession s = be.NewSession(m, c.Input);
            input.CopyTo(s.Input);
            s.Run();
            // fp16 storage: probabilities to ~1e-2; the argmax of the sequence heads must not move
            Verify(c, s.OutputShape, s.Output, 0.03f, 0.03f, "vulkan");
            ran = true;
        }
        if (OperatingSystem.IsMacOS())
        {
            MetalBackend mb = MetalBackend.Default;
            using MtlInferenceSession s = mb.NewSession(m, c.Input);
            input.CopyTo(s.Input);
            s.Run();
            Verify(c, s.OutputShape, s.Output, 0.03f, 0.03f, "metal");
            ran = true;
        }
        Skip.IfNot(ran, "no GPU device");
    }

    /// <summary>
    /// The official text-line orientation export against the onnxsim'd copy SimdPaddleOCR ships: same output and
    /// the same compiled plan (node list, layouts, arena), so the raw graph costs nothing at runtime.
    /// </summary>
    [SkippableFact]
    public void TextlineOrientation_RawPlanEqualsSimplified()
    {
        OnnxModel raw = Load("PP-LCNet_x0_25_textline_ori");
        string? simplified = FusionTests.PaddleModelDirForTests();
        Skip.If(simplified is null, "SimdPaddleOCR models not found");
        OnnxModel sim = OnnxModel.Load(Path.Combine(simplified!, "cls.onnx"));
        foreach (int[] shape in new[] { new[] { 1, 3, 80, 160 }, new[] { 4, 3, 48, 192 } })
        {
            ExecPlan a = GraphCompiler.Compile(raw, shape), b = GraphCompiler.Compile(sim, shape);
            Assert.Equal(b.Nodes.Select(n => n.Op), a.Nodes.Select(n => n.Op));
            Assert.Equal(b.ArenaFloats, a.ArenaFloats);
            using var sa = new InferenceSession(a);
            using var sb = new InferenceSession(b);
            float[] x = Input(shape);
            x.CopyTo(sa.Input); x.CopyTo(sb.Input);
            sa.Run(); sb.Run();
            float[] ya = sa.Output.ToArray(), yb = sb.Output.ToArray();
            for (int i = 0; i < ya.Length; i++) Assert.True(Math.Abs(ya[i] - yb[i]) <= 1e-5f, $"[{i}] raw {ya[i]} vs simplified {yb[i]}");
        }
    }
}
