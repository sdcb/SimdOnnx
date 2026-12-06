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

    // ---------------- PP-DocLayoutV3 (RT-DETR: GridSample, TopK, GatherND, ScatterND, three outputs) ----------------

    private sealed record DocLayoutGolden(int Count, float[][] Det, bool[][] Mask);

    private static readonly Lazy<DocLayoutGolden> s_docLayout = new(() =>
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "RawModels", "doclayout.json")));
        var rows = doc.RootElement.GetProperty("rows").EnumerateArray().ToArray();
        return new DocLayoutGolden(doc.RootElement.GetProperty("count").GetInt32(),
            rows.Select(r => r.GetProperty("det").EnumerateArray().Select(x => x.GetSingle()).ToArray()).ToArray(),
            rows.Select(r =>
            {
                byte[] bits = Convert.FromBase64String(r.GetProperty("mask").GetString()!);
                return Enumerable.Range(0, 200 * 200).Select(i => (bits[i >> 3] & (0x80 >> (i & 7))) != 0).ToArray();
            }).ToArray());
    });

    /// <summary>The synthetic 800x800 page of tools/make-doclayout-golden.py: a title bar, six blocks of text lines.</summary>
    internal static float[] DocLayoutPage()
    {
        var v = new float[800 * 800];
        for (int y = 0; y < 800; y++)
            for (int x = 0; x < 800; x++)
            {
                float p = 1f;
                foreach ((int x0, int x1) in new[] { (60, 380), (420, 740) })
                    foreach ((int y0, int y1) in new[] { (80, 300), (340, 520), (560, 760) })
                        if (x >= x0 && x < x1 && y >= y0 && y < y1 && (y - y0) % 18 < 10 && x * 7 / 23 % 9 != 0) p = 0.1f;
                if (x >= 200 && x < 600 && y >= 25 && y < 55 && x * 5 / 31 % 7 != 0) p = 0f;
                v[y * 800 + x] = p;
            }
        var img = new float[3 * 800 * 800];
        for (int c = 0; c < 3; c++) v.CopyTo(img, c * 800 * 800);
        return img;
    }

    /// <summary>Inputs in graph order (im_shape, image, scale_factor) and the shapes of the later two.</summary>
    private static (float[][] inputs, CompileOptions opt) DocLayoutInputs() =>
        ([[800f, 800f], DocLayoutPage(), [1f, 1f]],
         new CompileOptions(CompileOptions.DefaultNhwc) { InputShapes = [[1, 3, 800, 800], [1, 2]] });

    /// <summary>The first eight detections (score gaps above 5e-4) by position, all twelve by class and box,
    /// their masks to 0.5 % of the pixels; <paramref name="tol"/> on scores and box corners (px / 1000).</summary>
    private static void VerifyDocLayout(float[][] got, float tol, string what)
    {
        DocLayoutGolden g = s_docLayout.Value;
        Assert.Equal(300 * 7, got[0].Length);
        Assert.Equal(g.Count, (int)got[1][0]);
        for (int r = 0; r < g.Det.Length; r++)
        {
            int q = r;
            if (r >= 8)
            {
                // tail rows score within 1e-4 of each other: find the same detection near its position
                q = Enumerable.Range(Math.Max(0, r - 3), 7).Where(k => k < 300).OrderBy(k =>
                    Math.Abs(got[0][k * 7] - g.Det[r][0]) * 1e6 + Enumerable.Range(2, 4).Max(j => Math.Abs(got[0][k * 7 + j] - g.Det[r][j]))).First();
            }
            Assert.True(got[0][q * 7] == g.Det[r][0], $"{what}: row {r} class {got[0][q * 7]} vs onnxruntime {g.Det[r][0]}");
            Assert.True(Math.Abs(got[0][q * 7 + 1] - g.Det[r][1]) <= tol, $"{what}: row {r} score {got[0][q * 7 + 1]} vs {g.Det[r][1]}");
            for (int j = 2; j < 6; j++)
                Assert.True(Math.Abs(got[0][q * 7 + j] - g.Det[r][j]) <= tol * 1000, $"{what}: row {r} box[{j - 2}] {got[0][q * 7 + j]} vs {g.Det[r][j]}");
            int diff = 0;
            for (int i = 0; i < 200 * 200; i++) if (got[2][q * 40000 + i] > 0.5f != g.Mask[r][i]) diff++;
            Assert.True(diff <= 200, $"{what}: row {r} mask differs in {diff} of 40000 pixels");
        }
    }

    [SkippableFact]
    public void DocLayoutV3_Cpu_MatchesOnnxRuntime()
    {
        OnnxModel m = Load("PP-DocLayoutV3");
        var (inputs, opt) = DocLayoutInputs();
        ExecPlan plan = GraphCompiler.Compile(m, [1, 2], opt);
        Assert.True(plan.RuntimeIntegers, "TopK / GatherND indices are runtime integers");
        using var s = new InferenceSession(plan);
        Assert.Equal(3, s.OutputCount);
        for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
        s.Run();
        VerifyDocLayout(Enumerable.Range(0, 3).Select(k => s.GetOutput(k).ToArray()).ToArray(), 1e-3f, "cpu");
    }

    [SkippableFact]
    public void DocLayoutV3_Gpu_MatchesOnnxRuntime()
    {
        OnnxModel m = Load("PP-DocLayoutV3");
        var (inputs, opt) = DocLayoutInputs();
        bool ran = false;
        VkBackend? be = null;
        try { be = VkBackend.Default; _ = be.DeviceName; } catch { be = null; }
        if (be is not null)
        {
            using VkInferenceSession s = be.NewSession(m, [1, 2], opt);
            for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
            s.Run();
            // runtime integers: the whole graph runs with fp32 storage
            VerifyDocLayout(Enumerable.Range(0, 3).Select(k => s.GetOutput(k).ToArray()).ToArray(), 2e-3f, "vulkan");
            ran = true;
        }
        if (OperatingSystem.IsMacOS())
        {
            using MtlInferenceSession s = MetalBackend.Default.NewSession(m, [1, 2], opt);
            for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
            s.Run();
            VerifyDocLayout(Enumerable.Range(0, 3).Select(k => s.GetOutput(k).ToArray()).ToArray(), 2e-3f, "metal");
            ran = true;
        }
        Skip.IfNot(ran, "no GPU device");
    }

    // ---------------- PP-DocLayoutV4 (quads, reading-order relations, page deformation: six outputs) ----------------

    private sealed record DocLayoutV4Golden(int Count, float[][] Rows, int[] Qi, float[][] Rel, float[][] Roor, float[] Warp);

    private static readonly Lazy<DocLayoutV4Golden> s_docLayoutV4 = new(() =>
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "RawModels", "doclayout-v4.json")));
        JsonElement r = doc.RootElement;
        static float[] F(JsonElement e) => e.EnumerateArray().Select(x => x.GetSingle()).ToArray();
        return new DocLayoutV4Golden(r.GetProperty("count").GetInt32(),
            r.GetProperty("rows").EnumerateArray().Select(F).ToArray(),
            r.GetProperty("qi").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            r.GetProperty("rel").EnumerateArray().Select(F).ToArray(),
            r.GetProperty("roor").EnumerateArray().Select(F).ToArray(),
            F(r.GetProperty("warp")));
    });

    /// <summary>
    /// Each golden detection against the same detection among the first rows (matched by class and quad,
    /// since near-equal scores may swap places), its query index, the relation logits between the matched
    /// queries and the deformation parameters; <paramref name="tol"/> on scores, logits and deformation,
    /// <c>tol * 1000</c> px on the quad corners.
    /// </summary>
    private static void VerifyDocLayoutV4(float[][] got, float tol, string what)
    {
        DocLayoutV4Golden g = s_docLayoutV4.Value;
        Assert.Equal(6, got.Length);
        Assert.Equal(300 * 10, got[0].Length);
        Assert.Equal(g.Count, (int)got[1][0]);
        int[] qi = new int[g.Rows.Length];
        for (int r = 0; r < g.Rows.Length; r++)
        {
            float[] want = g.Rows[r];
            int q = Enumerable.Range(Math.Max(0, r - 3), 7).Where(k => k < 300 && got[0][k * 10] == want[0])
                .OrderBy(k => Enumerable.Range(2, 8).Max(j => Math.Abs(got[0][k * 10 + j] - want[j]))).DefaultIfEmpty(-1).First();
            Assert.True(q >= 0, $"{what}: no row of class {want[0]} near row {r}");
            Assert.True(Math.Abs(got[0][q * 10 + 1] - want[1]) <= tol, $"{what}: row {r} score {got[0][q * 10 + 1]} vs onnxruntime {want[1]}");
            for (int j = 2; j < 10; j++)
                Assert.True(Math.Abs(got[0][q * 10 + j] - want[j]) <= tol * 1000, $"{what}: row {r} quad[{j - 2}] {got[0][q * 10 + j]} vs {want[j]}");
            qi[r] = (int)got[2][q];
            Assert.True(qi[r] == g.Qi[r], $"{what}: row {r} query {qi[r]} vs onnxruntime {g.Qi[r]}");
        }
        for (int a = 0; a < qi.Length; a++)
            for (int b = 0; b < qi.Length; b++)
            {
                float rel = got[3][qi[a] * 300 + qi[b]], roor = got[4][qi[a] * 300 + qi[b]];
                Assert.True(Math.Abs(rel - g.Rel[a][b]) <= tol * 10, $"{what}: rel[{qi[a]}, {qi[b]}] {rel} vs {g.Rel[a][b]}");
                Assert.True(Math.Abs(roor - g.Roor[a][b]) <= tol * 10, $"{what}: roor[{qi[a]}, {qi[b]}] {roor} vs {g.Roor[a][b]}");
            }
        for (int k = 0; k < 5; k++)
            Assert.True(Math.Abs(got[5][k] - g.Warp[k]) <= tol, $"{what}: warp[{k}] {got[5][k]} vs {g.Warp[k]}");
    }

    [SkippableFact]
    public void DocLayoutV4_Cpu_MatchesOnnxRuntime()
    {
        OnnxModel m = Load("PP-DocLayoutV4");
        var (inputs, opt) = DocLayoutInputs();
        ExecPlan plan = GraphCompiler.Compile(m, [1, 2], opt);
        using var s = new InferenceSession(plan);
        Assert.Equal(6, s.OutputCount);
        for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
        s.Run();
        VerifyDocLayoutV4(Enumerable.Range(0, 6).Select(k => s.GetOutput(k).ToArray()).ToArray(), 1e-3f, "cpu");
    }

    [SkippableFact]
    public void DocLayoutV4_Gpu_MatchesOnnxRuntime()
    {
        OnnxModel m = Load("PP-DocLayoutV4");
        var (inputs, opt) = DocLayoutInputs();
        bool ran = false;
        VkBackend? be = null;
        try { be = VkBackend.Default; _ = be.DeviceName; } catch { be = null; }
        if (be is not null)
        {
            using VkInferenceSession s = be.NewSession(m, [1, 2], opt);
            for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
            s.Run();
            VerifyDocLayoutV4(Enumerable.Range(0, 6).Select(k => s.GetOutput(k).ToArray()).ToArray(), 2e-3f, "vulkan");
            ran = true;
        }
        if (OperatingSystem.IsMacOS())
        {
            using MtlInferenceSession s = MetalBackend.Default.NewSession(m, [1, 2], opt);
            for (int i = 0; i < 3; i++) inputs[i].CopyTo(s.GetInput(i));
            s.Run();
            VerifyDocLayoutV4(Enumerable.Range(0, 6).Select(k => s.GetOutput(k).ToArray()).ToArray(), 2e-3f, "metal");
            ran = true;
        }
        Skip.IfNot(ran, "no GPU device");
    }

    // ---------------- SLANet_plus (autoregressive decoder in an ONNX Loop, data-dependent output length) ----------------

    private sealed record SlaNetCase(int H, int W, int Rows, int Cols, int Steps, int[] Tokens, float[] Boxes);

    private static readonly Lazy<SlaNetCase[]> s_slaNet = new(() =>
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "RawModels", "slanet.json")));
        return doc.RootElement.EnumerateArray().Select(e => new SlaNetCase(
            e.GetProperty("h").GetInt32(), e.GetProperty("w").GetInt32(), e.GetProperty("rows").GetInt32(), e.GetProperty("cols").GetInt32(),
            e.GetProperty("steps").GetInt32(),
            e.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            e.GetProperty("boxes").EnumerateArray().Select(x => x.GetSingle()).ToArray())).ToArray();
    });

    public static TheoryData<int> SlaNetCases() => new() { 0, 1 };

    /// <summary>The synthetic ruled table of tools/make-slanet-golden.py, ImageNet-normalised, padded to 488x488.</summary>
    internal static float[] SyntheticTable(int h, int w, int rows, int cols)
    {
        var img = new double[h * w];
        Array.Fill(img, 255.0);
        for (int r = 0; r <= rows; r++)
        {
            int y = Math.Min(h - 2, r * (h - 2) / rows);
            for (int x = 0; x < w; x++) img[y * w + x] = img[(y + 1) * w + x] = 0;
        }
        for (int c = 0; c <= cols; c++)
        {
            int x = Math.Min(w - 2, c * (w - 2) / cols);
            for (int y = 0; y < h; y++) img[y * w + x] = img[y * w + x + 1] = 0;
        }
        int ch = (h - 2) / rows, cw = (w - 2) / cols;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
            {
                int y0 = r * (h - 2) / rows + ch / 3, x0 = c * (w - 2) / cols + cw / 5;
                int y1 = Math.Min(h, y0 + Math.Max(2, ch / 4)), x1 = Math.Min(w, x0 + cw * (2 + (r * cols + c) % 3) / 6);
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++) img[y * w + x] = 40;
            }
        double[] mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
        var t = new float[3 * 488 * 488];
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) t[(k * 488 + y) * 488 + x] = (float)((img[y * w + x] / 255.0 - mean[k]) / std[k]);
        return t;
    }

    /// <summary>Same number of decode steps, the same structure token at every step, cell boxes within tol.</summary>
    private static void VerifySlaNet(SlaNetCase g, int[] boxShape, float[] boxes, int[] probShape, float[] probs, float tol, string what)
    {
        Assert.Equal([1, g.Steps, 8], boxShape);
        Assert.Equal([1, g.Steps, 50], probShape);
        for (int t = 0; t < g.Steps; t++)
        {
            int best = 0;
            for (int j = 1; j < 50; j++) if (probs[t * 50 + j] > probs[t * 50 + best]) best = j;
            Assert.True(best == g.Tokens[t], $"{what}: step {t} token {best} vs onnxruntime {g.Tokens[t]}");
        }
        for (int i = 0; i < g.Boxes.Length; i++)
            Assert.True(Math.Abs(boxes[i] - g.Boxes[i]) <= tol, $"{what}: box value [{i}] {boxes[i]} vs onnxruntime {g.Boxes[i]}");
    }

    [SkippableTheory]
    [MemberData(nameof(SlaNetCases))]
    public void SlaNet_Cpu_MatchesOnnxRuntime(int index)
    {
        SlaNetCase g = s_slaNet.Value[index];
        OnnxModel m = Load("SLANet_plus");
        using var s = new InferenceSession(GraphCompiler.Compile(m, [1, 3, 488, 488]));
        Assert.Equal(2, s.OutputCount);
        SyntheticTable(g.H, g.W, g.Rows, g.Cols).CopyTo(s.Input);
        s.Run();
        VerifySlaNet(g, s.GetOutputShape(0), s.GetOutput(0).ToArray(), s.GetOutputShape(1), s.GetOutput(1).ToArray(), 1e-4f, "cpu");
    }

    [SkippableTheory]
    [MemberData(nameof(SlaNetCases))]
    public void SlaNet_Gpu_MatchesOnnxRuntime(int index)
    {
        SlaNetCase g = s_slaNet.Value[index];
        OnnxModel m = Load("SLANet_plus");
        float[] x = SyntheticTable(g.H, g.W, g.Rows, g.Cols);
        bool ran = false;
        VkBackend? be = null;
        try { be = VkBackend.Default; _ = be.DeviceName; } catch { be = null; }
        if (be is not null)
        {
            using VkInferenceSession s = be.NewSession(m, [1, 3, 488, 488]);
            x.CopyTo(s.Input);
            s.Run();
            VerifySlaNet(g, s.GetOutputShape(0), s.GetOutput(0).ToArray(), s.GetOutputShape(1), s.GetOutput(1).ToArray(), 2e-3f, "vulkan");
            ran = true;
        }
        if (OperatingSystem.IsMacOS())
        {
            using MtlInferenceSession s = MetalBackend.Default.NewSession(m, [1, 3, 488, 488]);
            x.CopyTo(s.Input);
            s.Run();
            VerifySlaNet(g, s.GetOutputShape(0), s.GetOutput(0).ToArray(), s.GetOutputShape(1), s.GetOutput(1).ToArray(), 2e-3f, "metal");
            ran = true;
        }
        Skip.IfNot(ran, "no GPU device");
    }
}
