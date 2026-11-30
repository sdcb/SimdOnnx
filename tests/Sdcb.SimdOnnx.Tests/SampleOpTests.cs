#if !NETFRAMEWORK
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
#endif
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// GridSample, per-channel PRelu, edge Pad, align_corners Resize and the Unsqueeze → 5-D Pad → Squeeze
/// collapse that UVDoc (and PP-DocLayoutV3's deformable attention) need: CPU against a scalar
/// reference, both CPU plan layouts against each other, and every GPU backend present against the CPU.
/// </summary>
public class SampleOpTests
{
    public static TheoryData<string> Backends() => new() { "vulkan", "metal" };

    public static TheoryData<string, string, int> GridModes()
    {
        var d = new TheoryData<string, string, int>();
        foreach (string mode in new[] { "bilinear", "nearest" })
            foreach (string pad in new[] { "zeros", "border" })
                foreach (int ac in new[] { 0, 1 })
                    d.Add(mode, pad, ac);
        return d;
    }

    // ---- reference ----

    private static float RefGridSample(float[] x, int c, int h, int w, int b, int ch, float gx, float gy, string mode, string pad, int ac)
    {
        float Un(float g, int size) => ac != 0 ? (g + 1f) * 0.5f * (size - 1) : ((g + 1f) * size - 1f) * 0.5f;
        float ix = Un(gx, w), iy = Un(gy, h);
        if (pad == "border") { ix = Math.Min(Math.Max(ix, 0f), w - 1); iy = Math.Min(Math.Max(iy, 0f), h - 1); }
        float At(int yy, int xx)
        {
            if (pad == "border") { yy = Math.Min(Math.Max(yy, 0), h - 1); xx = Math.Min(Math.Max(xx, 0), w - 1); }
            return (uint)yy < (uint)h && (uint)xx < (uint)w ? x[((b * c + ch) * h + yy) * w + xx] : 0f;
        }
        if (mode == "nearest")
            return At((int)Math.Round(iy, MidpointRounding.ToEven), (int)Math.Round(ix, MidpointRounding.ToEven));
        int x0 = (int)Math.Floor(ix), y0 = (int)Math.Floor(iy);
        float dx = ix - x0, dy = iy - y0;
        return (1 - dy) * ((1 - dx) * At(y0, x0) + dx * At(y0, x0 + 1)) + dy * ((1 - dx) * At(y0 + 1, x0) + dx * At(y0 + 1, x0 + 1));
    }

    /// <summary>Grid values; for nearest, unnormalised coordinates sit 0.25 px from any rounding boundary
    /// (fp16 GPU storage must not flip a tap).</summary>
    private static float[] Grid(Random rng, int n, int ho, int wo, int h, int w, string mode, int ac)
    {
        float[] g = new float[n * ho * wo * 2];
        for (int i = 0; i < g.Length; i++)
        {
            int size = i % 2 == 0 ? w : h;
            if (mode == "nearest")
            {
                float pix = rng.Next(-2, size + 2) + (rng.Next(2) == 0 ? 0.25f : -0.25f);
                g[i] = ac != 0 ? pix / (size - 1) * 2f - 1f : (2f * pix + 1f) / size - 1f;
            }
            else g[i] = (float)(rng.NextDouble() * 2.6 - 1.3);
        }
        return g;
    }

    private static byte[] GridModel(int n, int c, int h, int w, float[] grid, int ho, int wo, string mode, string pad, int ac) =>
        new OnnxBuilder().Opset(16).Input("x", n, c, h, w)
            .Init("g", grid, n, ho, wo, 2)
            .Node("GridSample", ["x", "g"], ["y"], ("mode", mode), ("padding_mode", pad), ("align_corners", ac))
            .Output("y").Build();

    [Theory]
    [MemberData(nameof(GridModes))]
    public void GridSample_MatchesReference(string mode, string pad, int ac)
    {
        // c = 8 / 32 (vector path on channels-last), 3 (scalar tail), batch 2, Ho·Wo ≠ H·W
        foreach (int c in new[] { 3, 8, 32 })
        {
            var rng = new Random(c * 7 + ac);
            int n = 2, h = 9, w = 13, ho = 5, wo = 7;
            float[] grid = Grid(rng, n, ho, wo, h, w, mode, ac);
            OnnxModel m = OnnxModel.Load(GridModel(n, c, h, w, grid, ho, wo, mode, pad, ac));
            float[] x = Rand(rng, n * c * h * w, 2f);
            foreach (bool nhwc in new[] { true, false })
            {
                using var s = new InferenceSession(GraphCompiler.Compile(m, [n, c, h, w], new CompileOptions(Nhwc: nhwc)));
                x.CopyTo(s.Input);
                s.Run();
                float[] got = s.Output.ToArray();
                for (int b = 0; b < n; b++)
                    for (int ch = 0; ch < c; ch++)
                        for (int oy = 0; oy < ho; oy++)
                            for (int ox = 0; ox < wo; ox++)
                            {
                                int gi = ((b * ho + oy) * wo + ox) * 2;
                                float want = RefGridSample(x, c, h, w, b, ch, grid[gi], grid[gi + 1], mode, pad, ac);
                                float v = got[((b * c + ch) * ho + oy) * wo + ox];
                                Assert.True(Math.Abs(v - want) <= 1e-5f + 1e-5f * Math.Abs(want),
                                    $"{mode}/{pad}/ac{ac} c{c} nhwc={nhwc} [{b},{ch},{oy},{ox}]: {v} vs {want}");
                            }
            }
        }
    }

#if !NETFRAMEWORK
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void GridSample_MatchesCpu(string backend)
    {
        foreach (var row in GridModes())
        {
            string mode = (string)row[0], pad = (string)row[1];
            int ac = (int)row[2];
            foreach (int c in new[] { 3, 32 })
            {
                var rng = new Random(c + ac * 3);
                float[] grid = Grid(rng, 2, 5, 7, 9, 13, mode, ac);
                Check(backend, OnnxModel.Load(GridModel(2, c, 9, 13, grid, 5, 7, mode, pad, ac)), [2, c, 9, 13], $"gridsample {mode}/{pad}/ac{ac} c{c}");
            }
        }
    }
#endif

    /// <summary>UVDoc's tail: a small 2-channel flow from a conv, upsampled (align_corners) to the
    /// input size, transposed to [N,H,W,2] and sampled from the input image.</summary>
    private static byte[] UnwarpLike(int c, int h, int w)
    {
        var rng = new Random(9);
        return new OnnxBuilder().Opset(16).Input("x", 1, c, h, w)
            .Init("W", Rand(rng, 2 * c * 9, 0.4f), 2, c, 3, 3)
            .InitI64("sz", [1, 2, h, w], 4)
            .Node("Conv", ["x", "W"], ["f"], ("kernel_shape", new[] { 3, 3 }), ("strides", new[] { 2, 2 }), ("pads", new[] { 1, 1, 1, 1 }))
            .Node("Tanh", ["f"], ["t"])
            .Node("Resize", ["t", "", "", "sz"], ["u"], ("mode", "linear"), ("coordinate_transformation_mode", "align_corners"))
            .Node("Transpose", ["u"], ["g"], ("perm", new[] { 0, 2, 3, 1 }))
            .Node("GridSample", ["x", "g"], ["y"], ("mode", "bilinear"), ("padding_mode", "zeros"), ("align_corners", 1))
            .Output("y").Build();
    }

    [Fact]
    public void UnwarpLike_LayoutsAgree()
    {
        OnnxModel m = OnnxModel.Load(UnwarpLike(3, 23, 17));
        int[] shape = [1, 3, 23, 17];
        float[] x = Rand(new Random(4), 3 * 23 * 17, 1f);
        float[] Run(CompileOptions o)
        {
            using var s = new InferenceSession(GraphCompiler.Compile(m, shape, o));
            x.CopyTo(s.Input);
            s.Run();
            return s.Output.ToArray();
        }
        float[] a = Run(new CompileOptions(Nhwc: true)), b = Run(new CompileOptions(Nhwc: false));
        for (int i = 0; i < a.Length; i++) Assert.True(Math.Abs(a[i] - b[i]) <= 1e-5f, $"[{i}] {a[i]} vs {b[i]}");
    }

#if !NETFRAMEWORK
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void UnwarpLike_MatchesCpu(string backend) =>
        Check(backend, OnnxModel.Load(UnwarpLike(3, 23, 17)), [1, 3, 23, 17], "unwarp-like");
#endif

    [Fact]
    public void ResizeAlignCorners_MatchesReference()
    {
        // linear, align_corners, up and down, with sizes
        foreach ((int ih, int iw, int oh, int ow) in new[] { (5, 7, 12, 19), (12, 19, 5, 7), (4, 6, 1, 6) })
        {
            OnnxModel m = OnnxModel.Load(new OnnxBuilder().Input("x", 1, 3, ih, iw)
                .InitI64("sz", [1, 3, oh, ow], 4)
                .Node("Resize", ["x", "", "", "sz"], ["y"], ("mode", "linear"), ("coordinate_transformation_mode", "align_corners"))
                .Output("y").Build());
            float[] x = Rand(new Random(ih * iw), 3 * ih * iw, 1f);
            foreach (bool nhwc in new[] { true, false })
            {
                using var s = new InferenceSession(GraphCompiler.Compile(m, [1, 3, ih, iw], new CompileOptions(Nhwc: nhwc)));
                x.CopyTo(s.Input);
                s.Run();
                float[] got = s.Output.ToArray();
                for (int ch = 0; ch < 3; ch++)
                    for (int y = 0; y < oh; y++)
                        for (int xx = 0; xx < ow; xx++)
                        {
                            double fy = oh > 1 ? y * (ih - 1.0) / (oh - 1) : 0, fx = ow > 1 ? xx * (iw - 1.0) / (ow - 1) : 0;
                            int y0 = (int)Math.Floor(fy), x0 = (int)Math.Floor(fx);
                            int y1 = Math.Min(y0 + 1, ih - 1), x1 = Math.Min(x0 + 1, iw - 1);
                            double dy = fy - y0, dx = fx - x0;
                            float At(int yy, int xv) => x[(ch * ih + yy) * iw + xv];
                            double want = (1 - dy) * ((1 - dx) * At(y0, x0) + dx * At(y0, x1)) + dy * ((1 - dx) * At(y1, x0) + dx * At(y1, x1));
                            float v = got[(ch * oh + y) * ow + xx];
                            Assert.True(Math.Abs(v - want) <= 1e-5, $"{ih}x{iw}->{oh}x{ow} nhwc={nhwc} [{ch},{y},{xx}]: {v} vs {want}");
                        }
            }
        }
    }

    private static byte[] PadPReluModel(string padMode)
    {
        var rng = new Random(2);
        int c = 6;
        return new OnnxBuilder().Input("x", 1, c, 10, 12)
            .Init("W", Rand(rng, c * c * 9, 0.3f), c, c, 3, 3)
            .Init("slope", Rand(rng, c, 0.5f), c, 1, 1)
            .Init("one", [0.25f], 1, 1, 1)
            .InitI64("pads", [0, 0, 2, 1, 0, 0, 1, 3], 8)
            .Node("PRelu", ["x", "slope"], ["p0"])                       // graph input: identity layout
            .Node("Conv", ["x", "W"], ["c1"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }))
            .Node("PRelu", ["c1", "slope"], ["p1"])                      // channels-last
            .Node("PRelu", ["p1", "one"], ["p2"])                        // scalar slope: LeakyRelu
            .Node("Add", ["p0", "p2"], ["s"])
            .Node("Pad", ["s", "pads"], ["y"], ("mode", padMode))
            .Output("y").Build();
    }

    [Fact]
    public void PadAndPRelu_LayoutsAgreeWithReference()
    {
        foreach (string mode in new[] { "edge", "reflect", "constant" })
        {
            OnnxModel m = OnnxModel.Load(PadPReluModel(mode));
            int[] shape = [1, 6, 10, 12];
            ExecPlan plan = GraphCompiler.Compile(m, shape);
            Assert.Equal(2, plan.Nodes.Count(x => x.Op == ExecOp.PRelu));
            Assert.Contains(plan.Nodes, x => x.Op == ExecOp.LeakyRelu);
            float[] x = Rand(new Random(1), 6 * 10 * 12, 2f);
            float[] Run(CompileOptions o)
            {
                using var s = new InferenceSession(GraphCompiler.Compile(m, shape, o));
                x.CopyTo(s.Input);
                s.Run();
                return s.Output.ToArray();
            }
            float[] a = Run(new CompileOptions(Nhwc: true)), b = Run(new CompileOptions(Nhwc: false));
            Assert.Equal(6 * 13 * 16, a.Length);
            for (int i = 0; i < a.Length; i++) Assert.True(Math.Abs(a[i] - b[i]) <= 1e-4f, $"{mode} [{i}] {a[i]} vs {b[i]}");
            if (mode != "edge") continue;
            // edge semantics on the first channel's corners: rows/cols clamp to the source border
            float[] src = Run(new CompileOptions(Nhwc: false, Fuse: false));
            Assert.Equal(src[0], src[1 * 16 + 0]);                 // rows 0..2 copy source row 0 (pad top 2)
            Assert.Equal(src[2 * 16 + 1], src[2 * 16 + 0]);       // col 0 copies source col 0 (pad left 1)
            Assert.Equal(src[2 * 16 + 1], src[0]);
        }
    }

#if !NETFRAMEWORK
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void PadAndPRelu_MatchCpu(string backend)
    {
        foreach (string mode in new[] { "edge", "reflect" })
            Check(backend, OnnxModel.Load(PadPReluModel(mode)), [1, 6, 10, 12], $"pad {mode} + prelu");
    }
#endif

    [Fact]
    public void UnitAxisPad_CollapsesAndFoldsIntoConv()
    {
        // paddle2onnx pad2d: Unsqueeze(2) → 5-D reflect Pad → Squeeze(2) → 5x5 conv without pads
        var rng = new Random(6);
        int c = 4;
        float[] w = Rand(rng, c * c * 25, 0.2f);
        byte[] five = new OnnxBuilder().Opset(16).Input("x", 1, c, 11, 9)
            .Init("W", w, c, c, 5, 5)
            .InitI64("ax", [2], 1)
            .InitI64("p5", [0, 0, 0, 2, 2, 0, 0, 0, 2, 2], 10)
            .Node("Unsqueeze", ["x", "ax"], ["u"])
            .Node("Pad", ["u", "p5"], ["p"], ("mode", "reflect"))
            .Node("Squeeze", ["p", "ax"], ["s"])
            .Node("Conv", ["s", "W"], ["y"], ("kernel_shape", new[] { 5, 5 }))
            .Output("y").Build();
        byte[] four = new OnnxBuilder().Opset(16).Input("x", 1, c, 11, 9)
            .Init("W", w, c, c, 5, 5)
            .InitI64("p4", [0, 0, 2, 2, 0, 0, 2, 2], 8)
            .Node("Pad", ["x", "p4"], ["s"], ("mode", "reflect"))
            .Node("Conv", ["s", "W"], ["y"], ("kernel_shape", new[] { 5, 5 }))
            .Output("y").Build();
        OnnxModel m5 = OnnxModel.Load(five), m4 = OnnxModel.Load(four);
        int[] shape = [1, c, 11, 9];
        ExecPlan plan = GraphCompiler.Compile(m5, shape);
        Assert.DoesNotContain(plan.Nodes, x => x.Op == ExecOp.Pad);
        Assert.Contains(plan.Nodes, x => x.P is ConvP { PadMode: PadMode.Reflect });
        float[] x = Rand(new Random(8), c * 11 * 9, 1f);
        float[] Run(OnnxModel m)
        {
            using var s = new InferenceSession(GraphCompiler.Compile(m, shape));
            x.CopyTo(s.Input);
            s.Run();
            return s.Output.ToArray();
        }
        Assert.Equal(Run(m4), Run(m5));
    }

    private static byte[] DilatedModel(int pad3)
    {
        // UVDoc-like: 5x5 dilation 3 ("same" when pad3 = 6) and 3x3 dilation 2, each + Relu
        var rng = new Random(13);
        int c = 8;
        return new OnnxBuilder().Input("x", 1, c, 17, 13)
            .Init("W1", Rand(rng, c * c * 25, 0.2f), c, c, 5, 5).Init("B1", Rand(rng, c, 0.3f), c)
            .Init("W2", Rand(rng, c * c * 9, 0.3f), c, c, 3, 3)
            .Node("Conv", ["x", "W1", "B1"], ["c1"], ("kernel_shape", new[] { 5, 5 }), ("dilations", new[] { 3, 3 }),
                ("pads", new[] { pad3, pad3, pad3, pad3 }))
            .Node("Relu", ["c1"], ["r1"])
            .Node("Conv", ["r1", "W2"], ["c2"], ("kernel_shape", new[] { 3, 3 }), ("dilations", new[] { 2, 2 }), ("pads", new[] { 2, 2, 2, 2 }))
            .Node("Relu", ["c2"], ["y"])
            .Output("y").Build();
    }

    [Fact]
    public void DilatedConv_NativeAndDecomposedAgree()
    {
        foreach (int pad3 in new[] { 6, 0 })
        {
            OnnxModel m = OnnxModel.Load(DilatedModel(pad3));
            int[] shape = [1, 8, 17, 13];
            // NCHW CPU plans (and GPU plans) decompose the "same" convs; channels-last CPU runs them natively
            ExecPlan nchw = GraphCompiler.Compile(m, shape, new CompileOptions(Nhwc: false));
            Assert.Equal(pad3 == 6 ? 2 : 1, nchw.Nodes.Count(x => x.Op == ExecOp.SpaceToBatch));
            Assert.DoesNotContain(nchw.Nodes, x => x.Op == ExecOp.Relu);
            Assert.DoesNotContain(GraphCompiler.Compile(m, shape).Nodes, x => x.Op == ExecOp.SpaceToBatch);
            float[] x = Rand(new Random(3), 8 * 17 * 13, 1f);
            float[] Run(CompileOptions o)
            {
                using var s = new InferenceSession(GraphCompiler.Compile(m, shape, o));
                x.CopyTo(s.Input);
                s.Run();
                return s.Output.ToArray();
            }
            float[] a = Run(new CompileOptions(Nhwc: true)), b = Run(new CompileOptions(Nhwc: false)),
                r = Run(new CompileOptions(Nhwc: false, Fuse: false));
            for (int i = 0; i < a.Length; i++)
            {
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-4f, $"pad{pad3} [{i}] nhwc {a[i]} vs nchw {b[i]}");
                Assert.True(Math.Abs(a[i] - r[i]) <= 1e-4f, $"pad{pad3} [{i}] nhwc {a[i]} vs unfused {r[i]}");
            }
        }
    }

#if !NETFRAMEWORK
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void DilatedConv_MatchesCpu(string backend) =>
        Check(backend, OnnxModel.Load(DilatedModel(6)), [1, 8, 17, 13], "dilated conv");

    // ---- GPU vs CPU ----

    private static void Check(string backend, OnnxModel m, int[] shape, string what)
    {
        Func<float[], float[]>? gpu = Gpu(backend, m, shape);
        Skip.If(gpu is null, $"no {backend} device");
        using var cpu = new InferenceSession(GraphCompiler.Compile(m, shape));
        float[] input = Rand(new Random(shape.Sum()), cpu.Input.Length, 2f);
        input.CopyTo(cpu.Input);
        cpu.Run();
        float[] want = cpu.Output.ToArray();
        float[] got = gpu!(input);
        Assert.Equal(want.Length, got.Length);
        float tol = 0.01f * want.Max(Math.Abs) + 0.02f;   // fp16 storage
        float maxd = 0;
        int at = 0;
        for (int i = 0; i < got.Length; i++)
        {
            float d = Math.Abs(got[i] - want[i]);
            if (!(d <= maxd)) { maxd = d; at = i; }
        }
        Assert.True(maxd <= tol, $"{backend} {what}: max |gpu-cpu| {maxd} (tol {tol}) at {at}: gpu={got[at]} cpu={want[at]}");
    }

    private static Func<float[], float[]>? Gpu(string backend, OnnxModel m, int[] shape)
    {
        if (backend == "vulkan")
        {
            VkBackend be;
            try { be = VkBackend.Default; _ = be.DeviceName; }
            catch { return null; }
            return input =>
            {
                using VkInferenceSession s = be.NewSession(m, shape);
                input.CopyTo(s.Input);
                s.Run();
                return s.Output.ToArray();
            };
        }
        if (!OperatingSystem.IsMacOS()) return null;
        MetalBackend mb;
        try { mb = MetalBackend.Default; _ = mb.DeviceName; }
        catch { return null; }
        return input =>
        {
            using MtlInferenceSession s = mb.NewSession(m, shape);
            input.CopyTo(s.Input);
            s.Run();
            return s.Output.ToArray();
        };
    }

#endif

    private static float[] Rand(Random rng, int n, float scale) =>
        Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
}
