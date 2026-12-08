using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;
using Xunit;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// CPU memory views: contiguous Slices planned as sub-ranges of their input (<see cref="CompileOptions.FuseSliceViews"/>),
/// GridSample reading its input / grid through their strides (<see cref="CompileOptions.StridedOperands"/>), and the
/// load / compile paths that avoid transient weight copies (in-place BatchNorm fold, float constant Slice). Every
/// plan must be bit-identical to the one without the view, also on a second run over the same arena.
/// </summary>
public class ViewFusionTests
{
    private static float[] Rand(int n, int seed, float scale = 1f)
    {
        var r = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => ((float)r.NextDouble() * 2 - 1) * scale).ToArray();
    }

    private static float[][] Run(ExecPlan p, float[][] inputs)
    {
        using var s = new InferenceSession(p);
        float[][] Once()
        {
            for (int k = 0; k < inputs.Length; k++) inputs[k].CopyTo(s.GetInput(k));
            s.Run();
            return Enumerable.Range(0, s.OutputCount).Select(k => s.GetOutput(k).ToArray()).ToArray();
        }
        float[][] a = Once(), b = Once();
        for (int k = 0; k < a.Length; k++) Assert.True(a[k].AsSpan().SequenceEqual(b[k]), $"output {k}: second run differs");
        return a;
    }

    private static void Identical(float[][] a, float[][] b, string what)
    {
        Assert.Equal(b.Length, a.Length);
        for (int k = 0; k < a.Length; k++)
        {
            Assert.Equal(b[k].Length, a[k].Length);
            for (int i = 0; i < a[k].Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(a[k][i]) == BitConverter.SingleToInt32Bits(b[k][i]),
                    $"{what}: output {k}[{i}] {a[k][i]} vs {b[k][i]}");
        }
    }

    private static int Count(ExecPlan p, ExecOp op) => p.Nodes.Count(n => n.Op == op);

    /// <summary>
    /// Multi-scale deformable attention sampling as paddle2onnx exports it: value [1, L, heads, d] (a runtime value),
    /// split per level by Slice, flatten → transpose → reshape to [heads, d, H, W]; sampling locations
    /// [1, Q, heads, levels, points, 2] sliced per level and transposed to [heads, Q, points, 2]; GridSample per level.
    /// </summary>
    private static OnnxModel Deformable(int d, string mode, string pad, int ac, bool sumLevels)
    {
        const int heads = 2, q = 7, points = 3;
        (int h, int w)[] levels = [(4, 5), (2, 3), (1, 1)];
        int len = levels.Sum(l => l.h * l.w);
        var b = new OnnxBuilder().Opset(16).Input("vin", 1, len, heads, d).Input("loc", 1, q, heads, levels.Length, points, 2)
            .Init("bias", Rand(d, 5), d)
            .InitI64("ax1", [1]).InitI64("ax3", [3])
            .InitI64("flat", [1, -1, heads * d]).InitI64("locq", [1, q, heads, points, 2]).InitI64("gshape", [heads, q, points, 2])
            .Node("Add", ["vin", "bias"], ["v"]);
        int off = 0;
        var outs = new List<string>();
        for (int l = 0; l < levels.Length; l++)
        {
            (int h, int w) = levels[l];
            b.InitI64($"s{l}", [off]).InitI64($"e{l}", [off + h * w]).InitI64($"ls{l}", [l]).InitI64($"le{l}", [l + 1])
                .InitI64($"vshape{l}", [heads, d, h, w])
                .Node("Slice", ["v", $"s{l}", $"e{l}", "ax1"], [$"vl{l}"])
                .Node("Reshape", [$"vl{l}", "flat"], [$"vf{l}"])
                .Node("Transpose", [$"vf{l}"], [$"vt{l}"], ("perm", new[] { 0, 2, 1 }))
                .Node("Reshape", [$"vt{l}", $"vshape{l}"], [$"x{l}"])
                .Node("Slice", ["loc", $"ls{l}", $"le{l}", "ax3"], [$"gl{l}"])
                .Node("Reshape", [$"gl{l}", "locq"], [$"gq{l}"])
                .Node("Transpose", [$"gq{l}"], [$"gt{l}"], ("perm", new[] { 0, 2, 1, 3, 4 }))
                .Node("Reshape", [$"gt{l}", "gshape"], [$"g{l}"])
                .Node("GridSample", [$"x{l}", $"g{l}"], [$"y{l}"], ("mode", mode), ("padding_mode", pad), ("align_corners", ac));
            outs.Add($"y{l}");
            off += h * w;
        }
        if (sumLevels)
        {
            b.Node("Add", [outs[0], outs[1]], ["y01"]).Node("Add", ["y01", outs[2]], ["y"]).Output("y");
        }
        else foreach (string o in outs) b.Output(o);
        return OnnxModel.Load(b.Build());
    }

    [Theory]
    [InlineData(8, "bilinear", "zeros", 0, true)]
    [InlineData(32, "bilinear", "zeros", 0, false)]
    [InlineData(3, "bilinear", "border", 1, true)]
    [InlineData(8, "nearest", "zeros", 1, false)]
    public void DeformableSampling_ReadsValueSlicesInPlace(int d, string mode, string pad, int ac, bool sumLevels)
    {
        OnnxModel m = Deformable(d, mode, pad, ac, sumLevels);
        int len = 20 + 6 + 1;
        float[][] inputs = [Rand(len * 2 * d, 1), Rand(7 * 2 * 3 * 3 * 2, 2, 1.3f)];
        var opt = new CompileOptions(Nhwc: true);
        ExecPlan on = GraphCompiler.Compile(m, [1, len, 2, d], opt);
        ExecPlan off = GraphCompiler.Compile(m, [1, len, 2, d], opt with { FuseSliceViews = false, StridedOperands = false });
        ExecPlan nchw = GraphCompiler.Compile(m, [1, len, 2, d], new CompileOptions(Nhwc: false));
        float[][] a = Run(on, inputs), b = Run(off, inputs), c = Run(nchw, inputs);
        Identical(a, b, "views vs copies");
        Identical(a, c, "views vs NCHW plan");
        // no relayout in front of the samplers (value and grid, 3 levels; the graph outputs keep theirs), and the
        // value slices are views
        Assert.All(on.Nodes.Where(n => n.Op == ExecOp.GridSample), n =>
            Assert.DoesNotContain(on.Nodes, t => t.Op == ExecOp.Transpose && (t.Out[0] == n.In[0] || t.Out[0] == n.In[1])));
        Assert.All(on.Nodes.Where(n => n.Op == ExecOp.Transpose), t => Assert.Contains(t.Out[0], on.OutputValues));
        Assert.True(Count(off, ExecOp.Transpose) >= Count(on, ExecOp.Transpose) + 4);
        Assert.Equal(Count(off, ExecOp.Slice) - 3, Count(on, ExecOp.Slice));
    }

    [Fact]
    public void GpuPlan_KeepsRelayouts()
    {
        // GPU shaders address dense NHWC inputs and [N, Ho, Wo, 2] grids: their plans keep the relayouts and copies
        OnnxModel m = Deformable(8, "bilinear", "zeros", 0, true);
        ExecPlan gpu = GraphCompiler.Compile(m, [1, 27, 2, 8], new CompileOptions(Nhwc: true) { Target = PlanTarget.Vulkan });
        Assert.All(gpu.Nodes.Where(n => n.Op == ExecOp.GridSample), n =>
        {
            CValue x = gpu.Values[n.In[0]], g = gpu.Values[n.In[1]];
            Assert.True(Layout.Equivalent(x.Shape, x.Layout ?? Layout.Identity(4), Layout.Nhwc));
            Assert.True(Layout.Equivalent(g.Shape, g.Layout ?? Layout.Identity(4), Layout.Identity(4)));
        });
        Assert.Equal(6, Count(gpu, ExecOp.Slice));
    }

    /// <summary>
    /// Slices of a conv output (NHWC storage): along H (contiguous: a view), a slice of that slice (a view of a view),
    /// along W and C (strided: copied), a slice that is a graph output (keeps its own buffer), a slice of the graph
    /// input (not a view), and an input that a later node still reads / that has several readers.
    /// </summary>
    [Fact]
    public void ConvOutputSlices_ViewsOnlyWhereSafe()
    {
        var b = new OnnxBuilder().Opset(13).Input("x", 1, 4, 6, 5)
            .Init("w", Rand(8 * 4, 3, 0.5f), 8, 4, 1, 1).Init("wb", Rand(8, 4), 8)
            .InitI64("h1", [1]).InitI64("h4", [4]).InitI64("z", [0]).InitI64("two", [2]).InitI64("four", [4])
            .InitI64("ax1", [1]).InitI64("ax2", [2]).InitI64("ax3", [3])
            .Node("Conv", ["x", "w", "wb"], ["r"], ("kernel_shape", new[] { 1, 1 }))
            .Node("Slice", ["r", "h1", "h4", "ax2"], ["sh"])          // view
            .Node("Slice", ["sh", "z", "two", "ax2"], ["shh"])        // view of a view
            .Node("Slice", ["r", "z", "two", "ax3"], ["sw"])          // strided: a copy
            .Node("Slice", ["r", "z", "four", "ax1"], ["sc"])         // strided channels: a copy
            .Node("Slice", ["x", "h1", "h4", "ax2"], ["sx"])          // graph input
            .Node("Relu", ["sh"], ["a"])
            .Node("Sigmoid", ["shh"], ["bb"])
            .Node("Mul", ["sh", "sh"], ["sq"])
            .Node("Add", ["r", "r"], ["rr"])
            .Node("Slice", ["rr", "h1", "h4", "ax2"], ["out5"])       // a graph output: own buffer
            .Node("Relu", ["sx"], ["sxr"]);
        foreach (string o in new[] { "a", "bb", "sq", "sw", "sc", "rr", "out5", "sxr" }) b.Output(o);
        OnnxModel m = OnnxModel.Load(b.Build());
        float[][] inputs = [Rand(4 * 6 * 5, 9)];
        var opt = new CompileOptions(Nhwc: true);
        ExecPlan on = GraphCompiler.Compile(m, [1, 4, 6, 5], opt);
        ExecPlan off = GraphCompiler.Compile(m, [1, 4, 6, 5], opt with { FuseSliceViews = false });
        Identical(Run(on, inputs), Run(off, inputs), "slice views");
        float[][] a = Run(on, inputs), c = Run(GraphCompiler.Compile(m, [1, 4, 6, 5], new CompileOptions(Nhwc: false)), inputs);
        for (int k = 0; k < a.Length; k++)
            for (int i = 0; i < a[k].Length; i++)
                Assert.True(Math.Abs(a[k][i] - c[k][i]) <= 1e-6f * Math.Max(1f, Math.Abs(c[k][i])), $"vs NCHW: output {k}[{i}]");
        // sh, shh, and out5 (the graph output is the relayout after it, so the slice itself is internal)
        Assert.Equal(Count(off, ExecOp.Slice) - 3, Count(on, ExecOp.Slice));
        // physical outputs: out5 is a graph output buffer and keeps its copy
        var phys = new CompileOptions(Nhwc: true, PhysicalIo: true);
        ExecPlan pOn = GraphCompiler.Compile(m, [1, 4, 6, 5], phys), pOff = GraphCompiler.Compile(m, [1, 4, 6, 5], phys with { FuseSliceViews = false });
        Identical(Run(pOn, inputs), Run(pOff, inputs), "slice views, physical I/O");
        Assert.Equal(Count(pOff, ExecOp.Slice) - 2, Count(pOn, ExecOp.Slice));
    }

    [Theory]
    [InlineData(new long[] { 1, 2, 2, 3 }, new long[] { 0, 1 }, new long[] { 1, 1 })]
    [InlineData(new long[] { 0, 0, 4, 6 }, new long[] { 0, 1 }, new long[] { 1, 2 })]
    [InlineData(new long[] { 3, -1, -5, 0 }, new long[] { 0, -1 }, new long[] { -1, -2 })]
    public void ConstantFloatSlice_MatchesReference(long[] startsEnds, long[] axes, long[] steps)
    {
        // a constant [4, 6] sliced at compile time (float path), added to the input
        float[] c = Rand(24, 11);
        long[] starts = [startsEnds[0], startsEnds[1]], ends = [startsEnds[2], startsEnds[3]];
        var ax = axes.Select(a => (int)(a < 0 ? a + 2 : a)).ToArray();
        int[] dims = [4, 6];
        var range = new List<int>[2];
        for (int d = 0; d < 2; d++) range[d] = Enumerable.Range(0, dims[d]).ToList();
        for (int i = 0; i < 2; i++)
        {
            int d = ax[i], n = dims[d];
            long st = steps[i], s0 = starts[i] < 0 ? starts[i] + n : starts[i], e0 = ends[i] < 0 ? ends[i] + n : ends[i];
            var idx = new List<int>();
            if (st > 0) for (long k = Math.Clamp(s0, 0, n); k < Math.Clamp(e0, 0, n); k += st) idx.Add((int)k);
            else for (long k = Math.Clamp(s0, -1, n - 1); k > Math.Clamp(e0, -1, n - 1); k += st) idx.Add((int)k);
            range[d] = idx;
        }
        float[] want = range[0].SelectMany(r => range[1].Select(col => c[r * 6 + col])).ToArray();
        byte[] model = new OnnxBuilder().Opset(13).Input("x", range[0].Count, range[1].Count)
            .Init("c", c, 4, 6).InitI64("st", starts).InitI64("en", ends).InitI64("ax", axes).InitI64("sp", steps)
            .Node("Slice", ["c", "st", "en", "ax", "sp"], ["cs"])
            .Node("Add", ["x", "cs"], ["y"]).Output("y").Build();
        ExecPlan p = GraphCompiler.Compile(OnnxModel.Load(model), [range[0].Count, range[1].Count]);
        float[] got = Run(p, [new float[want.Length]])[0];
        Assert.Equal(want, got);
    }

    /// <summary>The BatchNorm fold scales a conv's weights in place only when nothing else reads them: a conv
    /// sharing the weights must still see the original values.</summary>
    [Fact]
    public void BatchNormFold_SharedWeights_StayIntact()
    {
        float[] w = Rand(3 * 2, 13), gamma = [1.5f, -0.5f, 2f], beta = [0.1f, 0.2f, -0.3f], mean = [0.05f, -0.1f, 0.2f], var = [0.9f, 1.2f, 0.5f];
        byte[] model = new OnnxBuilder().Opset(13).Input("x", 1, 2, 1, 1)
            .Init("w", w, 3, 2, 1, 1).Init("g", gamma, 3).Init("b", beta, 3).Init("m", mean, 3).Init("v", var, 3)
            .Init("w2", Rand(3 * 2, 14), 3, 2, 1, 1)
            .Node("Conv", ["x", "w"], ["c1"], ("kernel_shape", new[] { 1, 1 }))
            .Node("BatchNormalization", ["c1", "g", "b", "m", "v"], ["bn"])
            .Node("Conv", ["x", "w"], ["c2"], ("kernel_shape", new[] { 1, 1 }))
            .Node("Conv", ["x", "w2"], ["c3"], ("kernel_shape", new[] { 1, 1 }))
            .Node("BatchNormalization", ["c3", "g", "b", "m", "v"], ["bn3"])
            .Output("bn").Output("c2").Output("bn3").Build();
        OnnxModel m = OnnxModel.Load(model);
        float[] x = [0.7f, -1.3f];
        float[][] got = Run(GraphCompiler.Compile(m, [1, 2, 1, 1], new CompileOptions(Nhwc: false)), [x]);
        float[] w2 = Rand(3 * 2, 14);
        for (int o = 0; o < 3; o++)
        {
            float conv = w[o * 2] * x[0] + w[o * 2 + 1] * x[1], conv3 = w2[o * 2] * x[0] + w2[o * 2 + 1] * x[1];
            float s = gamma[o] / MathF.Sqrt(var[o] + 1e-5f);
            Assert.Equal(conv, got[1][o], 5);
            Assert.Equal((conv - mean[o]) * s + beta[o], got[0][o], 4);
            Assert.Equal((conv3 - mean[o]) * s + beta[o], got[2][o], 4);
        }
    }

    [Fact]
    public void Where_RowCondition_MatchesReference()
    {
        // [1, R, 1] condition / else value over [1, R, C] (the masked encoder memory of RT-DETR style decoders)
        const int rows = 37, cols = 40;
        var r = new Random(3);
        float[] cond = Enumerable.Range(0, rows).Select(_ => r.Next(2) == 0 ? 0f : 1f).ToArray();
        float[] x = Rand(rows * cols, 4), y = Rand(rows, 5);
        byte[] model = new OnnxBuilder().Opset(13).Input("c", 1, rows, 1).Input("x", 1, rows, cols).Input("y", 1, rows, 1)
            .Node("Cast", ["c"], ["cb"], ("to", 9))
            .Node("Where", ["cb", "x", "y"], ["o"]).Output("o").Build();
        ExecPlan p = GraphCompiler.Compile(OnnxModel.Load(model), [1, rows, 1], new CompileOptions(Nhwc: true)
        {
            InputShapes = [[1, rows, cols], [1, rows, 1]],
        });
        float[] got = Run(p, [cond, x, y])[0];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                Assert.Equal(cond[i] != 0 ? x[i * cols + j] : y[i], got[i * cols + j]);
    }

    // ---- post-activation residual into the 1x1 conv (CompileOptions.FusePostAdd) ----

    private static int _w;

    private static string Conv(OnnxBuilder b, string x, int ic, int oc, int k, string? act, int seed)
    {
        string w = $"cw{_w++}", bias = $"cb{_w++}", o = $"co{_w++}";
        b.Init(w, Rand(oc * ic * k * k, seed, 1f / MathF.Sqrt(ic * k * k)), oc, ic, k, k).Init(bias, Rand(oc, seed + 1, 0.2f), oc)
            .Node("Conv", [x, w, bias], [o], ("kernel_shape", new[] { k, k }), ("pads", new[] { k / 2, k / 2, k / 2, k / 2 }));
        if (act is null) return o;
        b.Node(act, [o], [o + act]);
        return o + act;
    }

    /// <summary>
    /// Residual Adds after activated convs: a 1x1 conv that runs after the skip (fused; Relu, none, a
    /// pre-activation addend too, an oc tail of 20 and a pixel tail), one whose skip is computed after it and one
    /// whose output has a second reader (not fused), a concat read in place by the 1x1 (segmented A) with a post
    /// add, and a 3x3 producer (not a GEMM: no fusion). Batch 1 and 2.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void PostActivationResidual_FusedIntoGemm(int batch)
    {
        var b = new OnnxBuilder().Opset(13).Input("x", batch, 16, 9, 11);
        string s1 = Conv(b, "x", 16, 20, 3, "Relu", 1);
        string c1 = Conv(b, "x", 16, 20, 1, "Relu", 3);
        b.Node("Add", [c1, s1], ["y1"]);                           // fused (c1 after s1)
        string c2 = Conv(b, "y1", 20, 20, 1, "Sigmoid", 5);
        b.Node("Add", ["y1", c2], ["y2"]);                         // Sigmoid stays a node of its own: not a conv output
        string pre = Conv(b, "y2", 20, 20, 1, null, 7);
        b.Node("Add", [pre, "y1"], ["pre_add"]).Node("Relu", ["pre_add"], ["pre_act"]);
        b.Node("Add", ["pre_act", "y2"], ["y3"]);                  // pre-activation addend + post add
        string c4 = Conv(b, "y3", 20, 20, 1, "Relu", 9);
        string s4 = Conv(b, "y3", 20, 20, 3, "Relu", 11);          // skip computed after the 1x1
        b.Node("Add", [c4, s4], ["y4"]);
        string c5 = Conv(b, "y4", 20, 20, 1, "Relu", 13);
        b.Node("Add", [c5, "y4"], ["y5"]).Node("Mul", [c5, c5], ["c5sq"]);   // second reader
        b.Node("Concat", ["y5", "y4"], ["cat"], ("axis", 1));
        string c6 = Conv(b, "cat", 40, 20, 1, "Relu", 15);
        string c6b = Conv(b, "cat", 40, 20, 1, null, 17);
        b.Node("Add", [c6, "y5"], ["y6"]).Node("Add", ["y6", c6b], ["y7"]);   // concat in place + post add (twice)
        string c8 = Conv(b, "y7", 20, 20, 3, "Relu", 19);
        b.Node("Add", [c8, "y7"], ["y8"]);                         // 3x3 producer: not fused
        b.Output("y8").Output("c5sq").Output("y2");
        OnnxModel m = OnnxModel.Load(b.Build());
        float[][] inputs = [Rand(batch * 16 * 9 * 11, 21)];
        var opt = new CompileOptions(Nhwc: true);
        ExecPlan on = GraphCompiler.Compile(m, [batch, 16, 9, 11], opt);
        ExecPlan off = GraphCompiler.Compile(m, [batch, 16, 9, 11], opt with { FusePostAdd = false });
        Identical(Run(on, inputs), Run(off, inputs), "post add");
        int fused = on.Nodes.Count(n => n.P is ConvP { PostAdd: >= 0 });
        Assert.Equal(4, fused);   // y1, y3 (with a pre-activation addend), y6 and y7 (concat read in place)
        Assert.Equal(Count(off, ExecOp.Elementwise) - fused, Count(on, ExecOp.Elementwise));
        // GPU plans never get it
        ExecPlan gpu = GraphCompiler.Compile(m, [batch, 16, 9, 11], opt with { Target = PlanTarget.Vulkan });
        Assert.DoesNotContain(gpu.Nodes, n => n.P is ConvP { PostAdd: >= 0 });
    }
}
