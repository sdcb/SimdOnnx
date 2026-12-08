using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;
using Xunit;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// <see cref="CompileOptions.FuseConcat"/> (GraphCompiler.FuseConcat): channel concats read in place by 1x1 convs,
/// concat inputs written in place by their producers (strided channel slices, contiguous slabs). The fused plan
/// must be bit-identical to the unfused one, drop the Concat nodes it claims to and shrink the arena; GPU plans
/// must not change.
/// </summary>
public class ConcatFusionTests
{
    private sealed class G
    {
        private readonly OnnxBuilder _b = new();
        private int _n;
        private readonly Random _rng = new(7);
        public G Input(string name, params int[] shape) { _b.Input(name, shape); return this; }

        private string W(int oc, int icg, int kh, int kw)
        {
            string name = $"w{_n++}";
            float s = 1f / MathF.Sqrt(icg * kh * kw);
            _b.Init(name, Enumerable.Range(0, oc * icg * kh * kw).Select(_ => ((float)_rng.NextDouble() * 2 - 1) * s).ToArray(), oc, icg, kh, kw);
            return name;
        }

        private string B(int oc)
        {
            string name = $"b{_n++}";
            _b.Init(name, Enumerable.Range(0, oc).Select(_ => (float)_rng.NextDouble() - 0.5f).ToArray(), oc);
            return name;
        }

        public string Conv(string x, int ic, int oc, int k, int stride = 1, int group = 1, string? act = "Relu", int[]? pads = null)
        {
            string o = $"t{_n++}";
            int p = k / 2;
            _b.Node("Conv", [x, W(oc, ic / group, k, k), B(oc)], [o], ("kernel_shape", new[] { k, k }), ("strides", new[] { stride, stride }),
                ("pads", pads ?? new[] { p, p, p, p }), ("group", group));
            return act is null ? o : Op(act, o);
        }

        public string Op(string op, params string[] xs)
        {
            string o = $"t{_n++}";
            _b.Node(op, xs, [o]);
            return o;
        }

        public string MaxPool(string x, int k, int s, int pad, bool endOnly = false)
        {
            string o = $"t{_n++}";
            _b.Node("MaxPool", [x], [o], ("kernel_shape", new[] { k, k }), ("strides", new[] { s, s }), ("pads", endOnly ? new[] { 0, 0, pad, pad } : new[] { pad, pad, pad, pad }));
            return o;
        }

        public string Upsample2(string x)
        {
            string o = $"t{_n++}", sc = $"s{_n++}";
            _b.Init(sc, [1f, 1f, 2f, 2f], 4);
            _b.Node("Resize", [x, "", sc], [o], ("mode", "nearest"), ("nearest_mode", "floor"), ("coordinate_transformation_mode", "asymmetric"));
            return o;
        }

        public string Concat(int axis, params string[] xs)
        {
            string o = $"t{_n++}";
            _b.Node("Concat", xs, [o], ("axis", axis));
            return o;
        }

        public OnnxModel Build(params string[] outputs)
        {
            foreach (string o in outputs) _b.Output(o);
            return OnnxModel.Load(_b.Build());
        }
    }

    private static int Concats(ExecPlan p) => p.Nodes.Count(n => n.Op == ExecOp.Concat);

    private static float[] Input(int[] shape, int seed)
    {
        var r = new Random(seed);
        return Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)r.NextDouble() * 2 - 1).ToArray();
    }

    /// <summary>Fused vs unfused plan: bit-identical outputs; returns both plans.</summary>
    private static (ExecPlan on, ExecPlan off) Check(OnnxModel m, int[] shape, CompileOptions? baseOpt = null)
    {
        CompileOptions opt = baseOpt ?? new CompileOptions(Nhwc: true);
        ExecPlan on = GraphCompiler.Compile(m, shape, opt);
        ExecPlan off = GraphCompiler.Compile(m, shape, opt with { FuseConcat = false });
        float[] x = Input(shape, 3);
        float[][] Run(ExecPlan p)
        {
            using var s = new InferenceSession(p);
            x.CopyTo(s.Input);
            s.Run();
            float[][] r = Enumerable.Range(0, s.OutputCount).Select(k => s.GetOutput(k).ToArray()).ToArray();
            // a second run over the same arena: in-place writes must not depend on fresh memory
            x.CopyTo(s.Input);
            s.Run();
            for (int k = 0; k < r.Length; k++) Assert.True(r[k].AsSpan().SequenceEqual(s.GetOutput(k)), $"output {k}: second run differs");
            return r;
        }
        float[][] a = Run(on), b = Run(off);
        Assert.Equal(b.Length, a.Length);
        for (int k = 0; k < a.Length; k++)
        {
            Assert.Equal(b[k].Length, a[k].Length);
            for (int i = 0; i < a[k].Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(a[k][i]) == BitConverter.SingleToInt32Bits(b[k][i]),
                    $"output {k}[{i}]: fused {a[k][i]} vs unfused {b[k][i]}");
        }
        return (on, off);
    }

    [Fact]
    public void CspBlock_ConcatInto1x1_NeverMaterialized()
    {
        // HGNet / CSP block: x -> c1 -> c2 -> c3 chain, concat of every stage (each also read by the next conv), 1x1 out;
        // a wide segment (> one K block), oc tails (20), a residual on the 1x1, a non-Relu epilogue, a pixel tail
        var g = new G().Input("x", 1, 16, 19, 21);
        string c1 = g.Conv("x", 16, 24, 1);
        string c2 = g.Conv(c1, 24, 24, 3);                      // Winograd-eligible
        string c3 = g.Conv(c2, 24, 24, 5, group: 24);            // depthwise
        string c4 = g.Conv(c3, 24, 300, 1, act: null);           // wide segment
        string cat = g.Concat(1, "x", c1, c2, c3, c4);
        string y = g.Conv(cat, 16 + 24 * 3 + 300, 20, 1, act: "Sigmoid");
        string z = g.Conv(cat, 16 + 24 * 3 + 300, 20, 1, act: null);
        string sum = g.Op("Add", z, g.Conv(y, 20, 20, 1, act: null));
        OnnxModel m = g.Build(g.Op("Relu", sum));
        var (on, off) = Check(m, [1, 16, 19, 21]);
        if (Kernels.GemmSchedule.SegmentsSupported)
        {
            Assert.Equal(0, Concats(on));
            Assert.Equal(2, on.Nodes.Count(n => n.P is ConvP { ConcatIn.Length: 5 }));
            Assert.True(on.ArenaFloats < off.ArenaFloats, $"arena {on.ArenaFloats} vs {off.ArenaFloats}");
        }
        Assert.Equal(1, Concats(off));
    }

    internal static OnnxModel CspModel()
    {
        var g = new G().Input("x", 1, 16, 13, 11);
        string c1 = g.Conv("x", 16, 24, 1);
        string c2 = g.Conv(c1, 24, 24, 3);
        string cat = g.Concat(1, "x", c1, c2);
        return g.Build(g.Conv(cat, 64, 20, 1, act: "Sigmoid"));
    }

    /// <summary>A plan whose 1x1 convs read a concat in place, run with the segmented GEMM unavailable
    /// (<see cref="Kernels.Nhwc.GemmSched"/> off after compiling): the session gathers the concat into scratch.</summary>
    internal static void FallbackWithoutScheduler()
    {
        OnnxModel m = CspModel();
        int[] shape = [1, 16, 13, 11];
        ExecPlan on = GraphCompiler.Compile(m, shape, new CompileOptions(Nhwc: true));
        Skip.If(!on.Nodes.Any(n => n.P is ConvP { ConcatIn: not null }), "no segmented GEMM on this tier");
        ExecPlan off = GraphCompiler.Compile(m, shape, new CompileOptions(Nhwc: true) { FuseConcat = false });
        float[] x = Input(shape, 5);
        float[] Run(ExecPlan p)
        {
            using var s = new InferenceSession(p);
            x.CopyTo(s.Input);
            s.Run();
            return s.Output.ToArray();
        }
        float[] want = Run(off);
        bool keep = Kernels.Nhwc.GemmSched;
        try
        {
            Kernels.Nhwc.GemmSched = false;
            float[] got = Run(on);
            Assert.True(got.AsSpan().SequenceEqual(want), "scratch fallback differs from the unfused plan");
        }
        finally { Kernels.Nhwc.GemmSched = keep; }
    }

    [Fact]
    public void Batch2_ConcatInto1x1()
    {
        var g = new G().Input("x", 2, 8, 9, 7);
        string a = g.Conv("x", 8, 16, 3);
        string cat = g.Concat(1, "x", a, g.Conv(a, 16, 16, 3, stride: 1));
        OnnxModel m = g.Build(g.Conv(cat, 40, 24, 1));
        var (on, _) = Check(m, [2, 8, 9, 7]);
        if (Kernels.GemmSchedule.SegmentsSupported) Assert.Equal(0, Concats(on));
    }

    [Fact]
    public void Producers_WriteChannelSlices_InPlace()
    {
        // HGNet stem: maxpool (k2 s1 pad) || conv 2x2 -> concat -> 3x3 s2 (no 1x1 consumer: producers write in place);
        // plus a stride-2 conv, an oc-tail conv with Swish, an upsample and a bilinear-free nearest resize
        var g = new G().Input("x", 1, 16, 24, 24);
        string stem = g.Conv("x", 16, 16, 3, stride: 2);                        // 12x12
        string mp = g.MaxPool(stem, 2, 1, 1, endOnly: true);
        string c2 = g.Conv(g.Conv(stem, 16, 8, 2, pads: [0, 0, 1, 1]), 8, 16, 2, pads: [0, 0, 1, 1]);   // 2x2 convs, padded right / bottom
        string c3 = g.Conv(stem, 16, 20, 3, act: null);                            // oc tail
        c3 = g.Op("Mul", c3, g.Op("Sigmoid", c3));                                 // Swish: a non-Relu conv epilogue
        string c4 = g.Conv(g.Conv("x", 16, 16, 3, stride: 2), 16, 32, 3, stride: 1, act: null);
        string up = g.Upsample2(g.Conv(stem, 16, 16, 3, stride: 2));               // 6x6 -> 12x12
        string cat = g.Concat(1, mp, c2, c3, c4, up);
        string y = g.Conv(cat, 16 + 16 + 20 + 32 + 16, 24, 3, stride: 2);
        OnnxModel m = g.Build(y);
        var (on, off) = Check(m, [1, 16, 24, 24]);
        Assert.True(Concats(on) == 0, string.Join(" | ", on.Nodes.Where(n => n.Op == ExecOp.Concat).Select(n => string.Join(",", ((ConcatP)n.P!).InPlace ?? []))));
        Assert.True(on.ArenaFloats < off.ArenaFloats, $"arena {on.ArenaFloats} vs {off.ArenaFloats}");
    }

    [Fact]
    public void Partial_InputReadTwice_GraphInput_Elementwise()
    {
        // a: read by the concat and another node -> copied; x: graph input -> copied; e: elementwise (no strided
        // store) -> copied; c: conv -> in place. The Concat stays and copies only the three.
        var g = new G().Input("x", 1, 8, 10, 10);
        string a = g.Conv("x", 8, 8, 3);
        string other = g.Conv(a, 8, 8, 3);
        string e = g.Op("Mul", g.Conv("x", 8, 8, 3, act: null), g.Conv("x", 8, 8, 1, act: null));
        string c = g.Conv("x", 8, 12, 3, stride: 1, act: null);
        string cat = g.Concat(1, a, "x", e, c);
        OnnxModel m = g.Build(g.Conv(cat, 36, 8, 3), other);
        var (on, _) = Check(m, [1, 8, 10, 10]);
        ExecNode cn = Assert.Single(on.Nodes, n => n.Op == ExecOp.Concat);
        string plan = string.Join(" | ", on.Nodes.Select(n => $"{n.Op} {string.Join(",", n.In)} -> {string.Join(",", n.Out)} {(n.P is ConvP cp ? $"add={cp.AddValue} k={cp.Kernel[0]}" : "")}"));
        Assert.True(((ConcatP)cn.P!).InPlace is [false, false, false, true], plan);
    }

    [Fact]
    public void NestedConcat_SlicesRebased()
    {
        var g = new G().Input("x", 1, 8, 12, 12);
        string inner = g.Concat(1, g.Conv("x", 8, 8, 3), g.MaxPool("x", 3, 1, 1), "x");   // x: graph input, copied
        string outer = g.Concat(1, g.Conv("x", 8, 16, 3, act: null), inner);
        OnnxModel m = g.Build(g.Conv(outer, 40, 8, 3));
        var (on, _) = Check(m, [1, 8, 12, 12]);
        // the inner concat stays (it copies x) but writes its slice of the outer; the outer is gone
        ExecNode cn = Assert.Single(on.Nodes, n => n.Op == ExecOp.Concat);
        Assert.Equal(3, cn.In.Length);
        Assert.True(on.Values[cn.Out[0]].RowStride == 40);
    }

    [Fact]
    public void Slab_OuterAxisConcat_InPlace()
    {
        // [1, N] rows: a contiguous slab per input, any producer writes it in place
        var g = new G().Input("x", 1, 64);
        string a = g.Op("Relu", "x"), b = g.Op("Sigmoid", "x"), c = g.Op("Tanh", "x");
        string cat = g.Concat(1, a, b, "x", c);
        OnnxModel m = g.Build(g.Op("Sigmoid", cat));
        var (on, _) = Check(m, [1, 64]);
        ExecNode cn = Assert.Single(on.Nodes, n => n.Op == ExecOp.Concat);
        Assert.Equal([true, true, false, true], ((ConcatP)cn.P!).InPlace!);
    }

    [Fact]
    public void NchwPlan_AndGpuPlans_Unchanged()
    {
        var g = new G().Input("x", 1, 16, 12, 12);
        string a = g.Conv("x", 16, 16, 3);
        string cat = g.Concat(1, g.MaxPool("x", 3, 1, 1), a, g.Conv(a, 16, 16, 3));
        OnnxModel m = g.Build(g.Conv(cat, 48, 16, 1), g.Conv(cat, 48, 8, 3));
        Check(m, [1, 16, 12, 12], new CompileOptions(Nhwc: false));
        ExecPlan cpuNchw = GraphCompiler.Compile(m, [1, 16, 12, 12], new CompileOptions(Nhwc: false));
        Assert.Equal(1, Concats(cpuNchw));
        foreach (PlanTarget t in new[] { PlanTarget.Vulkan, PlanTarget.Metal })
        {
            var opt = new CompileOptions(Nhwc: true, Target: t);
            ExecPlan a1 = GraphCompiler.Compile(m, [1, 16, 12, 12], opt), a2 = GraphCompiler.Compile(m, [1, 16, 12, 12], opt with { FuseConcat = false });
            Assert.Equal(a2.Nodes.Length, a1.Nodes.Length);
            Assert.Equal(1, Concats(a1));
            Assert.Equal(a2.ArenaFloats, a1.ArenaFloats);
            Assert.All(a1.Values, v => Assert.Equal(0, v.RowStride));
            Assert.DoesNotContain(a1.Nodes, n => n.P is ConvP { ConcatIn: not null });
        }
    }
}

#if NET
/// <summary>Toggles <see cref="Kernels.Nhwc.GemmSched"/>: runs alone.</summary>
[Collection(TierToggle.Name)]
public class ConcatFusionToggleTests
{
    [SkippableFact]
    public void ConcatInto1x1_ScratchFallback_MatchesUnfused() => ConcatFusionTests.FallbackWithoutScheduler();
}
#endif
