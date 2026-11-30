#if NET
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
#endif
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// The plain float ops detection / table-structure models need besides convolutions: elementwise math
/// (Exp, Log, Floor, ...), Min / Max, Pow, reductions over any axes, Softmax / LayerNormalization off the
/// last axis, ceil-mode pooling, Einsum lowered to MatMul, and batched MatMul broadcasting. CPU results
/// against straightforward references, GPU plans (Vulkan here, Metal on the macOS runners) against the CPU.
/// </summary>
public class MathOpTests
{
#if NET   // GPU backends: net10.0 only (the net48 host runs the netstandard2.0 CPU engine)
    public static TheoryData<string> Backends() => new() { "vulkan", "metal" };

    // ---------------- GPU vs CPU ----------------

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void UnaryMath_MatchesCpu(string backend)
    {
        // inputs k/8 + 1/16: exact in fp16 storage and never on a floor / ceil / round boundary
        foreach ((string op, bool positive) in new[] { ("Exp", false), ("Log", true), ("Floor", false), ("Ceil", false), ("Neg", false),
            ("Abs", false), ("Reciprocal", true), ("Round", false), ("Sign", false), ("Sqrt", true) })
        {
            var b = new OnnxBuilder().Input("x", 2, 3, 10, 8);
            string src = "x";
            if (positive)
            {
                b.Node("Abs", ["x"], ["ax"]).Init("c", [0.5f], 1).Node("Add", ["ax", "c"], ["px"]);
                src = "px";
            }
            byte[] m = b.Node(op, [src], ["y"]).Output("y").Build();
            Check(backend, OnnxModel.Load(m), [2, 3, 10, 8], op, Grid);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void PowMinMax_MatchCpu(string backend)
    {
        foreach (float e in new[] { 3f, 0.5f, -1f, 1.5f, -2f })
        {
            byte[] m = new OnnxBuilder().Input("x", 2, 3, 10, 8)
                .Node("Abs", ["x"], ["ax"]).Init("c", [0.25f], 1).Node("Add", ["ax", "c"], ["px"])
                .Init("e", [e]).Node("Pow", ["px", "e"], ["y"]).Output("y").Build();
            Check(backend, OnnxModel.Load(m), [2, 3, 10, 8], $"pow {e}");
        }
        var rng = new Random(3);
        // Min against a channel vector, Max against an activation, three-input Max
        byte[] mm = new OnnxBuilder().Input("x", 2, 3, 10, 8)
            .Init("v", Rand(rng, 3, 1f), 1, 3, 1, 1).Init("w", Rand(rng, 8, 1f), 8)
            .Node("Min", ["x", "v"], ["a"])
            .Node("Sigmoid", ["x"], ["s"])
            .Node("Max", ["a", "s"], ["b"])
            .Node("Max", ["b", "w", "a"], ["y"])
            .Output("y").Build();
        Check(backend, OnnxModel.Load(mm), [2, 3, 10, 8], "min / max");
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void Reductions_MatchCpu(string backend)
    {
        (string op, int[] axes, int keep)[] cases =
        [
            ("ReduceSum", [-1], 0), ("ReduceMax", [2, 3], 0), ("ReduceMin", [1], 1), ("ReduceMean", [0, 2], 1),
            ("ReduceMax", [3], 1), ("ReduceMax", [], 0), ("ReduceMean", [-1], 1),
        ];
        foreach (var (op, axes, keep) in cases)
        {
            var b = new OnnxBuilder().Opset(13).Input("x", 2, 3, 10, 300);
            var attrs = new List<(string, object)> { ("keepdims", keep) };
            if (op == "ReduceSum")
            {
                if (axes.Length > 0) b.InitI64("ax", axes.Select(a => (long)a).ToArray(), axes.Length);
                b.Node(op, axes.Length > 0 ? ["x", "ax"] : ["x"], ["y"], [.. attrs]);
            }
            else
            {
                if (axes.Length > 0) attrs.Add(("axes", axes));
                b.Node(op, ["x"], ["y"], [.. attrs]);
            }
            Check(backend, OnnxModel.Load(b.Output("y").Build()), [2, 3, 10, 300], $"{op} [{string.Join(',', axes)}] keep {keep}");
        }
        // after a conv (channels-last storage): channel and spatial reductions
        var rng = new Random(9);
        foreach ((string op, int[] axes) in new[] { ("ReduceMax", new[] { 1 }), ("ReduceSum", new[] { 2, 3 }), ("ReduceMin", new[] { 1, 2 }) })
        {
            var b = new OnnxBuilder().Opset(13).Input("x", 1, 4, 9, 7)
                .Init("W", Rand(rng, 16 * 4, 0.5f), 16, 4, 1, 1)
                .Node("Conv", ["x", "W"], ["c"], ("kernel_shape", new[] { 1, 1 }));
            if (op == "ReduceSum") b.InitI64("ax", axes.Select(a => (long)a).ToArray(), axes.Length).Node(op, ["c", "ax"], ["y"], ("keepdims", 0));
            else b.Node(op, ["c"], ["y"], ("axes", axes), ("keepdims", 0));
            Check(backend, OnnxModel.Load(b.Output("y").Build()), [1, 4, 9, 7], $"conv -> {op} [{string.Join(',', axes)}]");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void SoftmaxLayerNormAxes_MatchCpu(string backend)
    {
        var rng = new Random(4);
        byte[] sm = new OnnxBuilder().Input("x", 2, 7, 5).Node("Softmax", ["x"], ["y"], ("axis", 1)).Output("y").Build();
        Check(backend, OnnxModel.Load(sm), [2, 7, 5], "softmax axis 1");
        byte[] sm11 = new OnnxBuilder().Opset(11).Input("x", 2, 7, 5).Node("Softmax", ["x"], ["y"]).Output("y").Build();
        Check(backend, OnnxModel.Load(sm11), [2, 7, 5], "softmax opset 11 (coerced 2-D)");
        byte[] ln = new OnnxBuilder().Opset(17).Input("x", 2, 4, 6)
            .Init("g", Rand(rng, 24, 1f), 4, 6).Init("b", Rand(rng, 6, 1f), 6)
            .Node("LayerNormalization", ["x", "g", "b"], ["y"], ("axis", 1)).Output("y").Build();
        Check(backend, OnnxModel.Load(ln), [2, 4, 6], "layernorm axis 1");
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void PoolCeilHardSwishEinsum_MatchCpu(string backend)
    {
        var rng = new Random(6);
        // DocLayoutV3's maxpool: k2 s1 SAME_UPPER (ceil_mode set but moot), and an explicit-pad ceil_mode pool
        byte[] p = new OnnxBuilder().Input("x", 1, 8, 13, 11)
            .Init("W", Rand(rng, 8 * 8, 0.5f), 8, 8, 1, 1)
            .Node("Conv", ["x", "W"], ["c"], ("kernel_shape", new[] { 1, 1 }))
            .Node("MaxPool", ["c"], ["p1"], ("kernel_shape", new[] { 2, 2 }), ("strides", new[] { 1, 1 }), ("auto_pad", "SAME_UPPER"), ("ceil_mode", 1))
            .Node("MaxPool", ["p1"], ["y"], ("kernel_shape", new[] { 3, 3 }), ("strides", new[] { 2, 2 }), ("ceil_mode", 1))
            .Output("y").Build();
        Check(backend, OnnxModel.Load(p), [1, 8, 13, 11], "maxpool ceil");
        // SLANet's HardSwish nodes after a conv (fuses into the conv epilogue) and standalone
        byte[] hs = new OnnxBuilder().Opset(17).Input("x", 1, 8, 9, 10)
            .Init("W", Rand(rng, 16 * 8 * 9, 0.3f), 16, 8, 3, 3)
            .Node("Conv", ["x", "W"], ["c"], ("kernel_shape", new[] { 3, 3 }), ("pads", new[] { 1, 1, 1, 1 }))
            .Node("HardSwish", ["c"], ["h"])
            .Node("HardSwish", ["x"], ["hx"])
            .Node("ReduceMean", ["hx"], ["mx"], ("axes", new[] { 1 }), ("keepdims", 1))
            .Node("Add", ["h", "mx"], ["y"])
            .Output("y").Build();
        Check(backend, OnnxModel.Load(hs), [1, 8, 9, 10], "hardswish");
        // DocLayoutV3's Einsum (bmd,bnd->bmn) between two activations, and a const operand shared over the batch
        byte[] es = new OnnxBuilder().Opset(17).Input("x", 2, 10, 8)
            .Node("Sigmoid", ["x"], ["s"])
            .Node("Einsum", ["x", "s"], ["e"], ("equation", "bmd,bnd->bmn"))
            .Init("W", Rand(rng, 5 * 10, 0.5f), 5, 10)
            .Node("MatMul", ["W", "e"], ["y"])
            .Output("y").Build();
        Check(backend, OnnxModel.Load(es), [2, 10, 8], "einsum / matmul shared A");
    }

#endif

    // ---------------- CPU references ----------------

    [Theory]
    [InlineData("bmd,bnd->bmn", new[] { 2, 4, 3 }, new[] { 2, 5, 3 })]
    [InlineData("bij,bjk->bik", new[] { 2, 4, 3 }, new[] { 2, 3, 5 })]
    [InlineData("ij,jk->ik", new[] { 4, 3 }, new[] { 3, 5 })]
    [InlineData("ik,kj->ji", new[] { 4, 3 }, new[] { 3, 5 })]
    [InlineData("bhqd,bhkd->bhqk", new[] { 2, 3, 4, 6 }, new[] { 2, 3, 5, 6 })]
    [InlineData("nqd,nkd->nkq", new[] { 2, 4, 3 }, new[] { 2, 5, 3 })]
    public void Einsum_MatchesReference(string eq, int[] sa, int[] sb)
    {
        var rng = new Random(eq.Length);
        float[] a = Rand(rng, sa.Aggregate(1, (x, y) => x * y), 1f), b = Rand(rng, sb.Aggregate(1, (x, y) => x * y), 1f);
        byte[] m = new OnnxBuilder().Opset(17).Input("a", sa).Init("b", b, sb)
            .Node("Einsum", ["a", "b"], ["y"], ("equation", eq)).Output("y").Build();
        foreach (bool nhwc in new[] { true, false })
        {
            using var s = new InferenceSession(GraphCompiler.Compile(OnnxModel.Load(m), sa, new CompileOptions(nhwc)));
            a.CopyTo(s.Input);
            s.Run();
            float[] got = s.Output.ToArray(), want = EinsumRef(eq, a, sa, b, sb, out _);
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
                Assert.True(Math.Abs(got[i] - want[i]) <= 1e-4f + 1e-4f * Math.Abs(want[i]), $"{eq} nhwc={nhwc} [{i}] {got[i]} vs {want[i]}");
        }
    }

    [Theory]
    [InlineData("ii->i")]
    [InlineData("ij,jk->i")]
    [InlineData("ij->ji")]
    public void Einsum_RefusesWhatIsNotAMatMul(string eq)
    {
        var b = new OnnxBuilder().Opset(17).Input("a", 3, 3);
        b = eq.Contains(',') ? b.Init("b", new float[9], 3, 3).Node("Einsum", ["a", "b"], ["y"], ("equation", eq))
            : b.Node("Einsum", ["a"], ["y"], ("equation", eq));
        Assert.Throws<NotSupportedException>(() => GraphCompiler.Compile(OnnxModel.Load(b.Output("y").Build()), [3, 3]));
    }

    [Fact]
    public void Reduce_StridedAndRows_MatchReference()
    {
        // large enough to take the parallel paths; axes that are a middle run, the tail and everything
        int[] shape = [3, 37, 5, 129];
        var rng = new Random(12);
        float[] x = Rand(rng, shape.Aggregate(1, (a, b) => a * b), 3f);
        foreach ((string op, int[] axes) in new[] { ("ReduceSum", new[] { 1 }), ("ReduceMax", new[] { 1, 2 }), ("ReduceMin", new[] { 3 }),
            ("ReduceMean", new[] { 0, 3 }), ("ReduceMax", new int[0]) })
        {
            var b = new OnnxBuilder().Opset(13).Input("x", shape);
            if (op == "ReduceSum") b.InitI64("ax", axes.Select(a => (long)a).ToArray(), axes.Length).Node(op, ["x", "ax"], ["y"], ("keepdims", 1));
            else if (axes.Length > 0) b.Node(op, ["x"], ["y"], ("axes", axes), ("keepdims", 1));
            else b.Node(op, ["x"], ["y"], ("keepdims", 1));
            using var s = new InferenceSession(GraphCompiler.Compile(OnnxModel.Load(b.Output("y").Build()), shape));
            x.CopyTo(s.Input);
            s.Run();
            float[] got = s.Output.ToArray(), want = ReduceRef(op, x, shape, axes.Length == 0 ? [0, 1, 2, 3] : axes);
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
                Assert.True(Math.Abs(got[i] - want[i]) <= 1e-3f + 1e-4f * Math.Abs(want[i]), $"{op} [{i}] {got[i]} vs {want[i]}");
        }
    }

    [Fact]
    public unsafe void ParallelSplit_CoversTheTail()
    {
        // 16 chunks of a length whose floor(n / 16) is a multiple of 16 (32768) but n is not: the chunk step
        // used to round down and leave the last n % 16 elements unwritten
        const int n = 16 * 16 * 2048 + 8;
        float[] a = Enumerable.Range(0, n).Select(i => (float)(i % 97) - 48f).ToArray();
        float[] d = new float[n];
        using (Kernels.Par.Use(16))
        fixed (float* pa = a, pd = d)
        {
            Kernels.Ew.Scalar(pa, 2f, pd, n, EwOp.Mul, rev: false, relu: false);
            Assert.Equal(2f * a[^1], d[^1]);
            Kernels.Act.Apply(pa, pd, n, ActivationKind.Relu);
            Assert.Equal(Math.Max(a[^1], 0f), d[^1]);
            Array.Clear(d, 0, n);
            Kernels.Ew.Binary(pa, pa, pd, n, EwOp.Max, relu: false);
            Assert.Equal(a[^1], d[^1]);
            Kernels.MathOps.Unary(pa, pd, n, UnaryKind.Neg, 0f);
            Assert.Equal(-a[^1], d[^1]);
        }
    }

    // ---------------- helpers ----------------

    private static float[] ReduceRef(string op, float[] x, int[] shape, int[] axes)
    {
        int rank = shape.Length;
        int[] os = shape.Select((d, i) => axes.Contains(i) ? 1 : d).ToArray();
        int n = os.Aggregate(1, (a, b) => a * b);
        double[] acc = new double[n];
        int[] cnt = new int[n];
        Array.Fill(acc, op == "ReduceMax" ? double.NegativeInfinity : op == "ReduceMin" ? double.PositiveInfinity : 0);
        int[] st = Str(shape), ost = Str(os);
        static int[] Str(int[] s) { int[] r = new int[s.Length]; for (int i = s.Length - 1, acc = 1; i >= 0; i--) { r[i] = acc; acc *= s[i]; } return r; }
        for (int e = 0; e < x.Length; e++)
        {
            int rem = e, o = 0;
            for (int d = 0; d < rank; d++) { int c = rem / st[d]; rem %= st[d]; o += (axes.Contains(d) ? 0 : c) * ost[d]; }
            acc[o] = op switch { "ReduceMax" => Math.Max(acc[o], x[e]), "ReduceMin" => Math.Min(acc[o], x[e]), _ => acc[o] + x[e] };
            cnt[o]++;
        }
        return acc.Select((v, i) => (float)(op == "ReduceMean" ? v / cnt[i] : v)).ToArray();
    }

    private static float[] EinsumRef(string eq, float[] a, int[] sa, float[] b, int[] sb, out int[] outShape)
    {
        string[] parts = eq.Split(new[] { "->" }, StringSplitOptions.None);
        string[] ins = parts[0].Split(',');
        string so = parts[1];
        var size = new Dictionary<char, int>();
        for (int i = 0; i < ins[0].Length; i++) size[ins[0][i]] = sa[i];
        for (int i = 0; i < ins[1].Length; i++) size[ins[1][i]] = sb[i];
        string all = new(size.Keys.ToArray());
        outShape = so.Select(c => size[c]).ToArray();
        float[] o = new float[outShape.Aggregate(1, (x, y) => x * y)];
        int[] idx = new int[all.Length];
        int total = all.Aggregate(1, (acc, c) => acc * size[c]);
        int Off(string s, int[] shape) { int off = 0; for (int i = 0; i < s.Length; i++) off = off * shape[i] + idx[all.IndexOf(s[i])]; return off; }
        for (int t = 0; t < total; t++)
        {
            int rem = t;
            for (int i = all.Length - 1; i >= 0; i--) { idx[i] = rem % size[all[i]]; rem /= size[all[i]]; }
            o[Off(so, outShape)] += a[Off(ins[0], sa)] * b[Off(ins[1], sb)];
        }
        return o;
    }

#if NET
    /// <summary>k/8 + 1/16 for k in [-24, 24): exact in fp16, a quarter step away from any integer / half.</summary>
    private static float[] Grid(Random rng, int n) =>
        Enumerable.Range(0, n).Select(_ => rng.Next(-24, 24) / 8f + 1f / 16f).ToArray();

    private static void Check(string backend, OnnxModel m, int[] shape, string what, Func<Random, int, float[]>? input = null)
    {
        Func<float[], float[]>? gpu = Gpu(backend, m, shape);
        Skip.If(gpu is null, $"no {backend} device");
        using var cpu = new InferenceSession(GraphCompiler.Compile(m, shape));
        var rng = new Random(shape.Sum());
        float[] x = input?.Invoke(rng, cpu.Input.Length) ?? Rand(rng, cpu.Input.Length, 2f);
        x.CopyTo(cpu.Input);
        cpu.Run();
        float[] want = cpu.Output.ToArray();
        float[] got = gpu!(x);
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
