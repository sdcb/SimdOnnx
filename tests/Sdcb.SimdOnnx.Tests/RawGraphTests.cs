using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Kernels;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// What raw exporter graphs need beyond onnxsim'd ones: shape math folded at compile time, runtime comparison /
/// selection ops on float-carried integers, several graph outputs, rank-5 broadcasts.
/// </summary>
public class RawGraphTests
{
    /// <summary>A small graph with shape math, a mask, a selection and three outputs (one a folded constant).</summary>
    internal static OnnxModel MixedModel() => OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", 2, 3, 4, 6)
        .Init("half", [0.5f]).Init("two", [2f]).Init("w", [1f, -2f, 0.5f], 1, 3, 1, 1)
        .InitI64("i0", [0], 1).InitI64("i1", [1], 1).InitI64("ax0", [0], 1).InitI64("minus1", [-1], 1)
        // shape math: S = Shape(x); n = S[0]; c = S[1]; Range(0, c) -> [0, 1, 2]; mask = Range < 2
        .Node("Shape", ["x"], ["S"])
        .Node("Gather", ["S", "i1"], ["c1"], ("axis", 0))
        .Node("Squeeze", ["c1", "ax0"], ["c"])
        .InitI64("z", [0]).InitI64("one", [1])
        .Node("Range", ["z", "c", "one"], ["rng"])
        .Node("Cast", ["rng"], ["rngf"], ("to", 1))
        // runtime: m = x > 0.5; y = Where(m, x * w, -x); count = ReduceSum-free: cast(m) as int then float
        .Node("Greater", ["x", "half"], ["m"])
        .Node("Mul", ["x", "w"], ["xw"])
        .Node("Neg", ["x"], ["nx"])
        .Node("Where", ["m", "xw", "nx"], ["y"])
        .Node("Cast", ["m"], ["mi"], ("to", 7))
        .Node("Cast", ["mi"], ["mf"], ("to", 1))
        .Node("Floor", ["y"], ["fy"])
        .Node("Mod", ["fy", "two"], ["md"], ("fmod", 0))
        .Node("Add", ["md", "mf"], ["z1"])
        .Node("Not", ["m"], ["nm"])
        .Node("Cast", ["nm"], ["nmf"], ("to", 1))
        .Node("Max", ["z1", "nmf", "half"], ["out1"])
        // rank-5 affine (paddle2onnx style): Unsqueeze -> Add -> Squeeze
        .Node("Unsqueeze", ["y", "i0"], ["y5"])
        .Node("Add", ["y5", "half"], ["y5b"])
        .Node("Squeeze", ["y5b", "i0"], ["out2"])
        .Output("out1").Output("out2").Output("rngf").Build());

    internal static float[] Data(int n, int seed) =>
        Enumerable.Range(0, n).Select(i => (float)Math.Round(Math.Sin(i * 0.7 + seed) * 3, 2)).ToArray();

    /// <summary>The same math in plain C# (logical NCHW).</summary>
    internal static (float[] out1, float[] out2) Reference(float[] x)
    {
        float[] w = [1f, -2f, 0.5f];
        var o1 = new float[x.Length];
        var o2 = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            int ch = i / 24 % 3;
            bool m = x[i] > 0.5f;
            float y = m ? x[i] * w[ch] : -x[i];
            float fy = MathF.Floor(y);
            float md = fy - MathF.Floor(fy / 2f) * 2f;
            o1[i] = MathF.Max(MathF.Max(md + (m ? 1 : 0), m ? 0f : 1f), 0.5f);
            o2[i] = y + 0.5f;
        }
        return (o1, o2);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MixedGraph_FoldsShapeMath_AndRunsSeveralOutputs(bool nhwc)
    {
        OnnxModel m = MixedModel();
        int[] shape = [2, 3, 4, 6];
        ExecPlan plan = GraphCompiler.Compile(m, shape, new CompileOptions(nhwc));
        Assert.Equal(3, plan.Outputs.Length);
        Assert.False(plan.RuntimeIntegers);   // the int64 cast of a bool holds 0 / 1: exact in any storage
        using var s = new InferenceSession(plan);
        Assert.Equal(3, s.OutputCount);
        Assert.Equal(["out1", "out2", "rngf"], Enumerable.Range(0, 3).Select(s.GetOutputName));
        Assert.Equal([3], s.GetOutputShape(2));
        float[] x = Data(144, 1);
        x.CopyTo(s.Input);
        s.Run();
        var (o1, o2) = Reference(x);
        Assert.Equal(o1, s.GetOutput(0).ToArray());
        float[] g2 = s.GetOutput(1).ToArray();
        for (int i = 0; i < o2.Length; i++) Assert.True(Math.Abs(g2[i] - o2[i]) < 1e-5f, $"out2[{i}] {g2[i]} vs {o2[i]}");
        Assert.Equal([0f, 1f, 2f], s.GetOutput(2).ToArray());
        // the outputs sit back to back at the end of the arena
        (long first, long count, long[] offs) = plan.OutputRegion();
        Assert.Equal(first + offs[2] + 3, Math.Min(plan.ArenaFloats, first + count));
    }

    [Fact]
    public void ConstantSubgraphs_Fold()
    {
        // Shape / Gather / Range / ConstantOfShape / Expand / Equal / Where / Tile chains of constants leave no node
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", 1, 2, 3)
            .Init("f", [1f, 2f, 3f], 3).InitI64("i2", [2], 1).InitI64("z", [0]).InitI64("one", [1]).InitI64("rep", [2, 1], 2)
            .Node("Shape", ["x"], ["S"])
            .Node("Gather", ["S", "i2"], ["d"], ("axis", 0))
            .Node("ConstantOfShape", ["d"], ["cs"])
            .Node("Add", ["cs", "f"], ["af"])
            .Node("Equal", ["af", "f"], ["eq"])
            .Node("Where", ["eq", "f", "cs"], ["wf"])
            .Node("Unsqueeze", ["wf", "z"], ["wf2"])
            .Node("Tile", ["wf2", "rep"], ["tl"])
            .Node("Add", ["x", "tl"], ["y"])
            .Output("y").Build());
        ExecPlan plan = GraphCompiler.Compile(m, [1, 2, 3], new CompileOptions(false));
        Assert.Single(plan.Nodes);   // only the final runtime Add
        Assert.Equal(ExecOp.Elementwise, plan.Nodes[0].Op);
        CValue c = plan.Values[plan.Nodes[0].In[1]];
        Assert.Equal([2, 3], c.Shape);
        Assert.NotNull(c.Floats);
        Assert.Equal([1f, 2f, 3f, 1f, 2f, 3f], c.Floats);
    }

    [Fact]
    public void RuntimeIntegers_AreFlagged()
    {
        // a float -> int64 cast of a runtime value: an integer activation (GPU backends need exact storage)
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", 1, 8)
            .Init("k", [3f])
            .Node("Mul", ["x", "k"], ["s"]).Node("Cast", ["s"], ["i"], ("to", 7)).Node("Cast", ["i"], ["y"], ("to", 1))
            .Output("y").Build());
        ExecPlan plan = GraphCompiler.Compile(m, [1, 8], new CompileOptions(false));
        Assert.True(plan.RuntimeIntegers);
        using var s = new InferenceSession(plan);
        float[] x = [-1.7f, -0.2f, 0f, 0.3f, 0.9f, 1.5f, 2.2f, 1000.1f];
        x.CopyTo(s.Input);
        s.Run();
        Assert.Equal(x.Select(v => (float)Math.Truncate(v * 3f)).ToArray(), s.Output.ToArray());
    }

    /// <summary>
    /// paddle2onnx's broadcast_tensors over constants (full_like + Add, PP-DocLayoutV3's mask grids): the expansion
    /// is not folded into a huge constant but runs as runtime ops on the small inputs, with the same result.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LargeConstantBroadcast_StaysRuntime(bool nhwc)
    {
        const int n = 40, h = 200, w = 200;   // 1.6M elements > ConstFold.MaxElements
        float[] grid = Enumerable.Range(0, h * w).Select(i => (float)(i % w)).ToArray();
        OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", 1, n, h, w)
            .Init("grid", grid, 1, 1, h, w).Init("zero", [0f]).InitI64("shape", [1, n, h, w], 4)
            .Node("Expand", ["zero", "shape"], ["zeros"])
            .Node("Cast", ["zeros"], ["zb"], ("to", 9))
            .Node("Cast", ["zb"], ["zf"], ("to", 1))
            .Node("Add", ["grid", "zf"], ["g"])                  // [1, n, h, w], all-constant
            .Node("Greater", ["x", "g"], ["gt"])
            .Node("Where", ["gt", "x", "g"], ["out"])
            .Output("out").Build());
        ExecPlan plan = GraphCompiler.Compile(m, [1, n, h, w], new CompileOptions(nhwc));
        long biggestConst = plan.Values.Where(v => v.IsConst).Select(v => (long)(v.Floats?.Length ?? 0) + (v.Ints?.Length ?? 0)).Max();
        Assert.True(biggestConst <= h * w, $"a {biggestConst}-element constant was folded");
        // the broadcast copies are read through their sources: only Greater and Where touch the full tensor
        Assert.Equal(2, plan.Nodes.Count(nd => nd.Out.Any(o => plan.Values[o].ElementCount == (long)n * h * w)));
        using var s = new InferenceSession(plan);
        float[] x = Data(n * h * w, 3).Select(v => v * 70f + 100f).ToArray();
        x.CopyTo(s.Input);
        s.Run();
        float[] expected = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float g = i % w;
            expected[i] = x[i] > g ? x[i] : g;
        }
        Assert.Equal(expected, s.Output.ToArray());
    }

    /// <summary>The coalesced comparison / select / integer-cast kernels against a scalar reference, over the
    /// broadcast patterns they special-case (full, scalar, row vector, zero stride) and odd lengths.</summary>
    [Theory]
    [InlineData("Less")]
    [InlineData("Greater")]
    [InlineData("Equal")]
    [InlineData("LessOrEqual")]
    [InlineData("GreaterOrEqual")]
    [InlineData("And")]
    [InlineData("Or")]
    public void BroadcastCompare_MatchesReference(string op)
    {
        foreach ((int[] a, int[] b) in new (int[], int[])[]
                 { ([3, 37, 41], [3, 37, 41]), ([3, 37, 41], [1]), ([1], [3, 37, 41]), ([3, 37, 41], [1, 1, 41]), ([3, 1, 41], [3, 37, 1]) })
        {
            int[] o = a.Length >= b.Length ? (int[])a.Clone() : (int[])b.Clone();
            for (int i = 0; i < o.Length; i++) o[i] = Math.Max(a.Length == o.Length ? a[i] : 1, b.Length == o.Length ? b[i] : 1);
            int na = a.Aggregate(1, (x, y) => x * y), nb = b.Aggregate(1, (x, y) => x * y);
            float[] av = Enumerable.Range(0, na).Select(i => (float)(i * 7 % 5)).ToArray();
            float[] bv = Enumerable.Range(0, nb).Select(i => (float)(i * 3 % 4)).ToArray();
            OnnxModel m = OnnxModel.Load(new OnnxBuilder().Opset(13).Input("x", a).Init("b", bv, b)
                .Node(op, ["x", "b"], ["c"]).Node("Cast", ["c"], ["cb"], ("to", 9))
                .Node("Where", ["cb", "x", "b"], ["out"]).Output("out").Build());
            using var s = new InferenceSession(GraphCompiler.Compile(m, a, new CompileOptions(Nhwc: false)));
            av.CopyTo(s.Input);
            s.Run();
            int[] sa = GenericOps.BroadcastStrides(a, o.Length), sb = GenericOps.BroadcastStrides(b, o.Length);
            int total = o.Aggregate(1, (x, y) => x * y);
            float[] expected = new float[total];
            for (int i = 0; i < total; i++)
            {
                int rem = i, ia = 0, ib = 0;
                for (int d = o.Length - 1; d >= 0; d--) { int k = rem % o[d]; rem /= o[d]; ia += k * sa[d]; ib += k * sb[d]; }
                float x = av[ia], y = bv[ib];
                bool c = op switch
                {
                    "Less" => x < y, "Greater" => x > y, "Equal" => x == y, "LessOrEqual" => x <= y,
                    "GreaterOrEqual" => x >= y, "And" => x != 0 && y != 0, _ => x != 0 || y != 0,
                };
                expected[i] = c ? x : y;
            }
            Assert.Equal(expected, s.Output.ToArray());
        }
    }
}
