#if !NETFRAMEWORK
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
#endif
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Runtime index ops (TopK, Gather / GatherElements / GatherND, ScatterElements / ScatterND, ArgMax, OneHot): CPU
/// against plain C# references, then Vulkan / Metal against the CPU. The shapes follow PP-DocLayoutV3 (TopK 300 of
/// 13125, GatherND row gathers of [1, 13125, 256]) and SLANet_plus (ArgMax / OneHot / ScatterElements of the decoder
/// step), so indices well above 2048 (fp16's exact-integer limit) go through every backend.
/// </summary>
public class IndexOpTests
{
    public static TheoryData<string> Backends() => new() { "vulkan", "metal" };

    // ---------------- models ----------------

    /// <summary>x [1, n] → TopK(k): values, indices (with ties: x is rounded to a few levels when <paramref name="ties"/>).</summary>
    private static OnnxModel TopKModel(int n, int k, bool largest, bool ties)
    {
        var b = new OnnxBuilder().Opset(17).Input("x", 1, n).InitI64("k", [k], 1);
        if (ties)
            b.Init("s", [4f]).Node("Mul", ["x", "s"], ["xs"]).Node("Round", ["xs"], ["xr"]);
        else
            b.Node("Identity", ["x"], ["xr"]);
        b.Node("TopK", ["xr", "k"], ["v", "i"], ("axis", 1), ("largest", largest ? 1 : 0), ("sorted", 1));
        return OnnxModel.Load(b.Output("v").Output("i").Build());
    }

    /// <summary>
    /// DocLayoutV3's query selection: TopK(300) over the per-row max of x [1, n, c], then GatherND of the rows
    /// ([1, 300, 2] (batch, row) tuples built at runtime), plus a Gather along axis 1 and a GatherElements with
    /// the same indices.
    /// </summary>
    private static OnnxModel QuerySelectModel(int n, int c, int k)
    {
        byte[] m = new OnnxBuilder().Opset(17).Input("x", 1, n, c)
            .InitI64("k", [k], 1).Init("ones", Enumerable.Repeat(1f, c).ToArray(), c, 1).InitI64("shp", [1, k, 1], 3)
            .InitI64("zero", [0], 1).InitI64("tile", [1, k, 1], 3).InitI64("two", [2], 1)
            .Node("MatMul", ["x", "ones"], ["mx3"])
            .Node("Squeeze", ["mx3", "two"], ["mx"])
            .Node("TopK", ["mx", "k"], ["tv", "ti"], ("axis", 1))
            .Node("Reshape", ["ti", "shp"], ["ti3"])
            .Node("Expand", ["zero", "shp"], ["b0"])
            .Node("Concat", ["b0", "ti3"], ["tup"], ("axis", 2))
            .Node("GatherND", ["x", "tup"], ["rows"])
            .Node("Squeeze", ["ti", "zero"], ["ti1"])
            .Node("Gather", ["x", "ti1"], ["rows2"], ("axis", 1))
            .Node("Tile", ["ti3", "tile"], ["ti3t"])
            .Node("GatherElements", ["mx", "ti"], ["vals"], ("axis", 1))
            .Output("rows").Output("rows2").Output("vals").Build();
        return OnnxModel.Load(m);
    }

    /// <summary>
    /// SLANet's decoder step: ArgMax over the class logits → OneHot → a ScatterElements write of the step's row into a
    /// [1, steps, c] buffer and a ScatterND of the token id into a [1, steps] buffer.
    /// </summary>
    private static OnnxModel DecoderStepModel(int c, int steps, int step)
    {
        byte[] m = new OnnxBuilder().Opset(17).Input("x", 1, c)
            .InitI64("depth", [c], 1).Init("vals", [0f, 1f], 2)
            .Init("buf", Enumerable.Range(0, steps * c).Select(i => (i % 7) * 0.1f).ToArray(), 1, steps, c)
            .Init("ids", new float[steps], 1, steps)
            .InitI64("rowIdx", Enumerable.Repeat((long)step, c).ToArray(), 1, 1, c)
            .InitI64("shp", [1, 1, c], 3).InitI64("shp2", [1, 1], 2).InitI64("pos", [0, step], 1, 1, 2)
            .Node("ArgMax", ["x"], ["am"], ("axis", 1), ("keepdims", 0))
            .Node("OneHot", ["am", "depth", "vals"], ["oh"], ("axis", -1))
            .Node("Reshape", ["x", "shp"], ["x3"])
            .Node("ScatterElements", ["buf", "rowIdx", "x3"], ["buf2"], ("axis", 1))
            .Node("Cast", ["am"], ["amf"], ("to", 1))
            .Node("Reshape", ["amf", "shp2"], ["amfu"])
            .Node("ScatterND", ["ids", "pos", "amfu"], ["ids2"])
            .Output("oh").Output("buf2").Output("ids2").Build();
        return OnnxModel.Load(m);
    }

    // ---------------- CPU vs references ----------------

    [Theory]
    [InlineData(13125, 300, true, false)]
    [InlineData(13125, 300, true, true)]
    [InlineData(300, 300, false, false)]   // DocLayoutV3's argsort of the 300 query scores
    [InlineData(7500, 300, true, true)]
    [InlineData(5, 3, false, true)]
    public void TopK_Cpu_MatchesReference(int n, int k, bool largest, bool ties)
    {
        OnnxModel m = TopKModel(n, k, largest, ties);
        float[] x = Data(n, 17 + n);
        using var s = new InferenceSession(GraphCompiler.Compile(m, [1, n]));
        x.CopyTo(s.GetInput(0));
        s.Run();
        float[] xr = ties ? x.Select(v => MathF.Round(v * 4f, MidpointRounding.ToEven)).ToArray() : x;
        int[] want = Enumerable.Range(0, n)
            .OrderBy(i => largest ? -xr[i] : xr[i]).ThenBy(i => i).Take(k).ToArray();
        float[] gi = s.GetOutput(1).ToArray(), gv = s.GetOutput(0).ToArray();
        Assert.Equal(want.Select(i => (float)i).ToArray(), gi);
        Assert.Equal(want.Select(i => xr[i]).ToArray(), gv);
    }

    [Fact]
    public void QuerySelect_Cpu_MatchesReference()
    {
        int n = 3000, c = 8, k = 300;
        OnnxModel m = QuerySelectModel(n, c, k);
        float[] x = Data(n * c, 5);
        using var s = new InferenceSession(GraphCompiler.Compile(m, [1, n, c]));
        x.CopyTo(s.GetInput(0));
        s.Run();
        float[] mx = Enumerable.Range(0, n).Select(r => Enumerable.Range(0, c).Sum(j => x[r * c + j])).ToArray();
        int[] top = Enumerable.Range(0, n).OrderBy(i => -mx[i]).ThenBy(i => i).Take(k).ToArray();
        float[] rows = top.SelectMany(r => x.Skip(r * c).Take(c)).ToArray();
        Assert.Equal(rows, s.GetOutput(0).ToArray());
        Assert.Equal(rows, s.GetOutput(1).ToArray());
        Assert.Equal(top.Select(r => mx[r]).ToArray(), s.GetOutput(2).ToArray());
        Assert.Equal([1, k, c], s.GetOutputShape(0));
    }

    [Fact]
    public void DecoderStep_Cpu_MatchesReference()
    {
        int c = 50, steps = 12, step = 7;
        OnnxModel m = DecoderStepModel(c, steps, step);
        float[] x = Data(c, 9);
        using var s = new InferenceSession(GraphCompiler.Compile(m, [1, c]));
        x.CopyTo(s.GetInput(0));
        s.Run();
        int am = Array.IndexOf(x, x.Max());
        float[] oh = Enumerable.Range(0, c).Select(i => i == am ? 1f : 0f).ToArray();
        Assert.Equal(oh, s.GetOutput(0).ToArray());
        float[] buf = Enumerable.Range(0, steps * c).Select(i => (i % 7) * 0.1f).ToArray();
        x.CopyTo(buf, step * c);
        Assert.Equal(buf, s.GetOutput(1).ToArray());
        float[] ids = new float[steps];
        ids[step] = am;
        Assert.Equal(ids, s.GetOutput(2).ToArray());
    }

    [Fact]
    public void GatherND_BatchDims_Cpu_MatchesReference()
    {
        // data [2, 5, 3], indices [2, 4, 1] with batch_dims 1: out[b, t, :] = data[b, idx[b, t], :]
        long[] idx = [4, 0, -1, 2, 1, 1, 3, -5];
        byte[] mb = new OnnxBuilder().Opset(17).Input("x", 2, 5, 3).InitI64("i", idx, 2, 4, 1)
            .Node("GatherND", ["x", "i"], ["y"], ("batch_dims", 1)).Output("y").Build();
        float[] x = Data(30, 3);
        using var s = new InferenceSession(GraphCompiler.Compile(OnnxModel.Load(mb), [2, 5, 3]));
        x.CopyTo(s.GetInput(0));
        s.Run();
        var want = new List<float>();
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 4; t++)
            {
                long r = idx[b * 4 + t];
                if (r < 0) r += 5;
                want.AddRange(x.Skip((int)(b * 15 + r * 3)).Take(3));
            }
        Assert.Equal(want.ToArray(), s.Output.ToArray());
        Assert.Equal([2, 4, 3], s.OutputShape);
    }

#if !NETFRAMEWORK
    // ---------------- GPU vs CPU (the GPU backends are net10.0 only) ----------------

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void TopK_MatchesCpu(string backend)
    {
        foreach ((int n, int k, bool largest, bool ties) in new[] { (13125, 300, true, false), (13125, 300, true, true), (300, 300, false, false), (7500, 300, true, true), (2100, 1000, true, false), (5, 3, false, true) })
            Compare(backend, TopKModel(n, k, largest, ties), [1, n], $"topk n{n} k{k} {(largest ? "max" : "min")}{(ties ? " ties" : "")}", exact: true);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void QuerySelect_MatchesCpu(string backend) =>
        Compare(backend, QuerySelectModel(13125, 16, 300), [1, 13125, 16], "query select", exact: true);

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void DecoderStep_MatchesCpu(string backend) =>
        Compare(backend, DecoderStepModel(50, 501, 333), [1, 50], "decoder step", exact: true);

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void GatherND_BatchDims_MatchesCpu(string backend)
    {
        long[] idx = [4, 0, -1, 2, 1, 1, 3, -5];
        byte[] mb = new OnnxBuilder().Opset(17).Input("x", 2, 5, 3).InitI64("i", idx, 2, 4, 1)
            .Node("GatherND", ["x", "i"], ["y"], ("batch_dims", 1)).Output("y").Build();
        Compare(backend, OnnxModel.Load(mb), [2, 5, 3], "gathernd batch_dims", exact: true);
    }

    /// <summary>Every output of the GPU session against the CPU plan; <paramref name="exact"/>: the inputs are
    /// multiples of 1/64 in [-2, 2], exact in fp16, and index ops only move values.</summary>
    private static void Compare(string backend, OnnxModel m, int[] shape, string what, bool exact)
    {
        float[] x = Data(shape.Aggregate(1, (a, b) => a * b), shape.Sum());
        using var cpu = new InferenceSession(GraphCompiler.Compile(m, shape));
        x.CopyTo(cpu.GetInput(0));
        cpu.Run();
        int outs = cpu.OutputCount;
        float[][] want = Enumerable.Range(0, outs).Select(k => cpu.GetOutput(k).ToArray()).ToArray();
        float[][] got;
        if (backend == "vulkan")
        {
            VkBackend be;
            try { be = VkBackend.Default; _ = be.DeviceName; }
            catch { Skip.If(true, "no vulkan device"); return; }
            using VkInferenceSession s = be.NewSession(m, shape);
            x.CopyTo(s.Input);
            s.Run();
            got = Enumerable.Range(0, s.OutputCount).Select(k => s.GetOutput(k).ToArray()).ToArray();
        }
        else
        {
            Skip.IfNot(OperatingSystem.IsMacOS(), "no metal device");
            MetalBackend mb;
            try { mb = MetalBackend.Default; _ = mb.DeviceName; }
            catch { Skip.If(true, "no metal device"); return; }
            using MtlInferenceSession s = mb.NewSession(m, shape);
            x.CopyTo(s.Input);
            s.Run();
            got = Enumerable.Range(0, s.OutputCount).Select(k => s.GetOutput(k).ToArray()).ToArray();
        }
        Assert.Equal(outs, got.Length);
        for (int k = 0; k < outs; k++)
        {
            Assert.Equal(want[k].Length, got[k].Length);
            float tol = exact ? 0f : 0.01f * want[k].Max(Math.Abs) + 0.02f;
            for (int i = 0; i < want[k].Length; i++)
                Assert.True(Math.Abs(got[k][i] - want[k][i]) <= tol, $"{backend} {what} out{k}[{i}]: gpu {got[k][i]} vs cpu {want[k][i]}");
        }
    }

#endif

    /// <summary>Multiples of 1/64 in [-2, 2] (exact in fp16).</summary>
    internal static float[] Data(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => rng.Next(-128, 129) / 64f).ToArray();
    }
}
