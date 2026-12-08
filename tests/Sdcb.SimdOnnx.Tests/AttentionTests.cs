using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Kernels;
using Sdcb.SimdOnnx.Onnx;
using Xunit;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// CPU attention (<see cref="ExecOp.Attention"/>, <see cref="Attn"/>) and activation × activation MatMul
/// (<see cref="Ops.MatMul"/> through the GEMM scheduler): fused plan vs unfused plan vs a double-precision
/// scalar reference, over head sizes, sequence tails, scale placements and operand layouts.
/// </summary>
public class AttentionTests
{
    private static float[] Rand(Random rng, int n, float scale) =>
        Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();

    /// <summary>softmax(scale · q kᵀ [+ mask]) v in double; q [B,T,D], k [B,S,D], v [B,S,DV] per (n,h) batch.</summary>
    private static float[] Reference(float[] q, float[] k, float[] v, int b, int t, int s, int d, int dv, double scale, float[]? mask = null)
    {
        float[] o = new float[b * t * dv];
        double[] p = new double[s];
        for (int bi = 0; bi < b; bi++)
            for (int ti = 0; ti < t; ti++)
            {
                double max = double.NegativeInfinity;
                for (int si = 0; si < s; si++)
                {
                    double acc = 0;
                    for (int di = 0; di < d; di++) acc += (double)q[(bi * t + ti) * d + di] * k[(bi * s + si) * d + di];
                    p[si] = acc * scale + (mask is null ? 0 : mask[ti * s + si]);
                    max = Math.Max(max, p[si]);
                }
                double sum = 0;
                for (int si = 0; si < s; si++) sum += p[si] = Math.Exp(p[si] - max);
                for (int j = 0; j < dv; j++)
                {
                    double acc = 0;
                    for (int si = 0; si < s; si++) acc += p[si] * v[(bi * s + si) * dv + j];
                    o[(bi * t + ti) * dv + j] = (float)(acc / sum);
                }
            }
        return o;
    }

    private static float[] RunPlan(ExecPlan plan, float[][] inputs)
    {
        using var s = new InferenceSession(plan);
        for (int i = 0; i < inputs.Length; i++) inputs[i].CopyTo(s.GetInput(i));
        s.Run();
        return s.Output.ToArray();
    }

    private static void Close(float[] want, float[] got, string what, float rel = 2e-5f)
    {
        Assert.Equal(want.Length, got.Length);
        float tol = rel * Math.Max(1f, want.Max(Math.Abs));
        for (int i = 0; i < want.Length; i++)
            Assert.True(Math.Abs(want[i] - got[i]) <= tol, $"{what}: [{i}] {got[i]} vs {want[i]} (tol {tol})");
    }

    public enum ScaleAt { None, MulScores, DivScores, MulQ, MulK }

    public static TheoryData<int, int, int, int, int, int, bool, ScaleAt> Shapes() => new()
    {
        // n, h, t, s, d, dv, kPreTransposed, scale placement
        { 1, 8, 132, 132, 15, 15, false, ScaleAt.MulQ },     // SVTR rec (PP-OCRv6)
        { 1, 8, 300, 300, 32, 32, false, ScaleAt.MulScores }, // RT-DETR decoder self-attention
        { 1, 2, 625, 625, 32, 32, true, ScaleAt.MulScores },  // AIFI encoder (fewer heads)
        { 2, 3, 37, 41, 16, 16, false, ScaleAt.DivScores },
        { 1, 4, 70, 70, 64, 64, false, ScaleAt.MulK },
        { 1, 2, 33, 17, 16, 24, true, ScaleAt.None },
        { 1, 1, 5, 3, 64, 64, false, ScaleAt.MulQ },
        { 1, 3, 1, 9, 8, 5, false, ScaleAt.MulScores },
        { 2, 1, 6, 1, 7, 3, true, ScaleAt.None },
        { 1, 5, 19, 200, 12, 40, false, ScaleAt.DivScores },
    };

    /// <summary>q [n,h,t,d], k [n,h,s,d] (or kᵀ [n,h,d,s]), v [n,h,s,dv] graph inputs.</summary>
    [Theory]
    [MemberData(nameof(Shapes))]
    public void Attention_Fused_MatchesUnfusedAndReference(int n, int h, int t, int s, int d, int dv, bool kT, ScaleAt at)
    {
        float scale = 1f / MathF.Sqrt(d);
        var b = new OnnxBuilder().Input("q", n, h, t, d)
            .Input("k", kT ? new[] { n, h, d, s } : new[] { n, h, s, d }).Input("v", n, h, s, dv)
            .Init("c", [at == ScaleAt.DivScores ? MathF.Sqrt(d) : scale]);
        string q = "q", k = "k";
        if (at == ScaleAt.MulQ) { b.Node("Mul", ["q", "c"], ["qs"]); q = "qs"; }
        if (at == ScaleAt.MulK) { b.Node("Mul", ["c", "k"], ["ks"]); k = "ks"; }
        if (!kT) { b.Node("Transpose", [k], ["kt"], ("perm", new[] { 0, 1, 3, 2 })); k = "kt"; }
        b.Node("MatMul", [q, k], ["sc"]);
        string sc = "sc";
        if (at == ScaleAt.MulScores) { b.Node("Mul", ["sc", "c"], ["scs"]); sc = "scs"; }
        if (at == ScaleAt.DivScores) { b.Node("Div", ["sc", "c"], ["scs"]); sc = "scs"; }
        b.Node("Softmax", [sc], ["p"], ("axis", -1)).Node("MatMul", ["p", "v"], ["y"]);
        OnnxModel m = OnnxModel.Load(b.Output("y").Build());
        var rng = new Random(n * 1000 + h * 100 + t + s + d);
        float[] qv = Rand(rng, n * h * t * d, 2f), kv = Rand(rng, n * h * s * d, 2f), vv = Rand(rng, n * h * s * dv, 1f);
        // the reference takes k as [.., s, d]
        float[] kRef = kv;
        if (kT)
        {
            kRef = new float[kv.Length];
            for (int bi = 0; bi < n * h; bi++)
                for (int di = 0; di < d; di++)
                    for (int si = 0; si < s; si++) kRef[(bi * s + si) * d + di] = kv[(bi * d + di) * s + si];
        }
        float[] want = Reference(qv, kRef, vv, n * h, t, s, d, dv, at == ScaleAt.None ? 1.0 : 1.0 / Math.Sqrt(d));
        float[][] ins = [qv, kv, vv];
        ExecPlan fused = GraphCompiler.Compile(m, [n, h, t, d]);
        if (Env.Flag("NOFUSE_ATTN") != "1")
        {
            Assert.Single(fused.Nodes, x => x.Op == ExecOp.Attention);
            Assert.DoesNotContain(fused.Nodes, x => x.Op is ExecOp.Softmax or ExecOp.MatMul or ExecOp.Transpose);
        }
        Close(want, RunPlan(fused, ins), "fused");
        Close(want, RunPlan(GraphCompiler.Compile(m, [n, h, t, d], new CompileOptions(Nhwc: true, Fuse: false)), ins), "unfused");
        // single-threaded (the serial task path and other block sizes)
        using (Par.Use(1)) Close(want, RunPlan(fused, ins), "fused, 1 thread");
    }

    /// <summary>An additive mask before the softmax is not an attention the kernel runs: the plan stays unfused and right.</summary>
    [Fact]
    public void Attention_WithMask_StaysUnfused()
    {
        int h = 2, t = 23, d = 16;
        var rng = new Random(5);
        float[] mask = Enumerable.Range(0, t * t).Select(i => i % t > i / t ? -1e4f : 0f).ToArray();   // causal
        var b = new OnnxBuilder().Input("q", 1, h, t, d).Input("k", 1, h, t, d).Input("v", 1, h, t, d)
            .Init("c", [1f / MathF.Sqrt(d)]).Init("mask", mask, 1, 1, t, t)
            .Node("Transpose", ["k"], ["kt"], ("perm", new[] { 0, 1, 3, 2 }))
            .Node("MatMul", ["q", "kt"], ["sc"]).Node("Mul", ["sc", "c"], ["scs"]).Node("Add", ["scs", "mask"], ["scm"])
            .Node("Softmax", ["scm"], ["p"], ("axis", -1)).Node("MatMul", ["p", "v"], ["y"]);
        OnnxModel m = OnnxModel.Load(b.Output("y").Build());
        float[] qv = Rand(rng, h * t * d, 2f), kv = Rand(rng, h * t * d, 2f), vv = Rand(rng, h * t * d, 1f);
        ExecPlan plan = GraphCompiler.Compile(m, [1, h, t, d]);
        Assert.DoesNotContain(plan.Nodes, x => x.Op == ExecOp.Attention);
        Close(Reference(qv, kv, vv, h, t, t, d, d, 1.0 / Math.Sqrt(d), mask), RunPlan(plan, [qv, kv, vv]), "masked");
    }

    /// <summary>SVTR / ViT block (packed qkv through reshape, transpose and slices, q · scale): the CPU plan fuses
    /// and agrees with the unfused plan.</summary>
    [Theory]
    [InlineData(132, 8, 15)]
    [InlineData(37, 4, 12)]
    [InlineData(70, 2, 40)]
    public void Attention_PackedQkv_FusesOnCpu(int t, int h, int d)
    {
        var rng = new Random(t);
        int c = h * d;
        var b = new OnnxBuilder().Input("x", 1, t, c)
            .Init("Wqkv", Rand(rng, c * 3 * c, 0.4f), c, 3 * c).Init("Bqkv", Rand(rng, 3 * c, 0.2f), 3 * c)
            .Init("Wo", Rand(rng, c * c, 0.3f), c, c)
            .Init("scale", [1f / MathF.Sqrt(d)])
            .InitI64("s5", [1, t, 3, h, d], 5).InitI64("s4", [1, h, t, d], 4).InitI64("s3", [1, t, c], 3)
            .Node("MatMul", ["x", "Wqkv"], ["qkv0"]).Node("Add", ["qkv0", "Bqkv"], ["qkv1"])
            .Node("Reshape", ["qkv1", "s5"], ["qkv5"])
            .Node("Transpose", ["qkv5"], ["qkvt"], ("perm", new[] { 2, 0, 3, 1, 4 }));
        foreach ((string name, int i) in new[] { ("q", 0), ("k", 1), ("v", 2) })
            b.Node("Slice", ["qkvt"], [name + "5"], ("starts", new[] { i }), ("ends", new[] { i + 1 }), ("axes", new[] { 0 }))
                .Node("Reshape", [name + "5", "s4"], [name]);
        b.Node("Mul", ["q", "scale"], ["qs"])
            .Node("Transpose", ["k"], ["kt"], ("perm", new[] { 0, 1, 3, 2 }))
            .Node("MatMul", ["qs", "kt"], ["sc"])
            .Node("Softmax", ["sc"], ["pr"], ("axis", -1))
            .Node("MatMul", ["pr", "v"], ["ctx"])
            .Node("Transpose", ["ctx"], ["ctxt"], ("perm", new[] { 0, 2, 1, 3 }))
            .Node("Reshape", ["ctxt", "s3"], ["ctx3"])
            .Node("MatMul", ["ctx3", "Wo"], ["y"]);
        OnnxModel m = OnnxModel.Load(b.Output("y").Build());
        int[] shape = [1, t, c];
        ExecPlan fused = GraphCompiler.Compile(m, shape);
        if (Env.Flag("NOFUSE_ATTN") != "1")
        {
            Assert.Single(fused.Nodes, x => x.Op == ExecOp.Attention);
            Assert.DoesNotContain(fused.Nodes, x => x.Op is ExecOp.Slice or ExecOp.Softmax or ExecOp.Transpose or ExecOp.MatMul);
        }
        float[] x = Rand(new Random(t + 1), t * c, 2f);
        float[] want = RunPlan(GraphCompiler.Compile(m, shape, new CompileOptions(Nhwc: true, Fuse: false)), [x]);
        Close(want, RunPlan(fused, [x]), $"packed qkv t{t} h{h} d{d}", 1e-4f);
        Close(want, RunPlan(GraphCompiler.Compile(m, shape, new CompileOptions(Nhwc: false)), [x]), $"packed qkv nchw t{t}", 1e-4f);
    }

    public static TheoryData<int[], int[]> MatMulShapes() => new()
    {
        { [1, 300, 300], [1, 300, 300] },
        { [2, 1, 37, 19], [1, 3, 19, 45] },     // broadcast batch both ways
        { [3, 130, 15], [15, 132] },            // rank-2 activation B broadcast over A's batch
        { [8, 6, 64], [8, 64, 16] },
        { [1, 5, 1], [1, 1, 7] },
        { [4, 65, 33], [4, 33, 17] },
        { [100, 100], [100, 100] },
    };

    [Theory]
    [MemberData(nameof(MatMulShapes))]
    public void MatMul_Batched_MatchesReference(int[] aShape, int[] bShape)
    {
        int rank = Math.Max(aShape.Length, bShape.Length);
        int m = aShape[^2], k = aShape[^1], n = bShape[^1];
        int[] outShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
        {
            int ai = i - (rank - aShape.Length), bi = i - (rank - bShape.Length);
            outShape[i] = Math.Max(ai >= 0 ? aShape[ai] : 1, bi >= 0 ? bShape[bi] : 1);
        }
        outShape[^2] = m;
        outShape[^1] = n;
        var rng = new Random(m + n + k);
        float[] a = Rand(rng, aShape.Aggregate(1, (x, y) => x * y), 1f), b = Rand(rng, bShape.Aggregate(1, (x, y) => x * y), 1f);
        int batch = outShape.Take(rank - 2).Aggregate(1, (x, y) => x * y);
        float[] want = new float[batch * m * n];
        for (int bi = 0; bi < batch; bi++)
        {
            // batch offsets with broadcasting
            int rem = bi, ao = 0, bo = 0, aMul = m * k, bMul = k * n;
            for (int dI = rank - 3; dI >= 0; dI--)
            {
                int idx = rem % outShape[dI];
                rem /= outShape[dI];
                int ad = dI - (rank - aShape.Length), bd = dI - (rank - bShape.Length);
                int aDim = ad >= 0 ? aShape[ad] : 1, bDim = bd >= 0 ? bShape[bd] : 1;
                if (aDim != 1) ao += idx * aMul;
                if (bDim != 1) bo += idx * bMul;
                aMul *= aDim;
                bMul *= bDim;
            }
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double acc = 0;
                    for (int kk = 0; kk < k; kk++) acc += (double)a[ao + i * k + kk] * b[bo + kk * n + j];
                    want[(bi * m + i) * n + j] = (float)acc;
                }
        }
        byte[] model = new OnnxBuilder().Input("a", aShape).Input("b", bShape).Node("MatMul", ["a", "b"], ["y"]).Output("y").Build();
        OnnxModel om = OnnxModel.Load(model);
        ExecPlan plan = GraphCompiler.Compile(om, aShape);
        Assert.Contains(plan.Nodes, x => x.Op == ExecOp.MatMul);
        bool prev = Ops.MatMulSched;
        try
        {
            foreach (bool sched in new[] { true, false })
            {
                Ops.MatMulSched = sched;
                Close(want, RunPlan(plan, [a, b]), $"matmul sched={sched}", 1e-5f * MathF.Sqrt(k));
                using (Par.Use(1)) Close(want, RunPlan(plan, [a, b]), $"matmul sched={sched}, 1 thread", 1e-5f * MathF.Sqrt(k));
            }
        }
        finally { Ops.MatMulSched = prev; }
    }
}
