using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// ONNX Loop / If (paddle2onnx while loops, SLANet's decoder): counted loops with scan outputs, while loops that a
/// device condition ends early, host-side counters that write positions and bound the trip count, a slice after
/// the loop whose extent the loop decides, loop-invariant code motion, and If inlining. Checked against hand
/// computed results on the CPU and every GPU backend present.
/// </summary>
public class LoopTests
{
    public static TheoryData<string> Backends() => new() { "cpu", "vulkan", "metal" };

    private const int Int64 = 7, Bool = 9;

    // acc' = 0.5 acc + x·W + i (i: the iteration number, a host value fed as data); scan = 2 acc'; M = 4
    private static OnnxModel CountedModel()
    {
        var body = new OnnxBuilder()
            .InputT("i", Int64).InputT("c", Bool).Input("acc", 2, 3)
            .Init("half", [0.5f]).Init("two", [2f])
            .Node("MatMul", ["x", "W"], ["xw"])            // loop invariant: moved out
            .Node("Cast", ["i"], ["fi"], ("to", 1))
            .Node("Mul", ["acc", "half"], ["t"])
            .Node("Add", ["t", "xw"], ["t2"])
            .Node("Add", ["t2", "fi"], ["acc2"])
            .Node("Identity", ["c"], ["c2"])
            .Node("Mul", ["acc2", "two"], ["scan"])
            .Output("c2").Output("acc2").Output("scan");
        byte[] m = new OnnxBuilder().Opset(13).Input("x", 2, 3)
            .Init("W", Enumerable.Range(0, 9).Select(v => (v - 4) * 0.25f).ToArray(), 3, 3)
            .InitI64("M", [4]).InitBool("cond", [true])
            .Node("Loop", ["M", "cond", "x"], ["accF", "scans"], ("body", body))
            .Output("accF").Output("scans").Build();
        return OnnxModel.Load(m);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void CountedLoop_ScanAndInvariant(string backend)
    {
        float[] x = [0.5f, -1f, 2f, 1.5f, 0f, -0.25f];
        float[] w = Enumerable.Range(0, 9).Select(v => (v - 4) * 0.25f).ToArray();
        float[] xw = new float[6];
        for (int r = 0; r < 2; r++) for (int c = 0; c < 3; c++) for (int k = 0; k < 3; k++) xw[r * 3 + c] += x[r * 3 + k] * w[k * 3 + c];
        float[] acc = (float[])x.Clone();
        var scans = new List<float>();
        for (int i = 0; i < 4; i++)
        {
            for (int e = 0; e < 6; e++) acc[e] = 0.5f * acc[e] + xw[e] + i;
            scans.AddRange(acc.Select(v => 2 * v));
        }
        var outs = Run(backend, CountedModel(), [2, 3], [x]);
        Near(backend, "accF", acc, outs[0].Data, [2, 3], outs[0].Shape);
        Near(backend, "scans", scans.ToArray(), outs[1].Data, [4, 2, 3], outs[1].Shape);
    }

    // paddle2onnx's while loop in small: a host counter s writes row s of a buffer (mask = Range == s, a host value
    // fed as data), a dead Slice of the buffer at [s, s+1) only gives a Shape, the condition is
    // And(s + 1 < 6 (host bound), acc' < th (device)); after the loop out = buf[:, :s] and its softmax.
    private static OnnxModel WhileModel()
    {
        var body = new OnnxBuilder()
            .InputT("i", Int64).InputT("c", Bool).InputT("s", Int64).Input("buf", 1, 6, 4).Input("acc", 1, 1)
            .InitI64("one", [1]).InitI64("six", [6]).InitI64("zero", [0]).InitI64("ax1", [1]).InitI64("r161", [1, 6, 1])
            .Init("onef", [1f])
            .Node("Add", ["s", "one"], ["s1"])
            .Node("Less", ["s1", "six"], ["lim"])
            .Node("Range", ["zero", "six", "one"], ["r"])
            .Node("Reshape", ["r", "r161"], ["rr"])
            .Node("Equal", ["rr", "s"], ["mask"])
            .Node("Cast", ["s"], ["sf"], ("to", 1))
            .Node("Mul", ["x", "sf"], ["xs"])
            .Node("Add", ["xs", "acc"], ["row"])
            .Node("Unsqueeze", ["row", "ax1"], ["rowu"])
            .Node("Slice", ["buf", "s", "s1", "ax1"], ["dead"])
            .Node("Shape", ["dead"], ["dshape"])
            .Node("Expand", ["rowu", "dshape"], ["rowe"])
            .Node("Where", ["mask", "rowe", "buf"], ["buf2"])
            .Node("Add", ["acc", "onef"], ["acc2"])
            .Node("Less", ["acc2", "th"], ["dc"])
            .Node("Squeeze", ["dc"], ["dcs"])
            .Node("And", ["lim", "dcs"], ["c2"])
            .Output("c2").Output("s1").Output("buf2").Output("acc2");
        byte[] m = new OnnxBuilder().Opset(13).Input("x", 1, 4).Input("th", 1, 1)
            .InitI64("s0", [0], []).Init("buf0", new float[24], 1, 6, 4).Init("acc0", [0f], 1, 1)
            .InitI64("ax1", [1]).InitI64("zero", [0]).InitI64("shape1", [1])
            .Node("Loop", ["", "", "s0", "buf0", "acc0"], ["sF", "bufF", "accF"], ("body", body))
            .Node("Reshape", ["sF", "shape1"], ["end"])
            .Node("Slice", ["bufF", "zero", "end", "ax1"], ["rows"])
            .Node("Softmax", ["rows"], ["probs"], ("axis", -1))
            .Output("rows").Output("probs").Output("accF").Build();
        return OnnxModel.Load(m);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void WhileLoop_DeviceConditionAndHostBound(string backend)
    {
        float[] x = [0.25f, -0.5f, 1f, 2f];
        // th 3.5: the device condition ends it after 4 trips; th 100: the host bound (s + 1 < 6) after 6
        foreach ((float th, int trips) in new[] { (3.5f, 4), (100f, 6) })
        {
            var rows = new List<float>();
            for (int k = 0; k < trips; k++) rows.AddRange(x.Select(v => v * k + k));
            float[] probs = new float[rows.Count];
            for (int r = 0; r < trips; r++)
            {
                double mx = Enumerable.Range(0, 4).Max(j => rows[r * 4 + j]);
                double sum = Enumerable.Range(0, 4).Sum(j => Math.Exp(rows[r * 4 + j] - mx));
                for (int j = 0; j < 4; j++) probs[r * 4 + j] = (float)(Math.Exp(rows[r * 4 + j] - mx) / sum);
            }
            var outs = Run(backend, WhileModel(), [1, 4], [x, [th]]);
            Near(backend, $"rows th={th}", rows.ToArray(), outs[0].Data, [1, trips, 4], outs[0].Shape);
            Near(backend, $"probs th={th}", probs, outs[1].Data, [1, trips, 4], outs[1].Shape);
            Near(backend, $"accF th={th}", [trips], outs[2].Data, [1, 1], outs[2].Shape);
        }
    }

    /// <summary>The CPU executor evaluates each trip's host side once per plan (LoopP.Trip): runs of one plan with
    /// different trip counts (the device condition ends them at 4, then the host bound at 6, then 4 again), on one
    /// session and on a second one, must match a fresh evaluation every time.</summary>
    [Fact]
    public void WhileLoop_HostTripsCachedAcrossRuns()
    {
        float[] x = [0.25f, -0.5f, 1f, 2f];
        ExecPlan plan = GraphCompiler.Compile(WhileModel(), [1, 4]);
        using var s1 = new InferenceSession(plan);
        using var s2 = new InferenceSession(plan);
        foreach ((InferenceSession s, float th, int trips) in new[] { (s1, 3.5f, 4), (s1, 100f, 6), (s1, 3.5f, 4), (s2, 100f, 6), (s2, 3.5f, 4) })
        {
            var rows = new List<float>();
            for (int k = 0; k < trips; k++) rows.AddRange(x.Select(v => v * k + k));
            x.CopyTo(s.GetInput(0));
            s.GetInput(1)[0] = th;
            s.Run();
            Near("cpu", $"rows th={th}", rows.ToArray(), s.GetOutput(0).ToArray(), [1, trips, 4], s.GetOutputShape(0));
            Near("cpu", $"accF th={th}", [trips], s.GetOutput(2).ToArray(), [1, 1], s.GetOutputShape(2));
        }
    }

    [Fact]
    public void WhileLoop_PlanShape()
    {
        ExecPlan plan = GraphCompiler.Compile(WhileModel(), [1, 4]);
        ExecNode loop = plan.Nodes.Single(n => n.Op == ExecOp.Loop);
        var p = (LoopP)loop.P!;
        Assert.Equal(6, p.MaxTrips);
        Assert.Equal(2, p.HostCarried.Length);              // s and acc (+1 per trip) live on the host
        Assert.Equal(1, p.DeviceCarried);                   // buf
        Assert.Contains("mask", p.HostInputs);               // the write mask is fed per iteration
        Assert.Equal("lim", p.HostBound);
        Assert.NotNull(plan.OutputDyn);
        Assert.Equal(1, plan.OutputDyn![0]!.Axis);
        Assert.Equal(6, plan.OutputDyn[0]!.Bound);
        // the invariant MatMul of the counted model runs once, before the loop
        ExecPlan counted = GraphCompiler.Compile(CountedModel(), [2, 3]);
        var cp = (LoopP)counted.Nodes.Single(n => n.Op == ExecOp.Loop).P!;
        Assert.DoesNotContain(cp.Body!.Nodes, n => n.Op is ExecOp.MatMul or ExecOp.Gemm);
        Assert.Contains(counted.Nodes, n => n.Op is ExecOp.MatMul or ExecOp.Gemm);
    }

    // If with a runtime condition: inlined as Where(c, then, else)
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void If_IsInlined(string backend)
    {
        var then = new OnnxBuilder().Node("Neg", ["x"], ["t"]).Output("t");
        var els = new OnnxBuilder().Init("k", [2f]).Node("Mul", ["x", "k"], ["e"]).Output("e");
        byte[] m = new OnnxBuilder().Opset(13).Input("x", 3)
            .InitI64("st", [0]).InitI64("en", [1]).Init("zero", [0f]).InitI64("sc", [], 0)
            .Node("Slice", ["x", "st", "en"], ["x0"])
            .Node("Reshape", ["x0", "sc"], ["x0s"])
            .Node("Less", ["x0s", "zero"], ["c"])
            .Node("If", ["c"], ["y"], ("then_branch", then), ("else_branch", els))
            .Output("y").Build();
        OnnxModel model = OnnxModel.Load(m);
        foreach (float[] x in new[] { new[] { -1f, 2f, 3f }, new[] { 1f, 2f, -3f } })
        {
            float[] want = x[0] < 0 ? x.Select(v => -v).ToArray() : x.Select(v => 2 * v).ToArray();
            var outs = Run(backend, model, [3], [x]);
            Near(backend, "if", want, outs[0].Data, [3], outs[0].Shape);
        }
    }

    // acc' = acc + x, a device value the device condition (acc' < th) reads; M bounds the trips. Iterations of the
    // GPU batch past the stop still run the body, so its outputs move on: the final must be the committed acc.
    private static OnnxModel DeviceCarriedModel(long m, bool cond0)
    {
        var body = new OnnxBuilder()
            .InputT("i", Int64).InputT("c", Bool).Input("acc", 1, 1)
            .Node("Add", ["acc", "x"], ["acc2"])
            .Node("Less", ["acc2", "th"], ["dc"])
            .Node("Squeeze", ["dc"], ["c2"])
            .Output("c2").Output("acc2");
        byte[] b = new OnnxBuilder().Opset(13).Input("x", 1, 1).Input("th", 1, 1)
            .InitI64("M", [m]).InitBool("cond", [cond0]).Init("acc0", [0.5f], 1, 1)
            .Node("Loop", ["M", "cond", "acc0"], ["accF"], ("body", body))
            .Output("accF").Build();
        return OnnxModel.Load(b);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void DeviceCarried_FinalIsCommittedState(string backend)
    {
        // x 1, th 3.7: acc' 1.5, 2.5, 3.5, 4.5 (stop) -> 4.5 after 4 of the 16 batched trips
        var outs = Run(backend, DeviceCarriedModel(10, true), [1, 1], [[1f], [3.7f]]);
        Near(backend, "accF stop", [4.5f], outs[0].Data, [1, 1], outs[0].Shape);
        // th 100: M = 10 ends it
        outs = Run(backend, DeviceCarriedModel(10, true), [1, 1], [[1f], [100f]]);
        Near(backend, "accF M", [10.5f], outs[0].Data, [1, 1], outs[0].Shape);
    }

    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void ZeroTripLoop_ReturnsInitialState(string backend)
    {
        var outs = Run(backend, DeviceCarriedModel(10, false), [1, 1], [[1f], [100f]]);
        Near(backend, "cond false", [0.5f], outs[0].Data, [1, 1], outs[0].Shape);
        outs = Run(backend, DeviceCarriedModel(0, true), [1, 1], [[1f], [100f]]);
        Near(backend, "M 0", [0.5f], outs[0].Data, [1, 1], outs[0].Shape);
    }

    // torch exports while loops with M = INT64_MAX: compiling must not simulate that many trips
    [Fact]
    public void HugeTripCount_DeviceConditionOnly()
    {
        OnnxModel m = DeviceCarriedModel(long.MaxValue, true);
        ExecPlan plan = GraphCompiler.Compile(m, [1, 1]);
        Assert.Equal(long.MaxValue, ((LoopP)plan.Nodes.Single(n => n.Op == ExecOp.Loop).P!).MaxTrips);
        var outs = Run("cpu", m, [1, 1], [[1f], [3.7f]]);
        Near("cpu", "accF", [4.5f], outs[0].Data, [1, 1], outs[0].Shape);
        // a GPU schedules every trip up front: refused with a clear message
        var p = (LoopP)plan.Nodes.Single(n => n.Op == ExecOp.Loop).P!;
        var ex = Assert.Throws<NotSupportedException>(() => p.Schedule("Vulkan", "loop"));
        Assert.Contains("bound", ex.Message);
    }

    // If under a constant condition: the chosen branch as it is, whatever the other branch's shape
    [SkippableTheory]
    [MemberData(nameof(Backends))]
    public void If_ConstantCondition_TakesTheBranchShape(string backend)
    {
        var then = new OnnxBuilder().Node("Neg", ["x"], ["t"]).Output("t");
        var els = new OnnxBuilder().InitI64("s13", [1, 3]).Node("Reshape", ["x", "s13"], ["e"]).Output("e");
        foreach (bool c in new[] { true, false })
        {
            byte[] b = new OnnxBuilder().Opset(13).Input("x", 3).InitBool("c", [c])
                .Node("If", ["c"], ["y"], ("then_branch", then), ("else_branch", els))
                .Output("y").Build();
            float[] x = [1f, -2f, 3f];
            var outs = Run(backend, OnnxModel.Load(b), [3], [x]);
            if (c) Near(backend, "then", [-1f, 2f, -3f], outs[0].Data, [3], outs[0].Shape);
            else Near(backend, "else", x, outs[0].Data, [1, 3], outs[0].Shape);
        }
    }

    [Fact]
    public void If_RuntimeCondition_DifferentBranchShapes_IsRefused()
    {
        var then = new OnnxBuilder().Node("Neg", ["x"], ["t"]).Output("t");
        var els = new OnnxBuilder().InitI64("s13", [1, 3]).Node("Reshape", ["x", "s13"], ["e"]).Output("e");
        byte[] b = new OnnxBuilder().Opset(13).Input("x", 3)
            .InitI64("st", [0]).InitI64("en", [1]).Init("zero", [0f]).InitI64("sc", [], 0)
            .Node("Slice", ["x", "st", "en"], ["x0"])
            .Node("Reshape", ["x0", "sc"], ["x0s"])
            .Node("Less", ["x0s", "zero"], ["c"])
            .Node("If", ["c"], ["y"], ("then_branch", then), ("else_branch", els))
            .Output("y").Build();
        var ex = Assert.Throws<NotSupportedException>(() => GraphCompiler.Compile(OnnxModel.Load(b), [3]));
        Assert.Contains("one shape", ex.Message);
    }

    private static void Near(string backend, string what, float[] want, float[] got, int[] wantShape, int[] gotShape)
    {
        Assert.Equal(wantShape, gotShape);
        Assert.Equal(want.Length, got.Length);
        float tol = backend == "cpu" ? 1e-4f : 0.01f * Math.Max(1f, want.Max(Math.Abs));
        for (int i = 0; i < want.Length; i++)
            Assert.True(Math.Abs(want[i] - got[i]) <= tol, $"{backend} {what}[{i}]: got {got[i]}, want {want[i]} | got=[{string.Join(",", got)}] want=[{string.Join(",", want)}]");
    }

    private static List<(float[] Data, int[] Shape)> Run(string backend, OnnxModel m, int[] shape, float[][] inputs)
    {
        var r = new List<(float[], int[])>();
        switch (backend)
        {
            case "cpu":
            {
                using var s = new InferenceSession(GraphCompiler.Compile(m, shape));
                for (int k = 0; k < inputs.Length; k++) inputs[k].CopyTo(s.GetInput(k));
                s.Run();
                for (int k = 0; k < s.OutputCount; k++) r.Add((s.GetOutput(k).ToArray(), s.GetOutputShape(k)));
                break;
            }
            case "vulkan":
            {
                VkBackend be;
                try { be = VkBackend.Default; _ = be.DeviceName; }
                catch { Skip.If(true, "no vulkan device"); return r; }
                using VkInferenceSession s = be.NewSession(m, shape);
                for (int k = 0; k < inputs.Length; k++) inputs[k].CopyTo(s.GetInput(k));
                s.Run();
                for (int k = 0; k < s.OutputCount; k++) r.Add((s.GetOutput(k).ToArray(), s.GetOutputShape(k)));
                break;
            }
            default:
            {
                Skip.IfNot(OperatingSystem.IsMacOS(), "no metal device");
                MetalBackend mb;
                try { mb = MetalBackend.Default; _ = mb.DeviceName; }
                catch { Skip.If(true, "no metal device"); return r; }
                using MtlInferenceSession s = mb.NewSession(m, shape);
                for (int k = 0; k < inputs.Length; k++) inputs[k].CopyTo(s.GetInput(k));
                s.Run();
                for (int k = 0; k < s.OutputCount; k++) r.Add((s.GetOutput(k).ToArray(), s.GetOutputShape(k)));
                break;
            }
        }
        return r;
    }
}
