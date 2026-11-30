using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;
using Xunit.Abstractions;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Local whole-model check of a model with an ONNX Loop (SLANet_plus: an autoregressive table-structure decoder in a
/// paddle2onnx while loop) against ONNX Runtime. SIMDONNX_LOOP_REF points at a folder with model.onnx, meta.json
/// ([{tag, out0, out1}]) and in_TAG.f32 / out0_TAG.f32 / out1_TAG.f32 (raw float32); skipped when unset.
/// </summary>
public class LoopModelTests(ITestOutputHelper log)
{
    [SkippableTheory]
    [InlineData("cpu")]
    [InlineData("vulkan")]
    [InlineData("metal")]
    public void LoopModel_MatchesOrt(string backend)
    {
        string? dir = Environment.GetEnvironmentVariable("SIMDONNX_LOOP_REF");
        Skip.If(string.IsNullOrEmpty(dir) || !Directory.Exists(dir), "SIMDONNX_LOOP_REF not set");
        OnnxModel m = OnnxModel.Load(Path.Combine(dir!, "model.onnx"));
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir!, "meta.json")));
        foreach (JsonElement e in meta.RootElement.EnumerateArray())
        {
            string tag = e.GetProperty("tag").GetString()!;
            int[] hw = tag.Split('x').Select(int.Parse).ToArray();
            float[] x = Read(Path.Combine(dir!, $"in_{tag}.f32"));
            int[] shape = [1, x.Length / (hw[0] * hw[1]), hw[0], hw[1]];
            var outs = new List<(float[] Want, int[] Shape)>();
            for (int k = 0; ; k++)
            {
                string f = Path.Combine(dir!, $"out{k}_{tag}.f32");
                if (!File.Exists(f)) break;
                outs.Add((Read(f), e.GetProperty($"out{k}").EnumerateArray().Select(v => v.GetInt32()).ToArray()));
            }
            Func<(float[] Data, int[] Shape)[]>? run = Runner(backend, m, shape, x);
            Skip.If(run is null, $"no {backend} device");
            var sw = Stopwatch.StartNew();
            var got = run!();
            double first = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            for (int i = 0; i < 5; i++) got = run();
            double ms = sw.Elapsed.TotalMilliseconds / 5;
            for (int k = 0; k < outs.Count; k++)
            {
                Assert.Equal(outs[k].Shape, got[k].Shape);
                double maxd = 0;
                for (int i = 0; i < outs[k].Want.Length; i++) maxd = Math.Max(maxd, Math.Abs(outs[k].Want[i] - got[k].Data[i]));
                log.WriteLine($"{backend} {tag} out{k} [{string.Join(',', got[k].Shape)}]: max|d| {maxd:g4}");
                Assert.True(maxd < (backend == "cpu" ? 2e-3 : 0.05), $"{backend} {tag} out{k}: max|d| {maxd}");
            }
            log.WriteLine($"{backend} {tag}: {ms:F1} ms (first run {first:F0} ms)");
        }
    }

    [SkippableFact]
    public void Dump()
    {
        string? dir = Environment.GetEnvironmentVariable("SIMDONNX_LOOP_REF");
        Skip.If(string.IsNullOrEmpty(dir) || !Directory.Exists(dir), "SIMDONNX_LOOP_REF not set");
        OnnxModel m = OnnxModel.Load(Path.Combine(dir!, "model.onnx"));
        ExecPlan plan = GraphCompiler.Compile(m, [1, 3, 488, 488]);
        foreach (ExecNode n in plan.Nodes)
        {
            if (n.Op != ExecOp.Loop) { if (n.Op == ExecOp.Softmax) log.WriteLine($"outer softmax {n.Name} in={string.Join('x', plan.Values[n.In[0]].Shape)}"); continue; }
            ExecPlan b = ((LoopP)n.P!).Body!;
            foreach (ExecNode bd in b.Nodes)
                if (bd.Op == ExecOp.Softmax)
                {
                    int v = bd.In[0];
                    for (int depth = 0; depth < 8 && v >= 0; depth++)
                    {
                        CValue cv = b.Values[v];
                        log.WriteLine($"   v{v} '{cv.Name}' shape={string.Join('x', cv.Shape)} layout={Engine.Layout.Str(cv.Layout ?? [])} alias={cv.AliasOf} buf={cv.Buf}");
                        ExecNode? prod = b.Nodes.FirstOrDefault(x => x.Out.Contains(v));
                        if (prod is null) { v = cv.AliasOf; continue; }
                        log.WriteLine($"      <- {prod.Op} '{prod.Name}' in=[{string.Join(",", prod.In)}]");
                        v = cv.AliasOf >= 0 ? cv.AliasOf : prod.In[0];
                    }
                }
        }
    }

    private static float[] Read(string f) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(f)).ToArray();

    private static Func<(float[] Data, int[] Shape)[]>? Runner(string backend, OnnxModel m, int[] shape, float[] x)
    {
        switch (backend)
        {
            case "cpu":
            {
                var s = new InferenceSession(GraphCompiler.Compile(m, shape));
                return () =>
                {
                    x.CopyTo(s.Input);
                    s.Run();
                    return Enumerable.Range(0, s.OutputCount).Select(k => (s.GetOutput(k).ToArray(), s.GetOutputShape(k))).ToArray();
                };
            }
            case "vulkan":
            {
                VkBackend be;
                try { be = VkBackend.Default; _ = be.DeviceName; }
                catch { return null; }
                VkInferenceSession s = be.NewSession(m, shape);
                return () =>
                {
                    x.CopyTo(s.Input);
                    s.Run();
                    return Enumerable.Range(0, s.OutputCount).Select(k => (s.GetOutput(k).ToArray(), s.GetOutputShape(k))).ToArray();
                };
            }
            default:
            {
                if (!OperatingSystem.IsMacOS()) return null;
                MetalBackend mb;
                try { mb = MetalBackend.Default; _ = mb.DeviceName; }
                catch { return null; }
                MtlInferenceSession s = mb.NewSession(m, shape);
                return () =>
                {
                    x.CopyTo(s.Input);
                    s.Run();
                    return Enumerable.Range(0, s.OutputCount).Select(k => (s.GetOutput(k).ToArray(), s.GetOutputShape(k))).ToArray();
                };
            }
        }
    }
}
