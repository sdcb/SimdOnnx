using System.Diagnostics;
using System.Runtime.Intrinsics;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Bench;

/// <summary>Kernel micro-benchmarks: <c>--micro ew|dw|conv1x1|gemm ...</c> (single thread unless the case takes a thread list).</summary>
internal static class Micro
{
    public static void Run(string[] args)
    {
        switch (args[0])
        {
            case "ew":
            {
                int[] s = [1, 6, 80, 96];
                int n = s.Aggregate(1, (a, b) => a * b);
                float[] a = Rand(n, 1), b = Rand(n, 2), d = new float[n];
                Time("ew same-shape add 46080", () => Ops.Elementwise(a, s, b, s, d, s, EwOp.Add));
                int[] cs = [1, 1, 1, 96];
                float[] c = Rand(96, 3);
                Time("ew channel mul 46080", () => Ops.Elementwise(a, s, c, cs, d, s, EwOp.Mul));
                foreach (ActivationKind k in Enum.GetValues<ActivationKind>())
                    if (k != ActivationKind.None)
                        Time($"act {k} 46080", () => Ops.Activation(a, d, k));
                Time("relu 46080", () => Ops.Relu(a, d));
                                float[] big = Rand(40 * 6906, 5), outb = new float[big.Length];
                Time("exp128 276k", () => Exp128(big, outb), 200);
                Time("exp256 276k", () => Exp256(big, outb), 200);
                Time("softmax(noalloc) 40x6906", () => Ops.Softmax(big, outb, 6906), 200);
                break;
            }
            case "wino":
            {
                // Winograd 3x3 s1 pad 1 GF/s (direct-conv FLOPs): micro wino [threads=16] [HxWxICxOC,...|layout]
                // old = fused per-block WinoTiles, new = batched three-phase schedule where it applies (bit-identity checked)
                int[] threads = (args.Length > 1 ? args[1] : "16").Split(',').Select(int.Parse).ToArray();
                string set = args.Length > 2 ? args[2] : "layout";
                string[] shapes = set == "layout"
                    ? ["100x100x256x256", "50x50x256x256", "50x50x258x128", "25x25x256x256", "200x200x64x64", "100x100x128x128", "50x50x512x512"]
                    : set.Split(',');
                Console.WriteLine($"{"wino (old / new)",-22}" + string.Concat(threads.Select(t => $"{"t" + t + " old",9}{"new",8}")));
                foreach (string sh in shapes)
                {
                    int[] d = sh.Split('x').Select(int.Parse).ToArray();
                    int h = d[0], w = d[1], ic = d[2], oc = d[3];
                    float[] src = Rand(h * w * ic, 1), wt = Rand(oc * ic * 9, 2), bias = Rand(oc, 3), dst = new float[h * w * oc];
                    var p = new ConvP { Pads = [1, 1, 1, 1], Strides = [1, 1], Dilations = [1, 1], Kernel = [3, 3], Act = ActivationKind.Relu };
                    NhwcConvPlan kp = Nhwc.Pack(wt, [oc, ic, 3, 3], bias, 1, ic, denseW: false);
                    kp.WinoU = Nhwc.PackWinograd(wt, oc, ic);
                    Action run = () => Nhwc.Conv(src, h, w, ic, dst, h, w, oc, p, kp, default);
                    double flop = 2.0 * h * w * oc * ic * 9;
                    bool keepU = Nhwc.WinoBatch;
                    Nhwc.WinoBatch = false; run(); float[] want = (float[])dst.Clone();
                    Nhwc.WinoBatch = true; Array.Clear(dst); run();
                    string same = want.AsSpan().SequenceEqual(dst) ? "  bit-identical" : "  MISMATCH";
                    Console.Write($"{sh,-22}");
                    foreach (int t in threads)
                        using (Par.Use(t))
                        {
                            double o = 0, nw = 0;
                            foreach (bool mode in new[] { false, true, true, false })
                            {
                                Nhwc.WinoBatch = mode;
                                double s = Secs(run);
                                if (mode) nw += s; else o += s;
                            }
                            Console.Write($"{2 * flop / o / 1e9,9:F0}{2 * flop / nw / 1e9,8:F0}");
                        }
                    Nhwc.WinoBatch = keepU;
                    Console.WriteLine(same);
                }
                break;
            }
            case "kconv":
            {
                // dense KxK conv GF/s, direct row kernels (old) vs implicit GEMM (new): micro kconv [threads] [HxWxICxOCxKxSxD,...]
                int[] threads = (args.Length > 1 ? args[1] : "16").Split(',').Select(int.Parse).ToArray();
                string[] shapes = args.Length > 2 ? args[2].Split(',')
                    : ["100x100x256x256x3x2x1", "400x400x64x32x3x2x1", "50x50x256x256x3x2x1", "800x800x3x32x3x2x1", "400x400x16x32x2x1x1",
                       "400x400x32x16x2x1x1", "50x50x258x128x3x1x1", "50x50x128x128x3x1x2", "50x50x128x128x3x1x4"];
                Console.WriteLine($"{"kconv (old / new)",-26}" + string.Concat(threads.Select(t => $"{"t" + t + " old",9}{"new",8}")));
                foreach (string sh in shapes)
                {
                    int[] d = sh.Split('x').Select(int.Parse).ToArray();
                    int h = d[0], w = d[1], ic = d[2], oc = d[3], k = d[4], st = d[5], dl = d[6];
                    int pad = k == 2 ? 0 : dl * (k / 2), ohh = (h + 2 * pad - dl * (k - 1) - 1) / st + 1, oww = (w + 2 * pad - dl * (k - 1) - 1) / st + 1;
                    float[] src = Rand(h * w * ic, 1), wt = Rand(oc * ic * k * k, 2), bias = Rand(oc, 3), dst = new float[ohh * oww * oc];
                    var p = new ConvP { Pads = [pad, pad, pad, pad], Strides = [st, st], Dilations = [dl, dl], Kernel = [k, k],
                        Act = Enum.Parse<ActivationKind>(Environment.GetEnvironmentVariable("MICRO_ACT") ?? "Relu") };
                    NhwcConvPlan kp = Nhwc.Pack(wt, [oc, ic, k, k], bias, 1, ic);
                    Action run = () => Nhwc.Conv(src, h, w, ic, dst, ohh, oww, oc, p, kp, default);
                    double flop = 2.0 * ohh * oww * oc * ic * k * k;
                    bool keep = GemmSchedule.ConvGemm;
                    GemmSchedule.ConvGemm = false; run(); float[] want = (float[])dst.Clone();
                    GemmSchedule.ConvGemm = true; Array.Clear(dst); run();
                    string same = want.AsSpan().SequenceEqual(dst) ? "  bit-identical" : "  MISMATCH";
                    Console.Write($"{sh,-26}");
                    foreach (int t in threads)
                        using (Par.Use(t))
                        {
                            double o = 0, nw = 0;
                            foreach (bool mode in new[] { false, true, true, false })
                            {
                                GemmSchedule.ConvGemm = mode;
                                double s = Secs(run);
                                if (mode) nw += s; else o += s;
                            }
                            Console.Write($"{2 * flop / o / 1e9,9:F0}{2 * flop / nw / 1e9,8:F0}");
                        }
                    GemmSchedule.ConvGemm = keep;
                    Console.WriteLine(same);
                }
                break;
            }
            case "calib":
            {
                // dependent multiply chain: 1e9 × imul (3-cycle latency) → GHz estimate
                long x = 1;
                long t0 = Stopwatch.GetTimestamp();
                for (int i = 0; i < 1_000_000_000; i++) x = x * 3;
                double s = Stopwatch.GetElapsedTime(t0).TotalSeconds;
                Console.WriteLine($"calib: {s:F3}s → ~{3.0 / s:F2} GHz effective ({x & 1})");
                break;
            }
            case "dwk":
                unsafe
                {
                    int c = 64, taps = 25;
                    float* src = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(64 * 1024 * 4, 64);
                    float* w = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(taps * c * 4), 64);
                    float* b = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(c * 4), 64);
                    float* o = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(4 * c * 4), 64);
                    for (int i = 0; i < 64 * 1024; i++) src[i] = (i % 7) * 0.1f;
                    for (int i = 0; i < taps * c; i++) w[i] = (i % 5) * 0.1f;
                    for (int i = 0; i < c; i++) b[i] = 0.5f;
                    float** ptrs = stackalloc float*[taps * 4];
                    for (int p = 0; p < 4; p++)
                        for (int t = 0; t < taps; t++) ptrs[p * taps + t] = src + ((t / 5) * 80 + p + t % 5) * c;
                    const int N = 200000;
                    for (int i = 0; i < 1000; i++) Nhwc.DwBlockAvx(ptrs, taps, c, w, b, o, null, 4, ActivationKind.None);
                    long t0 = Stopwatch.GetTimestamp();
                    for (int i = 0; i < N; i++) Nhwc.DwBlockAvx(ptrs, taps, c, w, b, o, null, 4, ActivationKind.None);
                    double ns = Stopwatch.GetElapsedTime(t0).TotalMilliseconds * 1e6 / N;
                    Console.WriteLine($"DwBlockAvx 4px x 64ch x 25 taps: {ns:F1} ns/call  ({ns * 4.4 / (taps * 4 * 64 / 8.0):F2} cycles per vector FMA @4.4GHz)");
                }
                break;
            case "compile":
            {
                // per-shape plan compile cost after the first (packs cached): micro compile <model.onnx> CxHxW
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] chw = args[2].Split('x').Select(int.Parse).ToArray();
                var cm = new CpuModel(model, new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true));
                foreach (int n in new[] { 8, 16, 24, 32, 40, 1, 2, 3 })
                {
                    long al = GC.GetAllocatedBytesForCurrentThread();
                    long t0 = Stopwatch.GetTimestamp();
                    ExecPlan plan = cm.Plan(args.Length > 3 ? [1, chw[0], chw[1] + 32 * n, chw[2]] : [n, .. chw]);
                    Console.Write($"alloc {(GC.GetAllocatedBytesForCurrentThread() - al) / 1024.0,8:F0}KB  ");
                    double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                    t0 = Stopwatch.GetTimestamp();
                    using (var s = new InferenceSession(plan)) { }
                    Console.WriteLine($"N={n,-3} plan {ms,7:F2} ms   session {Stopwatch.GetElapsedTime(t0).TotalMilliseconds,6:F2} ms  nodes={plan.Nodes.Length}");
                }
                break;
            }
            case "vkcompile":
            {
                // Vulkan-target plan compile cost per new shape: micro vkcompile <model.onnx> NxCxHxW [count]
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] s0 = args[2].Split('x').Select(int.Parse).ToArray();
                int count = args.Length > 3 ? int.Parse(args[3]) : 200;
                var opt = new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true, Target: PlanTarget.Vulkan,
                    OutputName: args.Length > 4 ? args[4] : null);
                GraphCompiler.Compile(model, s0, opt);
                long t0 = Stopwatch.GetTimestamp();
                for (int i = 0; i < count; i++) GraphCompiler.Compile(model, [s0[0], s0[1], s0[2], s0[3] + 32 * (i % 40)], opt);
                Console.WriteLine($"compile avg {Stopwatch.GetElapsedTime(t0).TotalMilliseconds / count:F3} ms");
                long al = GC.GetTotalAllocatedBytes(true);
                for (int i = 0; i < 20; i++) GraphCompiler.Compile(model, [s0[0], s0[1], s0[2], s0[3] + 32 * (i % 40)], opt);
                Console.WriteLine($"alloc/compile {(GC.GetTotalAllocatedBytes(true) - al) / 20 / 1024.0:F0} KB");
                if (Sdcb.SimdOnnx.Backends.Vulkan.VkBackend.Default is var vb && vb.GraphFor(model, s0, opt with { PhysicalIo = false, LogicalOutput = false }) is not null)
                {
                    al = GC.GetTotalAllocatedBytes(true);
                    t0 = Stopwatch.GetTimestamp();
                    for (int i = 0; i < 20; i++) vb.GraphFor(model, [s0[0], s0[1], s0[2] + 32, s0[3] + 32 * (i % 40)], opt with { PhysicalIo = false, LogicalOutput = false });
                    Console.WriteLine($"vkgraph (compile+emit) avg {Stopwatch.GetElapsedTime(t0).TotalMilliseconds / 20:F3} ms, alloc {(GC.GetTotalAllocatedBytes(true) - al) / 20 / 1024.0:F0} KB");
                }
                break;
            }
            case "planhash":
            {
                // fingerprint of compiled plans (nodes, params, layouts, arena), to prove compiler
                // refactors plan-neutral: micro planhash <model.onnx> NxCxHxW[,NxCxHxW...]
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                foreach (string sh in args[2].Split(','))
                {
                    int[] s0 = sh.Split('x').Select(int.Parse).ToArray();
                    foreach (PlanTarget target in new[] { PlanTarget.Cpu, PlanTarget.Vulkan, PlanTarget.Metal })
                        foreach (bool phys in new[] { false, true })
                        {
                            var opt = new CompileOptions(Nhwc: true, PhysicalIo: phys, LogicalOutput: phys, Target: target);
                            ExecPlan p = GraphCompiler.Compile(model, s0, opt);
                            var sb = new System.Text.StringBuilder();
                            string A(int[]? a) => a is null ? "-" : string.Join(",", a);
                            foreach (ExecNode n in p.Nodes)
                            {
                                sb.Append(n.Op).Append('|').Append(A(n.In)).Append('|').Append(A(n.Out)).Append('|');
                                if (n.P is not null)
                                    foreach (var f in n.P.GetType().GetFields())
                                    {
                                        object? v = f.GetValue(n.P);
                                        sb.Append(f.Name).Append('=').Append(v switch
                                        {
                                            int[] ia => A(ia), float[] fa => string.Join(",", fa), long[] la => string.Join(",", la),
                                            PoolP pp => $"pool({A(pp.Kernel)};{A(pp.Strides)};{A(pp.Pads)};{pp.FuseRelu})",
                                            _ => v?.ToString(),
                                        }).Append(';');
                                    }
                                sb.Append(';');
                            }
                            foreach (CValue v in p.Values)
                                sb.Append(A(v.Shape)).Append('|').Append(v.Buf).Append('|').Append(A(v.Layout)).Append('|').Append(v.AliasOf)
                                    .Append('|').Append(v.Floats?.Length ?? -1).Append('|').Append(v.Floats is { Length: > 0 } fl ? fl.Sum() : 0).Append(';');
                            sb.Append(A(p.BufSize)).Append('|').Append(A(p.BufOffset)).Append('|').Append(p.ArenaFloats)
                                .Append('|').Append(p.InputValue).Append('|').Append(p.OutputValue);
                            byte[] h = System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(sb.ToString()));
                            Console.WriteLine($"{sh} {target} phys={phys} nodes={p.Nodes.Length} {Convert.ToHexString(h)[..16]}");
                        }
                }
                break;
            }
            case "multi":
            {
                // multi-input model against a reference output (tools/ort_ref_multi.py):
                // micro multi <model.onnx> <shape0;shape1;..> <in0.f32,in1.f32,..> <ref.f32> <cpu,vulkan,metal> [iters] [threads]
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[][] shapes = args[2].Split(';').Select(s => s.Split('x').Select(int.Parse).ToArray()).ToArray();
                float[][] ins = args[3].Split(',').Select(f => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(f)).ToArray()).ToArray();
                float[] want = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[4])).ToArray();
                int iters = args.Length > 6 ? int.Parse(args[6]) : 10;
                int threads = args.Length > 7 ? int.Parse(args[7]) : Environment.ProcessorCount;
                var opt = new CompileOptions(Nhwc: true, InputShapes: shapes.Skip(1).ToArray());
                foreach (string engine in args[5].Split(','))
                {
                    var sw = Stopwatch.StartNew();
                    (Func<int, Span<float>> input, Action run, Func<float[]> output, IDisposable s) = engine switch
                    {
                        "cpu" => Cpu(),
                        "vulkan" => Vk(),
                        "metal" => Mtl(),
                        _ => throw new ArgumentException(engine),
                    };
                    double setup = sw.Elapsed.TotalMilliseconds;
                    for (int k = 0; k < ins.Length; k++) ins[k].CopyTo(input(k));
                    run();
                    float[] got = output();
                    var times = new List<double>();
                    for (int i = 0; i < iters; i++)
                    {
                        for (int k = 0; k < ins.Length; k++) ins[k].CopyTo(input(k));
                        long t0 = Stopwatch.GetTimestamp();
                        run();
                        times.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                    }
                    double maxd = 0, sum = 0, se = 0;
                    for (int i = 0; i < want.Length; i++)
                    {
                        double d = Math.Abs(got[i] - want[i]);
                        maxd = Math.Max(maxd, d); sum += d; se += d * d;
                    }
                    double mse = se / want.Length, psnr = 10 * Math.Log10(1.0 / Math.Max(mse, 1e-20));
                    times.Sort();
                    Console.WriteLine($"{engine,-7} setup {setup,7:F1} ms  median {times[times.Count / 2],8:F2} ms  min {times[0],8:F2} ms  " +
                        $"max|d| {maxd:E2} mean|d| {sum / want.Length:E2} psnr-vs-ref {psnr:F1} dB  peakWS {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576} MB");
                    s.Dispose();
                    if (EngineProfile.Enabled && engine == "cpu")
                    {
                        // GCDRNET_PROF=1: per-op / per-conv-class ms per run over the timed runs (+ the first)
                        foreach (var (k, v) in EngineProfile.Operators().OrderByDescending(kv => kv.Value.Ms))
                            Console.WriteLine($"    {k,-22} {v.Ms / (iters + 1),8:F2} ms  x{v.Calls / (iters + 1)}");
                        foreach (var (k, v) in EngineProfile.ConvClasses().OrderByDescending(kv => kv.Value.Ms))
                            Console.WriteLine($"      {k,-20} {v.Ms / (iters + 1),8:F2} ms  x{v.Calls / (iters + 1)}");
                        EngineProfile.Reset();
                    }
                }
                break;

                (Func<int, Span<float>>, Action, Func<float[]>, IDisposable) Cpu()
                {
                    var s = new InferenceSession(GraphCompiler.Compile(model, shapes[0], opt)) { Threads = threads };
                    return (k => s.GetInput(k), s.Run, () => s.Output.ToArray(), s);
                }
                (Func<int, Span<float>>, Action, Func<float[]>, IDisposable) Vk()
                {
                    var s = Sdcb.SimdOnnx.Backends.Vulkan.VkBackend.Default.NewSession(model, shapes[0], opt);
                    if (Environment.GetEnvironmentVariable("GCDRNET_PROF") == "1")
                        return (k => s.GetInput(k), s.Run, () =>
                        {
                            float[] o = s.Output.ToArray();
                            var agg = s.DebugProfile();
                            Console.WriteLine($"    gpu sum {agg.Values.Sum():F3} ms over {s.PerDispatch!.Length} dispatches");
                            foreach (var (name, ms) in agg.OrderByDescending(kv => kv.Value))
                                Console.WriteLine($"    {name,-16} {ms,7:F3} ms  n={s.PerDispatch!.Count(d => d.Name.StartsWith(name + "("))}");
                            if (Environment.GetEnvironmentVariable("PROF_ALL") == "1")
                                foreach (var (name, ms) in s.PerDispatch!.OrderByDescending(d => d.Ms).Take(25))
                                    Console.WriteLine($"      {ms,7:F3} ms {name}");
                            return o;
                        }, s);
                    return (k => s.GetInput(k), s.Run, () => s.Output.ToArray(), s);
                }
                (Func<int, Span<float>>, Action, Func<float[]>, IDisposable) Mtl()
                {
                    var s = Sdcb.SimdOnnx.Backends.Metal.MetalBackend.Default.NewSession(model, shapes[0], opt);
                    return (k => s.GetInput(k), s.Run, () => s.Output.ToArray(), s);
                }
            }
            case "runalloc":
            {
                // managed bytes allocated per CPU run at a fixed shape: micro runalloc <model.onnx> NxCxHxW [threads]
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] s0 = args[2].Split('x').Select(int.Parse).ToArray();
                var cm = new CpuModel(model, new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true));
                using var s = new InferenceSession(cm.Plan(s0));
                s.Threads = args.Length > 3 ? int.Parse(args[3]) : 4;
                for (int i = 0; i < 3; i++) s.Run();
                long al = GC.GetTotalAllocatedBytes(true);
                long t0 = Stopwatch.GetTimestamp();
                for (int i = 0; i < 20; i++) s.Run();
                Console.WriteLine($"run {Stopwatch.GetElapsedTime(t0).TotalMilliseconds / 20:F2} ms, alloc {(GC.GetTotalAllocatedBytes(true) - al) / 20 / 1024.0:F0} KB per run, {s.Plan.Nodes.Length} nodes");
                break;
            }
            case "vkemit":
            {
                // Vulkan graph emission cost alone (plan compiled once): micro vkemit <model.onnx> NxCxHxW [count] [output]
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] s0 = args[2].Split('x').Select(int.Parse).ToArray();
                int count = args.Length > 3 ? int.Parse(args[3]) : 200;
                var be = Sdcb.SimdOnnx.Backends.Vulkan.VkBackend.Default;
                var opt = Sdcb.SimdOnnx.Backends.Vulkan.VkBackend.PlanOptions with { Target = PlanTarget.Vulkan, OutputName = args.Length > 4 ? args[4] : null };
                ExecPlan plan = GraphCompiler.Compile(model, s0, opt);
                // one live graph keeps the model's const pool (as the backend cache does)
                var keep = new Sdcb.SimdOnnx.Backends.Vulkan.VkGraphModel(be.Dev, plan, be.F16, constKey: model);
                long al = GC.GetTotalAllocatedBytes(true);
                long t0 = Stopwatch.GetTimestamp();
                for (int i = 0; i < count; i++)
                    new Sdcb.SimdOnnx.Backends.Vulkan.VkGraphModel(be.Dev, plan, be.F16, constKey: model).Release();
                Console.WriteLine($"emit avg {Stopwatch.GetElapsedTime(t0).TotalMilliseconds / count:F3} ms, alloc {(GC.GetTotalAllocatedBytes(true) - al) / count / 1024.0:F0} KB, {plan.Nodes.Length} nodes");
                keep.Release();
                break;
            }
            case "plansize":
            {
                // retained bytes per cached plan: micro plansize <model.onnx> NxCxHxW
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] s0 = args[2].Split('x').Select(int.Parse).ToArray();
                var popt = new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true, Target: Environment.GetEnvironmentVariable("PLAN_GPU") == "1" ? PlanTarget.Vulkan : PlanTarget.Cpu);
                var cm = new CpuModel(model, popt);
                cm.Plan(s0);
                long m0 = GC.GetTotalMemory(true);
                var keep = new List<ExecPlan>();
                int step = args.Length > 3 ? int.Parse(args[3]) : 8;
                for (int i = 1; i <= 16; i++) keep.Add(cm.Plan([s0[0], s0[1], s0[2], s0[3] + step * i]));
                long m1 = GC.GetTotalMemory(true);
                Console.WriteLine($"retained per plan: {(m1 - m0) / 16 / 1024.0:F1} KB");
                ExecPlan p = keep[^1];
                long floats = 0;
                var seen = new HashSet<float[]>(ReferenceEqualityComparer.Instance);
                foreach (CValue v in p.Values)
                    if (v.Floats is { } f && seen.Add(f)) floats += f.Length;
                Console.WriteLine($"values={p.Values.Length} nodes={p.Nodes.Length} distinct const floats={floats * 4 / 1024.0:F1} KB");
                foreach (CValue v in p.Values.Where(v => v.Floats is { Length: > 4096 }).OrderByDescending(v => v.Floats!.Length).Take(8))
                    Console.WriteLine($"  {v.Name,-40} [{string.Join('x', v.Shape)}] {v.Floats!.Length * 4 / 1024.0:F1} KB shared={keep[0].Values.Any(u => ReferenceEquals(u.Floats, v.Floats))}");
                break;
            }
            case "packsize":
            {
                // packed-weight bytes vs raw weights: micro packsize <model.onnx> NxCxHxW
                var model = Sdcb.SimdOnnx.Onnx.OnnxModel.Load(args[1]);
                int[] s0 = args[2].Split('x').Select(int.Parse).ToArray();
                long gc0 = GC.GetTotalMemory(true);
                var cm = new CpuModel(model, new CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true));
                ExecPlan p = cm.Plan(s0);
                long gc1 = GC.GetTotalMemory(true);
                long w = 0, u = 0, raw = 0;
                foreach (ExecNode n in p.Nodes)
                    if (n.P is ConvP { KernelPlan: NhwcConvPlan kp })
                    {
                        w += kp.W.Length; u += kp.WinoU?.Length ?? 0;
                        raw += p.Values[n.In[1]].Floats?.Length ?? 0;
                    }
                Console.WriteLine($"conv raw={raw * 4 / 1048576.0:F2}MB packedW={w * 4 / 1048576.0:F2}MB winoU={u * 4 / 1048576.0:F2}MB  model+plan managed={(gc1 - gc0) / 1048576.0:F2}MB");
                GC.KeepAlive(cm);
                break;
            }
            case "conv1x1":
            case "gemm":
            {
                // dense 1x1 conv / constant-B Gemm GF/s: micro conv1x1|gemm [threads=1,4,8,16] [shapes|layout|v6|all]
                // shapes: HxWxICxOC (conv1x1) or MxKxN (gemm), comma-separated. MICRO_ACT = epilogue act,
                // MICRO_ADD=1 = residual addend (conv1x1), MICRO_AB=1 = old vs new scheduling, ABBA in-process; MICRO_COLD=1 = L3 evicted before each call.
                bool gemm = args[0] == "gemm";
                int[] threads = (args.Length > 1 ? args[1] : "1,4,8,16").Split(',').Select(int.Parse).ToArray();
                string set = args.Length > 2 ? args[2] : "all";
                string[] layout = gemm
                    ? ["13125x256x256", "13125x256x1024", "13125x1024x256", "300x256x256", "300x256x1024", "300x1024x256"]
                    : ["25x25x3328x1024", "50x50x2176x512", "50x50x1664x512", "100x100x704x256", "25x25x1024x2048",
                       "50x50x512x1024", "100x100x512x256", "200x200x336x64"];
                string[] v6 = gemm
                    ? ["80x480x480", "40x120x480", "160x256x64", "40x64x6625"]
                    : ["12x40x512x512", "12x80x256x256", "24x80x128x128", "24x160x64x128", "48x320x32x64", "12x320x64x256",
                       "3x80x480x480", "6x40x256x512", "160x160x24x96", "80x80x96x48"];
                string[] shapes = set switch
                {
                    "layout" => layout,
                    "v6" => v6,
                    "all" => [.. layout, .. v6],
                    _ => set.Split(','),
                };
                var act = Enum.Parse<ActivationKind>(Environment.GetEnvironmentVariable("MICRO_ACT") ?? "None");
                bool ab = Environment.GetEnvironmentVariable("MICRO_AB") == "1";
                bool withAdd = Environment.GetEnvironmentVariable("MICRO_ADD") == "1";
                Console.WriteLine($"{(gemm ? "gemm" : "conv1x1"),-22} act={act} GF/s per thread count" + (ab ? " (old / new, ABBA)" : ""));
                Console.WriteLine($"{"shape",-22}" + string.Concat(threads.Select(t => ab ? $"{"t" + t + " old",9}{"new",8}" : $"{"t" + t,9}")));
                foreach (string sh in shapes)
                {
                    int[] d = sh.Split('x').Select(int.Parse).ToArray();
                    int m = gemm ? d[0] : d[0] * d[1], k = gemm ? d[1] : d[2], n = gemm ? d[2] : d[3];
                    float[] src = Rand(m * k, 1), wt = Rand(n * k, 2), bias = Rand(n, 3), dst = new float[m * n];
                    float[] add = withAdd && !gemm ? Rand(m * n, 4) : [];
                    var p = new ConvP { Pads = [0, 0, 0, 0], Strides = [1, 1], Dilations = [1, 1], Kernel = [1, 1], Act = act };
                    NhwcConvPlan kp = gemm ? Nhwc.PackGemm(wt, k, n, false, bias) : Nhwc.Pack(wt, [n, k, 1, 1], bias, 1, k);
                    Action run = gemm
                        ? () => Nhwc.Gemm(src, m, k, dst, n, kp, act)
                        : () => Nhwc.Conv(src, d[0], d[1], k, dst, d[0], d[1], n, p, kp, add);
                    double flop = 2.0 * m * n * k;
                    string same = "";
                    if (ab)
                    {
                        // old vs new scheduling must agree bit for bit (K blocking keeps the summation order)
                        bool keep = Nhwc.GemmSched;
                        Nhwc.GemmSched = false; run(); float[] want = (float[])dst.Clone();
                        Nhwc.GemmSched = true; Array.Clear(dst); run();
                        Nhwc.GemmSched = keep;
                        same = want.AsSpan().SequenceEqual(dst) ? "  bit-identical" : "  MISMATCH";
                    }
                    Console.Write($"{sh,-22}");
                    foreach (int t in threads)
                        using (Par.Use(t))
                        {
                            if (!ab) { Console.Write($"{flop / Secs(run) / 1e9,9:F0}"); continue; }
                            bool keep = Nhwc.GemmSched;
                            double o = 0, nw = 0;
                            foreach (bool mode in new[] { false, true, true, false, false, true })
                            {
                                Nhwc.GemmSched = mode;
                                double s = Secs(run);
                                if (mode) nw += s; else o += s;
                            }
                            Nhwc.GemmSched = keep;
                            Console.Write($"{3 * flop / o / 1e9,9:F0}{3 * flop / nw / 1e9,8:F0}");
                        }
                    Console.WriteLine(same);
                }
                break;
            }
            case "dw":
            {
                foreach ((int h, int w, int c, int k, int s) in new[] { (5, 80, 64, 5, 1), (40, 80, 8, 3, 1), (20, 80, 16, 3, 1), (6, 80, 48, 3, 1) })
                {
                    int pad = k / 2, oh = (h + 2 * pad - k) / s + 1, ow = (w + 2 * pad - k) / s + 1;
                    float[] src = Rand(h * w * c, 1), wt = Rand(c * k * k, 2), bias = Rand(c, 3), dst = new float[oh * ow * c];
                    var p = new ConvP { Pads = [pad, pad, pad, pad], Strides = [s, s], Dilations = [1, 1], Kernel = [k, k], Group = c, Act = Enum.Parse<ActivationKind>(Environment.GetEnvironmentVariable("MICRO_ACT") ?? "HardSwish") };
                    NhwcConvPlan kp = Nhwc.Pack(wt, [c, 1, k, k], bias, c, c);
                    double macs = (double)oh * ow * c * k * k;
                    Time($"dw{k}x{k}s{s} {h}x{w}x{c} ({macs / 1e6:F2}M MAC)", () => Nhwc.Conv(src, h, w, c, dst, oh, ow, c, p, kp, default));
                }
                break;
            }
        }
    }

    private static unsafe void Exp128(float[] s, float[] d)
    {
        fixed (float* ps = s, pd = d)
            for (int i = 0; i + 4 <= s.Length; i += 4)
                SimdMath.ExpCore(System.Runtime.Intrinsics.Vector128.Load(ps + i)).Store(pd + i);
    }

    private static unsafe void Exp256(float[] s, float[] d)
    {
        fixed (float* ps = s, pd = d)
            for (int i = 0; i + 8 <= s.Length; i += 8)
                SimdMath.ExpCore(System.Runtime.Intrinsics.Vector256.Load(ps + i)).Store(pd + i);
    }

    internal static float[] Rand(int n, int seed)
    {
        var r = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)r.NextDouble() * 2 - 1).ToArray();
    }

    /// <summary>Seconds per call: warm-up, then the median of 5 batches of about 60 ms each.</summary>
    internal static double Secs(Action a)
    {
        if (Environment.GetEnvironmentVariable("MICRO_COLD") == "1") return SecsCold(a);
        long t0 = Stopwatch.GetTimestamp();
        int warm = 0;
        do { a(); warm++; } while (warm < 3 || Stopwatch.GetElapsedTime(t0).TotalMilliseconds < 40);
        double per = Stopwatch.GetElapsedTime(t0).TotalSeconds / warm;
        int iters = Math.Max(1, (int)(0.06 / per));
        var b = new double[5];
        for (int r = 0; r < b.Length; r++)
        {
            t0 = Stopwatch.GetTimestamp();
            for (int i = 0; i < iters; i++) a();
            b[r] = Stopwatch.GetElapsedTime(t0).TotalSeconds / iters;
        }
        Array.Sort(b);
        return b[2];
    }

    private static byte[]? s_evict;

    /// <summary>MICRO_COLD=1: median of 15 single calls, each after streaming a 96 MB buffer (evicts L3),
    /// so weights and activations arrive from DRAM as they do inside a model run.</summary>
    internal static double SecsCold(Action a)
    {
        s_evict ??= new byte[96 << 20];
        var b = new double[15];
        a();
        for (int r = 0; r < b.Length; r++)
        {
            Parallel.For(0, 16, i => s_evict.AsSpan(i * (6 << 20), 6 << 20).Fill((byte)r));
            long t0 = Stopwatch.GetTimestamp();
            a();
            b[r] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }
        Array.Sort(b);
        return b[b.Length / 2];
    }

    internal static void Time(string name, Action a, int iters = 2000)
    {
        for (int i = 0; i < 50; i++) a();
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < iters; i++) a();
        Console.WriteLine($"{name,-40} {Stopwatch.GetElapsedTime(t0).TotalMilliseconds * 1000 / iters,8:F2} us");
    }
}
