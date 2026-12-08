using System.Diagnostics;
using G = Sdcb.SimdOnnx;

// Run an ONNX model through SimdOnnx on CPU, Vulkan or Metal; compare outputs (against the first
// engine listed), latency and memory.
// usage: <model.onnx> <input_HxW.f32> <engines: gcdr,gcdr-vk,gcdr-mtl,...> [threads] [iters]
if (args[0] == "--micro")
{
    // kernel micro-benchmarks run single-threaded (conv1x1 / gemm set their own budgets via Par.Use);
    // whole-model runs (multi) take a thread count instead
    if (args[1] != "multi") Environment.SetEnvironmentVariable("GCDRNET_THREADS", "1");
    Sdcb.SimdOnnx.Bench.Micro.Run(args[1..]);
    return;
}
string modelPath = args[0], inputPath = args[1];
string[] engines = args[2].Split(',');
int threads = args.Length > 3 ? int.Parse(args[3]) : Environment.ProcessorCount;
int iters = args.Length > 4 ? int.Parse(args[4]) : 20;
bool prof = Environment.GetEnvironmentVariable("GCDRNET_PROF") == "1";
// must be set before the GcdrNet kernels' static init
Environment.SetEnvironmentVariable("GCDRNET_THREADS", threads.ToString());

string[] hw = Path.GetFileNameWithoutExtension(inputPath).Split('_')[^1].Split(':')[^1].Split('x');
int[] shape = hw.Length == 4 ? hw.Select(int.Parse).ToArray() : [1, 3, int.Parse(hw[0]), int.Parse(hw[1])];
float[] input = new float[shape.Aggregate(1, (a, b) => a * b)];
if (inputPath.StartsWith("rand:"))
{
    // deterministic smooth pseudo-image in [-1, 1] (rec/cls inputs are normalized that way)
    var rng = new Random(42);
    for (int i = 0; i < input.Length; i++) input[i] = MathF.Sin(i * 0.013f) * 0.6f + (float)(rng.NextDouble() - 0.5) * 0.8f;
}
else
{
    using FileStream fs = File.OpenRead(inputPath);
    fs.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
}
byte[] modelBytes = File.ReadAllBytes(modelPath);
if (Environment.GetEnvironmentVariable("BENCH_SAVE_INPUT") is { Length: > 0 } saveIn)
    File.WriteAllBytes(saveIn, System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()).ToArray());

long ws0 = Process.GetCurrentProcess().WorkingSet64;
Console.WriteLine($"model={Path.GetFileName(modelPath)} input={string.Join('x', shape)} threads={threads} iters={iters}");

float[]? reference = null;
int[]? outShape = null;
foreach (string e in engines)
{
    float[] o = e switch
    {
        _ when e.StartsWith("file:") => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(e[5..])).ToArray(),
        "gcdr" => RunGcdr(),
        "gcdr-compile" => CompileSweep(),
        "gcdr-ref" => RunGcdr(new G.Engine.CompileOptions(false)),
        "gcdr-mem" => MemGcdr(),
        "gcdr-vk" => RunGcdrVk(),
        "gcdr-vkdiff" => VkDiff(),
        "gcdr-vkshapes" => VkShapes(),
        "gcdr-mtl" => RunGcdrMtl(),
        _ => throw new ArgumentException(e),
    };
    if (reference is null) { reference = o; continue; }
    if (o.Length != reference.Length) { Console.WriteLine($"  vs {engines[0]}: LENGTH {o.Length} != {reference.Length}"); continue; }
    double maxAbs = 0, sumAbs = 0; int flips = 0;
    for (int i = 0; i < o.Length; i++)
    {
        double d = Math.Abs(o[i] - reference[i]);
        maxAbs = Math.Max(maxAbs, d); sumAbs += d;
        if (o[i] > 0.3f != reference[i] > 0.3f) flips++;
    }
    string argmax = "";
    if (outShape is { Length: >= 2 } os && os[^1] > 1)
    {
        int c = os[^1], rows = o.Length / c, diff = 0;
        for (int r = 0; r < rows; r++)
        {
            int ia = 0, ib = 0;
            for (int k = 1; k < c; k++)
            {
                if (o[r * c + k] > o[r * c + ia]) ia = k;
                if (reference[r * c + k] > reference[r * c + ib]) ib = k;
            }
            if (ia != ib) diff++;
        }
        argmax = $" argmax-diff={diff}/{rows}";
    }
    Console.WriteLine($"  vs {engines[0]}: max|d|={maxAbs:E2} mean|d|={sumAbs / o.Length:E2} mask@0.3 flips={flips} / {o.Length}{argmax}");
}

float[] CompileSweep()
{
    // per-shape specialization cost once the model is loaded (REC widths vary per line)
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    G.Engine.CompiledModel.Compile(m, shape);
    var sw = Stopwatch.StartNew();
    int count = 0;
    for (int w = shape[3] + 8; w < shape[3] + 8 + 32 * 8; w += 32, count++)
        G.Engine.CompiledModel.Compile(m, [shape[0], shape[1], shape[2], w]);
    double compile = sw.Elapsed.TotalMilliseconds / count;
    sw.Restart();
    for (int w = shape[3] + 8; w < shape[3] + 8 + 32 * 8; w += 32)
        G.Engine.CompiledModel.Compile(m, [shape[0], shape[1], shape[2], w]).CreateSession().Dispose();
    Console.WriteLine($"compile: {compile:F2} ms, compile+pack+session: {sw.Elapsed.TotalMilliseconds / count:F2} ms per new shape");
    return RunGcdr();
}

// retained memory after compiling/running a sweep of widths (REC-like shape churn)
int[][] MemShapes() => Enumerable.Range(0, 24).Select(i => new[] { shape[0], shape[1], shape[2], shape[3] + 16 * i }).ToArray();

void MemReport(string name, long gc0, long priv0)
{
    var p = Process.GetCurrentProcess();
    p.Refresh();
    Console.WriteLine($"{name,-11} managed={(GC.GetTotalMemory(true) - gc0) / 1048576.0,7:F1}MB private={(p.PrivateMemorySize64 - priv0) / 1048576.0,7:F1}MB ws={p.WorkingSet64 / 1048576.0,7:F1}MB");
}

float[] MemGcdr()
{
    long gc0 = GC.GetTotalMemory(true), priv0 = Process.GetCurrentProcess().PrivateMemorySize64;
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    var cm = new G.Engine.CpuModel(m, new G.Engine.CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true));
    MemReport("gcdr-load", gc0, priv0);
    foreach (int[] sh in MemShapes())
    {
        using var s = new G.Engine.InferenceSession(cm.Plan(sh));
        s.Run();
    }
    MemReport("gcdr-sweep", gc0, priv0);
    GC.KeepAlive(cm);
    return [];
}

float[] RunGcdr(G.Engine.CompileOptions? opt = null)
{
    var sw = Stopwatch.StartNew();
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    G.Engine.CompiledModel cm = opt is null ? G.Engine.CompiledModel.Compile(m, shape) : G.Engine.CompiledModel.Compile(m, shape, opt);
    using var s = cm.CreateSession();
    double compileMs = sw.Elapsed.TotalMilliseconds;
    input.CopyTo(s.Input);
    double first = Time(() => s.Run());
    s.ResetProfile();
    var times = Enumerable.Range(0, iters).Select(_ => { input.CopyTo(s.Input); return Time(() => s.Run()); }).ToArray();
    Report("gcdr", compileMs, first, times, $"nodes={cm.NodeCount} arena={cm.ArenaFloats * 4.0 / 1048576:F1}MB");
    outShape = s.OutputShape;
    if (prof)
    {
        foreach (var (op, t) in s.Profile().OrderByDescending(kv => kv.Value))
            Console.WriteLine($"    {op,-14} {t.TotalMilliseconds / iters,7:F2}ms");
        string Cls(G.Engine.ExecNode n) => n.P is G.Engine.ConvP c
            ? $"{(c.Group > 1 ? "dw" : "dense")}{c.Kernel[0]}x{c.Kernel[1]}s{c.Strides[0]}"
            : n.Op.ToString();
        foreach (var g in s.NodeProfile().Where(x => x.n.Op == G.Engine.ExecOp.Conv).GroupBy(x => Cls(x.n)).OrderByDescending(g => g.Sum(x => x.t.Ticks)))
            Console.WriteLine($"    conv {g.Key,-14} x{g.Count(),-3} {g.Sum(x => x.t.TotalMilliseconds) / iters,7:F2}ms");
        if (Environment.GetEnvironmentVariable("BENCH_TOP") is { } top)
            foreach (var (i, n, t) in s.NodeProfile()
                .Where(x => Environment.GetEnvironmentVariable("BENCH_OP") is not { } only || x.n.Op.ToString() == only)
                .OrderByDescending(x => x.t).Take(int.Parse(top)))
                Console.WriteLine($"      #{i,-3} {n.Op,-12} {t.TotalMilliseconds / iters,6:F3}ms " +
                    string.Join(" ", n.In.Select(v => $"[{string.Join('x', cm.Plan.Values[v].PhysShape)}]")) + " -> " +
                    string.Join(" ", n.Out.Select(v => $"[{string.Join('x', cm.Plan.Values[v].PhysShape)}]")) + $" {n.P}");
    }
    return s.Output.ToArray();
}

// per-node GPU vs CPU on the same (Vulkan-target) plan: first mismatching nodes
float[] VkDiff()
{
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    var be = G.Backends.Vulkan.VkBackend.Default;
    var plan = G.Engine.GraphCompiler.Compile(m, shape, G.Backends.Vulkan.VkBackend.PlanOptions);
    using var cpu = new G.Engine.InferenceSession(plan);
    using var gpu = be.NewSession(m, shape);
    input.CopyTo(cpu.Input);
    input.CopyTo(gpu.Input);
    gpu.DebugUploadInput();
    var graph = be.GraphFor(m, shape);
    int shown = 0;
    for (int i = 0; i < plan.Nodes.Length && shown < 6; i++)
    {
        var n = plan.Nodes[i];
        cpu.ExecNode(i);
        var (ds, dc) = graph.NodeRanges[i];
        gpu.DebugRunRange(ds, dc);
        int ov = n.Out[0];
        var v = plan.Values[ov];
        float[] got = new float[v.ElementCount];
        gpu.DebugDownload(ov, got);
        float[] want = cpu.ValueSpan(ov).ToArray();
        double maxd = 0, maxw = 1e-6; int at = 0;
        for (int j = 0; j < want.Length; j++)
        {
            double d = Math.Abs(got[j] - want[j]);
            if (!(d <= maxd)) { maxd = d; at = j; }
            maxw = Math.Max(maxw, Math.Abs(want[j]));
        }
        bool bad = !(maxd <= 0.05 * maxw + 0.05);
        if (bad || Environment.GetEnvironmentVariable("VKDIFF_ALL") == "1")
        {
            shown += bad ? 1 : 0;
            Console.WriteLine($"#{i,-3} {n.Op,-13} {(bad ? "BAD" : "ok "),-4} max|d|={maxd:G4} @{at} (|want|max {maxw:G4}) gpu={got[at]:G5} cpu={want[at]:G5} " +
                string.Join(" ", n.In.Select(x => $"[{string.Join('x', plan.Values[x].PhysShape)}]")) + " -> " + $"[{string.Join('x', v.PhysShape)}] {n.P}");
        }
    }
    return [];
}

// per-new-shape GPU cost (REC width churn): graph compile, session creation, first run, managed growth
float[] VkShapes()
{
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    var be = G.Backends.Vulkan.VkBackend.Default;
    var opt = new G.Engine.CompileOptions(Nhwc: true, PhysicalIo: true, LogicalOutput: true);
    long gc0 = GC.GetTotalMemory(true);
    // VKSHAPES_N = shape count, VKSHAPES_STEP = width step (0 = same shape every time)
    int nShapes = int.TryParse(Environment.GetEnvironmentVariable("VKSHAPES_N"), out int ns) ? ns : 12;
    int step = int.TryParse(Environment.GetEnvironmentVariable("VKSHAPES_STEP"), out int st) ? st : 32;
    for (int i = 0; i < nShapes; i++)
    {
        int[] sh = [shape[0], shape[1], shape[2], shape[3] + step * i];
        var sw = Stopwatch.StartNew();
        long al0 = GC.GetTotalAllocatedBytes(true);
        var g = be.AcquireGraph(m, sh, opt);
        double tg = sw.Elapsed.TotalMilliseconds;
        double galloc = (GC.GetTotalAllocatedBytes(true) - al0) / 1048576.0;
        sw.Restart();
        using var s = new G.Backends.Vulkan.VkInferenceSession(be.Dev, g.Plan, g);
        g.Release();
        double ts = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        s.Run();
        double tr = sw.Elapsed.TotalMilliseconds;
        sw.Restart();
        s.Run();
        double tr2 = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"[{string.Join('x', sh)}] graph {tg,7:F2} ms  session {ts,6:F2} ms  run1 {tr,6:F2} ms  run2 {tr2,6:F2} ms  managed +{(GC.GetTotalMemory(true) - gc0) / 1048576.0,6:F1} MB consts#{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(g.Consts)} {g.ConstBytes / 1048576.0:F1}MB galloc={galloc:F1}MB ws={Process.GetCurrentProcess().WorkingSet64 / 1048576.0:F0}MB priv={Process.GetCurrentProcess().PrivateMemorySize64 / 1048576.0:F0}MB");
    }
    return [];
}

float[] RunGcdrVk()
{
    var sw = Stopwatch.StartNew();
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    var be = G.Backends.Vulkan.VkBackend.Default;
    // BENCH_VK_OCR=1: vec4 memory-bound kernels on every device, as SimdPaddleOCR compiles its Vulkan graphs
    // (GpuOcrSession.OptionsFor; its physical NHWC input is not modelled here)
    using var s = Environment.GetEnvironmentVariable("BENCH_VK_OCR") == "1"
        ? be.NewSession(m, shape, new G.Engine.CompileOptions(Nhwc: true, Vec4Eltwise: true))
        : be.NewSession(m, shape);
    double compileMs = sw.Elapsed.TotalMilliseconds;
    input.CopyTo(s.Input);
    double first = Time(() => s.Run());
    var times = Enumerable.Range(0, iters).Select(_ => { input.CopyTo(s.Input); return Time(() => s.Run()); }).ToArray();
    Report("gcdr-vk", compileMs, first, times, $"f16={s.F16} gpu-arena={s.Arena.Size / 1048576.0:F1}MB");
    float[] o = s.Output.ToArray();
    if (prof)
    {
        var agg = s.DebugProfile();
        Console.WriteLine($"    gpu sum {agg.Values.Sum():F3}ms over {s.PerDispatch!.Length} dispatches");
        foreach (var (name, ms) in agg.OrderByDescending(kv => kv.Value))
            Console.WriteLine($"    {name,-16} {ms,7:F3}ms  n={s.PerDispatch!.Count(d => d.Name.StartsWith(name))}");
        if (Environment.GetEnvironmentVariable("PROF_ALL") == "1")
            foreach (var (name, ms) in s.PerDispatch!.OrderByDescending(d => d.Ms).Take(40))
                Console.WriteLine($"      {ms,7:F3}ms {name}");
    }
    return o;
}

float[] RunGcdrMtl()
{
    var sw = Stopwatch.StartNew();
    G.Onnx.OnnxModel m = G.Onnx.OnnxModel.Load(modelBytes);
    var be = G.Backends.Metal.MetalBackend.Default;
    using var s = be.NewSession(m, shape);
    double compileMs = sw.Elapsed.TotalMilliseconds;
    input.CopyTo(s.Input);
    double first = Time(() => s.Run());
    var times = Enumerable.Range(0, iters).Select(_ => { input.CopyTo(s.Input); return Time(() => s.Run()); }).ToArray();
    Report("gcdr-mtl", compileMs, first, times, $"gpu-arena={s.DebugPlan.ArenaFloats * 2.0 / 1048576:F1}MB");
    float[] o = s.Output.ToArray();
    if (prof)
        foreach (var (name, ms) in s.DebugProfile().OrderByDescending(kv => kv.Value))
            Console.WriteLine($"    {name,-16} {ms,7:F3}ms");
    return o;
}

static double Time(Action a)
{
    long a0 = GC.GetTotalAllocatedBytes(true);
    long t0 = Stopwatch.GetTimestamp();
    a();
    double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
    AllocStats.Bytes += GC.GetTotalAllocatedBytes(true) - a0;
    AllocStats.Runs++;
    return ms;
}

void Report(string name, double compileMs, double first, double[] t, string extra)
{
    Array.Sort(t);
    var p = Process.GetCurrentProcess();
    p.Refresh();
    Console.WriteLine($"{name,-9} load+compile={compileMs,7:F1}ms first={first,7:F1}ms median={t[t.Length / 2],7:F2}ms min={t[0],7:F2}ms " +
        $"peakWS={(p.PeakWorkingSet64 - ws0) / 1048576.0,6:F1}MB(+base) private={p.PrivateMemorySize64 / 1048576.0,6:F1}MB " +
        $"alloc/run={(AllocStats.Runs == 0 ? 0 : AllocStats.Bytes / AllocStats.Runs / 1024.0),7:F1}KB {extra}");
    AllocStats.Bytes = 0;
    AllocStats.Runs = 0;
}

delegate void ReshapeFn(ReadOnlySpan<int> shape);
delegate ReadOnlySpan<float> RunFn(ReadOnlySpan<float> input);

static class AllocStats
{
    public static long Bytes, Runs;
}
