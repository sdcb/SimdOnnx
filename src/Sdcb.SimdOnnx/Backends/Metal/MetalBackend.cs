using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Backends.Metal;

/// <summary>
/// Metal backend root: the device, the per-(model, shape) graph cache, and
/// factories for inference sessions and fused enhancer pipelines. Thread-safe;
/// dispose with the process or when the backend is torn down.
/// </summary>
internal sealed class MetalBackend : IDisposable
{
    internal readonly MtlDevice Dev;
    private readonly Dictionary<(OnnxModel m, string shape, CompileOptions opt), MtlGraphModel> _graphs = new();
    private readonly object _gate = new();

    private static readonly Lazy<MetalBackend> s_default = new(() => new MetalBackend());
    public static MetalBackend Default => s_default.Value;

    /// <summary>The device's capabilities.</summary>
    public GpuDeviceInfo Device { get; }

    /// <summary><see cref="Default"/>, or false off macOS or when no Metal device exists.</summary>
    public static bool TryGetDefault([System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out MetalBackend? backend)
    {
        try { backend = OperatingSystem.IsMacOS() ? Default : null; }
        catch (Exception ex) when (ex is not OutOfMemoryException) { backend = null; }
        return backend is not null;
    }

    public static CompileOptions PlanOptions => new(Nhwc: true, PhysicalIo: false, Target: PlanTarget.Metal);
    public static CompileOptions PipeOptions => new(Nhwc: true, PhysicalIo: true, Target: PlanTarget.Metal);

    internal MetalBackend()
    {
        Dev = MtlDevice.Probe() ?? throw new PlatformNotSupportedException("Metal: no device");
        // Apple GPUs: fp16 storage, 32-lane simdgroups, unified memory
        Device = new GpuDeviceInfo(Dev.Name, 0, Fp16Storage: true, CooperativeMatrixFp16: false,
            SubgroupSizeMin: 32, SubgroupSizeMax: 32, UnifiedMemory: true, DeviceLocalBytes: 0);
        if (Environment.GetEnvironmentVariable("GCDRNET_MTL_VERBOSE") == "1")
            Console.Error.WriteLine($"[metal] device: {Dev.Name}");
    }

    /// <summary>New inference session for a model and input shape (non-physical I/O plan).</summary>
    public MtlInferenceSession NewSession(OnnxModel m, int[] shape) => NewSession(m, shape, (EngineExtensions?)null);

    internal MtlInferenceSession NewSession(OnnxModel m, int[] shape, EngineExtensions? ext)
    {
        MtlGraphModel g = AcquireGraph(m, shape, physIo: false, ext);   // caller ref: later evictions can't free it under us
        try { return new MtlInferenceSession(Dev, g.Plan, g); }
        finally { g.Release(); }
    }

    /// <summary>The cached graph for (model, shape); acquires a reference for the caller.</summary>
    internal MtlGraphModel GraphFor(OnnxModel m, int[] shape, bool physIo = false, EngineExtensions? ext = null) =>
        GraphFor(m, shape, (physIo ? PipeOptions : PlanOptions) with { Extensions = ext });

    /// <summary>The cached graph for (model, shape, options); acquires a reference for the caller.</summary>
    internal MtlGraphModel GraphFor(OnnxModel m, int[] shape, CompileOptions opt)
    {
        opt = opt with { Target = PlanTarget.Metal, Nhwc = true };
        var key = (m, string.Join('x', shape), opt);
        lock (_gate)
        {
            if (_graphs.TryGetValue(key, out var gg))
            {
                gg.Acquire();
                return gg;
            }
        }
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        ExecPlan plan = GraphCompiler.Compile(m, shape, opt);
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        // Metal stores activations as fp16 (exact integers only up to 2048): a plan that carries integers at
        // runtime (indices, counters) cannot run here yet; consumers fall back to the CPU
        if (plan.RuntimeIntegers)
            throw new NotSupportedException("Metal: the graph carries integer tensors at runtime, which fp16 storage cannot hold exactly.");
        var g = new MtlGraphModel(Dev, plan, constKey: m);
        if (EngineProfile.Enabled)
        {
            EngineProfile.AddOp("MtlCompilePlan", t1 - t0);
            EngineProfile.AddOp("MtlBuildGraph", System.Diagnostics.Stopwatch.GetTimestamp() - t1);
        }
        lock (_gate)
        {
            if (_graphs.TryGetValue(key, out var won)) { g.Release(); won.Acquire(); return won; }
            _graphs[key] = g;
            // bound the cache: graphs share the model's const store, so eviction only
            // frees the small per-size plan+dispatch list
            while (_graphs.Count > MaxGraphs)
            {
                var victim = _graphs.Keys.First(k => !k.Equals(key));
                _graphs.Remove(victim, out var old);
                old?.Release();
            }
            g.Acquire();
            return g;
        }
    }
    private const int MaxGraphs = 256;

    /// <summary>Alias: acquires the graph for the caller (caller must Release).</summary>
    internal MtlGraphModel AcquireGraph(OnnxModel m, int[] shape, bool physIo, EngineExtensions? ext = null)
        => GraphFor(m, shape, physIo, ext);

    /// <summary>The device's name.</summary>
    public string DeviceName => Dev.Name;

    /// <summary>A session over the graph of <paramref name="m"/> at <paramref name="shape"/> under explicit options;
    /// with <paramref name="arena"/> it borrows that grow-only arena instead of owning one.</summary>
    public MtlInferenceSession NewSession(OnnxModel m, int[] shape, CompileOptions opt, MtlArena? arena = null)
    {
        MtlGraphModel g = GraphFor(m, shape, opt);
        try { return new MtlInferenceSession(Dev, g.Plan, g, arena); }
        finally { g.Release(); }
    }

    /// <summary>A grow-only arena for sessions that never run concurrently.</summary>
    public MtlArena CreateArena() => new(Dev);

    /// <summary>A reusable multi-unit batch (see <see cref="MtlBatch"/>).</summary>
    public MtlBatch CreateBatch() => new(this);

    /// <summary>Output shape of the graph of <paramref name="m"/> at <paramref name="shape"/> (compiles and caches it).</summary>
    public int[] OutputShape(OnnxModel m, int[] shape, CompileOptions opt)
    {
        MtlGraphModel g = GraphFor(m, shape, opt);
        try { return g.Plan.Values[g.Plan.OutputValue].Shape; }
        finally { g.Release(); }
    }

    /// <summary>An image-to-image session over <paramref name="model"/> (pixels in, pixels out, one command
    /// buffer per image); see <see cref="MtlImageSession"/>.</summary>
    public MtlImageSession CreateImageSession(OnnxModel model, Imaging.ImageSessionOptions? options = null) =>
        new(this, model, options);

    public void Dispose() => Dev.Dispose();
}
