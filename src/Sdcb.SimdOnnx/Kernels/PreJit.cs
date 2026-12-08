using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sdcb.SimdOnnx.Decoding.Kernels;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdOnnx.Imaging;
using Sdcb.SimdOnnx.Imaging.Kernels;
#if NET5_0_OR_GREATER
using System.Diagnostics.CodeAnalysis;
using System.Runtime.Intrinsics.X86;
#endif

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Background pre-JIT of the AggressiveOptimization kernels, once per process, started by the first CPU
/// model / session. Those kernels are compiled fully optimized at first call, which otherwise lands in the
/// first inference (~160 ms of JIT for PP-DocLayoutV4 on a 5800X). A few below-normal threads compile
/// them while the caller loads models and decodes images; a kernel still being compiled when a run needs
/// it just waits for that compile. Only this machine's ISA tier is compiled (name convention: Neon /
/// AdvSimd, Pk / PackedSimd, Sse, 512, Avx, Vec8), hottest classes and largest methods first.
/// Off with SIMDONNX_PREJIT=0 (SIMDONNX_PREJIT=log prints counts and times to stderr), and wherever
/// code is not jitted (NativeAOT, wasm).
/// </summary>
internal static class PreJit
{
    private static int s_started;

    internal static void Start()
    {
        if (Interlocked.Exchange(ref s_started, 1) != 0) return;
        try
        {
            string? flag = Env.Flag("PREJIT");
            if (flag == "0" || !Jitted()) return;
            KernelStatics.EnsureInitialized();   // the compiles below must see initialized classes
            var t = new Thread(() => Run(flag == "log")) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "SimdOnnx pre-JIT" };
            t.Start();
        }
        catch
        {
            // best effort: kernels then compile on first use, as without pre-JIT
        }
    }

    private static bool Jitted()
    {
#if NET5_0_OR_GREATER
        return RuntimeFeature.IsDynamicCodeCompiled && !OperatingSystem.IsBrowser() && !OperatingSystem.IsWasi();
#else
        return !RuntimeInformation.IsOSPlatform(OSPlatform.Create("BROWSER"));
#endif
    }

    private readonly struct Item(RuntimeMethodHandle method, RuntimeTypeHandle[]? instantiation)
    {
        public readonly RuntimeMethodHandle Method = method;
        public readonly RuntimeTypeHandle[]? Instantiation = instantiation;
    }

    private static void Run(bool log)
    {
        try
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            Item[] items = Collect();
            int workers = Math.Max(1, Math.Min(Environment.ProcessorCount / 2, 4));
            int next = -1, failed = 0;
            long jitTicks = 0;
            void Work()
            {
#if NET5_0_OR_GREATER
                TimeSpan j0 = System.Runtime.JitInfo.GetCompilationTime(currentThread: true);
#endif
                for (int i; (i = Interlocked.Increment(ref next)) < items.Length;)
                {
                    try
                    {
                        if (items[i].Instantiation is { } inst) RuntimeHelpers.PrepareMethod(items[i].Method, inst);
                        else RuntimeHelpers.PrepareMethod(items[i].Method);
                    }
                    catch
                    {
                        // a method this runtime cannot prepare compiles on first use instead
                        Interlocked.Increment(ref failed);
                    }
                }
#if NET5_0_OR_GREATER
                Interlocked.Add(ref jitTicks, (System.Runtime.JitInfo.GetCompilationTime(currentThread: true) - j0).Ticks);
#endif
            }
            var others = new Thread[workers - 1];
            for (int w = 0; w < others.Length; w++)
            {
                others[w] = new Thread(Work) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "SimdOnnx pre-JIT" };
                others[w].Start();
            }
            Work();
            if (!log) return;
            foreach (Thread o in others) o.Join();
            double ms = (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            Console.Error.WriteLine($"[simdonnx] pre-JIT: {items.Length} methods ({failed} failed) on {workers} threads, {ms:F0} ms wall, " +
                $"{TimeSpan.FromTicks(jitTicks).TotalMilliseconds:F0} ms JIT");
        }
        catch
        {
            // best effort
        }
    }

    // reflection over the engine's own kernel classes: members the trimmer removed are simply not
    // pre-jitted, and NativeAOT never gets here (Jitted)
#if NET5_0_OR_GREATER
    [UnconditionalSuppressMessage("Trimming", "IL2026")]
    [UnconditionalSuppressMessage("Trimming", "IL2070")]
    [UnconditionalSuppressMessage("Trimming", "IL2075")]
    [UnconditionalSuppressMessage("AOT", "IL3050")]
#endif
    private static Item[] Collect()
    {
        // hottest first: NHWC conv / Gemm / Winograd / depthwise, elementwise, activations, then the rest
        Type[] types =
        [
            typeof(Nhwc), typeof(FusedKernels), typeof(Ew), typeof(Act), typeof(MathOps), typeof(SimdMath), typeof(Ops),
            typeof(InferenceSession), typeof(Attn), typeof(Strided), typeof(Sample), typeof(IndexOps), typeof(Avx2Kernels),
            typeof(NeonKernels), typeof(SseKernels), typeof(PackedKernels),
            typeof(ImageTensor), typeof(PixelRow), typeof(MatMul), typeof(ArgMax), typeof(SimdOps),
        ];
        var found = new List<(int prio, int il, Item item)>();
        for (int p = 0; p < types.Length; p++)
        {
            Type top = types[p];
            List<Type> ops = [];   // value types of the class: the instantiations of its struct-op generics
            var all = new List<Type>();
            Nested(top, all);
            foreach (Type t in all)
                if (t.IsValueType && !t.IsGenericTypeDefinition) ops.Add(t);
            foreach (Type t in all)
                foreach (MethodInfo m in t.GetMethods(BindingFlags.DeclaredOnly | BindingFlags.Public | BindingFlags.NonPublic
                             | BindingFlags.Static | BindingFlags.Instance))
                {
                    if ((m.MethodImplementationFlags & (MethodImplAttributes)512) == 0 || m.IsAbstract) continue;
                    if (!ForThisMachine(top.Name, m.Name)) continue;
                    int il = m.GetMethodBody()?.GetILAsByteArray()?.Length ?? 0;
                    Type[] gp = [.. t.IsGenericTypeDefinition ? t.GetGenericArguments() : Type.EmptyTypes,
                        .. m.IsGenericMethodDefinition ? m.GetGenericArguments() : Type.EmptyTypes];
                    if (gp.Length == 0)
                        found.Add((p, il, new Item(m.MethodHandle, null)));
                    else if (gp.Length == 1)
                        foreach (Type op in ops)
                            if (Satisfies(gp[0], op)) found.Add((p, il, new Item(m.MethodHandle, [op.TypeHandle])));
                }
        }
        return [.. found.OrderBy(f => f.prio).ThenByDescending(f => f.il).Select(f => f.item)];
    }

#if NET5_0_OR_GREATER
    [UnconditionalSuppressMessage("Trimming", "IL2070")]
#endif
    private static void Nested(Type t, List<Type> into)
    {
        into.Add(t);
        foreach (Type n in t.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic)) Nested(n, into);
    }

    private static bool Satisfies(Type parameter, Type candidate)
    {
        GenericParameterAttributes a = parameter.GenericParameterAttributes;
        if ((a & GenericParameterAttributes.NotNullableValueTypeConstraint) != 0 && !candidate.IsValueType) return false;
        Type[] constraints = parameter.GetGenericParameterConstraints();
        // an unconstrained parameter (e.g. a pooled array's T) has no known instantiation set
        if (constraints.Length == 0 || constraints.All(c => c == typeof(ValueType))) return false;
        foreach (Type c in constraints)
            if (c != typeof(ValueType) && !c.IsAssignableFrom(candidate)) return false;
        return true;
    }

    /// <summary>Whether a kernel of this ISA tier can run here (by the kernel naming convention).</summary>
    private static bool ForThisMachine(string type, string method)
    {
        string n = type + "." + method;
        if (n.Contains("Neon") || n.Contains("AdvSimd") || method.Contains("WinogradGrouped")) return Nhwc.UseNeon;
        if (n.Contains("PackedSimd") || type == nameof(PackedKernels) || PackedSuffix(method)) return Nhwc.UsePacked;
        if (n.Contains("Sse")) return Nhwc.UseSse;
        if (n.Contains("Vec8") || method.Contains("DwBlockVec") || method.Contains("DwRunVec")) return Nhwc.UseVec8;
#if NET5_0_OR_GREATER
        if (n.Contains("512")) return Avx512F.IsSupported;
        if (n.Contains("Avx")) return Nhwc.UseAvx;
        return true;
#else
        // netstandard2.0: the intrinsic tiers are stubs that never run
        return !n.Contains("512") && !n.Contains("Avx");
#endif
    }

    // "Pk" ending a word of the name: DenseRowPk, TilePkK (not e.g. "Pkg")
    private static bool PackedSuffix(string method)
    {
        for (int i = method.IndexOf("Pk", StringComparison.Ordinal); i >= 0; i = method.IndexOf("Pk", i + 1, StringComparison.Ordinal))
            if (i + 2 == method.Length || !char.IsLower(method[i + 2])) return true;
        return false;
    }
}
