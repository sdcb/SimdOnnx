using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Runs the static constructors of the kernel classes before their first kernel is compiled. The
/// AggressiveOptimization kernels are jitted fully optimized once and never re-jitted, so a class still
/// uninitialized at that point keeps its static readonly fields (env switches, thread budget, constants)
/// as loads behind init checks instead of JIT constants.
/// </summary>
internal static class KernelStatics
{
    private static volatile bool s_done;

    internal static void EnsureInitialized()
    {
        if (s_done) return;
        // one call per type: typeof operands keep the trimmer / AOT analysis exact
        RuntimeHelpers.RunClassConstructor(typeof(Nhwc).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Par).TypeHandle);
#if NET5_0_OR_GREATER
        // netstandard2.0: its Vector256 constants throw (intrinsics stubs) and its kernels never run
        RuntimeHelpers.RunClassConstructor(typeof(Avx2Kernels).TypeHandle);
#endif
        RuntimeHelpers.RunClassConstructor(typeof(FusedKernels).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Ops).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Ew).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Act).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(MathOps).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(SimdMath).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Strided).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(IndexOps).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(Sample).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(EngineProfile).TypeHandle);
        RuntimeHelpers.RunClassConstructor(typeof(InferenceSession).TypeHandle);
        s_done = true;
    }
}
