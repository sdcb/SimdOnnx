using Sdcb.SimdOnnx.Backends.Metal;
using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Tests;

/// <summary>
/// Metal index kernels (Shaders/index.metal) dispatched directly, in both storage builds: _f (fp32 data, the build
/// plans with runtime integers need) and _h (fp16 data, small indices), against the CPU kernels (IndexOps).
/// </summary>
public unsafe class MtlIndexKernelTests
{
    private static bool MetalOk()
    {
        if (!OperatingSystem.IsMacOS()) return false;
        try { return MetalBackend.Default.Dev is not null; }
        catch { return false; }
    }

    /// <summary>Runs <paramref name="kernel"/>: inputs (fp32 or fp16), then the output (<paramref name="outF32"/> or fp16),
    /// then the push constants; <paramref name="groups"/> threadgroups of 256.</summary>
    private static float[] Run(string kernel, (float[] data, bool f32)[] ins, int outLen, bool outF32, uint[] pc, uint groups,
        float[]? outInit = null)
    {
        var dev = MetalBackend.Default.Dev;
        using var pool = AutoReleasePool.Create();
        var bufs = new List<MtlBuffer>();
        MtlBuffer Upload(float[] f, bool f32)
        {
            if (f32)
                fixed (float* fp = f) return dev.NewBuffer(fp, (nuint)(Math.Max(f.Length, 1) * 4));
            var h = new Half[Math.Max(f.Length, 1)];
            for (int i = 0; i < f.Length; i++) h[i] = (Half)f[i];
            fixed (Half* hp = h) return dev.NewBuffer(hp, (nuint)(h.Length * 2));
        }
        foreach (var (f, f32) in ins) bufs.Add(Upload(f, f32));
        MtlBuffer ob = Upload(outInit ?? new float[outLen], outF32);
        var enc = dev.BeginCommands();
        enc.SetPipeline(dev.Pipe(kernel));
        int bi = 0;
        foreach (var b in bufs) enc.SetBuffer(b, 0, bi++);
        enc.SetBuffer(ob, 0, bi++);
        byte[] pcb = new byte[pc.Length * 4];
        Buffer.BlockCopy(pc, 0, pcb, 0, pcb.Length);
        fixed (byte* p = pcb) enc.SetPc(p, (nuint)pcb.Length, bi);
        enc.Dispatch(groups, 1, 1, 256, 1, 1);
        enc.End();
        enc.CommitAndWait();
        var dst = new float[outLen];
        if (outF32) new ReadOnlySpan<float>(ob.Contents.ToPointer(), outLen).CopyTo(dst);
        else
        {
            var sp = new ReadOnlySpan<Half>(ob.Contents.ToPointer(), outLen);
            for (int i = 0; i < outLen; i++) dst[i] = (float)sp[i];
        }
        foreach (var b in bufs) b.Dispose();
        ob.Dispose();
        return dst;
    }

    private static uint[] Pad6(IEnumerable<long> v)
    {
        var r = v.Select(x => (uint)x).ToList();
        while (r.Count < 6) r.Add(1);
        return [.. r];
    }

    [SkippableTheory]
    [InlineData(13125, 300, true)]
    [InlineData(300, 300, false)]
    [InlineData(2100, 1000, true)]
    [InlineData(5, 3, false)]
    public void TopK_F32_MatchesCpu(int n, int k, bool largest)
    {
        Skip.IfNot(MetalOk(), "no Metal device");
        float[] x = IndexOpTests.Data(n, n + k);
        var want = new float[k];
        IndexOps.TopK(x, [1, n], 1, k, largest, want);
        uint kp = 1;
        while (kp < k) kp <<= 1;
        float[] got = Run("topk_f", [(x, true)], k, true, [(uint)n, (uint)k, 1, kp, largest ? 1u : 0u], 1);
        Assert.Equal(want, got);
        // fp16 data, same kernel logic (the values are exact in fp16)
        float[] gotH = Run("topk_h", [(x, false)], k, true, [(uint)n, (uint)k, 1, kp, largest ? 1u : 0u], 1);
        Assert.Equal(want, gotH);
    }

    [SkippableFact]
    public void GatherND_F32_MatchesCpu()
    {
        Skip.IfNot(MetalOk(), "no Metal device");
        // DocLayoutV3: data [1, 13125, 8], indices [1, 300, 2] → [1, 300, 8]
        int n = 13125, c = 8, k = 300;
        float[] data = IndexOpTests.Data(n * c, 1);
        var rng = new Random(2);
        float[] idx = Enumerable.Range(0, k).SelectMany(_ => new[] { 0f, rng.Next(-n, n) }).ToArray();
        var want = new float[k * c];
        IndexOps.GatherND(data, [1, n, c], idx, [1, k, 2], 0, want);
        uint[] pc = [(uint)(k * c), (uint)c, 2, (uint)k, (uint)(n * c), 0, .. Pad6([1, n]), .. Pad6([n * c, c])];
        float[] got = Run("gathernd_f", [(data, true), (idx, true)], k * c, true, pc, (uint)(k * c + 255) / 256);
        Assert.Equal(want, got);
        // ScatterND back (scatter pass only; the output starts as the data)
        float[] upd = IndexOpTests.Data(k * c, 3);
        float[] wantS = new float[n * c];
        IndexOps.ScatterND(data, [1, n, c], idx, [1, k, 2], upd, wantS);
        float[] gotS = Run("gathernd_f", [(upd, true), (idx, true)], n * c, true,
            [(uint)(k * c), (uint)c, 2, (uint)k, (uint)(n * c), 1, .. Pad6([1, n]), .. Pad6([n * c, c])], (uint)(k * c + 255) / 256, data);
        // duplicate tuples: the CPU keeps the last update, the GPU any of them; compare where tuples are unique
        var seen = idx.Where((_, i) => i % 2 == 1).Select(v => ((int)v % n + n) % n).GroupBy(r => r).Where(g => g.Count() > 1).Select(g => g.Key).ToHashSet();
        for (int i = 0; i < n * c; i++)
            if (!seen.Contains(i / c)) Assert.Equal(wantS[i], gotS[i]);
    }

    [SkippableFact]
    public void GatherElements_Gather_ArgMax_OneHot_F32_MatchCpu()
    {
        Skip.IfNot(MetalOk(), "no Metal device");
        // GatherElements axis 1 on [2, 3000, 3] with indices [2, 40, 3] (indices above 2048)
        float[] data = IndexOpTests.Data(2 * 3000 * 3, 4);
        var rng = new Random(5);
        float[] ind = Enumerable.Range(0, 2 * 40 * 3).Select(_ => (float)rng.Next(-3000, 3000)).ToArray();
        var want = new float[ind.Length];
        IndexOps.GatherElements(data, [2, 3000, 3], ind, [2, 40, 3], 1, want);
        uint[] pc = [(uint)ind.Length, 3, 1, 3000, .. Pad6([2, 40, 3]), .. Pad6(IndexOps.Strides([2, 3000, 3])), 0];
        Assert.Equal(want, Run("gather_el_f", [(data, true), (ind, true)], ind.Length, true, pc, (uint)(ind.Length + 255) / 256));

        // Gather axis 1, 7 indices
        float[] gi = [2999, 0, -1, 2048, 2049, 5, -3000];
        var wantG = new float[2 * 7 * 3];
        IndexOps.Gather(data, [2, 3000, 3], gi, 1, wantG);
        Assert.Equal(wantG, Run("gather_ax_f", [(data, true), (gi, true)], wantG.Length, true, [(uint)wantG.Length, 7, 3, 3000], 1));

        // ArgMax / ArgMin over axis 1 of [2, 3000, 3]
        foreach (bool max in new[] { true, false })
        {
            var wantA = new float[6];
            IndexOps.Arg(data, [2, 3000, 3], 1, max, false, wantA);
            Assert.Equal(wantA, Run("argmax_f", [(data, true)], 6, true, [6, 3000, 3, max ? 1u : 0u, 0], 1));
        }

        // OneHot depth 50 at the last axis
        float[] oi = [3, 49, -1, 0, 60];
        var wantO = new float[5 * 50];
        IndexOps.OneHot(oi, [5, 50], 1, 50, 0f, 1f, wantO);
        byte[] f = BitConverter.GetBytes(0f).Concat(BitConverter.GetBytes(1f)).ToArray();
        uint[] pcO = [250, 50, 1, BitConverter.ToUInt32(f, 0), BitConverter.ToUInt32(f, 4)];
        Assert.Equal(wantO, Run("onehot_f", [(oi, true)], 250, true, pcO, 1));
        Assert.Equal(wantO, Run("onehot_h", [(oi, true)], 250, false, pcO, 1));
    }
}
