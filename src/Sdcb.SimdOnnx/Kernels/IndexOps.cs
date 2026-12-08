using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// CPU kernels of the runtime index ops (TopK, Gather / GatherElements / GatherND, ScatterElements / ScatterND,
/// ArgMax / ArgMin, OneHot). Every operand is in the logical layout; indices are integers carried as float32
/// (exact up to 2^24, docs/decisions.md). Negative indices count from the end; out-of-range ones are clamped
/// (onnxruntime rejects them; clamping keeps a bad index from reading or writing outside the tensor).
/// These ops are memory-bound and small in the models that use them, so they are plain loops, split over
/// threads where a tensor is large.
/// </summary>
internal static unsafe class IndexOps
{
    /// <summary>Index <paramref name="v"/> (float-carried integer) wrapped and clamped into [0, len).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static long Wrap(float v, long len)
    {
        long i = (long)v;
        if (i < 0) i += len;
        return i < 0 ? 0 : i >= len ? len - 1 : i;
    }

    private static long Prod(int[] s, int from, int to)
    {
        long p = 1;
        for (int i = from; i < to; i++) p *= s[i];
        return p;
    }

    /// <summary>Row-major element strides.</summary>
    internal static long[] Strides(int[] s)
    {
        var r = new long[s.Length];
        long acc = 1;
        for (int i = s.Length - 1; i >= 0; i--) { r[i] = acc; acc *= s[i]; }
        return r;
    }

    // ---------------- TopK ----------------

    /// <summary>Orderable key of a float: larger float → larger key (NaN lowest, so it is never picked first).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint Key(float v, bool largest)
    {
        if (float.IsNaN(v)) return 0u;
        uint b = Unsafe.As<float, uint>(ref v);
        uint k = (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
        return largest ? k : ~k;
    }

    /// <summary>
    /// Indices of the <paramref name="k"/> best of each row along <paramref name="axis"/>: largest (or smallest)
    /// first, ties by the lower index (onnxruntime's order). Written as float32 into <paramref name="dst"/>
    /// (shape: x with the axis cut to k).
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void TopK(ReadOnlySpan<float> x, int[] shape, int axis, int k, bool largest, Span<float> dst)
    {
        long outer = Prod(shape, 0, axis), inner = Prod(shape, axis + 1, shape.Length);
        int n = shape[axis];
        long rows = outer * inner;
        if (k == 0 || rows == 0) return;
        fixed (float* xp = x, dp = dst)
        {
            float* xs = xp, ds = dp;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            void Row(long r)
            {
                long o = r / inner, i = r % inner;
                float* src = xs + o * n * inner + i;
                float* d = ds + o * k * inner + i;
                // min-heap (worst at the root) of the k best (key, index) pairs so far
                ulong[] heap = System.Buffers.ArrayPool<ulong>.Shared.Rent(k);
                try
                {
                    int size = 0;
                    for (int j = 0; j < n; j++)
                    {
                        // composite: key high, inverted index low → larger = better (lower index wins a tie)
                        ulong c = ((ulong)Key(src[j * inner], largest) << 32) | (uint)~(uint)j;
                        if (size < k)
                        {
                            int p = size++;
                            while (p > 0)
                            {
                                int q = (p - 1) >> 1;
                                if (heap[q] <= c) break;
                                heap[p] = heap[q];
                                p = q;
                            }
                            heap[p] = c;
                        }
                        else if (c > heap[0])
                        {
                            int p = 0;
                            while (true)
                            {
                                int l = 2 * p + 1;
                                if (l >= k) break;
                                int m = l + 1 < k && heap[l + 1] < heap[l] ? l + 1 : l;
                                if (heap[m] >= c) break;
                                heap[p] = heap[m];
                                p = m;
                            }
                            heap[p] = c;
                        }
                    }
                    Array.Sort(heap, 0, k);
                    for (int t = 0; t < k; t++)
                        d[t * inner] = ~(uint)heap[k - 1 - t];
                }
                finally { System.Buffers.ArrayPool<ulong>.Shared.Return(heap); }
            }
            if (rows == 1 || (long)n * rows < 1 << 16) for (long r = 0; r < rows; r++) Row(r);
            else Par.For(0, checked((int)rows), r => Row(r));
        }
    }

    // ---------------- Gather family ----------------

    /// <summary>GatherElements (and TopK's values): out[i] = data[i with axis := indices[i]].</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void GatherElements(ReadOnlySpan<float> data, int[] dShape, ReadOnlySpan<float> ind, int[] iShape, int axis, Span<float> dst)
    {
        int r = iShape.Length;
        long[] ds = Strides(dShape);
        long total = dst.Length;
        long axisLen = dShape[axis];
        int[] idx = new int[r];
        long off = 0;   // data offset of idx without the axis term
        for (long e = 0; e < total; e++)
        {
            dst[(int)e] = data[(int)(off + Wrap(ind[(int)e], axisLen) * ds[axis])];
            for (int d = r - 1; d >= 0; d--)
            {
                if (d != axis) off += ds[d];
                if (++idx[d] < iShape[d]) break;
                if (d != axis) off -= ds[d] * iShape[d];
                idx[d] = 0;
            }
        }
    }

    /// <summary>ScatterElements (reduction none): out = data, then out[i with axis := indices[i]] = updates[i].</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void ScatterElements(ReadOnlySpan<float> data, int[] dShape, ReadOnlySpan<float> ind, int[] iShape,
        ReadOnlySpan<float> upd, int axis, Span<float> dst)
    {
        if (dst.Length == 0) return;
        if (!Unsafe.AreSame(ref Unsafe.AsRef(in data[0]), ref dst[0])) data.CopyTo(dst);
        int r = iShape.Length;
        long[] ds = Strides(dShape);
        long total = ind.Length, axisLen = dShape[axis];
        int[] idx = new int[r];
        long off = 0;
        for (long e = 0; e < total; e++)
        {
            dst[(int)(off + Wrap(ind[(int)e], axisLen) * ds[axis])] = upd[(int)e];
            for (int d = r - 1; d >= 0; d--)
            {
                if (d != axis) off += ds[d];
                if (++idx[d] < iShape[d]) break;
                if (d != axis) off -= ds[d] * iShape[d];
                idx[d] = 0;
            }
        }
    }

    /// <summary>Gather along <paramref name="axis"/>: out[o, j.., i] = data[o, indices[j..], i].</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void Gather(ReadOnlySpan<float> data, int[] dShape, ReadOnlySpan<float> ind, int axis, Span<float> dst)
    {
        long outer = Prod(dShape, 0, axis), inner = Prod(dShape, axis + 1, dShape.Length), len = dShape[axis];
        int ni = ind.Length;
        if (dst.Length == 0) return;
        fixed (float* dp = data, ip = ind, op = dst)
        {
            float* dps = dp, ips = ip, ops = op;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            void Run(long t)
            {
                long o = t / ni, j = t % ni;
                Buffer.MemoryCopy(dps + (o * len + Wrap(ips[j], len)) * inner, ops + t * inner, inner * 4, inner * 4);
            }
            long tuples = outer * ni;
            if (tuples * inner < 1 << 16 || tuples < 2) for (long t = 0; t < tuples; t++) Run(t);
            else Par.For(0, checked((int)tuples), t => Run(t));
        }
    }

    /// <summary>
    /// GatherND: each index tuple (last dim m of <paramref name="iShape"/>) addresses data dims b .. b+m-1 within
    /// its batch (the first <paramref name="batchDims"/> dims, shared by data and indices); out = the slices.
    /// </summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void GatherND(ReadOnlySpan<float> data, int[] dShape, ReadOnlySpan<float> ind, int[] iShape, int batchDims, Span<float> dst)
    {
        int m = iShape[^1], b = batchDims;
        long slice = Prod(dShape, b + m, dShape.Length);
        long tuples = Prod(iShape, 0, iShape.Length - 1);
        long batches = Prod(iShape, 0, b);
        long perBatch = batches == 0 ? 0 : tuples / batches;
        long batchStride = Prod(dShape, b, dShape.Length);
        long[] ds = Strides(dShape);
        if (tuples == 0 || slice == 0) return;
        fixed (float* dp = data, ip = ind, op = dst)
        {
            float* dps = dp, ips = ip, ops = op;
            [MethodImpl(MethodImplCompat.AggressiveOptimization)]
            void Run(long t)
            {
                long off = t / perBatch * batchStride;
                for (int k = 0; k < m; k++) off += Wrap(ips[t * m + k], dShape[b + k]) * ds[b + k];
                Buffer.MemoryCopy(dps + off, ops + t * slice, slice * 4, slice * 4);
            }
            if (tuples * slice < 1 << 16 || tuples < 2) for (long t = 0; t < tuples; t++) Run(t);
            else Par.For(0, checked((int)tuples), t => Run(t));
        }
    }

    /// <summary>ScatterND (reduction none): out = data with the slices the index tuples address replaced by updates.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void ScatterND(ReadOnlySpan<float> data, int[] dShape, ReadOnlySpan<float> ind, int[] iShape,
        ReadOnlySpan<float> upd, Span<float> dst)
    {
        if (dst.Length == 0) return;
        if (!Unsafe.AreSame(ref Unsafe.AsRef(in data[0]), ref dst[0])) data.CopyTo(dst);
        int m = iShape[^1];
        long slice = Prod(dShape, m, dShape.Length);
        long tuples = Prod(iShape, 0, iShape.Length - 1);
        long[] ds = Strides(dShape);
        // sequential: with duplicate tuples the last update wins, as in onnxruntime
        for (long t = 0; t < tuples; t++)
        {
            long off = 0;
            for (int k = 0; k < m; k++) off += Wrap(ind[(int)(t * m + k)], dShape[k]) * ds[k];
            upd.Slice((int)(t * slice), (int)slice).CopyTo(dst.Slice((int)off, (int)slice));
        }
    }

    // ---------------- ArgMax / ArgMin, OneHot ----------------

    /// <summary>Index of the max (min) along <paramref name="axis"/>; the first one on ties unless <paramref name="selectLast"/>.</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void Arg(ReadOnlySpan<float> x, int[] shape, int axis, bool max, bool selectLast, Span<float> dst)
    {
        long outer = Prod(shape, 0, axis), inner = Prod(shape, axis + 1, shape.Length);
        int n = shape[axis];
        for (long o = 0; o < outer; o++)
            for (long i = 0; i < inner; i++)
            {
                long b = o * n * inner + i;
                float best = x[(int)b];
                int bi = 0;
                for (int j = 1; j < n; j++)
                {
                    float v = x[(int)(b + j * inner)];
                    bool better = max ? (selectLast ? v >= best : v > best) : (selectLast ? v <= best : v < best);
                    if (better || float.IsNaN(best) && !float.IsNaN(v)) { best = v; bi = j; }
                }
                dst[(int)(o * inner + i)] = bi;
            }
    }

    /// <summary>OneHot: out[o, d, i] = wrap(indices[o, i]) == d ? on : off (an index outside [-depth, depth) matches nothing).</summary>
    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    internal static void OneHot(ReadOnlySpan<float> ind, int[] outShape, int axis, int depth, float off, float on, Span<float> dst)
    {
        long outer = Prod(outShape, 0, axis), inner = Prod(outShape, axis + 1, outShape.Length);
        for (long o = 0; o < outer; o++)
            for (int d = 0; d < depth; d++)
                for (long i = 0; i < inner; i++)
                {
                    long v = (long)ind[(int)(o * inner + i)];
                    if (v < 0) v += depth;
                    dst[(int)((o * depth + d) * inner + i)] = v == d ? on : off;
                }
    }
}
