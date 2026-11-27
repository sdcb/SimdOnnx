#if !NETSTANDARD2_0
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using SimdMath = Sdcb.SimdOnnx.Kernels.SimdMath;

namespace Sdcb.SimdOnnx.Decoding.Kernels;

// x64 SSE / SSE4.2 (128-bit, no FMA) MatMul and fused MatMul+ArgMax over the
// [col/16][k][16] packed weights. An isolated 6-row × 8-column micro-kernel
// (12 XMM accumulators + 2 weight vectors + 1 broadcast + 1 scratch = 16 XMM regs)
// runs with zero spills, and MatMulArgMax blocks up to 24 rows per DRAM pass over
// each 16-column weight tile so the 28 MB CTC head weights stay L1d-resident across
// all 4 six-row groups (up to 6× less DRAM traffic than 4-row streaming).
internal static partial class MatMul
{
    private const int ArgMaxSseMaxBlock = 24;

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static unsafe void TrySse(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        Span<float> output, int batch, int rows, int inner, int columns, float[]? packedWeights)
    {
        if (packedWeights is null || rows < 6 || inner < 64 || columns < 1024)
        {
            TryVector(input, weights, output, batch, rows, inner, columns, packedWeights);
            return;
        }
        fixed (float* inputPtr = input, weightsPtr = weights, packedPtr = packedWeights, outputPtr = output)
        {
            for (int b = 0; b < batch; b++)
            {
                int row = 0;
                for (; row <= rows - 6; row += 6)
                {
                    float* in0 = inputPtr + (b * rows + row) * inner;
                    float* out0 = outputPtr + (b * rows + row) * columns;
                    int col = 0;
                    for (; col <= columns - 16; col += 16)
                    {
                        float* tile = packedPtr + (col / 16) * inner * 16;
                        Rows6x8Sse(in0, inner, tile, out0 + col, columns);
                        Rows6x8Sse(in0, inner, tile + 8, out0 + col + 8, columns);
                    }
                    for (int r = 0; r < 6; r++)
                        for (int c = col; c < columns; c++)
                        {
                            float sum = 0;
                            for (int k = 0; k < inner; k++)
                                sum += in0[r * inner + k] * weightsPtr[k * columns + c];
                            out0[r * columns + c] = sum;
                        }
                }
                if (row < rows)
                    MatMulRows1Vector(
                        input.Slice(b * rows * inner, rows * inner), weights,
                        output.Slice(b * rows * columns, rows * columns),
                        1, row, rows, inner, columns);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static unsafe void Rows6x8Sse(float* input, int inner, float* tile, float* output, int columns)
    {
        float* p0 = input, p1 = p0 + inner, p2 = p1 + inner, p3 = p2 + inner, p4 = p3 + inner, p5 = p4 + inner;
        Vector128<float> a0 = Vector128<float>.Zero, a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
        Vector128<float> b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;
        float* wk = tile;
        int k = 0;
        for (; k + 2 <= inner; k += 2, wk += 32)
        {
            Vector128<float> w0 = Sse.LoadVector128(wk);
            Vector128<float> w1 = Sse.LoadVector128(wk + 4);
            Vector128<float> v = Vector128.Create(p0[k]);
            a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
            v = Vector128.Create(p1[k]);
            a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
            v = Vector128.Create(p2[k]);
            a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
            v = Vector128.Create(p3[k]);
            a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
            v = Vector128.Create(p4[k]);
            a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
            v = Vector128.Create(p5[k]);
            a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));

            w0 = Sse.LoadVector128(wk + 16);
            w1 = Sse.LoadVector128(wk + 20);
            v = Vector128.Create(p0[k + 1]);
            a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
            v = Vector128.Create(p1[k + 1]);
            a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
            v = Vector128.Create(p2[k + 1]);
            a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
            v = Vector128.Create(p3[k + 1]);
            a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
            v = Vector128.Create(p4[k + 1]);
            a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
            v = Vector128.Create(p5[k + 1]);
            a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));
        }
        for (; k < inner; k++, wk += 16)
        {
            Vector128<float> w0 = Sse.LoadVector128(wk);
            Vector128<float> w1 = Sse.LoadVector128(wk + 4);
            Vector128<float> v = Vector128.Create(p0[k]);
            a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
            v = Vector128.Create(p1[k]);
            a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
            v = Vector128.Create(p2[k]);
            a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
            v = Vector128.Create(p3[k]);
            a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
            v = Vector128.Create(p4[k]);
            a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
            v = Vector128.Create(p5[k]);
            a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));
        }
        Sse.Store(output, a0); Sse.Store(output + 4, b0); output += columns;
        Sse.Store(output, a1); Sse.Store(output + 4, b1); output += columns;
        Sse.Store(output, a2); Sse.Store(output + 4, b2); output += columns;
        Sse.Store(output, a3); Sse.Store(output + 4, b3); output += columns;
        Sse.Store(output, a4); Sse.Store(output + 4, b4); output += columns;
        Sse.Store(output, a5); Sse.Store(output + 4, b5);
    }

    // ------------------------------------------------------------------ ArgMax

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static unsafe void MatMulArgMaxPackedSse(ReadOnlySpan<float> input,
        ReadOnlySpan<float> weights, ReadOnlySpan<float> packedWeights,
        ReadOnlySpan<float> bias, Span<int> indices, Span<float> scores,
        int batch, int rows, int inner, int columns, int threads)
    {
        int maxWorkers = ArgMaxWorkers(batch, rows, inner, columns, threads);
        // Choose row-block size (6..24, multiple of 6) that maximizes L1d weight-tile reuse
        // while keeping enough jobs to saturate all workers when threads > 1.
        int blockRows;
        if (maxWorkers <= 1)
            blockRows = ArgMaxSseMaxBlock;
        else
        {
            int targetPerWorker = (rows + maxWorkers - 1) / maxWorkers;
            blockRows = Math.Clamp(((targetPerWorker + 5) / 6) * 6, 6, ArgMaxSseMaxBlock);
        }
        int rowBlocks = (rows + blockRows - 1) / blockRows;
        int jobs = checked(batch * rowBlocks);
        int workers = Math.Min(maxWorkers, jobs);
        bool hasBias = !bias.IsEmpty;
        fixed (float* inputPin = input, weightsPin = weights,
            packedPin = packedWeights, biasPin = bias)
        fixed (int* indicesPin = indices)
        fixed (float* scoresPin = scores)
        {
            float* inputPtr = inputPin, weightsPtr = weightsPin,
                packedPtr = packedPin, biasPtr = biasPin;
            int* indicesPtr = indicesPin;
            float* scoresPtr = scoresPin;
            void Worker(int w)
            {
                for (int job = w; job < jobs; job += workers)
                {
                    int b = job / rowBlocks, jb = job - b * rowBlocks;
                    int rStart = jb * blockRows;
                    int bRows = Math.Min(blockRows, rows - rStart);
                    MatMulArgMaxBlockSse(inputPtr, weightsPtr, packedPtr,
                        biasPtr, hasBias, indicesPtr, scoresPtr, b, rStart, bRows,
                        rows, inner, columns);
                }
            }
            if (workers > 1) Parallel.For(0, workers, Worker);
            else Worker(0);
        }
    }

    [MethodImpl(MethodImplCompat.AggressiveOptimization)]
    private static unsafe void MatMulArgMaxBlockSse(float* input,
        float* weights, float* packed, float* bias, bool hasBias,
        int* indices, float* scores, int batch, int rowStart, int bRows,
        int rows, int inner, int columns)
    {
        Vector128<float>* state = stackalloc Vector128<float>[ArgMaxSseMaxBlock * 3];
        Vector128<float> negInf = Vector128.Create(float.NegativeInfinity);
        for (int r = 0; r < bRows; r++)
        {
            state[r] = negInf;
            state[ArgMaxSseMaxBlock + r] = Vector128<float>.Zero;
            state[2 * ArgMaxSseMaxBlock + r] = Vector128<float>.Zero;
        }
        float* pBase = input + (batch * rows + rowStart) * inner;
        Vector128<float>* tileOut = stackalloc Vector128<float>[12];
        int col = MatMulArgMaxScanSse(pBase, packed, hasBias ? bias : null, state, tileOut, bRows, inner, columns);
        Span<Vector<float>> vectorMaxima = stackalloc Vector<float>[ArgMaxSseMaxBlock];
        Span<Vector<float>> vectorIndices = stackalloc Vector<float>[ArgMaxSseMaxBlock];
        Span<Vector<float>> vectorSums = stackalloc Vector<float>[ArgMaxSseMaxBlock];
        for (int r = 0; r < bRows; r++)
        {
            vectorMaxima[r] = state[r].AsVector();
            vectorIndices[r] = state[ArgMaxSseMaxBlock + r].AsVector();
            vectorSums[r] = state[2 * ArgMaxSseMaxBlock + r].AsVector();
        }
        float* maxima = stackalloc float[ArgMaxSseMaxBlock];
        int* best = stackalloc int[ArgMaxSseMaxBlock];
        float* sums = stackalloc float[ArgMaxSseMaxBlock];
        ReduceVector(vectorMaxima.Slice(0, bRows), vectorIndices.Slice(0, bRows), vectorSums.Slice(0, bRows), maxima, best, sums);
        FinishScalarTail(input, weights, bias, hasBias, indices, scores,
            batch, rowStart, bRows, rows, inner, columns, col, maxima, best, sums);
    }

    /// <summary>
    /// Frame-pointer-free column scan (no stackalloc): keeps all 14 GPRs and 16 XMM registers
    /// available for the inline 6×8 k-loop across every 16-column weight tile.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static unsafe int MatMulArgMaxScanSse(float* pBase, float* packed, float* bias,
        Vector128<float>* state, Vector128<float>* tileOut, int bRows, int inner, int columns)
    {
        Vector128<float> lanes = Vector128.Create(0f, 1f, 2f, 3f);
        int full6 = (bRows / 6) * 6;
        int tail = bRows - full6;
        int col = 0;
        for (; col <= columns - 16; col += 16)
        {
            float* tile = packed + (col / 16) * inner * 16;
            for (int r0 = 0; r0 < full6; r0 += 6)
            {
                float* p0 = pBase + r0 * inner;
                float* p1 = p0 + inner, p2 = p1 + inner, p3 = p2 + inner, p4 = p3 + inner, p5 = p4 + inner;
                for (int half = 0; half < 16; half += 8)
                {
                    Vector128<float> a0 = Vector128<float>.Zero, a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
                    Vector128<float> b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;
                    float* wk = tile + half;
                    int k = 0;
                    for (; k + 2 <= inner; k += 2, wk += 32)
                    {
                        Vector128<float> w0 = Sse.LoadVector128(wk);
                        Vector128<float> w1 = Sse.LoadVector128(wk + 4);
                        Vector128<float> v = Vector128.Create(p0[k]);
                        a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
                        v = Vector128.Create(p1[k]);
                        a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
                        v = Vector128.Create(p2[k]);
                        a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
                        v = Vector128.Create(p3[k]);
                        a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
                        v = Vector128.Create(p4[k]);
                        a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
                        v = Vector128.Create(p5[k]);
                        a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));

                        w0 = Sse.LoadVector128(wk + 16);
                        w1 = Sse.LoadVector128(wk + 20);
                        v = Vector128.Create(p0[k + 1]);
                        a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
                        v = Vector128.Create(p1[k + 1]);
                        a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
                        v = Vector128.Create(p2[k + 1]);
                        a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
                        v = Vector128.Create(p3[k + 1]);
                        a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
                        v = Vector128.Create(p4[k + 1]);
                        a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
                        v = Vector128.Create(p5[k + 1]);
                        a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));
                    }
                    for (; k < inner; k++, wk += 16)
                    {
                        Vector128<float> w0 = Sse.LoadVector128(wk);
                        Vector128<float> w1 = Sse.LoadVector128(wk + 4);
                        Vector128<float> v = Vector128.Create(p0[k]);
                        a0 = Sse.Add(a0, Sse.Multiply(v, w0)); b0 = Sse.Add(b0, Sse.Multiply(v, w1));
                        v = Vector128.Create(p1[k]);
                        a1 = Sse.Add(a1, Sse.Multiply(v, w0)); b1 = Sse.Add(b1, Sse.Multiply(v, w1));
                        v = Vector128.Create(p2[k]);
                        a2 = Sse.Add(a2, Sse.Multiply(v, w0)); b2 = Sse.Add(b2, Sse.Multiply(v, w1));
                        v = Vector128.Create(p3[k]);
                        a3 = Sse.Add(a3, Sse.Multiply(v, w0)); b3 = Sse.Add(b3, Sse.Multiply(v, w1));
                        v = Vector128.Create(p4[k]);
                        a4 = Sse.Add(a4, Sse.Multiply(v, w0)); b4 = Sse.Add(b4, Sse.Multiply(v, w1));
                        v = Vector128.Create(p5[k]);
                        a5 = Sse.Add(a5, Sse.Multiply(v, w0)); b5 = Sse.Add(b5, Sse.Multiply(v, w1));
                    }
                    int column = col + half;
                    if (bias != null)
                    {
                        Vector128<float> bl = Sse.LoadVector128(bias + column);
                        Vector128<float> bh = Sse.LoadVector128(bias + column + 4);
                        a0 = Sse.Add(a0, bl); a1 = Sse.Add(a1, bl); a2 = Sse.Add(a2, bl);
                        a3 = Sse.Add(a3, bl); a4 = Sse.Add(a4, bl); a5 = Sse.Add(a5, bl);
                        b0 = Sse.Add(b0, bh); b1 = Sse.Add(b1, bh); b2 = Sse.Add(b2, bh);
                        b3 = Sse.Add(b3, bh); b4 = Sse.Add(b4, bh); b5 = Sse.Add(b5, bh);
                    }
                    tileOut[0] = a0; tileOut[1] = a1; tileOut[2] = a2; tileOut[3] = a3; tileOut[4] = a4; tileOut[5] = a5;
                    tileOut[6] = b0; tileOut[7] = b1; tileOut[8] = b2; tileOut[9] = b3; tileOut[10] = b4; tileOut[11] = b5;
                    UpdateTileSse(tileOut, Sse.Add(Vector128.Create((float)column), lanes), state, r0, 6);
                }
            }
            if (tail > 0)
            {
                float* pr = pBase + full6 * inner;
                Vector128<float> low0 = Sse.Add(Vector128.Create((float)col), lanes);
                MatMulTail6x8TileSse(pr, tail, inner, tile, bias != null ? bias + col : null, tileOut);
                UpdateTileSse(tileOut, low0, state, full6, tail);
                MatMulTail6x8TileSse(pr, tail, inner, tile + 8, bias != null ? bias + col + 8 : null, tileOut);
                UpdateTileSse(tileOut, Sse.Add(low0, Vector128.Create(8f)), state, full6, tail);
            }
        }
        return col;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static unsafe void MatMulTail6x8TileSse(float* p0, int rn, int inner, float* tile, float* bias, Vector128<float>* tileOut)
    {
        float* p1 = p0 + (rn > 1 ? inner : 0);
        float* p2 = p0 + (rn > 2 ? 2 * inner : 0);
        float* p3 = p0 + (rn > 3 ? 3 * inner : 0);
        float* p4 = p0 + (rn > 4 ? 4 * inner : 0);
        Vector128<float> a0 = Vector128<float>.Zero, a1 = a0, a2 = a0, a3 = a0, a4 = a0;
        Vector128<float> b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0;
        float* wk = tile;
        for (int k = 0; k < inner; k++, wk += 16)
        {
            Vector128<float> w0 = Sse.LoadVector128(wk);
            Vector128<float> w1 = Sse.LoadVector128(wk + 4);
            Vector128<float> v = Vector128.Create(p0[k]);
            a0 = Sse.Add(a0, Sse.Multiply(w0, v)); b0 = Sse.Add(b0, Sse.Multiply(w1, v));
            v = Vector128.Create(p1[k]);
            a1 = Sse.Add(a1, Sse.Multiply(w0, v)); b1 = Sse.Add(b1, Sse.Multiply(w1, v));
            v = Vector128.Create(p2[k]);
            a2 = Sse.Add(a2, Sse.Multiply(w0, v)); b2 = Sse.Add(b2, Sse.Multiply(w1, v));
            v = Vector128.Create(p3[k]);
            a3 = Sse.Add(a3, Sse.Multiply(w0, v)); b3 = Sse.Add(b3, Sse.Multiply(w1, v));
            v = Vector128.Create(p4[k]);
            a4 = Sse.Add(a4, Sse.Multiply(w0, v)); b4 = Sse.Add(b4, Sse.Multiply(w1, v));
        }
        if (bias != null)
        {
            Vector128<float> bl = Sse.LoadVector128(bias);
            Vector128<float> bh = Sse.LoadVector128(bias + 4);
            a0 = Sse.Add(a0, bl); a1 = Sse.Add(a1, bl); a2 = Sse.Add(a2, bl); a3 = Sse.Add(a3, bl); a4 = Sse.Add(a4, bl);
            b0 = Sse.Add(b0, bh); b1 = Sse.Add(b1, bh); b2 = Sse.Add(b2, bh); b3 = Sse.Add(b3, bh); b4 = Sse.Add(b4, bh);
        }
        tileOut[0] = a0; tileOut[1] = a1; tileOut[2] = a2; tileOut[3] = a3; tileOut[4] = a4;
        tileOut[6] = b0; tileOut[7] = b1; tileOut[8] = b2; tileOut[9] = b3; tileOut[10] = b4;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplCompat.AggressiveOptimization)]
    private static unsafe void UpdateTileSse(Vector128<float>* tile, Vector128<float> low, Vector128<float>* state, int r0, int rn)
    {
        Vector128<float> high = Sse.Add(low, Vector128.Create(4f));
        for (int r = 0; r < rn; r++)
            UpdateSse(tile[r], low, state, r0 + r);
        for (int r = 0; r < rn; r++)
            UpdateSse(tile[6 + r], high, state, r0 + r);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void UpdateSse(Vector128<float> values, Vector128<float> candidate,
        Vector128<float>* state, int row)
    {
        Vector128<float> previous = state[row];
        Vector128<float> replace = Sse.CompareGreaterThan(values, previous);
        Vector128<float> e = SimdMath.ExpCore(-Vector128.Abs(Sse.Subtract(values, previous)));
        Vector128<float> s = state[2 * ArgMaxSseMaxBlock + row];
        state[2 * ArgMaxSseMaxBlock + row] = Vector128.ConditionalSelect(replace, Sse.Add(Sse.Multiply(s, e), Vector128<float>.One), Sse.Add(s, e));
        state[row] = Sse.Max(previous, values);
        state[ArgMaxSseMaxBlock + row] = Vector128.ConditionalSelect(replace, candidate, state[ArgMaxSseMaxBlock + row]);
    }
}
#endif
