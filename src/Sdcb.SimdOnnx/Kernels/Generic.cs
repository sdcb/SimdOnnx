using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Reference kernels of the ops that index, compare or select rather than compute (comparison and logic
/// elementwise ops, Where, elementwise math other than the activations). They run on small tensors in the
/// graphs that use them (shape bookkeeping, detection heads, decoder state), so they are plain strided loops:
/// any broadcast, any rank. Runtime integers and booleans are float32 (docs/decisions.md).
/// </summary>
internal static class GenericOps
{
    /// <summary>Broadcast element strides of <paramref name="shape"/> right-aligned onto rank <paramref name="rank"/>.</summary>
    internal static int[] BroadcastStrides(int[] shape, int rank)
    {
        int[] s = new int[rank];
        int acc = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            int k = i + rank - shape.Length;
            s[k] = shape[i] == 1 ? 0 : acc;
            acc *= shape[i];
        }
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Binary(EwOp op, float a, float b) => op switch
    {
        EwOp.Add => a + b,
        EwOp.Sub => a - b,
        EwOp.Mul => a * b,
        EwOp.Div => a / b,
        EwOp.Max => MathF.Max(a, b),
        EwOp.Min => MathF.Min(a, b),
        EwOp.Pow => b == 2f ? a * a : b == 0.5f ? MathF.Sqrt(a) : MathF.Pow(a, b),
        EwOp.Mod => b == 0f ? 0f : a - MathF.Floor(a / b) * b,
        EwOp.FMod => b == 0f ? 0f : a % b,
        EwOp.Equal => a == b ? 1f : 0f,
        EwOp.NotEqual => a != b ? 1f : 0f,
        EwOp.Less => a < b ? 1f : 0f,
        EwOp.Greater => a > b ? 1f : 0f,
        EwOp.LessEq => a <= b ? 1f : 0f,
        EwOp.GreaterEq => a >= b ? 1f : 0f,
        EwOp.And => a != 0f && b != 0f ? 1f : 0f,
        EwOp.Or => a != 0f || b != 0f ? 1f : 0f,
        EwOp.Xor => (a != 0f) != (b != 0f) ? 1f : 0f,
        _ => throw new NotSupportedException($"elementwise {op}"),
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Unary(UnaryKind k, float x) => k switch
    {
        UnaryKind.Floor => MathF.Floor(x),
        UnaryKind.Ceil => MathF.Ceiling(x),
        UnaryKind.Round => (float)Math.Round(x, MidpointRounding.ToEven),
        UnaryKind.Trunc => (float)Math.Truncate(x),
        UnaryKind.Abs => MathF.Abs(x),
        UnaryKind.Neg => -x,
        UnaryKind.Exp => MathF.Exp(x),
        UnaryKind.Log => MathF.Log(x),
        UnaryKind.Reciprocal => 1f / x,
        UnaryKind.Sign => x > 0f ? 1f : x < 0f ? -1f : 0f,
        UnaryKind.Not => x == 0f ? 1f : 0f,
        UnaryKind.Bool => x != 0f ? 1f : 0f,
        UnaryKind.Sin => MathF.Sin(x),
        UnaryKind.Cos => MathF.Cos(x),
        UnaryKind.Softplus => x > 20f ? x : MathF.Log(1f + MathF.Exp(x)),
        UnaryKind.Sqrt => MathF.Sqrt(x),
        _ => throw new NotSupportedException($"unary {k}"),
    };

    internal static float Unary(UnaryKind k, float x, float arg) => k == UnaryKind.Pow ? MathF.Pow(x, arg) : Unary(k, x);

    /// <summary>dst = a op b over any broadcast (shapes in storage order, right-aligned onto <paramref name="outShape"/>).</summary>
    internal static void Binary(ReadOnlySpan<float> a, int[] aShape, ReadOnlySpan<float> b, int[] bShape,
        Span<float> dst, int[] outShape, EwOp op, ActivationKind act)
    {
        int r = outShape.Length;
        int[] sa = BroadcastStrides(aShape, r), sb = BroadcastStrides(bShape, r);
        int n = dst.Length;
        if (r == 0 || n == 0)
        {
            if (n > 0) dst[0] = Act(Binary(op, a[0], b[0]), act);
            return;
        }
        int[] idx = new int[r];
        int oa = 0, ob = 0;
        for (int i = 0; i < n; i++)
        {
            dst[i] = Act(Binary(op, a[oa], b[ob]), act);
            for (int d = r - 1; d >= 0; d--)
            {
                oa += sa[d]; ob += sb[d];
                if (++idx[d] < outShape[d]) break;
                oa -= sa[d] * outShape[d]; ob -= sb[d] * outShape[d];
                idx[d] = 0;
            }
        }
    }

    /// <summary>dst = cond != 0 ? x : y over any broadcast.</summary>
    internal static void Where(ReadOnlySpan<float> c, int[] cShape, ReadOnlySpan<float> x, int[] xShape,
        ReadOnlySpan<float> y, int[] yShape, Span<float> dst, int[] outShape)
    {
        int r = outShape.Length, n = dst.Length;
        int[] sc = BroadcastStrides(cShape, r), sx = BroadcastStrides(xShape, r), sy = BroadcastStrides(yShape, r);
        int[] idx = new int[r];
        int oc = 0, ox = 0, oy = 0;
        for (int i = 0; i < n; i++)
        {
            dst[i] = c[oc] != 0f ? x[ox] : y[oy];
            for (int d = r - 1; d >= 0; d--)
            {
                oc += sc[d]; ox += sx[d]; oy += sy[d];
                if (++idx[d] < outShape[d]) break;
                oc -= sc[d] * outShape[d]; ox -= sx[d] * outShape[d]; oy -= sy[d] * outShape[d];
                idx[d] = 0;
            }
        }
    }

    internal static void Unary(ReadOnlySpan<float> x, Span<float> dst, UnaryKind k, float arg = 0f)
    {
        for (int i = 0; i < dst.Length; i++) dst[i] = Unary(k, x[i], arg);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Act(float v, ActivationKind act) => act switch
    {
        ActivationKind.None => v,
        ActivationKind.Relu => MathF.Max(v, 0f),
        ActivationKind.Sigmoid => 1f / (1f + MathF.Exp(-v)),
        _ => throw new NotSupportedException($"activation {act} on a generic elementwise op"),
    };
}
