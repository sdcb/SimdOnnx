namespace Sdcb.SimdOnnx.Tools;

/// <summary>Pillow's <c>Image.resize</c> for 8-bit interleaved RGB (same fixed-point math; the filter widens when shrinking).</summary>
public static class PillowResize
{
    private const int PrecisionBits = 32 - 8 - 2;

    public static byte[] Bilinear(byte[] rgb, int width, int height, int newWidth, int newHeight) =>
        Resize(rgb, width, height, newWidth, newHeight, 1.0, x => Math.Max(0, 1 - Math.Abs(x)));

    public static byte[] Box(byte[] rgb, int width, int height, int newWidth, int newHeight) =>
        Resize(rgb, width, height, newWidth, newHeight, 0.5, x => x is > -0.5 and <= 0.5 ? 1 : 0);

    private static byte[] Resize(byte[] rgb, int width, int height, int newWidth, int newHeight, double support, Func<double, double> filter)
    {
        if (newWidth != width)
        {
            byte[] result = new byte[newWidth * height * 3];
            var windows = Windows(width, newWidth, support, filter);
            Parallel.For(0, height, y =>
            {
                for (int x = 0; x < newWidth; x++)
                    for (int c = 0; c < 3; c++)
                        result[(y * newWidth + x) * 3 + c] = Apply(rgb, (y * width + windows[x].First) * 3 + c, 3, windows[x].Weights);
            });
            (rgb, width) = (result, newWidth);
        }
        if (newHeight != height)
        {
            byte[] result = new byte[width * newHeight * 3];
            var windows = Windows(height, newHeight, support, filter);
            Parallel.For(0, newHeight, y =>
            {
                for (int x = 0; x < width * 3; x++)
                    result[y * width * 3 + x] = Apply(rgb, windows[y].First * width * 3 + x, width * 3, windows[y].Weights);
            });
            rgb = result;
        }
        return rgb;
    }

    private static byte Apply(byte[] source, int offset, int step, int[] weights)
    {
        int sum = 1 << (PrecisionBits - 1);
        foreach (int w in weights)
        {
            sum += source[offset] * w;
            offset += step;
        }
        return (byte)Math.Clamp(sum >> PrecisionBits, 0, 255);
    }

    private static (int First, int[] Weights)[] Windows(int size, int newSize, double support, Func<double, double> filter)
    {
        double scale = (double)size / newSize, widen = Math.Max(scale, 1);
        support *= widen;
        var windows = new (int, int[])[newSize];
        for (int i = 0; i < newSize; i++)
        {
            double center = (i + 0.5) * scale;
            int first = Math.Max((int)(center - support + 0.5), 0), end = Math.Min((int)(center + support + 0.5), size);
            double[] weights = new double[end - first];
            for (int k = 0; k < weights.Length; k++) weights[k] = filter((k + first - center + 0.5) * (1 / widen));
            double sum = weights.Sum();
            windows[i] = (first, [.. weights.Select(w => (int)Math.Round(w / sum * (1 << PrecisionBits), MidpointRounding.AwayFromZero))]);
        }
        return windows;
    }
}
