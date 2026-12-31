namespace Sdcb.SimdOnnx.Tools;

/// <summary>The synthetic 800x800 page of the PP-DocLayout goldens (RawModelTests.DocLayoutPage computes the same
/// pixels): a title bar and six blocks of text lines.</summary>
public static class DocLayoutPage
{
    private const int Size = 800;

    public static (string, float[], int[])[] Inputs() =>
    [
        ("im_shape", [Size, Size], [1, 2]),
        ("image", Image(), [1, 3, Size, Size]),
        ("scale_factor", [1, 1], [1, 2]),
    ];

    private static float[] Image()
    {
        float[] page = new float[Size * Size];
        Array.Fill(page, 1f);
        foreach (var (x0, x1) in new[] { (60, 380), (420, 740) })
            foreach (var (y0, y1) in new[] { (80, 300), (340, 520), (560, 760) })
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++)
                        if ((y - y0) % 18 < 10 && x * 7 / 23 % 9 != 0) page[y * Size + x] = 0.1f;
        for (int y = 25; y < 55; y++)
            for (int x = 200; x < 600; x++)
                if (x * 5 / 31 % 7 != 0) page[y * Size + x] = 0f;
        return [.. page, .. page, .. page];
    }
}
