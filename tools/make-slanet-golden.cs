// ONNX Runtime golden for RawModelTests.SlaNet_* (dev-time; the output is committed).
//
// usage: dotnet tools/make-slanet-golden.cs   (after tools/fetch-paddle-models.*)
//
// SLANet_plus keeps its autoregressive table decoder in an ONNX Loop that stops on the end token, so the
// output length depends on the image. Random inputs end after a handful of steps; this script draws
// synthetic ruled tables (RawModelTests.SyntheticTable computes the same pixels) so the loop runs for
// tens of steps, and records the structure tokens (argmax per step) and the cell boxes.
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

const int Size = 488;
List<object> results = [];
using var session = OrtRunner.Open(Script.PaddleModel("SLANet_plus"));
foreach (var (h, w, rows, cols) in new[] { (488, 488, 6, 4), (300, 488, 5, 6) })
{
    FloatTensor[] outputs = session.Run(("x", Table(h, w, rows, cols), [1, 3, Size, Size]));
    FloatTensor boxes = outputs[0], probs = outputs[1];
    results.Add(new (string, object)[]
    {
        ("h", h), ("w", w), ("rows", rows), ("cols", cols), ("steps", probs.Dims[1]),
        ("tokens", probs.ArgMaxRows()),
        ("boxes", boxes.Values.Select(v => PyJson.Round(v, 6))),
        ("probs", probs.Values.Chunk(probs.Dims[^1]).Select(row => PyJson.Round(row.Max(), 6))),
    });
    Console.WriteLine($"{h} {w} {rows} {cols} -> ({string.Join(", ", probs.Dims)})");
}
Script.WriteText(Path.Combine(Script.Root, "tests/Sdcb.SimdOnnx.Tests/RawModels/slanet.json"), PyJson.Dump(results, indent: null) + "\n");

// White page, 2 px black rules, one dark text bar per cell; ImageNet-normalised, padded to 488x488.
static float[] Table(int h, int w, int rows, int cols)
{
    double[] page = new double[h * w];
    Array.Fill(page, 255.0);
    for (int r = 0; r <= rows; r++) Fill(Math.Min(h - 2, r * (h - 2) / rows), 2, 0, w, 0);
    for (int c = 0; c <= cols; c++) Fill(0, h, Math.Min(w - 2, c * (w - 2) / cols), 2, 0);
    int ch = (h - 2) / rows, cw = (w - 2) / cols;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            Fill(r * (h - 2) / rows + ch / 3, Math.Max(2, ch / 4), c * (w - 2) / cols + cw / 5, cw * (2 + (r * cols + c) % 3) / 6, 40);

    double[] mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    float[] x = new float[3 * Size * Size];
    for (int k = 0; k < 3; k++)
        for (int row = 0; row < h; row++)
            for (int col = 0; col < w; col++)
                x[(k * Size + row) * Size + col] = (float)((page[row * w + col] / 255.0 - mean[k]) / std[k]);
    return x;

    void Fill(int y, int height, int x, int width, double value)
    {
        for (int row = y; row < Math.Min(y + height, h); row++)
            for (int col = x; col < Math.Min(x + width, w); col++) page[row * w + col] = value;
    }
}
