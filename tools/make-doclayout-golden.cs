// ONNX Runtime golden for RawModelTests.DocLayoutV3_* (dev-time; the output is committed).
//
// usage: dotnet tools/make-doclayout-golden.cs   (after tools/fetch-paddle-models.*)
//
// Runs the raw PP-DocLayoutV3 export (artifacts/cache/paddle-raw) on a synthetic 800x800 page (ToolKit/DocLayoutPage.cs)
// with graph optimisations off and writes the best detections ([class, score, x1, y1, x2, y2] plus each one's 200x200
// binary mask, bit-packed and base64-encoded) to tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout.json.
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

const int Rows = 12;
using var session = OrtRunner.Open(Script.PaddleModel("PP-DocLayoutV3"));
FloatTensor[] outputs = session.Run(DocLayoutPage.Inputs());
FloatTensor det = outputs[0], count = outputs[1], masks = outputs[2];
int columns = det.Dims[^1], maskSize = masks.Values.Length / masks.Dims[0];
var rows = Enumerable.Range(0, Rows).Select(r => new (string, object)[]
{
    ("det", det.Values[(r * columns)..(r * columns + 6)]),
    ("mask", Convert.ToBase64String(PackBits(masks.Values.AsSpan(r * maskSize, maskSize)))),
}).ToArray();
(string, object)[] result = [("model", "PP-DocLayoutV3"), ("count", (int)count.Values[0]), ("rows", rows)];
Console.WriteLine($"scores [{string.Join(", ", Enumerable.Range(0, Rows).Select(r => PyJson.Round(det.Values[r * columns + 1], 4)))}]");
Script.WriteText(Path.Combine(Script.Root, "tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout.json"), PyJson.Dump(result, indent: 1) + "\n");

// Most significant bit first, as numpy.packbits.
static byte[] PackBits(ReadOnlySpan<float> mask)
{
    byte[] bits = new byte[(mask.Length + 7) / 8];
    for (int i = 0; i < mask.Length; i++)
        if (mask[i] > 0.5f) bits[i / 8] |= (byte)(0x80 >> (i % 8));
    return bits;
}
