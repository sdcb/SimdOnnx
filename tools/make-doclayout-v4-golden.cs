// ONNX Runtime golden for RawModelTests.DocLayoutV4_* (dev-time; the output is committed).
//
// usage: dotnet tools/make-doclayout-v4-golden.cs   (after tools/fetch-paddle-models.*)
//
// Runs the raw PP-DocLayoutV4 export (artifacts/cache/paddle-raw) on the synthetic 800x800 page of
// make-doclayout-golden.cs with graph optimisations off and writes the best detections
// ([class, score, x1, y1, ..., x4, y4] quads), their query indices, the two reading-order relation
// matrices restricted to those queries, and the page deformation parameters to
// tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout-v4.json.
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

const int Rows = 12;
using var session = OrtRunner.Open(Script.PaddleModel("PP-DocLayoutV4"));
FloatTensor[] outputs = session.Run(DocLayoutPage.Inputs());
FloatTensor det = outputs[0], count = outputs[1], queries = outputs[2], rel = outputs[3], roor = outputs[4], warp = outputs[5];
float[][] rows = [.. det.Values.Chunk(det.Dims[^1]).Take(Rows)];
int[] q = [.. queries.Values.Take(Rows).Select(v => (int)v)];
(string, object)[] result =
[
    ("model", "PP-DocLayoutV4"), ("count", (int)count.Values[0]), ("rows", rows), ("qi", q),
    ("rel", Relation(rel)), ("roor", Relation(roor)), ("warp", warp.Values[..warp.Dims[^1]]),
];
Console.WriteLine($"scores [{string.Join(", ", rows.Select(r => PyJson.Round(r[1], 4)))}]");
Script.WriteText(Path.Combine(Script.Root, "tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout-v4.json"), PyJson.Dump(result, indent: 1) + "\n");

float[][] Relation(FloatTensor t) => [.. q.Select(a => q.Select(b => t.Values[a * t.Dims[^1] + b]).ToArray())];
