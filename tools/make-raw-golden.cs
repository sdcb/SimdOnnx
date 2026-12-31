// ONNX Runtime goldens for RawModelTests (dev-time; the output is committed).
//
// usage: dotnet tools/make-raw-golden.cs   (after tools/fetch-paddle-models.*)
//
// Runs each raw PaddlePaddle export in artifacts/cache/paddle-raw on a deterministic input (the same formula
// RawModelTests computes) with graph optimisations off, and writes sampled outputs (every `stride`-th value)
// plus per-row argmax for sequence heads to tests/Sdcb.SimdOnnx.Tests/RawModels/golden.json.
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

(string Model, int[] Shape, int Stride)[] cases =
[
    ("PP-LCNet_x0_25_textline_ori", [1, 3, 80, 160], 1),
    ("PP-LCNet_x1_0_doc_ori", [1, 3, 224, 224], 1),
    ("PP-LCNet_x1_0_table_cls", [2, 3, 224, 224], 1),
    ("en_PP-OCRv5_mobile_rec", [1, 3, 48, 320], 37),
    ("en_PP-OCRv5_mobile_rec", [2, 3, 48, 200], 37),
    ("PP-OCRv4_mobile_seal_det", [1, 3, 256, 384], 97),
    ("PP-OCRv4_mobile_seal_det", [1, 3, 320, 320], 97),
];
List<object> results = [];
foreach (var (model, shape, stride) in cases)
{
    using var session = OrtRunner.Open(Script.PaddleModel(model));
    FloatTensor y = session.Run((session.InputNames[0], Input(shape), shape))[0];
    (string, object)[] result =
    [
        ("model", model), ("input", shape), ("output", y.Dims), ("stride", stride),
        ("values", y.Values.Where((_, i) => i % stride == 0)),
    ];
    results.Add(y.Dims.Length == 3 ? [.. result, ("argmax", y.ArgMaxRows())] : result);
    Console.WriteLine($"{model} [{string.Join(", ", shape)}] -> [{string.Join(", ", y.Dims)}]");
}
Script.WriteText(Path.Combine(Script.Root, "tests/Sdcb.SimdOnnx.Tests/RawModels/golden.json"), PyJson.Dump(results, indent: 1) + "\n");

static float[] Input(int[] shape)
{
    float[] x = new float[shape.Aggregate(1, (a, b) => a * b)];
    for (long i = 0; i < x.Length; i++) x[i] = (float)(Math.Sin(i * 0.013) * 0.6 + (i * 7919 % 1000 / 1000.0 - 0.5) * 0.8);
    return x;
}
