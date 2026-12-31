// ONNX Runtime reference for the bench harness (debug aid).
//
// usage: dotnet tools/ort_ref.cs <model.onnx> <input.f32> <NxCxHxW> <out.f32> [tensor_name cut_model.onnx]
//
// Runs the model (or, with tensor_name, the sub-graph that ends at that tensor, saved to
// cut_model.onnx so the bench can run the same cut) on the raw float32 input and writes the
// output as raw float32.
#:project ToolKit/ToolKit.csproj
using Onnx;
using Sdcb.SimdOnnx.Tools;

string path = args[0];
int[] dims = [.. args[2].Split('x').Select(int.Parse)];
float[] x = Script.ReadFloats(args[1]);
if (args.Length > 5)
{
    ModelProto model = OnnxFile.Load(path);
    // shape inference is not needed by ORT for the extra output: declare it untyped
    model.Graph.Output.Clear();
    model.Graph.Output.Add(new ValueInfoProto { Name = args[4] });
    OnnxFile.Save(model, path = args[5]);
}
using var session = OrtRunner.Open(path);
FloatTensor y = session.Run((session.InputNames[0], x, dims))[0];
Console.WriteLine($"ort output ({string.Join(", ", y.Dims)}) {y.Type}");
Script.WriteFloats(args[3], y.Values);
