// Builds a single-Conv ONNX model (seeded random weights) for kernel bisecting.
// usage: dotnet tools/make_conv.cs out.onnx ic oc h w [k] [group] [stride]
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

int[] n = [.. args.Skip(1).Select(int.Parse)];
var (ic, oc, h, w) = (n[0], n[1], n[2], n[3]);
int k = n.Length > 4 ? n[4] : 1, group = n.Length > 5 ? n[5] : 1, stride = n.Length > 6 ? n[6] : 1;
var random = new Random(1);
float[] weights = Script.Normal(random, oc * (ic / group) * k * k, 0, 0.3), bias = Script.Normal(random, oc, 0, 0.1);
long pad = k / 2;
OnnxFile.Save(OnnxFile.Model(OnnxFile.Graph("conv",
    [OnnxFile.Node("Conv", ["x", "W", "B"], ["y"], ("kernel_shape", new long[] { k, k }), ("pads", new[] { pad, pad, pad, pad }),
        ("group", (long)group), ("strides", new long[] { stride, stride }))],
    [OnnxFile.FloatValue("x", [1, ic, h, w])],
    [OnnxFile.FloatValue("y", null)],
    OnnxFile.Tensor("W", weights, oc, ic / group, k, k), OnnxFile.Tensor("B", bias, oc))), args[0]);
