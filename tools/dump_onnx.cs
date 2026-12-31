// Prints the nodes of an ONNX model: inputs (constants as their shape, small ones with values), outputs, attributes.
// usage: dotnet tools/dump_onnx.cs <model.onnx> [first last]
#:project ToolKit/ToolKit.csproj
using System.Runtime.InteropServices;
using Onnx;
using Sdcb.SimdOnnx.Tools;
using AttributeType = Onnx.AttributeProto.Types.AttributeType;
using DataType = Onnx.TensorProto.Types.DataType;

GraphProto graph = OnnxFile.Load(args[0]).Graph;
var (first, last) = args.Length > 2 ? (int.Parse(args[1]), int.Parse(args[2])) : (0, int.MaxValue);
Dictionary<string, TensorProto> constants = [];
foreach (NodeProto n in graph.Node)
    if (n.OpType == "Constant" && n.Attribute[0].T is { } t) constants[n.Output[0]] = t;
foreach (TensorProto t in graph.Initializer) constants[t.Name] = t;

for (int i = first; i <= last && i < graph.Node.Count; i++)
{
    NodeProto n = graph.Node[i];
    if (n.OpType == "Constant") continue;
    string attributes = n.Attribute.Count == 0 ? "" : $"{{{string.Join(", ", n.Attribute.Select(a => $"'{a.Name}': {Attribute(a)}"))}}}";
    Console.WriteLine($"{i} {n.OpType} {List(n.Input.Select(Input))} -> {List(n.Output.Select(o => $"'{Tail(o)}'"))} {attributes}");
}

string Input(string name) => constants.TryGetValue(name, out TensorProto? t) ? $"'{Constant(t)}'" : $"'{Tail(name)}'";

static string Tail(string name) => name.Length > 16 ? name[^16..] : name;

static string List(IEnumerable<string> items) => $"[{string.Join(", ", items)}]";

static string Constant(TensorProto t)
{
    string shape = "C" + List(t.Dims.Select(d => d.ToString()));
    return t.Dims.Aggregate(1L, (a, b) => a * b) <= 4 && Values(t) is { } values ? $"{shape}={List(values)}" : shape;
}

static IEnumerable<string>? Values(TensorProto t) => (DataType)t.DataType switch
{
    DataType.Float => Raw<float>(t, t.FloatData).Select(v => PyJson.Float(v)),
    DataType.Double => Raw<double>(t, t.DoubleData).Select(PyJson.Float),
    DataType.Int64 => Raw<long>(t, t.Int64Data).Select(v => v.ToString()),
    DataType.Int32 => Raw<int>(t, t.Int32Data).Select(v => v.ToString()),
    DataType.Bool => t.HasRawData ? t.RawData.Select(v => v != 0 ? "True" : "False") : t.Int32Data.Select(v => v != 0 ? "True" : "False"),
    _ => null,
};

static IEnumerable<T> Raw<T>(TensorProto t, IEnumerable<T> typed) where T : unmanaged =>
    t.HasRawData ? MemoryMarshal.Cast<byte, T>(t.RawData.Span).ToArray() : typed;

static string Attribute(AttributeProto a) => a.Type switch
{
    AttributeType.Int => a.I.ToString(),
    AttributeType.Float => PyJson.Float(a.F),
    AttributeType.String => $"'{a.S.ToStringUtf8()}'",
    AttributeType.Ints => List(a.Ints.Select(v => v.ToString())),
    AttributeType.Floats => List(a.Floats.Select(v => PyJson.Float(v))),
    AttributeType.Strings => List(a.Strings.Select(v => $"'{v.ToStringUtf8()}'")),
    AttributeType.Tensor => Constant(a.T),
    AttributeType.Graph => $"<graph {a.G.Name}: {a.G.Node.Count} nodes>",
    _ => $"<{a.Type}>",
};
