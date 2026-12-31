using System.IO.Compression;
using System.Runtime.InteropServices;
using Google.Protobuf;
using Onnx;

namespace Sdcb.SimdOnnx.Tools;

/// <summary>Reads, builds and writes ONNX files; the counterpart of Python's <c>onnx.helper</c>, with the same field choices.</summary>
public static class OnnxFile
{
    public static ModelProto Load(string path) => Parse(File.ReadAllBytes(path));

    public static ModelProto Parse(byte[] bytes)
    {
        // weights can exceed protobuf's default size limit
        using var input = CodedInputStream.CreateWithLimits(new MemoryStream(bytes), int.MaxValue, 100);
        return ModelProto.Parser.ParseFrom(input);
    }

    public static void Save(ModelProto model, string path) => File.WriteAllBytes(path, model.ToByteArray());

    public static ModelProto Model(GraphProto graph, int opset = 13, int irVersion = 8) => new()
    {
        IrVersion = irVersion,
        Graph = graph,
        OpsetImport = { new OperatorSetIdProto { Domain = "", Version = opset } },
    };

    public static GraphProto Graph(string name, NodeProto[] nodes, ValueInfoProto[] inputs, ValueInfoProto[] outputs, params TensorProto[] initializers) =>
        new() { Name = name, Node = { nodes }, Input = { inputs }, Output = { outputs }, Initializer = { initializers } };

    /// <summary>A node; attribute values are <see cref="long"/> or <c>long[]</c>.</summary>
    public static NodeProto Node(string op, string[] inputs, string[] outputs, params (string Name, object Value)[] attributes)
    {
        var node = new NodeProto { OpType = op, Input = { inputs }, Output = { outputs } };
        foreach (var (name, value) in attributes.OrderBy(a => a.Name, StringComparer.Ordinal))
            node.Attribute.Add(value switch
            {
                long i => new AttributeProto { Name = name, I = i, Type = AttributeProto.Types.AttributeType.Int },
                long[] v => new AttributeProto { Name = name, Ints = { v }, Type = AttributeProto.Types.AttributeType.Ints },
                _ => throw new ArgumentException($"Attribute '{name}': unsupported type {value.GetType()}."),
            });
        return node;
    }

    /// <summary>A float graph input / output. Dims are <see cref="int"/> or a symbolic name; null means an unknown shape.</summary>
    public static ValueInfoProto FloatValue(string name, object[]? dims)
    {
        var tensor = new TypeProto.Types.Tensor { ElemType = (int)TensorProto.Types.DataType.Float };
        if (dims is not null)
        {
            tensor.Shape = new TensorShapeProto();
            foreach (object d in dims)
                tensor.Shape.Dim.Add(d is string s
                    ? new TensorShapeProto.Types.Dimension { DimParam = s }
                    : new TensorShapeProto.Types.Dimension { DimValue = (int)d });
        }
        return new ValueInfoProto { Name = name, Type = new TypeProto { TensorType = tensor } };
    }

    public static TensorProto Tensor(string name, float[] values, params long[] dims) =>
        Tensor(name, TensorProto.Types.DataType.Float, MemoryMarshal.AsBytes(values.AsSpan()), values.Length, dims);

    public static TensorProto Tensor(string name, long[] values, params long[] dims) =>
        Tensor(name, TensorProto.Types.DataType.Int64, MemoryMarshal.AsBytes(values.AsSpan()), values.Length, dims);

    private static TensorProto Tensor(string name, TensorProto.Types.DataType type, ReadOnlySpan<byte> raw, int count, long[] dims)
    {
        if (dims.Aggregate(1L, (a, b) => a * b) != count)
            throw new ArgumentException($"Tensor '{name}': {count} values for dims [{string.Join(",", dims)}].");
        return new TensorProto { Name = name, DataType = (int)type, Dims = { dims }, RawData = ByteString.CopyFrom(raw) };
    }

    public static byte[] ReadGzip(string path)
    {
        using var gzip = new GZipStream(File.OpenRead(path), CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        return bytes.ToArray();
    }

    /// <summary>
    /// Checks a fixture model (ONNX Runtime has to load it) and writes it gzip'ed. A file that already holds the same
    /// model is left alone, since compressed bytes differ between zlib builds.
    /// </summary>
    public static void WriteFixture(ModelProto model, string path)
    {
        byte[] bytes = model.ToByteArray();
        using (OrtRunner.Open(bytes)) { }
        if (File.Exists(path) && ReadGzip(path).AsSpan().SequenceEqual(bytes))
        {
            Console.WriteLine($"unchanged {path}");
            return;
        }
        using (var gzip = new GZipStream(File.Create(path), CompressionLevel.SmallestSize)) gzip.Write(bytes);
        Console.WriteLine($"wrote {path}");
    }
}
