using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Sdcb.SimdOnnx.Tools;

/// <summary>A dense tensor as floats, whatever its element type was in the model.</summary>
public sealed record FloatTensor(string Type, int[] Dims, float[] Values)
{
    /// <summary>Index of the largest value of every row (last dimension).</summary>
    public int[] ArgMaxRows()
    {
        int columns = Dims[^1];
        int[] best = new int[Values.Length / columns];
        for (int r = 0; r < best.Length; r++) best[r] = IndexOfMax(Values.AsSpan(r * columns, columns));
        return best;

        static int IndexOfMax(ReadOnlySpan<float> row)
        {
            int best = 0;
            for (int i = 1; i < row.Length; i++)
                if (row[i] > row[best]) best = i;
            return best;
        }
    }
}

/// <summary>ONNX Runtime as the reference engine: CPU, graph optimizations off.</summary>
public static class OrtRunner
{
    public static InferenceSession Open(byte[] model) => new(model, Options());
    public static InferenceSession Open(string path) => new(path, Options());

    private static SessionOptions Options() => new()
    {
        GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL,
        LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
    };

    /// <summary>Runs the model on float inputs and returns every output in graph order.</summary>
    public static FloatTensor[] Run(this InferenceSession session, params (string Name, float[] Values, int[] Dims)[] inputs)
    {
        OrtValue[] values = [.. inputs.Select(i => OrtValue.CreateTensorValueFromMemory(i.Values, [.. i.Dims.Select(d => (long)d)]))];
        try
        {
            using var options = new RunOptions();
            using var outputs = session.Run(options, [.. inputs.Select(i => i.Name)], values, session.OutputNames);
            return [.. outputs.Select(Read)];
        }
        finally { foreach (OrtValue v in values) v.Dispose(); }
    }

    private static FloatTensor Read(OrtValue value)
    {
        OrtTensorTypeAndShapeInfo info = value.GetTensorTypeAndShape();
        float[] data = info.ElementDataType switch
        {
            TensorElementType.Float => value.GetTensorDataAsSpan<float>().ToArray(),
            TensorElementType.Double => Convert<double>(value, v => (float)v),
            TensorElementType.Float16 => Convert<Half>(value, v => (float)v),
            TensorElementType.Int64 => Convert<long>(value, v => v),
            TensorElementType.Int32 => Convert<int>(value, v => v),
            TensorElementType.UInt8 or TensorElementType.Bool => Convert<byte>(value, v => v),
            TensorElementType.Int8 => Convert<sbyte>(value, v => v),
            var other => throw new NotSupportedException($"Output type {other}."),
        };
        return new FloatTensor(info.ElementDataType.ToString().ToLowerInvariant(), [.. info.Shape.Select(d => checked((int)d))], data);
    }

    private static float[] Convert<T>(OrtValue value, Func<T, float> convert) where T : unmanaged
    {
        ReadOnlySpan<T> source = MemoryMarshal.Cast<byte, T>(value.GetTensorMutableRawData());
        float[] result = new float[source.Length];
        for (int i = 0; i < result.Length; i++) result[i] = convert(source[i]);
        return result;
    }
}
