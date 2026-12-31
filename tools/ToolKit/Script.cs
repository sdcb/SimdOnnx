using System.Runtime.InteropServices;

namespace Sdcb.SimdOnnx.Tools;

public static class Script
{
    /// <summary>The repository root of a single-file script that lives one folder below it.</summary>
    public static string Root { get; } = Path.GetDirectoryName((string)(AppContext.GetData("EntryPointFileDirectoryPath")
        ?? throw new InvalidOperationException("Run the script with `dotnet <file>.cs`.")))!;

    public static string PaddleModel(string name)
    {
        string path = Path.Combine(Root, "artifacts", "cache", "paddle-raw", name + ".onnx");
        return File.Exists(path) ? path : throw new FileNotFoundException("Run tools/fetch-paddle-models first.", path);
    }

    /// <summary>Writes a committed text file (UTF-8, LF).</summary>
    public static void WriteText(string path, string text)
    {
        File.WriteAllText(path, text);
        Console.WriteLine($"wrote {path}");
    }

    public static void WriteFloats(string path, float[] values) => File.WriteAllBytes(path, MemoryMarshal.AsBytes(values.AsSpan()));

    public static float[] ReadFloats(string path) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray();

    /// <summary>Normally distributed values (Box-Muller), the same for every run of a seeded <paramref name="random"/>.</summary>
    public static float[] Normal(Random random, int count, double mean, double deviation)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = (float)(mean + deviation * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        return values;
    }
}
