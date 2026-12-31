// ONNX Runtime reference for multi-input models (bench `--micro multi`).
//
// usage: dotnet tools/ort_ref_multi.cs <model.onnx> <out_dir> <shape0;shape1;..> [image]
//
// Writes in<k>.f32 per graph input and ref.f32 (ORT CPU, graph optimizations off). With an image
// (PNG, JPEG, ...) the first rank-4 3-channel input gets it as RGB in [0,1] resized to its shape
// (bilinear), and every other 3-channel input a box-filtered thumbnail (DocGainNet's image / thumb
// pair); otherwise inputs are seeded random values in [0,1].
#:project ToolKit/ToolKit.csproj
#:package SkiaSharp@4.159.0
#:package SkiaSharp.NativeAssets.Linux.NoDependencies@4.159.0
using Sdcb.SimdOnnx.Tools;
using SkiaSharp;

string output = args[1];
int[][] shapes = [.. args[2].Split(';').Select(s => s.Split('x').Select(int.Parse).ToArray())];
Directory.CreateDirectory(output);
var random = new Random(1);
var (rgb, width, height) = args.Length > 3 ? ReadRgb(args[3]) : ([], 0, 0);
using var session = OrtRunner.Open(args[0]);
var inputs = new (string, float[], int[])[shapes.Length];
for (int k = 0; k < shapes.Length; k++)
{
    int[] d = shapes[k];
    float[] x;
    if (rgb.Length != 0 && d.Length == 4 && d[1] == 3)
    {
        byte[] image = k == 0 ? PillowResize.Bilinear(rgb, width, height, d[3], d[2]) : PillowResize.Box(rgb, width, height, d[3], d[2]);
        int plane = d[2] * d[3];
        x = new float[3 * plane];
        for (int i = 0; i < x.Length; i++) x[i] = image[i % plane * 3 + i / plane] / 255f;
    }
    else
    {
        x = Script.Normal(random, d.Aggregate(1, (a, b) => a * b), 0.5, 0.2);
        for (int i = 0; i < x.Length; i++) x[i] = Math.Clamp(x[i], 0, 1);
    }
    Script.WriteFloats(Path.Combine(output, $"in{k}.f32"), x);
    inputs[k] = (session.InputNames[k], x, d);
}
FloatTensor y = session.Run(inputs)[0];
Console.WriteLine($"ort output ({string.Join(", ", y.Dims)}) {y.Type}");
Script.WriteFloats(Path.Combine(output, "ref.f32"), y.Values);

static (byte[] Rgb, int Width, int Height) ReadRgb(string path)
{
    using var codec = SKCodec.Create(path) ?? throw new InvalidDataException($"Cannot read image {path}.");
    using var bitmap = SKBitmap.Decode(codec, new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul));
    ReadOnlySpan<byte> rgba = bitmap.GetPixelSpan();
    byte[] rgb = new byte[bitmap.Width * bitmap.Height * 3];
    for (int i = 0; i < rgb.Length; i++) rgb[i] = rgba[i / 3 * 4 + i % 3];
    return (rgb, bitmap.Width, bitmap.Height);
}
