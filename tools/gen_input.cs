// Writes normalized NCHW float32 det inputs (det_HxW.f32) from a document image: BGR, /255, ImageNet mean/std.
// usage: dotnet tools/gen_input.cs <image> <out_dir>
#:project ToolKit/ToolKit.csproj
#:package SkiaSharp@4.159.0
#:package SkiaSharp.NativeAssets.Linux.NoDependencies@4.159.0
using Sdcb.SimdOnnx.Tools;
using SkiaSharp;

using var codec = SKCodec.Create(args[0]) ?? throw new InvalidDataException($"Cannot read image {args[0]}.");
using var bitmap = SKBitmap.Decode(codec, new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul));
int w = bitmap.Width, h = bitmap.Height;
byte[] rgb = new byte[w * h * 3];
ReadOnlySpan<byte> rgba = bitmap.GetPixelSpan();
for (int i = 0; i < rgb.Length; i++) rgb[i] = rgba[i / 3 * 4 + i % 3];

float[] mean = [0.485f, 0.456f, 0.406f], std = [0.229f, 0.224f, 0.225f];
foreach (int limit in new[] { 960, 1600 })
{
    double scale = (double)limit / Math.Max(w, h);
    int width = Math.Max(32, (int)Math.Round(w * scale / 32) * 32), height = Math.Max(32, (int)Math.Round(h * scale / 32) * 32);
    byte[] image = PillowResize.Bilinear(rgb, w, h, width, height);
    int plane = width * height;
    float[] x = new float[3 * plane];
    for (int c = 0; c < 3; c++)   // B, G, R planes
        for (int i = 0; i < plane; i++) x[c * plane + i] = (image[i * 3 + 2 - c] / 255f - mean[c]) / std[c];
    string path = $"{args[1]}/det_{height}x{width}.f32";
    Script.WriteFloats(path, x);
    Console.WriteLine(path);
}
