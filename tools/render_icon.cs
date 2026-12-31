// Renders assets/icon.png (1024/256/128) from the same geometry as assets/icon.svg.
// usage: dotnet tools/render_icon.cs [out_dir]
#:project ToolKit/ToolKit.csproj
#:package SkiaSharp@4.159.0
#:package SkiaSharp.NativeAssets.Linux.NoDependencies@4.159.0
using Sdcb.SimdOnnx.Tools;
using SkiaSharp;

SKColor dark = new(31, 53, 224), light = new(140, 144, 245);
string output = args.Length > 0 ? args[0] : Path.Combine(Script.Root, "assets");
Directory.CreateDirectory(output);
foreach (var (size, name) in new[] { (1024, "icon.png"), (256, "icon-256.png"), (128, "icon-128.png") })
{
    // supersampled 4x, then averaged: smoother than the rasterizer's own coverage at 128 px
    using var large = new SKBitmap(size * 4, size * 4, SKColorType.Rgba8888, SKAlphaType.Premul);
    using (var canvas = new SKCanvas(large))
    {
        canvas.Clear(SKColors.Transparent);
        canvas.Scale(size * 4 / 1024f);
        Draw(canvas);
    }
    using SKBitmap half = Half(large), icon = Half(half);
    using SKData png = icon.Encode(SKEncodedImageFormat.Png, 100);
    string path = Path.Combine(output, name);
    File.WriteAllBytes(path, png.ToArray());
    Console.WriteLine(path);
}

static SKBitmap Half(SKBitmap source) =>
    source.Resize(source.Info.WithSize(source.Width / 2, source.Height / 2), new SKSamplingOptions(SKFilterMode.Linear));

void Draw(SKCanvas canvas)
{
    using var fill = new SKPaint { IsAntialias = true };
    using var stroke = new SKPaint { IsAntialias = true, Style = SKPaintStyle.Stroke };
    canvas.RotateDegrees(-10, 512, 512);
    // pins (drawn first; the chip stroke covers their inner ends)
    fill.Color = light;
    foreach (int y in new[] { 327, 437, 547, 657 })
        foreach (int x in new[] { 120, 792 }) canvas.DrawRoundRect(x, y, 112, 40, 20, 20, fill);
    // chip body
    fill.Color = SKColors.White;
    canvas.DrawRoundRect(240, 240, 544, 544, 68, 68, fill);
    (stroke.Color, stroke.StrokeWidth) = (dark, 56);
    canvas.DrawRoundRect(240, 240, 544, 544, 68, 68, stroke);
    // compute graph: 1 -> 2 -> 1
    SKPoint a = new(342, 512), b = new(457, 402), c = new(457, 622), d = new(572, 512);
    (stroke.Color, stroke.StrokeWidth) = (light, 26);
    foreach (var (from, to) in new[] { (a, b), (a, c), (b, d), (c, d) }) canvas.DrawLine(from, to, stroke);
    fill.Color = dark;
    foreach (SKPoint node in new[] { a, b, c, d }) canvas.DrawCircle(node, 40, fill);
    // SIMD lanes
    foreach (int y in new[] { 353, 443, 533, 623 }) canvas.DrawRoundRect(647, y, 90, 48, 24, 24, fill);
}
