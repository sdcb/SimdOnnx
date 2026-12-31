// Bisect helper: prints (index, op, first output name) of every node.
// usage: dotnet tools/list_outputs.cs <model.onnx> [start] [end]
#:project ToolKit/ToolKit.csproj
using Sdcb.SimdOnnx.Tools;

var nodes = OnnxFile.Load(args[0]).Graph.Node;
int start = args.Length > 1 ? int.Parse(args[1]) : 0;
int end = Math.Min(args.Length > 2 ? int.Parse(args[2]) : nodes.Count, nodes.Count);
for (int i = start; i < end; i++) Console.WriteLine($"{i} {nodes[i].OpType} {nodes[i].Output[0]}");
