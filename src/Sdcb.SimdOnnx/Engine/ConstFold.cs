using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

/// <summary>A compile-time constant tensor (values as doubles: int64 shape math and float data alike).</summary>
internal sealed class ConstTensor(int[] shape, double[] data, int dtype)
{
    public int[] Shape { get; } = shape;
    public double[] Data { get; } = data;
    /// <summary>ONNX element type (1 float, 7 int64, 9 bool, ...).</summary>
    public int DType { get; } = dtype;
    public int Count => Data.Length;
    public bool IsFloat => ConstFold.IsFloatType(DType);
    public long[] Longs => Array.ConvertAll(Data, ToLong);

    /// <summary>
    /// double → int64, saturating at the int64 range (NaN → 0). Integer constants are folded as doubles, so INT64_MAX
    /// (a common Slice end) arrives as 2^63; a plain cast of that is platform-dependent (.NET 9+ saturates, .NET
    /// Framework x64 gives long.MinValue).
    /// </summary>
    public static long ToLong(double d) =>
        double.IsNaN(d) ? 0 : d >= 9223372036854775807.0 ? long.MaxValue : d <= -9223372036854775808.0 ? long.MinValue : (long)d;
}

/// <summary>
/// Constant folding at compile time: every node whose inputs are all constants (initializers, Constant nodes,
/// shape values of the concrete input shape, or earlier folded results) is evaluated here instead of being
/// emitted. That covers the shape arithmetic exporters write around dynamic dims (Shape → Gather → Mul →
/// Concat → Reshape, Range / ConstantOfShape / Expand / Where for masks and positions) and float subgraphs
/// over weights (paddle2onnx scale / bias math).
/// </summary>
internal static class ConstFold
{
    /// <summary>Ops the folder evaluates (when all of their inputs are constant).</summary>
    public static readonly HashSet<string> Ops = new(StringComparer.Ordinal)
    {
        "Identity", "Squeeze", "Unsqueeze", "Reshape", "Flatten", "Concat", "Slice", "Gather", "Transpose",
        "Expand", "Tile", "ConstantOfShape", "Range", "Cast", "Add", "Sub", "Mul", "Div", "Mod", "Pow", "Min",
        "Max", "Sum", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "And", "Or", "Xor", "Not",
        "Neg", "Abs", "Floor", "Ceil", "Round", "Sqrt", "Reciprocal", "Exp", "Log", "Sign", "Where",
        "ReduceProd", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceMean", "Split", "Dropout", "Clip",
        "Relu", "Sigmoid", "Tanh", "NonZero", "ScatterND", "GatherElements", "GatherND", "Size", "CumSum",
        "ArgMax", "ArgMin", "EyeLike",
    };

    /// <summary>Largest broadcast result folded (elements); bigger expansions of smaller constants stay
    /// runtime ops (see GraphCompiler.FoldWouldExpand).</summary>
    public const long MaxElements = 1 << 20;

    /// <summary>An index into an axis of <paramref name="len"/>: negative wraps once, out of range clamps, as the
    /// runtime kernels do (docs/decisions.md, runtime index ops), so folded and run-time results agree.</summary>
    private static int Idx(double v, int len)
    {
        long i = ConstTensor.ToLong(v);
        if (i < 0) i += len;
        return (int)(i < 0 ? 0 : i >= len ? Math.Max(0, len - 1) : i);
    }

    public static bool IsFloatType(int dt) => dt is OnnxTensorData.TypeFloat or OnnxTensorData.TypeFloat16 or OnnxTensorData.TypeDouble;

    /// <summary>Evaluates <paramref name="n"/> over constant inputs (null entries: absent optional inputs).</summary>
    public static ConstTensor[] Eval(OnnxNodeData n, ConstTensor?[] x, int opset)
    {
        ConstTensor In(int i) => i < x.Length && x[i] is { } t ? t
            : throw new InvalidDataException($"{n.OpType} '{n.Name}': input {i} missing.");
        long[]? IntsArg(int i, string attr)
        {
            if (i < x.Length && x[i] is { } t) return t.Longs;
            return n.Attr(attr) is not null ? n.IntsAttr(attr) : null;
        }
        switch (n.OpType)
        {
            case "Identity" or "Dropout":
                return [In(0)];
            case "Squeeze":
            {
                ConstTensor t = In(0);
                long[]? axes = IntsArg(1, "axes");
                int r = t.Shape.Length;
                int[] shape = axes is null || axes.Length == 0
                    ? t.Shape.Where(d => d != 1).ToArray()
                    : t.Shape.Where((d, i) => !axes.Any(a => Norm(a, r) == i)).ToArray();
                return [new(shape, t.Data, t.DType)];
            }
            case "Unsqueeze":
            {
                ConstTensor t = In(0);
                long[] axes = IntsArg(1, "axes") ?? throw new InvalidDataException($"Unsqueeze '{n.Name}': no axes.");
                int r = t.Shape.Length + axes.Length;
                var norm = axes.Select(a => Norm(a, r)).ToHashSetCompat();
                int[] shape = new int[r];
                for (int i = 0, k = 0; i < r; i++) shape[i] = norm.Contains(i) ? 1 : t.Shape[k++];
                return [new(shape, t.Data, t.DType)];
            }
            case "Reshape":
            {
                ConstTensor t = In(0);
                int[] shape = GraphCompiler.ResolveReshapeShape(t.Shape, In(1).Longs, n.IntAttr("allowzero") == 1, t.Count);
                return [new(shape, t.Data, t.DType)];
            }
            case "Flatten":
            {
                ConstTensor t = In(0);
                int axis = Norm(n.IntAttr("axis", 1), t.Shape.Length + 1);
                int a = t.Shape.Take(axis).Aggregate(1, (p, d) => p * d);
                return [new([a, t.Count / Math.Max(a, 1)], t.Data, t.DType)];
            }
            case "Concat":
            {
                var ts = Enumerable.Range(0, x.Length).Where(i => x[i] is not null).Select(In).Where(t => t.Count > 0 || t.Shape.Length > 0).ToArray();
                int r = ts[0].Shape.Length, axis = Norm(n.IntAttr("axis"), r);
                int[] shape = (int[])ts[0].Shape.Clone();
                shape[axis] = ts.Sum(t => t.Shape[axis]);
                int outer = shape.Take(axis).Aggregate(1, (p, d) => p * d);
                int inner = shape.Skip(axis + 1).Aggregate(1, (p, d) => p * d);
                var data = new double[shape.Aggregate(1, (p, d) => p * d)];
                int o = 0;
                for (int b = 0; b < outer; b++)
                    foreach (ConstTensor t in ts)
                    {
                        int len = t.Shape[axis] * inner;
                        Array.Copy(t.Data, b * len, data, o, len);
                        o += len;
                    }
                return [new(shape, data, ts[0].DType)];
            }
            case "Split":
            {
                ConstTensor t = In(0);
                int r = t.Shape.Length, axis = Norm(n.IntAttr("axis"), r);
                long[]? split = IntsArg(1, "split");
                int outs = n.Outputs.Count;
                int[] sizes = split is { Length: > 0 } ? split.Select(v => (int)v).ToArray()
                    : Enumerable.Range(0, outs).Select(i =>
                    {
                        int each = (t.Shape[axis] + outs - 1) / outs;
                        return Math.Max(0, Math.Min(each, t.Shape[axis] - i * each));
                    }).ToArray();
                var res = new ConstTensor[sizes.Length];
                int start = 0;
                for (int i = 0; i < sizes.Length; i++)
                {
                    res[i] = SliceAxis(t, axis, start, sizes[i]);
                    start += sizes[i];
                }
                return res;
            }
            case "Slice":
            {
                ConstTensor t = In(0);
                long[] starts = IntsArg(1, "starts")!;
                long[] ends = IntsArg(2, "ends")!;
                long[] axes = IntsArg(3, "axes") ?? Enumerable.Range(0, starts.Length).Select(i => (long)i).ToArray();
                long[] steps = IntsArg(4, "steps") ?? starts.Select(_ => 1L).ToArray();
                GraphCompiler.SliceRange(t.Shape, starts, ends, axes, steps, out int[] os, out int[] st, out _, out int[] sp);
                int r = t.Shape.Length;
                int[] fs = new int[r], fstep = Enumerable.Repeat(1, r).ToArray();
                for (int i = 0; i < axes.Length; i++) { int a = Norm(axes[i], r); fs[a] = st[i]; fstep[a] = sp[i]; }
                int[] inStr = Strides(t.Shape);
                var data = new double[os.Aggregate(1, (p, d) => p * d)];
                ForEachIndex(os, (e, c) =>
                {
                    int off = 0;
                    for (int d = 0; d < r; d++) off += (fs[d] + c[d] * fstep[d]) * inStr[d];
                    data[e] = t.Data[off];
                });
                return [new(os, data, t.DType)];
            }
            case "Gather":
            {
                ConstTensor t = In(0), idx = In(1);
                int r = t.Shape.Length, axis = Norm(n.IntAttr("axis"), r);
                int[] shape = [.. t.Shape.Take(axis), .. idx.Shape, .. t.Shape.Skip(axis + 1)];
                int outer = t.Shape.Take(axis).Aggregate(1, (p, d) => p * d);
                int inner = t.Shape.Skip(axis + 1).Aggregate(1, (p, d) => p * d);
                int dim = t.Shape[axis];
                var data = new double[shape.Aggregate(1, (p, d) => p * d)];
                int o = 0;
                for (int b = 0; b < outer; b++)
                    foreach (double iv in idx.Data)
                    {
                        Array.Copy(t.Data, (b * dim + Idx(iv, dim)) * inner, data, o, inner);
                        o += inner;
                    }
                return [new(shape, data, t.DType)];
            }
            case "GatherElements":
            {
                ConstTensor t = In(0), idx = In(1);
                int r = t.Shape.Length, axis = Norm(n.IntAttr("axis"), r);
                int[] st = Strides(t.Shape);
                var data = new double[idx.Count];
                ForEachIndex(idx.Shape, (e, c) =>
                {
                    int i = Idx(idx.Data[e], t.Shape[axis]);
                    int off = 0;
                    for (int d = 0; d < r; d++) off += (d == axis ? i : c[d]) * st[d];
                    data[e] = t.Data[off];
                });
                return [new(idx.Shape, data, t.DType)];
            }
            case "GatherND":
            {
                ConstTensor t = In(0), idx = In(1);
                int bd = (int)n.IntAttr("batch_dims");
                int k = idx.Shape[^1];
                int[] st = Strides(t.Shape);
                int inner = t.Shape.Skip(bd + k).Aggregate(1, (p, d) => p * d);
                int rows = idx.Count / Math.Max(k, 1);
                int batches = idx.Shape.Take(bd).Aggregate(1, (p, d) => p * d);
                int perBatch = batches == 0 ? 0 : rows / batches;
                int batchStride = t.Shape.Skip(bd).Aggregate(1, (p, d) => p * d);
                int[] shape = [.. idx.Shape.Take(idx.Shape.Length - 1), .. t.Shape.Skip(bd + k)];
                var data = new double[rows * inner];
                for (int row = 0; row < rows; row++)
                {
                    int off = row / perBatch * batchStride;
                    for (int j = 0; j < k; j++) off += Idx(idx.Data[row * k + j], t.Shape[bd + j]) * st[bd + j];
                    Array.Copy(t.Data, off, data, row * inner, inner);
                }
                return [new(shape, data, t.DType)];
            }
            case "ScatterND":
            {
                ConstTensor t = In(0), idx = In(1), upd = In(2);
                if (n.StringAttr("reduction", "none") != "none") throw new NotSupportedException($"ScatterND '{n.Name}': reduction.");
                int k = idx.Shape[^1];
                int[] st = Strides(t.Shape);
                int inner = t.Shape.Skip(k).Aggregate(1, (p, d) => p * d);
                int rows = idx.Count / Math.Max(k, 1);
                double[] data = (double[])t.Data.Clone();
                for (int row = 0; row < rows; row++)
                {
                    int off = 0;
                    for (int j = 0; j < k; j++) off += Idx(idx.Data[row * k + j], t.Shape[j]) * st[j];
                    Array.Copy(upd.Data, row * inner, data, off, inner);
                }
                return [new(t.Shape, data, t.DType)];
            }
            case "Transpose":
            {
                ConstTensor t = In(0);
                int r = t.Shape.Length;
                int[] perm = n.IntsAttr("perm").Select(v => (int)v).ToArray();
                if (perm.Length == 0) perm = Enumerable.Range(0, r).Reverse().ToArray();
                int[] shape = perm.Select(p => t.Shape[p]).ToArray();
                int[] inStr = Strides(t.Shape);
                var data = new double[t.Count];
                ForEachIndex(shape, (e, c) =>
                {
                    int off = 0;
                    for (int d = 0; d < r; d++) off += c[d] * inStr[perm[d]];
                    data[e] = t.Data[off];
                });
                return [new(shape, data, t.DType)];
            }
            case "Expand":
            {
                ConstTensor t = In(0);
                int[] target = In(1).Longs.Select(v => (int)v).ToArray();
                int[] shape = Broadcast(t.Shape, target);
                return [BroadcastTo(t, shape)];
            }
            case "Tile":
            {
                ConstTensor t = In(0);
                long[] reps = In(1).Longs;
                int r = t.Shape.Length;
                int[] shape = t.Shape.Select((d, i) => d * (int)reps[i]).ToArray();
                int[] inStr = Strides(t.Shape);
                var data = new double[shape.Aggregate(1, (p, d) => p * d)];
                ForEachIndex(shape, (e, c) =>
                {
                    int off = 0;
                    for (int d = 0; d < r; d++) off += c[d] % t.Shape[d] * inStr[d];
                    data[e] = t.Data[off];
                });
                return [new(shape, data, t.DType)];
            }
            case "ConstantOfShape":
            {
                int[] shape = In(0).Longs.Select(v => (int)v).ToArray();
                double v = 0; int dt = OnnxTensorData.TypeFloat;
                if (n.Attr("value")?.Tensor is { } vt)
                {
                    dt = vt.DataType;
                    v = IsFloatType(dt) ? vt.AsFloats()[0] : vt.AsInt64s()[0];
                }
                var data = new double[shape.Aggregate(1, (p, d) => p * d)];
                if (v != 0) Array.Fill(data, v);
                return [new(shape, data, dt)];
            }
            case "Range":
            {
                ConstTensor s = In(0), l = In(1), d = In(2);
                double start = s.Data[0], limit = l.Data[0], delta = d.Data[0];
                int count = Math.Max(0, (int)Math.Ceiling((limit - start) / delta));
                var data = new double[count];
                for (int i = 0; i < count; i++) data[i] = start + i * delta;
                return [new([count], data, s.DType)];
            }
            case "EyeLike":
            {
                ConstTensor t = In(0);
                if (t.Shape.Length != 2) throw new NotSupportedException($"EyeLike '{n.Name}' needs a 2-D input.");
                int rows = t.Shape[0], cols = t.Shape[1];
                long k = n.IntAttr("k");
                int dt = (int)n.IntAttr("dtype", t.DType);
                var data = new double[rows * cols];
                for (int i = 0; i < rows; i++)
                {
                    long j = i + k;
                    if (j >= 0 && j < cols) data[i * cols + j] = 1;
                }
                return [new([rows, cols], data, dt)];
            }
            case "Size":
                return [new([], [In(0).Count], OnnxTensorData.TypeInt64)];
            case "NonZero":
            {
                ConstTensor t = In(0);
                int r = t.Shape.Length;
                var hits = new List<int[]>();
                ForEachIndex(t.Shape, (e, c) => { if (t.Data[e] != 0) hits.Add((int[])c.Clone()); });
                var data = new double[r * hits.Count];
                for (int d = 0; d < r; d++)
                    for (int h = 0; h < hits.Count; h++) data[d * hits.Count + h] = hits[h][d];
                return [new([r, hits.Count], data, OnnxTensorData.TypeInt64)];
            }
            case "Cast":
            {
                ConstTensor t = In(0);
                int to = (int)n.IntAttr("to");
                double[] data = IsFloatType(to) ? t.Data
                    : to == OnnxTensorData.TypeBool ? t.Data.Select(v => v != 0 ? 1d : 0d).ToArray()
                    : t.Data.Select(Math.Truncate).ToArray();
                if (to == OnnxTensorData.TypeFloat) data = data.Select(v => (double)(float)v).ToArray();
                return [new(t.Shape, data, to)];
            }
            case "Add" or "Sub" or "Mul" or "Div" or "Mod" or "Pow" or "Equal" or "Less" or "Greater"
                or "LessOrEqual" or "GreaterOrEqual" or "And" or "Or" or "Xor":
            {
                ConstTensor a = In(0), b = In(1);
                bool intMath = !a.IsFloat && n.OpType is "Div" or "Mod" or "Pow";
                bool fmod = n.IntAttr("fmod") == 1;
                bool cmp = n.OpType is "Equal" or "Less" or "Greater" or "LessOrEqual" or "GreaterOrEqual" or "And" or "Or" or "Xor";
                Func<double, double, double> f = n.OpType switch
                {
                    "Add" => (p, q) => p + q,
                    "Sub" => (p, q) => p - q,
                    "Mul" => (p, q) => p * q,
                    "Div" => intMath ? (p, q) => Math.Truncate(p / q) : (p, q) => p / q,
                    "Mod" => fmod ? (p, q) => q == 0 ? 0 : p % q
                        : (p, q) => q == 0 ? 0 : p - Math.Floor(p / q) * q,
                    "Pow" => (p, q) => Math.Pow(p, q),
                    "Equal" => (p, q) => p == q ? 1 : 0,
                    "Less" => (p, q) => p < q ? 1 : 0,
                    "Greater" => (p, q) => p > q ? 1 : 0,
                    "LessOrEqual" => (p, q) => p <= q ? 1 : 0,
                    "GreaterOrEqual" => (p, q) => p >= q ? 1 : 0,
                    "And" => (p, q) => p != 0 && q != 0 ? 1 : 0,
                    "Or" => (p, q) => p != 0 || q != 0 ? 1 : 0,
                    _ => (p, q) => (p != 0) != (q != 0) ? 1 : 0,
                };
                ConstTensor r = Binary(a, b, f, cmp ? OnnxTensorData.TypeBool : a.DType);
                return [a.DType == OnnxTensorData.TypeFloat && !cmp ? Round32(r) : r];
            }
            case "Min" or "Max" or "Sum":
            {
                ConstTensor acc = In(0);
                for (int i = 1; i < x.Length; i++)
                    if (x[i] is { } t)
                        acc = Binary(acc, t, n.OpType switch
                        {
                            "Min" => Math.Min,
                            "Max" => Math.Max,
                            _ => (p, q) => p + q,
                        }, acc.DType);
                return [acc];
            }
            case "Not" or "Neg" or "Abs" or "Floor" or "Ceil" or "Round" or "Sqrt" or "Reciprocal" or "Exp" or "Log"
                or "Sign" or "Relu" or "Sigmoid" or "Tanh":
            {
                ConstTensor t = In(0);
                Func<double, double> f = n.OpType switch
                {
                    "Not" => v => v == 0 ? 1 : 0,
                    "Neg" => v => -v,
                    "Abs" => Math.Abs,
                    "Floor" => Math.Floor,
                    "Ceil" => Math.Ceiling,
                    "Round" => v => Math.Round(v, MidpointRounding.ToEven),
                    "Sqrt" => Math.Sqrt,
                    "Reciprocal" => v => 1 / v,
                    "Exp" => Math.Exp,
                    "Log" => Math.Log,
                    "Sign" => v => Math.Sign(v),
                    "Relu" => v => Math.Max(v, 0),
                    "Sigmoid" => v => 1 / (1 + Math.Exp(-v)),
                    _ => Math.Tanh,
                };
                var r = new ConstTensor(t.Shape, t.Data.Select(f).ToArray(), n.OpType == "Not" ? OnnxTensorData.TypeBool : t.DType);
                return [t.DType == OnnxTensorData.TypeFloat ? Round32(r) : r];
            }
            case "Clip":
            {
                ConstTensor t = In(0);
                double lo = x.Length > 1 && x[1] is { } l ? l.Data[0] : n.Attr("min") is not null ? n.FloatAttr("min") : double.NegativeInfinity;
                double hi = x.Length > 2 && x[2] is { } h ? h.Data[0] : n.Attr("max") is not null ? n.FloatAttr("max") : double.PositiveInfinity;
                return [new(t.Shape, t.Data.Select(v => Math.Min(Math.Max(v, lo), hi)).ToArray(), t.DType)];
            }
            case "Where":
            {
                ConstTensor c = In(0), a = In(1), b = In(2);
                int[] shape = Broadcast(Broadcast(c.Shape, a.Shape), b.Shape);
                ConstTensor cb = BroadcastTo(c, shape), ab = BroadcastTo(a, shape), bb = BroadcastTo(b, shape);
                var data = new double[cb.Count];
                for (int i = 0; i < data.Length; i++) data[i] = cb.Data[i] != 0 ? ab.Data[i] : bb.Data[i];
                return [new(shape, data, a.DType)];
            }
            case "CumSum":
            {
                ConstTensor t = In(0);
                int r = t.Shape.Length, axis = Norm((long)In(1).Data[0], r);
                bool excl = n.IntAttr("exclusive") == 1, rev = n.IntAttr("reverse") == 1;
                int outer = t.Shape.Take(axis).Aggregate(1, (p, d) => p * d), dim = t.Shape[axis];
                int inner = t.Shape.Skip(axis + 1).Aggregate(1, (p, d) => p * d);
                var data = new double[t.Count];
                for (int o = 0; o < outer; o++)
                    for (int i = 0; i < inner; i++)
                    {
                        double s = 0;
                        for (int k0 = 0; k0 < dim; k0++)
                        {
                            int k = rev ? dim - 1 - k0 : k0;
                            int at = (o * dim + k) * inner + i;
                            if (excl) { data[at] = s; s += t.Data[at]; }
                            else { s += t.Data[at]; data[at] = s; }
                        }
                    }
                return [new(t.Shape, data, t.DType)];
            }
            case "ReduceProd" or "ReduceSum" or "ReduceMax" or "ReduceMin" or "ReduceMean" or "ArgMax" or "ArgMin":
            {
                ConstTensor t = In(0);
                int r = t.Shape.Length;
                bool arg = n.OpType.StartsWith("Arg", StringComparison.Ordinal);
                long[]? axesArg = arg ? [n.IntAttr("axis")] : IntsArg(1, "axes");
                bool keep = n.IntAttr("keepdims", 1) == 1;
                bool noopEmpty = n.IntAttr("noop_with_empty_axes") == 1;
                if (!arg && (axesArg is null || axesArg.Length == 0) && noopEmpty) return [t];
                var axes = (axesArg is null || axesArg.Length == 0 ? Enumerable.Range(0, r) : axesArg.Select(a => Norm(a, r))).ToHashSetCompat();
                int[] keptShape = t.Shape.Select((d, i) => axes.Contains(i) ? 1 : d).ToArray();
                int outCount = keptShape.Aggregate(1, (p, d) => p * d);
                var acc = new double[outCount];
                var cnt = new int[outCount];
                var best = new double[outCount];
                int[] kStr = Strides(keptShape);
                bool selLast = n.IntAttr("select_last_index") == 1;
                ForEachIndex(t.Shape, (e, c) =>
                {
                    int o = 0;
                    for (int d = 0; d < r; d++) if (!axes.Contains(d)) o += c[d] * kStr[d];
                    double v = t.Data[e];
                    int pos = arg ? c[axes.First()] : 0;
                    if (cnt[o] == 0) { acc[o] = n.OpType is "ArgMax" or "ArgMin" ? pos : v; best[o] = v; }
                    else switch (n.OpType)
                    {
                        case "ReduceProd": acc[o] *= v; break;
                        case "ReduceSum" or "ReduceMean": acc[o] += v; break;
                        case "ReduceMax": acc[o] = Math.Max(acc[o], v); break;
                        case "ReduceMin": acc[o] = Math.Min(acc[o], v); break;
                        case "ArgMax": if (v > best[o] || selLast && v == best[o]) { best[o] = v; acc[o] = pos; } break;
                        case "ArgMin": if (v < best[o] || selLast && v == best[o]) { best[o] = v; acc[o] = pos; } break;
                    }
                    cnt[o]++;
                });
                if (n.OpType == "ReduceMean") for (int i = 0; i < outCount; i++) acc[i] /= Math.Max(cnt[i], 1);
                int[] shape = keep ? keptShape : t.Shape.Where((_, i) => !axes.Contains(i)).ToArray();
                return [new(shape, acc, arg ? OnnxTensorData.TypeInt64 : t.DType)];
            }
            default:
                throw new NotSupportedException($"Constant folding of '{n.OpType}' (node '{n.Name}').");
        }
    }

    private static ConstTensor Round32(ConstTensor t) => new(t.Shape, t.Data.Select(v => (double)(float)v).ToArray(), t.DType);

    private static ConstTensor SliceAxis(ConstTensor t, int axis, int start, int len)
    {
        int[] shape = (int[])t.Shape.Clone();
        shape[axis] = len;
        int outer = t.Shape.Take(axis).Aggregate(1, (p, d) => p * d);
        int inner = t.Shape.Skip(axis + 1).Aggregate(1, (p, d) => p * d);
        var data = new double[outer * len * inner];
        for (int o = 0; o < outer; o++)
            Array.Copy(t.Data, (o * t.Shape[axis] + start) * inner, data, o * len * inner, len * inner);
        return new(shape, data, t.DType);
    }

    internal static ConstTensor Binary(ConstTensor a, ConstTensor b, Func<double, double, double> f, int dtype)
    {
        int[] shape = Broadcast(a.Shape, b.Shape);
        int r = shape.Length;
        int[] sa = Kernels.GenericOps.BroadcastStrides(a.Shape, r), sb = Kernels.GenericOps.BroadcastStrides(b.Shape, r);
        var data = new double[shape.Aggregate(1, (p, d) => p * d)];
        ForEachIndex(shape, (e, c) =>
        {
            int oa = 0, ob = 0;
            for (int d = 0; d < r; d++) { oa += c[d] * sa[d]; ob += c[d] * sb[d]; }
            data[e] = f(a.Data[oa], b.Data[ob]);
        });
        return new(shape, data, dtype);
    }

    internal static ConstTensor BroadcastTo(ConstTensor t, int[] shape)
    {
        if (t.Shape.SequenceEqual(shape)) return t;
        int r = shape.Length;
        int[] st = Kernels.GenericOps.BroadcastStrides(t.Shape, r);
        var data = new double[shape.Aggregate(1, (p, d) => p * d)];
        ForEachIndex(shape, (e, c) =>
        {
            int o = 0;
            for (int d = 0; d < r; d++) o += c[d] * st[d];
            data[e] = t.Data[o];
        });
        return new(shape, data, t.DType);
    }

    /// <summary>Numpy broadcast of two shapes (right-aligned; a 1 takes the other side, also 0).</summary>
    internal static int[] Broadcast(int[] a, int[] b) =>
        TryBroadcast(a, b) ?? throw new InvalidDataException($"Broadcast mismatch: [{string.Join(",", a)}] vs [{string.Join(",", b)}].");

    /// <summary><see cref="Broadcast"/>, or null when the shapes do not broadcast.</summary>
    internal static int[]? TryBroadcast(int[] a, int[] b)
    {
        int r = Math.Max(a.Length, b.Length);
        int[] s = new int[r];
        for (int i = 0; i < r; i++)
        {
            int da = i - (r - a.Length) >= 0 ? a[i - (r - a.Length)] : 1;
            int db = i - (r - b.Length) >= 0 ? b[i - (r - b.Length)] : 1;
            if (da != db && da != 1 && db != 1) return null;
            s[i] = da == 1 ? db : da;
        }
        return s;
    }

    private static int Norm(long a, int rank) => (int)(a < 0 ? a + rank : a);

    private static int[] Strides(int[] shape) => GraphCompiler.Strides(shape);

    /// <summary>Calls <paramref name="f"/>(flat index, coordinates) for every element of <paramref name="shape"/>
    /// in row-major order (the coordinate array is reused).</summary>
    private static void ForEachIndex(int[] shape, Action<int, int[]> f)
    {
        int n = shape.Aggregate(1, (p, d) => p * d);
        int r = shape.Length;
        int[] c = new int[r];
        for (int e = 0; e < n; e++)
        {
            f(e, c);
            for (int d = r - 1; d >= 0; d--)
            {
                if (++c[d] < shape[d]) break;
                c[d] = 0;
            }
        }
    }
}

internal static class EnumerableCompat
{
    /// <summary>ToHashSet for netstandard2.0.</summary>
    public static HashSet<T> ToHashSetCompat<T>(this IEnumerable<T> e) => new(e);
}
