using System.Runtime.CompilerServices;
using Sdcb.SimdOnnx.Onnx;

namespace Sdcb.SimdOnnx.Engine;

// Runtime index ops: TopK, Gather / GatherElements / GatherND, ScatterElements / ScatterND, ArgMax / ArgMin, OneHot.
// Indices are integers carried as float32 (exact up to 2^24, see docs/decisions.md); every op here runs in the
// logical layout (LayoutPlanner) and the index-producing ones are typed int64, so GPU plans holding them use fp32
// storage (ExecPlan.RuntimeIntegers).
internal static partial class GraphCompiler
{
    private sealed partial class Compiler
    {
        private static int NormAxis(long axis, int rank, string what)
        {
            long a = axis < 0 ? axis + rank : axis;
            if (a < 0 || a >= Math.Max(rank, 1)) throw new NotSupportedException($"{what}: axis {axis} out of range for rank {rank}.");
            return (int)a;
        }

        /// <summary>TopK → an index node (ExecOp.TopK) plus a GatherElements for the values.</summary>
        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitTopK(OnnxNodeData n)
        {
            int xi = FloatOperand(Input(0, n));
            CValue x = V(xi);
            int rank = x.Shape.Length;
            int axis = NormAxis(n.IntAttr("axis", -1), rank, $"TopK '{n.Name}'");
            long k = n.Inputs.Count > 1 && n.Inputs[1].Length > 0
                ? (V(Input(1, n)).Ints ?? throw new NotSupportedException($"TopK '{n.Name}': K must be a compile-time constant."))[0]
                : n.IntAttr("k", -1);
            if (k < 0 || k > x.Shape[axis]) throw new NotSupportedException($"TopK '{n.Name}': K = {k} for axis length {x.Shape[axis]}.");
            int[] shape = (int[])x.Shape.Clone();
            shape[axis] = (int)k;
            bool largest = n.IntAttr("largest", 1) != 0;
            string idxName = n.Outputs.Count > 1 && n.Outputs[1].Length > 0 ? n.Outputs[1] : n.Outputs[0] + "__topk_idx";
            int idx = Emit(ExecOp.TopK, [xi], TypedValue(idxName, shape, OnnxTensorData.TypeInt64),
                new TopKP { Axis = axis, K = (int)k, Largest = largest }, n);
            if (n.Outputs[0].Length > 0)
                Emit(ExecOp.GatherElements, [xi, idx], TypedValue(n.Outputs[0], shape, x.DType), new IndexP { Axis = axis }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGatherElements(OnnxNodeData n)
        {
            int d = FloatOperand(Input(0, n)), ix = FloatOperand(Input(1, n));
            CValue data = V(d), ind = V(ix);
            int rank = data.Shape.Length;
            if (ind.Shape.Length != rank) throw new NotSupportedException($"GatherElements '{n.Name}': indices rank {ind.Shape.Length} != data rank {rank}.");
            int axis = NormAxis(n.IntAttr("axis", 0), rank, $"GatherElements '{n.Name}'");
            Emit(ExecOp.GatherElements, [d, ix], TypedValue(n.Outputs[0], ind.Shape, data.DType), new IndexP { Axis = axis }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitScatterElements(OnnxNodeData n)
        {
            int d = FloatOperand(Input(0, n)), ix = FloatOperand(Input(1, n)), u = FloatOperand(Input(2, n));
            CValue data = V(d), ind = V(ix);
            int rank = data.Shape.Length;
            if (n.StringAttr("reduction", "none") is var rs && rs != "none")
                throw new NotSupportedException($"ScatterElements '{n.Name}': reduction '{rs}'.");
            if (ind.Shape.Length != rank || !ind.Shape.SequenceEqual(V(u).Shape))
                throw new NotSupportedException($"ScatterElements '{n.Name}': indices / updates shapes do not match.");
            int axis = NormAxis(n.IntAttr("axis", 0), rank, $"ScatterElements '{n.Name}'");
            Emit(ExecOp.ScatterElements, [d, ix, u], TypedValue(n.Outputs[0], data.Shape, data.DType), new IndexP { Axis = axis }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGather(OnnxNodeData n)
        {
            int d = FloatOperand(Input(0, n)), ix = FloatOperand(Input(1, n));
            CValue data = V(d), ind = V(ix);
            int axis = NormAxis(n.IntAttr("axis", 0), data.Shape.Length, $"Gather '{n.Name}'");
            int[] shape = [.. data.Shape.Take(axis), .. ind.Shape, .. data.Shape.Skip(axis + 1)];
            Emit(ExecOp.Gather, [d, ix], TypedValue(n.Outputs[0], shape, data.DType), new IndexP { Axis = axis }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitGatherND(OnnxNodeData n)
        {
            int d = FloatOperand(Input(0, n)), ix = FloatOperand(Input(1, n));
            CValue data = V(d), ind = V(ix);
            int b = (int)n.IntAttr("batch_dims", 0);
            int m = ind.Shape.Length == 0 ? 0 : ind.Shape[^1];
            if (ind.Shape.Length < 1 || b < 0 || b + m > data.Shape.Length || m < 1 || m > 6)
                throw new NotSupportedException($"GatherND '{n.Name}': indices {string.Join('x', ind.Shape)} on data {string.Join('x', data.Shape)} (batch_dims {b}).");
            for (int i = 0; i < b; i++)
                if (ind.Shape[i] != data.Shape[i]) throw new NotSupportedException($"GatherND '{n.Name}': batch dim {i} differs.");
            int[] shape = [.. ind.Shape.Take(ind.Shape.Length - 1), .. data.Shape.Skip(b + m)];
            Emit(ExecOp.GatherND, [d, ix], TypedValue(n.Outputs[0], shape, data.DType), new IndexP { BatchDims = b }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitScatterND(OnnxNodeData n)
        {
            int d = FloatOperand(Input(0, n)), ix = FloatOperand(Input(1, n)), u = FloatOperand(Input(2, n));
            CValue data = V(d), ind = V(ix), upd = V(u);
            if (n.StringAttr("reduction", "none") is var rs && rs != "none")
                throw new NotSupportedException($"ScatterND '{n.Name}': reduction '{rs}'.");
            int m = ind.Shape.Length == 0 ? 0 : ind.Shape[^1];
            int[] want = [.. ind.Shape.Take(ind.Shape.Length - 1), .. data.Shape.Skip(m)];
            if (m < 1 || m > 6 || m > data.Shape.Length || !upd.Shape.SequenceEqual(want))
                throw new NotSupportedException($"ScatterND '{n.Name}': indices {string.Join('x', ind.Shape)} / updates {string.Join('x', upd.Shape)} on data {string.Join('x', data.Shape)}.");
            Emit(ExecOp.ScatterND, [d, ix, u], TypedValue(n.Outputs[0], data.Shape, data.DType), new IndexP(), n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitArg(OnnxNodeData n, bool max)
        {
            int xi = FloatOperand(Input(0, n));
            CValue x = V(xi);
            int rank = x.Shape.Length;
            int axis = NormAxis(n.IntAttr("axis", 0), rank, $"{n.OpType} '{n.Name}'");
            bool keep = n.IntAttr("keepdims", 1) != 0;
            int[] shape = keep ? x.Shape.Select((s, i) => i == axis ? 1 : s).ToArray() : x.Shape.Where((_, i) => i != axis).ToArray();
            Emit(ExecOp.ArgMax, [xi], TypedValue(n.Outputs[0], shape, OnnxTensorData.TypeInt64),
                new ArgP { Axis = axis, Max = max, SelectLast = n.IntAttr("select_last_index", 0) != 0 }, n);
        }

        [MethodImpl(MethodImplCompat.AggressiveOptimization)]
        private void EmitOneHot(OnnxNodeData n)
        {
            int ii = FloatOperand(Input(0, n));
            CValue ind = V(ii);
            CValue depthV = V(Input(1, n)), vals = V(Input(2, n));
            long depth = depthV.Ints is { } di ? di[0] : depthV.Floats is { } df ? (long)df[0]
                : throw new NotSupportedException($"OneHot '{n.Name}': depth must be a compile-time constant.");
            float[] v = vals.Floats ?? vals.Ints?.Select(e => (float)e).ToArray()
                ?? throw new NotSupportedException($"OneHot '{n.Name}': values must be compile-time constants.");
            int rank = ind.Shape.Length + 1;
            int axis = NormAxis(n.IntAttr("axis", -1), rank, $"OneHot '{n.Name}'");
            int[] shape = [.. ind.Shape.Take(axis), (int)depth, .. ind.Shape.Skip(axis)];
            Emit(ExecOp.OneHot, [ii], TypedValue(n.Outputs[0], shape, vals.DType),
                new OneHotP { Axis = axis, Depth = (int)depth, Off = v[0], On = v[1] }, n);
        }
    }
}
