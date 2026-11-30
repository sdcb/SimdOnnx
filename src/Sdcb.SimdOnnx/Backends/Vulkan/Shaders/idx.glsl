// Shared helper of the runtime index ops (topk, gather*, scatter*, argmax, onehot).
// Indices are integers carried as float32 (docs/decisions.md); index operands are always fp32 buffers.
// Negative indices count from the end; out-of-range ones are clamped (as the CPU kernels do).
int wrapIdx(float v, int len)
{
    int i = int(v);
    if (i < 0) i += len;
    return clamp(i, 0, len - 1);
}
