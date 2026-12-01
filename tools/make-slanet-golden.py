"""ONNX Runtime golden for RawModelTests.SlaNet_* (dev-time; the output is committed).

usage: python tools/make-slanet-golden.py   (after tools/fetch-paddle-models.*)

SLANet_plus keeps its autoregressive table decoder in an ONNX Loop that stops on the end token, so the
output length depends on the image. Random inputs end after a handful of steps; this script draws
synthetic ruled tables (RawModelTests.SyntheticTable computes the same pixels) so the loop runs for
tens of steps, and records the structure tokens (argmax per step) and the cell boxes.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent.parent
model = root / "artifacts" / "cache" / "paddle-raw" / "SLANet_plus.onnx"
CASES = [(488, 488, 6, 4), (300, 488, 5, 6)]


def table(h, w, rows, cols):
    """White page, 2 px black rules, one dark text bar per cell; ImageNet-normalised, padded to 488x488."""
    img = np.full((h, w), 255.0)
    for r in range(rows + 1):
        y = min(h - 2, r * (h - 2) // rows)
        img[y:y + 2, :] = 0
    for c in range(cols + 1):
        x = min(w - 2, c * (w - 2) // cols)
        img[:, x:x + 2] = 0
    ch, cw = (h - 2) // rows, (w - 2) // cols
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * (h - 2) // rows, c * (w - 2) // cols
            img[y0 + ch // 3: y0 + ch // 3 + max(2, ch // 4),
                x0 + cw // 5: x0 + cw // 5 + cw * (2 + (r * cols + c) % 3) // 6] = 40
    x = img / 255.0
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    out = np.zeros((1, 3, 488, 488), np.float32)
    out[0, :, :h, :w] = np.stack([(x - mean[k]) / std[k] for k in range(3)])
    return out


ort.set_default_logger_severity(3)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
out = []
for h, w, rows, cols in CASES:
    boxes, probs = s.run(None, {"x": table(h, w, rows, cols)})
    out.append({"h": h, "w": w, "rows": rows, "cols": cols, "steps": int(probs.shape[1]),
                "tokens": [int(v) for v in probs[0].argmax(-1)],
                "boxes": [round(float(v), 6) for v in boxes.reshape(-1)],
                "probs": [round(float(v), 6) for v in probs[0].max(-1)]})
    print(h, w, rows, cols, "->", probs.shape)
dst = root / "tests" / "Sdcb.SimdOnnx.Tests" / "RawModels" / "slanet.json"
dst.write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
print("wrote", dst)
