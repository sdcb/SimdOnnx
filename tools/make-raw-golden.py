"""ONNX Runtime goldens for RawModelTests (dev-time; the output is committed).

usage: python tools/make-raw-golden.py   (after tools/fetch-paddle-models.*)

Runs each raw PaddlePaddle export in artifacts/cache/paddle-raw on a deterministic input (the same formula
RawModelTests computes) with graph optimisations off, and writes sampled outputs (every `stride`-th value)
plus per-row argmax for sequence heads to tests/Sdcb.SimdOnnx.Tests/RawModels/golden.json.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent.parent
cache = root / "artifacts" / "cache" / "paddle-raw"
CASES = [
    ("PP-LCNet_x0_25_textline_ori", [1, 3, 80, 160], 1),
    ("PP-LCNet_x1_0_doc_ori", [1, 3, 224, 224], 1),
    ("PP-LCNet_x1_0_table_cls", [2, 3, 224, 224], 1),
    ("en_PP-OCRv5_mobile_rec", [1, 3, 48, 320], 37),
    ("en_PP-OCRv5_mobile_rec", [2, 3, 48, 200], 37),
    ("PP-OCRv4_mobile_seal_det", [1, 3, 256, 384], 97),
    ("PP-OCRv4_mobile_seal_det", [1, 3, 320, 320], 97),
]


def make_input(shape):
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.int64)
    x = np.sin(i * 0.013) * 0.6 + (((i * 7919) % 1000) / 1000.0 - 0.5) * 0.8
    return x.astype(np.float32).reshape(shape)


ort.set_default_logger_severity(3)
out = []
for name, shape, stride in CASES:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(str(cache / f"{name}.onnx"), so, providers=["CPUExecutionProvider"])
    y = np.asarray(s.run(None, {s.get_inputs()[0].name: make_input(shape)})[0], dtype=np.float32)
    flat = y.reshape(-1)
    case = {"model": name, "input": shape, "output": list(y.shape), "stride": stride,
            "values": [float(v) for v in flat[::stride]]}
    if y.ndim == 3:
        case["argmax"] = [int(v) for v in y.reshape(-1, y.shape[-1]).argmax(-1)]
    out.append(case)
    print(name, shape, "->", list(y.shape))
dst = root / "tests" / "Sdcb.SimdOnnx.Tests" / "RawModels" / "golden.json"
dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print("wrote", dst)
