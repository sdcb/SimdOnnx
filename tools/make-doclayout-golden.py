"""ONNX Runtime golden for RawModelTests.DocLayoutV3_* (dev-time; the output is committed).

usage: python tools/make-doclayout-golden.py   (after tools/fetch-paddle-models.*)

Runs the raw PP-DocLayoutV3 export (artifacts/cache/paddle-raw) on a synthetic 800x800 page (the same formula
RawModelTests.DocLayoutPage computes: a title bar and six blocks of text lines) with graph optimisations off and
writes the best detections ([class, score, x1, y1, x2, y2] plus each one's 200x200 binary mask, bit-packed and
base64-encoded) to tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout.json.
"""
import base64
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent.parent
model = root / "artifacts" / "cache" / "paddle-raw" / "PP-DocLayoutV3.onnx"
ROWS = 12


def page():
    y, x = np.mgrid[0:800, 0:800]
    v = np.ones((800, 800), np.float32)
    for (x0, x1) in ((60, 380), (420, 740)):
        for (y0, y1) in ((80, 300), (340, 520), (560, 760)):
            m = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (((y - y0) % 18) < 10) & ((x * 7 // 23) % 9 != 0)
            v[m] = 0.1
    m = (x >= 200) & (x < 600) & (y >= 25) & (y < 55) & ((x * 5 // 31) % 7 != 0)
    v[m] = 0.0
    return np.ascontiguousarray(np.repeat(v[None, None], 3, axis=1))


ort.set_default_logger_severity(3)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
det, count, masks = s.run(None, {"im_shape": np.array([[800, 800]], np.float32), "image": page(),
                                 "scale_factor": np.array([[1, 1]], np.float32)})
rows = []
for r in range(ROWS):
    bits = np.packbits(masks[r].reshape(-1) > 0.5)
    rows.append({"det": [float(v) for v in det[r, :6]], "mask": base64.b64encode(bits.tobytes()).decode("ascii")})
out = {"model": "PP-DocLayoutV3", "count": int(np.asarray(count).reshape(-1)[0]), "rows": rows}
dst = root / "tests" / "Sdcb.SimdOnnx.Tests" / "RawModels" / "doclayout.json"
dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print("scores", [round(r["det"][1], 4) for r in rows])
print("wrote", dst)
