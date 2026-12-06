"""ONNX Runtime golden for RawModelTests.DocLayoutV4_* (dev-time; the output is committed).

usage: python tools/make-doclayout-v4-golden.py   (after tools/fetch-paddle-models.*)

Runs the raw PP-DocLayoutV4 export (artifacts/cache/paddle-raw) on the synthetic 800x800 page of
tools/make-doclayout-golden.py with graph optimisations off and writes the best detections
([class, score, x1, y1, ..., x4, y4] quads), their query indices, the two reading-order relation
matrices restricted to those queries, and the page deformation parameters to
tests/Sdcb.SimdOnnx.Tests/RawModels/doclayout-v4.json.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent.parent
model = root / "artifacts" / "cache" / "paddle-raw" / "PP-DocLayoutV4.onnx"
ROWS = 12

# the same page as the V3 golden
src = (root / "tools" / "make-doclayout-golden.py").read_text(encoding="utf-8")
page_src = src[src.index("def page():"):src.index("ort.set_default_logger_severity")]
ns = {"np": np}
exec(page_src, ns)
page = ns["page"]

ort.set_default_logger_severity(3)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
det, count, qi, rel, roor, warp = s.run(None, {"im_shape": np.array([[800, 800]], np.float32), "image": page(),
                                               "scale_factor": np.array([[1, 1]], np.float32)})
q = qi[0, :ROWS].astype(np.int64)
out = {
    "model": "PP-DocLayoutV4",
    "count": int(np.asarray(count).reshape(-1)[0]),
    "rows": [[float(v) for v in det[r]] for r in range(ROWS)],
    "qi": [int(v) for v in q],
    "rel": [[float(v) for v in rel[0, a, q]] for a in q],
    "roor": [[float(v) for v in roor[0, a, q]] for a in q],
    "warp": [float(v) for v in warp[0]],
}
dst = root / "tests" / "Sdcb.SimdOnnx.Tests" / "RawModels" / "doclayout-v4.json"
dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print("scores", [round(r[1], 4) for r in out["rows"]])
print("wrote", dst)
