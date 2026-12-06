#!/usr/bin/env bash
# Fetches the raw (un-simplified) PaddlePaddle ONNX exports the RawModelTests run into
# artifacts/cache/paddle-raw/<name>.onnx: official Hugging Face exports at a pinned revision, plus the
# paddle2onnx seal detector that sdcb/SimdPaddleOCR.Models commits (there is no official ONNX of it).
# Every file is checked by SHA-256. Same list as tools/fetch-paddle-models.ps1.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/artifacts/cache/paddle-raw"; mkdir -p "$dest"
hf=${PADDLE_HF_ENDPOINT:-https://huggingface.co}
fetch() { # name url sha256
  local f="$dest/$1.onnx"
  if [ -f "$f" ] && [ "$( (sha256sum "$f" 2>/dev/null || shasum -a 256 "$f") | cut -d' ' -f1)" = "$3" ]; then return; fi
  curl -sSL --fail -o "$f.part" "$2"
  local got; got=$( (sha256sum "$f.part" 2>/dev/null || shasum -a 256 "$f.part") | cut -d' ' -f1)
  [ "$got" = "$3" ] || { rm -f "$f.part"; echo "SHA-256 mismatch for $1: $got" >&2; exit 1; }
  mv "$f.part" "$f"; echo "fetched $1"
}
fetch PP-LCNet_x0_25_textline_ori "$hf/PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx/resolve/aea1f18d97338aaf84b463f90192f2820524a00a/inference.onnx" 94a6a0a0425f2b5f08b5df72086f2d72abe40f1d22f6d12d2cd83674f11f2ff3
fetch PP-LCNet_x1_0_doc_ori "$hf/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx" af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92
fetch PP-LCNet_x1_0_table_cls "$hf/PaddlePaddle/PP-LCNet_x1_0_table_cls_onnx/resolve/605f623b09f67a562bae77e781d5d5266f14905a/inference.onnx" f8e4cb1b58a29bebd36852edcb238b53e0acefa75116a8a4db443f13dbc72b0b
fetch en_PP-OCRv5_mobile_rec "$hf/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/inference.onnx" b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f
fetch PP-OCRv4_mobile_seal_det "https://raw.githubusercontent.com/sdcb/SimdPaddleOCR.Models/6fbe8869b4b8dfea3cf45cbfcc093334b2b95b00/models/PP-OCRv4_mobile_seal_det/inference.onnx" 1d559581c8e8ef19a7f6d3b82f267ff51da31d863dd44ebb2bd02dd5f1a99d12
fetch PP-DocLayoutV3 "$hf/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/46bbdf188bb0a772c08aed74882ce7e51a8f1ea6/inference.onnx" 45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba
fetch PP-DocLayoutV4 "$hf/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/70eac53301e3c064b848e7c9ec89b30a6f8d65ff/inference.onnx" 88729081d05408c7435a0c8766dc62f03d655767cca220bae00742e7a0cdf49a
fetch SLANet_plus "$hf/PaddlePaddle/SLANet_plus_onnx/resolve/7dbe640e127602bf506815e822c09758de73c482/inference.onnx" 7790c0c13ce064782c9d22ebeb16b4da8216f83d3ba576da962c106ef58386da
touch "$dest/.complete"
