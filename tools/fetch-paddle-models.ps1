# Fetches the raw (un-simplified) PaddlePaddle ONNX exports the RawModelTests run into
# artifacts/cache/paddle-raw/<name>.onnx; same list and hashes as tools/fetch-paddle-models.sh.
# Usage: pwsh tools/fetch-paddle-models.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root 'artifacts/cache/paddle-raw'
New-Item -ItemType Directory -Force $dest | Out-Null
$hf = if ($env:PADDLE_HF_ENDPOINT) { $env:PADDLE_HF_ENDPOINT } else { 'https://huggingface.co' }
$models = @(
    @('PP-LCNet_x0_25_textline_ori', "$hf/PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx/resolve/aea1f18d97338aaf84b463f90192f2820524a00a/inference.onnx", '94A6A0A0425F2B5F08B5DF72086F2D72ABE40F1D22F6D12D2CD83674F11F2FF3'),
    @('PP-LCNet_x1_0_doc_ori', "$hf/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx", 'AF9A0A4F317FF0709CE752067807F819CB15D883F8ECAD89F28DF1C6EE2D9C92'),
    @('PP-LCNet_x1_0_table_cls', "$hf/PaddlePaddle/PP-LCNet_x1_0_table_cls_onnx/resolve/605f623b09f67a562bae77e781d5d5266f14905a/inference.onnx", 'F8E4CB1B58A29BEBD36852EDCB238B53E0ACEFA75116A8A4DB443F13DBC72B0B'),
    @('en_PP-OCRv5_mobile_rec', "$hf/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/inference.onnx", 'B5F833DFC5D0EB71DA397B4EFA06EBEEE9B431B690A47D6AF40D77D8EABC557F'),
    @('PP-OCRv4_mobile_seal_det', 'https://raw.githubusercontent.com/sdcb/SimdPaddleOCR.Models/6fbe8869b4b8dfea3cf45cbfcc093334b2b95b00/models/PP-OCRv4_mobile_seal_det/inference.onnx', '1D559581C8E8EF19A7F6D3B82F267FF51DA31D863DD44EBB2BD02DD5F1A99D12'),
    @('PP-DocLayoutV3', "$hf/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/46bbdf188bb0a772c08aed74882ce7e51a8f1ea6/inference.onnx", '45BF71750B00739A41FC209F132EB104A4D6B5BB29483C9078164D8B87CF28BA'),
    @('PP-DocLayoutV4', "$hf/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/70eac53301e3c064b848e7c9ec89b30a6f8d65ff/inference.onnx", '88729081D05408C7435A0C8766DC62F03D655767CCA220BAE00742E7A0CDF49A'),
    @('SLANet_plus', "$hf/PaddlePaddle/SLANet_plus_onnx/resolve/7dbe640e127602bf506815e822c09758de73c482/inference.onnx", '7790C0C13CE064782C9D22EBEB16B4DA8216F83D3BA576DA962C106EF58386DA')
)
foreach ($m in $models) {
    $f = Join-Path $dest "$($m[0]).onnx"
    if ((Test-Path $f) -and (Get-FileHash $f -Algorithm SHA256).Hash -eq $m[2]) { continue }
    curl -sSL --fail -o "$f.part" $m[1]
    if ($LASTEXITCODE) { throw "download failed: $($m[0])" }
    $got = (Get-FileHash "$f.part" -Algorithm SHA256).Hash
    if ($got -ne $m[2]) { Remove-Item "$f.part"; throw "SHA-256 mismatch for $($m[0]): $got" }
    Move-Item -Force "$f.part" $f
    Write-Host "fetched $($m[0])"
}
New-Item -ItemType File -Force (Join-Path $dest '.complete') | Out-Null
