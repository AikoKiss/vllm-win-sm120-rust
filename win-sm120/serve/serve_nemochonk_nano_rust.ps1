$ErrorActionPreference = "Stop"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;" + $env:PATH
$env:AIKO_DISABLE_MTP = "0"
$env:AIKO_MOE_OVERLAP = "1"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$releaseDir = Join-Path $repoRoot "win-sm120\rust-serve\target\release"
$rustServe = if ($env:VLLM_RUST_SERVE_BIN) { $env:VLLM_RUST_SERVE_BIN } else { Join-Path $releaseDir "vllm-rust-serve.exe" }
$kernelsDll = if ($env:AIKO_KERNELS_DLL) { $env:AIKO_KERNELS_DLL } else { Join-Path $releaseDir "aiko_kernels.dll" }
$modelDir = if ($env:AIKO_MODEL_DIR) { $env:AIKO_MODEL_DIR } else { "D:\Serving\Mistral 5 Nano\NemoChonk-Nano-95B-A7B-Stripped" }
$modelName = if ($env:AIKO_MODEL_NAME) { $env:AIKO_MODEL_NAME } else { "NemoChonk-Nano-95B-A7B-ASI" }
$webDir = Join-Path $repoRoot "vllm\entrypoints\serve\aiko_dashboard\web"

& $rustServe `
    --host 0.0.0.0 `
    --port 8105 `
    --gpu 0 `
    --model-dir $modelDir `
    --model-name $modelName `
    --kernels-dll $kernelsDll `
    --web-dir $webDir `
    --docs-dir $repoRoot `
    @args
