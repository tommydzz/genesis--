param(
    [switch]$Gpu
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\Administrator\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

Set-Location $ProjectRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python $Python .venv
}

if ($Gpu) {
    Write-Host "Installing CUDA 12.8 PyTorch (large download, about 2.6 GiB)..."
    $DownloadDirectory = Join-Path $ProjectRoot ".downloads"
    $TorchWheel = Join-Path $DownloadDirectory "torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
    $TorchUrl = "https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl"
    $TorchSha256 = "7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c"

    New-Item -ItemType Directory -Force $DownloadDirectory | Out-Null
    Write-Host "Downloading with visible progress and resume support..."
    & curl.exe `
        --location `
        --fail `
        --retry 5 `
        --retry-delay 5 `
        --continue-at - `
        --progress-bar `
        --output $TorchWheel `
        $TorchUrl
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch wheel download failed."
    }

    Write-Host "Verifying SHA-256..."
    $ActualSha256 = (Get-FileHash -Algorithm SHA256 $TorchWheel).Hash.ToLowerInvariant()
    if ($ActualSha256 -ne $TorchSha256) {
        throw "Downloaded wheel checksum mismatch. Re-run the script to resume or replace it."
    }

    Write-Host "Installing CUDA PyTorch from the local wheel..."
    uv pip install --python ".venv\Scripts\python.exe" `
        --reinstall-package torch `
        $TorchWheel
}
else {
    Write-Host "Installing CPU PyTorch for scene validation..."
    uv pip install --python ".venv\Scripts\python.exe" `
        "torch==2.11.0" `
        --index-url "https://download.pytorch.org/whl/cpu"
}

uv pip install --python ".venv\Scripts\python.exe" -e .

if ($Gpu) {
    & ".venv\Scripts\python.exe" -c @"
import sys
import torch

print(f"Torch build: {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("GPU installation failed: this environment still cannot access CUDA.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
"@
}

Write-Host ""
Write-Host "Environment ready."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
Write-Host "Run with:      phygenesis-scene --viewer"
if (-not $Gpu) {
    Write-Host "Later GPU upgrade: .\scripts\setup_env.ps1 -Gpu"
}
