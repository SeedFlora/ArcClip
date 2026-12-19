param(
    [string]$Python = "",
    [switch]$DownloadFFmpeg,
    [switch]$DownloadModels,
    [ValidateSet("laptop", "cpu")][string]$Profile = "laptop"
)
$ErrorActionPreference = "Stop"
$VTubeRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $VTubeRoot

function Check-Exit([string]$Action) {
    if ($LASTEXITCODE -ne 0) { throw "$Action failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    if ($Python) {
        & $Python -m venv .venv
        Check-Exit "Create venv"
    } else {
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) {
            throw "Install Python 3.11 from python.org or use uv python install 3.11; uv venv --python 3.11 .venv. Then rerun."
        }
    }
}
$VTubePython = Join-Path $VTubeRoot ".venv\Scripts\python.exe"
& $VTubePython -c "import sys; assert sys.version_info[:2] == (3,11), 'Python 3.11 required'"
Check-Exit "Python version"
& $VTubePython -m ensurepip --upgrade
Check-Exit "pip bootstrap"
& $VTubePython -m pip install -r requirements-lock.txt
Check-Exit "Locked dependencies"
& $VTubePython -m pip install --no-deps -e .
Check-Exit "Application install"

if ($DownloadFFmpeg) {
    $VTubeTools = Join-Path $VTubeRoot ".tools"
    New-Item -ItemType Directory -Path $VTubeTools -Force | Out-Null
    $VTubeArchive = Join-Path $VTubeTools "ffmpeg-9.0.2.zip"
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-essentials_build.zip" -OutFile $VTubeArchive
    $VTubeExpectedHash = "60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba"
    if ((Get-FileHash -LiteralPath $VTubeArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $VTubeExpectedHash) {
        throw "FFmpeg checksum mismatch; archive was not extracted."
    }
    Expand-Archive -LiteralPath $VTubeArchive -DestinationPath (Join-Path $VTubeTools "ffmpeg") -Force
}
if ($DownloadModels) {
    & $VTubePython -m vtubeclip.cli prepare-models --profile $Profile
    Check-Exit "Model preparation"
}
& $VTubePython -m pytest -q
Check-Exit "Offline tests"
Write-Host "Setup complete. Start: powershell -ExecutionPolicy Bypass -File scripts/start-dashboard.ps1"
Write-Host "Doctor may report missing model/CUDA assets until explicitly prepared: .venv\Scripts\python.exe -m vtubeclip.cli doctor --profile $Profile"
