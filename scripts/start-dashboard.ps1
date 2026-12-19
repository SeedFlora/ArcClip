param(
    [ValidateRange(1024, 65535)][int]$Port = 8765,
    [switch]$NoBrowser,
    [switch]$Rebuild
)
$ErrorActionPreference = "Stop"
$VTubeDashboardRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VTubeDashboardPython = Join-Path $VTubeDashboardRoot ".venv\Scripts\python.exe"
$VTubeDashboardFrontend = Join-Path $VTubeDashboardRoot "frontend"
$VTubeDashboardUrl = "http://127.0.0.1:$Port"
if (-not (Test-Path -LiteralPath $VTubeDashboardPython)) {
    throw "Run scripts/setup.ps1 first to install Python dependencies."
}
if ($Rebuild -or -not (Test-Path -LiteralPath (Join-Path $VTubeDashboardFrontend "dist\index.html"))) {
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
        throw "Install Node.js 22.12+ or 24 LTS, then rerun this launcher."
    }
    Push-Location -LiteralPath $VTubeDashboardFrontend
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw "Frontend dependencies could not be installed." }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    } finally { Pop-Location }
}
$VTubeDashboardRunning = $false
try {
    $VTubeDashboardHealth = Invoke-RestMethod -Uri "$VTubeDashboardUrl/api/health" -TimeoutSec 2
    $VTubeDashboardRunning = $VTubeDashboardHealth.app -eq "vtubeclip" -and $VTubeDashboardHealth.status -eq "ok"
} catch { }
if (-not $VTubeDashboardRunning) {
    $VTubeDashboardListeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($VTubeDashboardListeners) { throw "Port $Port is already occupied. Use -Port with a different port." }
    $VTubeDashboardLogs = Join-Path $VTubeDashboardRoot "outputs\dashboard"
    New-Item -ItemType Directory -Path $VTubeDashboardLogs -Force | Out-Null
    $VTubeDashboardProcess = Start-Process -FilePath $VTubeDashboardPython `
        -ArgumentList @("-m", "vtubeclip.cli", "serve", "--port", "$Port") `
        -WorkingDirectory $VTubeDashboardRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $VTubeDashboardLogs "server.stdout.log") `
        -RedirectStandardError (Join-Path $VTubeDashboardLogs "server.stderr.log")
    Set-Content -LiteralPath (Join-Path $VTubeDashboardLogs "server.pid") -Value $VTubeDashboardProcess.Id
    for ($VTubeDashboardAttempt = 0; $VTubeDashboardAttempt -lt 40; $VTubeDashboardAttempt++) {
        if ($VTubeDashboardProcess.HasExited) { throw "Dashboard failed to start. Read outputs/dashboard/server.stderr.log." }
        try {
            $VTubeDashboardHealth = Invoke-RestMethod -Uri "$VTubeDashboardUrl/api/health" -TimeoutSec 1
            if ($VTubeDashboardHealth.app -eq "vtubeclip" -and $VTubeDashboardHealth.status -eq "ok") {
                $VTubeDashboardRunning = $true
                break
            }
        } catch { }
        Start-Sleep -Milliseconds 250
    }
    if (-not $VTubeDashboardRunning) { throw "Dashboard is still starting. Check outputs/dashboard/server.stderr.log." }
}
Write-Host "Dashboard ready: $VTubeDashboardUrl"
if (-not $NoBrowser) {
    & $VTubeDashboardPython -c "import sys, webbrowser; webbrowser.open(sys.argv[1])" $VTubeDashboardUrl
}
