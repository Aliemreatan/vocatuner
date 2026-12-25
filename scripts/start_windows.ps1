# VocaTuner Native Windows 10/11 Launcher (PowerShell)
param(
    [int]$Port = 7860,
    [string]$DataDir = "$env:USERPROFILE\.vocatuner",
    [switch]$NoAuth = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== VocaTuner Windows Launcher ==="

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10-3.12 not found in PATH. Install from https://www.python.org/downloads/."
    exit 1
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not found. Recommended install command:"
    Write-Host "  winget install Gyan.FFmpeg"
}

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} else {
    Write-Host "No NVIDIA GPU detected. Running in CPU mode (Piper inference and dry_run supported)."
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VocaExe = Join-Path $RepoRoot ".venv\Scripts\vocatuner.exe"
if (-not (Test-Path $VenvPy) -or -not (Test-Path $VocaExe)) {
    Write-Host "Setting up virtual environment (.venv)..."
    if (-not (Test-Path $VenvPy)) {
        python -m venv .venv
    }
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -e ".[audio]"
}

$ArgsList = @("--host", "127.0.0.1", "--port", "$Port", "--data-dir", "$DataDir")
if ($NoAuth) {
    $ArgsList += "--no-auth"
    Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://127.0.0.1:$using:Port/" } | Out-Null
} else {
    $Token = (& $VenvPy -c "import secrets; print(secrets.token_urlsafe(24))").Trim()
    $ArgsList += @("--token", $Token)
    Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://127.0.0.1:$using:Port/?token=$using:Token" } | Out-Null
}

& $VocaExe @ArgsList
