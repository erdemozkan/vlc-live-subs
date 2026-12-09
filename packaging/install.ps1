# Universal 1-command PowerShell installer for VLC Live AI Subtitles (Windows 10 & 11)
# Works from an extracted release folder OR directly via:
#   irm https://github.com/<owner>/vlc-live-subs/releases/latest/download/install.ps1 | iex
$ErrorActionPreference = "Stop"

$Repo = if ($env:VLC_LIVE_SUBS_REPO) { $env:VLC_LIVE_SUBS_REPO } else { "erdemozkan/vlc-live-subs" }
$Version = if ($env:VLC_LIVE_SUBS_VERSION) { $env:VLC_LIVE_SUBS_VERSION } else { "latest" }

$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$LocalCandidates = @(
    (Join-Path $ScriptDir "vlc-live-subs.exe"),
    (Join-Path $ScriptDir "..\target\release\vlc-live-subs.exe")
)
foreach ($Cand in $LocalCandidates) {
    if (Test-Path $Cand) {
        & $Cand --install @args
        exit $LASTEXITCODE
    }
}

$Arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x86_64" }
$Asset = "vlc-live-subs-windows-$Arch.zip"
$Url = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download/$Asset"
} else {
    "https://github.com/$Repo/releases/download/$Version/$Asset"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vlc-live-subs-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
try {
    $ZipPath = Join-Path $TmpDir $Asset
    Write-Host "Downloading $Url ..."
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    $Exe = Get-ChildItem -Path $TmpDir -Filter "vlc-live-subs.exe" -Recurse | Select-Object -First 1
    if (-not $Exe) {
        throw "vlc-live-subs.exe not found in downloaded archive"
    }
    & $Exe.FullName --install @args
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
