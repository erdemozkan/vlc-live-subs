# Universal 1-command PowerShell installer for VLC Live AI Subtitles (Windows 10 & 11)
# Works from an extracted release folder OR directly via:
#   irm https://raw.githubusercontent.com/erdemozkan/vlc-live-subs/main/packaging/install.ps1 | iex
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = if ($env:VLC_LIVE_SUBS_REPO) { $env:VLC_LIVE_SUBS_REPO } else { "erdemozkan/vlc-live-subs" }
$Version = if ($env:VLC_LIVE_SUBS_VERSION) { $env:VLC_LIVE_SUBS_VERSION } else { "latest" }

# Use a binary next to this script only when it runs from a file on disk. Piped through
# `irm | iex` there is no script folder, and the current folder must never be trusted.
if ($PSScriptRoot) {
    $LocalCandidates = @(
        (Join-Path $PSScriptRoot "vlc-live-subs.exe"),
        (Join-Path $PSScriptRoot "..\target\release\vlc-live-subs.exe")
    )
    foreach ($Cand in $LocalCandidates) {
        if (Test-Path $Cand) {
            & $Cand --install @args
            exit $LASTEXITCODE
        }
    }
}

# Windows on ARM runs the x86-64 build through Windows' built-in emulation.
$Asset = "vlc-live-subs-windows-x86_64.zip"
$Base = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
} else {
    "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vlc-live-subs-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
try {
    $ZipPath = Join-Path $TmpDir $Asset
    $SumsPath = Join-Path $TmpDir "SHA256SUMS"
    Write-Host "Downloading $Base/$Asset ..."
    Invoke-WebRequest -Uri "$Base/$Asset" -OutFile $ZipPath -UseBasicParsing
    Invoke-WebRequest -Uri "$Base/SHA256SUMS" -OutFile $SumsPath -UseBasicParsing

    $Expected = $null
    foreach ($Line in Get-Content $SumsPath) {
        $Parts = $Line -split '\s+', 2
        if ($Parts.Count -eq 2 -and $Parts[1].TrimStart('*') -eq $Asset) { $Expected = $Parts[0] }
    }
    $Actual = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash
    if (-not $Expected -or $Actual -ne $Expected.ToUpperInvariant()) {
        throw "Checksum mismatch for $Asset; refusing to install."
    }
    Write-Host "Checksum verified."

    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    $Exe = Get-ChildItem -Path $TmpDir -Filter "vlc-live-subs.exe" -Recurse | Select-Object -First 1
    if (-not $Exe) {
        throw "vlc-live-subs.exe not found in downloaded archive"
    }
    & $Exe.FullName --install @args
    if ($LASTEXITCODE -ne 0) { throw "Setup did not finish (code $LASTEXITCODE). See the message above." }
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
