<#
.SYNOPSIS
    Build the standalone Windows desktop package for AUTO-ANNOTATIONS using PyInstaller.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPyInstaller = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"
$SpecPath = Join-Path $PSScriptRoot "Auto-Annotations.spec"
$DistDir = Join-Path $RepoRoot "dist"
$WorkDir = Join-Path $RepoRoot "build\pyinstaller"

if (-not (Test-Path $VenvPyInstaller)) {
    throw "PyInstaller not found at $VenvPyInstaller"
}

Write-Host "Building AUTO-ANNOTATIONS Windows bundle..."
& $VenvPyInstaller --noconfirm --clean --distpath $DistDir --workpath $WorkDir $SpecPath
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$BundleDir = Join-Path $DistDir "Auto-Annotations"
$ExePath = Join-Path $BundleDir "Auto-Annotations.exe"
if (-not (Test-Path $ExePath)) {
    throw "Expected executable not produced: $ExePath"
}

# Create portable installer ZIP archive on D: alongside dist/
$ReleaseZip = Join-Path $DistDir "Auto-Annotations-v1.0.0-win64-portable.zip"
if (Test-Path $ReleaseZip) { Remove-Item $ReleaseZip -Force }
if (Get-Command tar.exe -ErrorAction SilentlyContinue) {
    Push-Location $DistDir
    tar.exe -a -cf $ReleaseZip "Auto-Annotations"
    Pop-Location
    if ($LASTEXITCODE -ne 0) { throw "Failed creating portable ZIP via tar.exe" }
} else {
    Compress-Archive -Path $BundleDir -DestinationPath $ReleaseZip -CompressionLevel Optimal
}

# If Inno Setup 6 is installed, compile installer.exe automatically
$Iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if (Test-Path $Iscc) {
    Write-Host "Inno Setup detected; compiling Windows Setup Installer..."
    & $Iscc (Join-Path $PSScriptRoot "installer.iss")
} else {
    Write-Host "Inno Setup (ISCC.exe) not installed; generated portable ZIP + install_windows.ps1 instead."
}

Write-Host "Build completed successfully:"
Write-Host "  Executable: $ExePath"
Write-Host "  Portable ZIP: $ReleaseZip"
