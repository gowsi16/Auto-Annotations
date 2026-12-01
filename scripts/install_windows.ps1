<#
.SYNOPSIS
    Installs the built AUTO-ANNOTATIONS Windows bundle into a clean destination folder
    with optional external storage root and Start Menu shortcut.
#>
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Programs\Auto-Annotations",
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BundleSrc = Join-Path $RepoRoot "dist\Auto-Annotations"

if (-not (Test-Path (Join-Path $BundleSrc "Auto-Annotations.exe"))) {
    throw "Built bundle not found at $BundleSrc. Run scripts\build_windows.ps1 first."
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Copy-Item -Path (Join-Path $BundleSrc "*") -Destination $InstallDir -Recurse -Force

$ExePath = Join-Path $InstallDir "Auto-Annotations.exe"
if ($DataDir) {
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
}

# Create Start Menu shortcut
$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$ShortcutPath = Join-Path $StartMenu "Auto-Annotations.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $ExePath
if ($DataDir) {
    $Shortcut.Arguments = "--data-dir `"$DataDir`""
}
$Shortcut.WorkingDirectory = $InstallDir
$Shortcut.Save()

Write-Host "Installed AUTO-ANNOTATIONS to: $InstallDir"
Write-Host "Start Menu shortcut created: $ShortcutPath"
