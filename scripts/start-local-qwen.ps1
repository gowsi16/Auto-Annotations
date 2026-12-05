param(
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$AppArgs
)

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectDir '.venv\Scripts\python.exe'
$ollama = Join-Path $projectDir 'ollama\app\ollama.exe'
$modelStore = Join-Path $projectDir 'ollama-models'
$model = 'qwen2.5vl:3b'
$server = 'http://127.0.0.1:11434'

function Get-LocalTags {
    try {
        Invoke-RestMethod "$server/api/tags" -TimeoutSec 2
    } catch {
        $null
    }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment not found at $python."
}

$tags = Get-LocalTags
if ($null -eq $tags) {
    if (-not (Test-Path -LiteralPath $ollama -PathType Leaf) -or
        -not (Test-Path -LiteralPath $modelStore -PathType Container)) {
        throw "Keep the supplied Ollama executable and model store under $projectDir."
    }
    $env:OLLAMA_MODELS = $modelStore
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $process = Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 30 -and $null -eq $tags; $attempt++) {
        Start-Sleep -Milliseconds 500
        $tags = Get-LocalTags
        if ($process.HasExited -and $null -eq $tags) {
            throw "The bundled Ollama server exited with code $($process.ExitCode)."
        }
    }
}

if ($null -eq $tags -or $model -notin $tags.models.name) {
    throw "$model is unavailable at $server. Check that the running Ollama server uses $modelStore."
}

Push-Location $projectDir
try {
    & $python (Join-Path $projectDir 'main.py') @AppArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
