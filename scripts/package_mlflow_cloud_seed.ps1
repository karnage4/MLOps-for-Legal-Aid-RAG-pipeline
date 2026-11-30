param(
    [string]$SeedDirectory = '',
    [string]$OutputPath = ''
)

$ErrorActionPreference = 'Stop'
if (-not $SeedDirectory -or -not $OutputPath) {
    $repoRoot = Split-Path $PSScriptRoot -Parent
    if (-not $SeedDirectory) {
        $SeedDirectory = Join-Path $repoRoot 'deploy\mlflow\seed'
    }
    if (-not $OutputPath) {
        $OutputPath = Join-Path $repoRoot 'output\mlflow-cloud-seed.zip'
    }
}
$seed = (Resolve-Path -LiteralPath $SeedDirectory).Path
$database = Join-Path $seed 'mlflow.db'
$artifacts = Join-Path $seed 'mlruns'
if (-not (Test-Path -LiteralPath $database -PathType Leaf)) {
    throw "Stage the seed before packaging; missing $database"
}
if (-not (Test-Path -LiteralPath $artifacts -PathType Container)) {
    throw "Stage the seed before packaging; missing $artifacts"
}

$outputDirectory = Split-Path $OutputPath -Parent
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
if (Test-Path -LiteralPath $OutputPath) {
    Remove-Item -LiteralPath $OutputPath
}

Compress-Archive -Path (Join-Path $seed '*') -DestinationPath $OutputPath
Write-Host "Cloud seed package created: $OutputPath"
