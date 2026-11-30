param(
    [Parameter(Mandatory = $true)]
    [string]$TrackingUri,

    [string]$RuntimeDirectory = '',

    [string]$BackupRoot = ''
)

$ErrorActionPreference = 'Stop'
if (-not $RuntimeDirectory -or -not $BackupRoot) {
    $repoRoot = Split-Path $PSScriptRoot -Parent
    $workspaceRoot = Split-Path $repoRoot -Parent
    if (-not $RuntimeDirectory) {
        $RuntimeDirectory = Join-Path $workspaceRoot `
            'shared-mlflow-runtime\local-proof-2026-11-29'
    }
    if (-not $BackupRoot) {
        $BackupRoot = Join-Path $workspaceRoot 'shared-mlflow-backups'
    }
}
$runtime = (Resolve-Path -LiteralPath $RuntimeDirectory).Path
$database = Join-Path $runtime 'mlflow.db'
$artifacts = Join-Path $runtime 'mlruns'

try {
    $response = Invoke-WebRequest `
        -Uri "$($TrackingUri.TrimEnd('/'))/health" `
        -TimeoutSec 5 `
        -UseBasicParsing
    if ($response.StatusCode -eq 200) {
        throw 'Refusing an inconsistent live copy. Stop MLflow, then rerun the backup.'
    }
} catch {
    if ($_.Exception.Message -like 'Refusing an inconsistent live copy*') {
        throw
    }
    # An unreachable health endpoint confirms the intended offline backup state.
}

if (-not (Test-Path -LiteralPath $database -PathType Leaf)) {
    throw "MLflow database does not exist: $database"
}
if (-not (Test-Path -LiteralPath $artifacts -PathType Container)) {
    throw "MLflow artifact directory does not exist: $artifacts"
}

New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
$stamp = Get-Date -Format 'yyyy-MM-dd-HHmmss'
$destination = Join-Path (Resolve-Path -LiteralPath $BackupRoot).Path "live-$stamp"
New-Item -ItemType Directory -Path $destination | Out-Null

Copy-Item -LiteralPath $database -Destination (Join-Path $destination 'mlflow.db')
Copy-Item -LiteralPath $artifacts -Destination (Join-Path $destination 'mlruns') -Recurse

$sourceHash = (Get-FileHash -LiteralPath $database -Algorithm SHA256).Hash
$backupDatabase = Join-Path $destination 'mlflow.db'
$backupHash = (Get-FileHash -LiteralPath $backupDatabase -Algorithm SHA256).Hash
if ($sourceHash -ne $backupHash) {
    throw 'Database hash mismatch after backup copy.'
}

[pscustomobject]@{
    CreatedAt = (Get-Date).ToString('o')
    Source = $runtime
    Destination = $destination
    DatabaseSha256 = $backupHash
    ArtifactFiles = (Get-ChildItem (Join-Path $destination 'mlruns') -File -Recurse).Count
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $destination 'backup-manifest.json')

Write-Host "Offline MLflow backup created and database hash verified: $destination"
