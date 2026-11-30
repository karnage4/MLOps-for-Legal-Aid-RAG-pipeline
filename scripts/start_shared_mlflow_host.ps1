param(
    [Parameter(Mandatory = $true)]
    [string]$HostAddress,

    [Parameter(Mandatory = $true)]
    [string]$MagicDnsName,

    [int]$Port = 5001,

    [string]$RuntimeDirectory = '',

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $RuntimeDirectory) {
    $repoRoot = Split-Path $PSScriptRoot -Parent
    $workspaceRoot = Split-Path $repoRoot -Parent
    $RuntimeDirectory = Join-Path $workspaceRoot `
        'shared-mlflow-runtime\local-proof-2026-11-29'
}
$runtime = (Resolve-Path -LiteralPath $RuntimeDirectory).Path
$database = Join-Path $runtime 'mlflow.db'
$artifacts = Join-Path $runtime 'mlruns'

if (-not (Test-Path -LiteralPath $database -PathType Leaf)) {
    throw "MLflow database does not exist: $database"
}
if (-not (Test-Path -LiteralPath $artifacts -PathType Container)) {
    throw "MLflow artifact directory does not exist: $artifacts"
}

$allowedHosts = @(
    $HostAddress,
    "${HostAddress}:$Port",
    $MagicDnsName,
    "${MagicDnsName}:$Port"
) -join ','
$corsOrigins = @(
    "http://${HostAddress}:$Port",
    "http://${MagicDnsName}:$Port"
) -join ','

$arguments = @(
    '-m', 'mlflow', 'server',
    '--backend-store-uri', 'sqlite:///mlflow.db',
    '--serve-artifacts',
    '--artifacts-destination', './mlruns',
    '--host', $HostAddress,
    '--port', $Port,
    '--workers', '1',
    '--allowed-hosts', $allowedHosts,
    '--cors-allowed-origins', $corsOrigins
)

if ($DryRun) {
    [pscustomobject]@{
        Python = (Get-Command python).Source
        WorkingDirectory = $runtime
        Arguments = $arguments -join ' '
        HealthUrl = "http://${HostAddress}:$Port/health"
    } | Format-List
    exit 0
}

$healthUrl = "http://${HostAddress}:$Port/health"
try {
    $existing = Invoke-WebRequest -Uri $healthUrl -TimeoutSec 5 -UseBasicParsing
    if ($existing.StatusCode -eq 200) {
        Write-Host "MLflow is already healthy at $healthUrl"
        exit 0
    }
} catch {
    # An unreachable health endpoint is expected before startup.
}

$stdout = Join-Path $runtime 'tailnet-server.stdout.log'
$stderr = Join-Path $runtime 'tailnet-server.stderr.log'
$process = Start-Process `
    -FilePath (Get-Command python).Source `
    -ArgumentList $arguments `
    -WorkingDirectory $runtime `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru
$process.Id | Set-Content -LiteralPath (Join-Path $runtime 'server.pid')

for ($attempt = 1; $attempt -le 30; $attempt++) {
    Start-Sleep -Seconds 2
    try {
        $response = Invoke-WebRequest -Uri $healthUrl -TimeoutSec 5 -UseBasicParsing
        if ($response.StatusCode -eq 200) {
            Write-Host "MLflow is healthy at $healthUrl (PID $($process.Id))."
            exit 0
        }
    } catch {
        if ($process.HasExited) {
            throw "MLflow exited during startup. Inspect $stderr"
        }
    }
}

throw "MLflow did not become healthy within 60 seconds. Inspect $stderr"
