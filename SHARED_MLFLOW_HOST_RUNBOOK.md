# Shared MLflow Host Runbook

This runbook operates the private, Tailscale-only MLflow proof server. It does
not turn the laptop into a public production service and does not expose API
keys. The current runtime is a disposable working copy; the immutable
`2026-11-29-baseline` backup must never be served or modified directly.

## Current verified configuration

- Tracking URL: `http://100.117.175.30:5001`
- MagicDNS URL: `http://desktop-fujb7dt.tailce6077.ts.net:5001`
- Runtime: `shared-mlflow-runtime/local-proof-2026-11-29`
- Backend: runtime-local `mlflow.db`
- Proxied artifacts: runtime-local `mlruns/`
- Binding: Tailscale IPv4 only, one worker
- Security: exact Host and CORS allowlists plus a Tailscale-range firewall rule

The command was recovered from the running Windows process and converted into
`scripts/start_shared_mlflow_host.ps1`. Relative database and artifact paths
are intentional: the script always starts MLflow with the runtime directory as
its working directory.

## Pre-demo startup

1. Connect the host to Tailscale and confirm its IPv4 and MagicDNS name have
   not changed.
2. Preview the exact command without changing the live server:

```powershell
.\scripts\start_shared_mlflow_host.ps1 `
  -HostAddress 100.117.175.30 `
  -MagicDnsName desktop-fujb7dt.tailce6077.ts.net `
  -DryRun
```

3. If MLflow is not running, remove `-DryRun`. The script starts a hidden
   process, writes `server.pid`, waits up to 60 seconds, and requires HTTP 200
   from `/health`.
4. Run the repository readiness audit:

```powershell
python -m scripts.check_shared_mlflow_readiness `
  --tracking-uri http://100.117.175.30:5001
```

Do not start a second server when `/health` already succeeds.

## Safe shutdown

Prefer `Ctrl+C` when MLflow is running in an interactive host terminal. For a
hidden process, first read `server.pid`, verify that the PID belongs to the
expected `mlflow.exe` process, and then stop its process tree. Do not target a
PID without verifying it because Windows can reuse process IDs.

After shutdown, confirm that this request fails before taking an offline copy:

```powershell
Invoke-WebRequest http://100.117.175.30:5001/health -TimeoutSec 5
```

## Backup

The backup script deliberately refuses to copy a live SQLite database. After
the health endpoint is unreachable, run:

```powershell
.\scripts\backup_shared_mlflow_host.ps1 `
  -TrackingUri http://100.117.175.30:5001
```

It creates a timestamped directory under `shared-mlflow-backups`, copies the
database and artifacts, verifies the copied database SHA-256, and writes a
JSON manifest. Restart the server after the copy and rerun the readiness audit.

## Recovery

1. Keep the failed runtime unchanged for diagnosis.
2. Copy the selected backup into a new directory under
   `shared-mlflow-runtime`; never run against the backup itself.
3. Point `-RuntimeDirectory` at that new working copy when invoking the start
   script.
4. Run the readiness audit. It must report `ready` before clients reconnect.
5. If the valid evaluation run or shared experiment is absent, stop and select
   a newer backup. Do not silently recreate evidence and call it restored.

## Common failures

| Symptom | Check | Action |
| --- | --- | --- |
| URL does not open for teammates | Tailscale connection, machine share, `tailscale ping` | Reconnect Tailscale; do not bind MLflow publicly |
| Host returns 403 | Host/CORS allowlists | Restart with the verified script and current MagicDNS/IP |
| `/health` fails locally | `tailnet-server.stderr.log` | Correct the reported startup error, then rerun readiness |
| Dataset or judges missing | Readiness JSON | Stop the demo and restore the correct runtime copy |
| Teammate identity is missing | Their `.env` and restarted terminal | Rerun their smoke test; never count a simulated trace |

## Post-demo

Export or capture the required evidence, stop writes, create an offline backup,
verify its manifest, and retain the branch commit and valid run ID alongside
the evidence index.
