# Azure Shared MLflow: First-Time Team Guide

This guide explains how to deploy and use the shared Azure MLflow server. Local
Docker is **not required** for deployment or normal client use. GitHub Actions
has already built the Linux image, Azure pulls it from GHCR, and each teammate
connects to the resulting HTTPS URL using Python.

## What each person needs

| Activity | Docker required? | Azure CLI required locally? | What is required |
| --- | --- | --- | --- |
| Initial Azure deployment | No | No | Browser, Azure Portal Cloud Shell, seed ZIP |
| Open the MLflow UI | No | No | Browser, Azure URL, MLflow username/password |
| Write a smoke trace | No | No | Git, Python environment, `.env` credentials |
| Run the Legal-Aid RAG application | No | No | Project dependencies, Pinecone/Groq keys, MLflow credentials |
| Rebuild the server image locally | Yes | No | Optional; GitHub Actions already performs this |

Only one team member performs the initial Azure deployment. Once the server is
healthy, everyone else starts at [Connect a team client](#connect-a-team-client).

## Part A: One-time Azure deployment

### 1. Open Cloud Shell

Open the Azure Portal and start **Cloud Shell → Bash**. Cloud Shell supplies the
Azure CLI, so nothing needs to be installed on the laptop.

### 2. Upload the prepared state

In Cloud Shell, select **Manage files → Upload** and upload:

```text
D:\downloads\Semester 7\MLOps\Project\MLOps for Legal-Aid-RAG pipeline\project pull\output\mlflow-cloud-seed.zip
```

This package contains the MLflow database and artifacts, including the
historical experiment, shared experiment, dataset, expectations, judges, and
verified evaluation run. It does not contain `.env` or API keys.

### 3. Extract the seed and obtain the deployment branch

Run in Cloud Shell:

```bash
mkdir -p "$HOME/mlflow-seed"
unzip -o "$HOME/mlflow-cloud-seed.zip" -d "$HOME/mlflow-seed"

git clone https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline.git \
  "$HOME/legal-aid-rag-cloud"
cd "$HOME/legal-aid-rag-cloud"
git checkout 16-cloud-shared-mlflow
```

If the repository was already cloned in Cloud Shell, use this instead:

```bash
cd "$HOME/legal-aid-rag-cloud"
git fetch origin
git checkout 16-cloud-shared-mlflow
git pull --ff-only origin 16-cloud-shared-mlflow
```

### 4. Deploy the authenticated server

Run:

```bash
IMAGE=ghcr.io/karnage4/legal-aid-rag-mlflow:sha-d351e06d5ba4ed45bc23eb842e1c9f095556d8f8 \
LOCATION=swedencentral \
SEED_DIR="$HOME/mlflow-seed" \
bash deploy/azure/deploy-mlflow-containerapp.sh
```

For a later configuration-only redeploy of the existing server, omit
`SEED_DIR` so the persistent database and artifacts are left in place:

```bash
git pull origin 16-cloud-shared-mlflow
IMAGE=ghcr.io/karnage4/legal-aid-rag-mlflow:sha-d351e06d5ba4ed45bc23eb842e1c9f095556d8f8 \
LOCATION=swedencentral \
MIN_REPLICAS=1 \
bash deploy/azure/deploy-mlflow-containerapp.sh
```

The script asks for two hidden values: an MLflow admin password (at least 12
characters) and the Groq API key used by server-side automatic LLM judges.
Use only letters, digits, and dashes in the password, because spaces, `#`,
`$`, or quotes can break `.env` parsing on the clients. For the Groq key, paste
only the value after `GROQ_API_KEY=`; the script removes stray quotes or a
`GROQ_API_KEY=` prefix and rejects anything not starting with `gsk_`. Keep both
private and store them in a password manager. Do not paste either value into
Git, screenshots, chat, reports, or source files. The deployment stores them as
Azure Container Apps secrets.

The script then:

1. reuses the existing resource group and creates (or reuses) a separate
   Container Apps environment, `legal-aid-rag-mlflow-env`, explicitly in
   `WorkloadProfiles` mode. The API's environment is an Azure Container Apps
   **Express** environment, which cannot mount Azure Files, and Azure makes a
   new environment Express unless `properties.environmentMode` is set (the
   `az containerapp env create` command does not set it), so the script uses
   the ARM API (`2025-10-02-preview`) and converts an empty Express environment
   in place. It checks the mode and the storage registration before it uploads
   anything and stops cleanly otherwise;
2. creates a persistent Azure Files share;
3. uploads the existing MLflow database and artifacts;
4. stores MLflow authentication and the Groq judge key as Azure secrets;
5. runs at most one MLflow replica (1 vCPU, 2 GiB, MLflow's `executor` job
   engine, Azure Files mounted with `nobrl` for SQLite and owned by the image's
   `mlflow` user so artifact uploads work), which sleeps when idle
   (see below); and
6. prints the final HTTPS URL after authenticated `/health` succeeds.

### 5. Sleep and wake (saving Azure for Students credit)

By default the server **scales to zero** about five minutes after its last
request, so it uses no compute while nobody is working; the database stays on
Azure Files. The next request (browser, readiness check, smoke test, or the
RAG app logging a trace) wakes it, which takes roughly a minute. The client
scripts in this repository wait for it to wake.

Automatic judges run inside the server, so they only score traces while it is
awake. For a demo or a long automatic-judging session, keep it awake from
Cloud Shell, then let it sleep again afterwards:

```bash
az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 1   # always on
az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 0   # sleep when idle
```

To deploy it always-on from the start, add `MIN_REPLICAS=1` to the deployment
command. To stop it completely (no automatic wake-up), use Azure Portal >
`legal-aid-rag-mlflow` > **Stop**; **Start** restores it with the same data.

Record the printed URL as `<AZURE_MLFLOW_URL>`. It resembles:

```text
https://legal-aid-rag-mlflow.<generated-name>.swedencentral.azurecontainerapps.io
```

## Part B: Connect a team client

These steps apply to every laptop. They require no Docker and no local Azure
CLI.

### Before team testing: create personal accounts

The administrator runs this once from a project Python environment, with the
server URL and admin credentials in the local `.env`:

```powershell
python -m scripts.setup_shared_mlflow_accounts
python -m scripts.setup_shared_mlflow_accounts --apply
```

The first command only reports existing accounts. The second creates `karam`,
`rayyan`, and `aadesh` as non-admin users and grants `EDIT` on
`legal-aid-rag-shared`. It verifies each login and experiment access without
writing traces or calling the RAG stack. This uses MLflow 3.17's unified
[permission API](https://mlflow.org/docs/latest/api_reference/auth/rest-api.html#grant-user-permission).
The server's configured default remains `READ`, so members can also view other
resources that inherit that default.

Each new password is saved before account creation in its own local file:

```text
output/mlflow-team-credentials/karam.env
output/mlflow-team-credentials/rayyan.env
output/mlflow-team-credentials/aadesh.env
```

These files are Git-ignored and contain plaintext credentials. Give each member
only their own file through a private channel or password manager. Do not
include them in screenshots or reports. Reruns reuse saved passwords; they never
reset an existing user's password. If an account already exists without its
local credentials file, setup stops rather than guessing or replacing its login.

On Aadesh's laptop, the administrator can create accounts and switch the local
`.env` to the verified `aadesh` login in one command:

```powershell
.\.venv\Scripts\python.exe -m scripts.setup_shared_mlflow_accounts --apply --use-local-user aadesh
```

The switch changes only `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD`. It first saves admin access separately to
`output/mlflow-team-credentials/admin-recovery.env`; keep that recovery file
private to the administrator. Restart any running application or terminal with
exported MLflow credentials after switching accounts.

### 1. Get the correct code

For a new clone:

```powershell
git clone https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline.git
cd MLOps-for-Legal-Aid-RAG-pipeline
git checkout 16-cloud-shared-mlflow
```

For an existing clone:

```powershell
git fetch origin
git checkout 16-cloud-shared-mlflow
git pull --ff-only origin 16-cloud-shared-mlflow
```

Use the same Python environment previously used for this project. At minimum,
the smoke and readiness commands need the repository's MLflow dependencies.

### 2. Configure the member profile

Use the member's own MLflow account for normal work. Never commit `.env` or a
named local profile such as `karam.env`; the repository ignores both `.env`
and `*.env`. Replace `<AZURE_MLFLOW_URL>` and `<MEMBER_PASSWORD>` with the
deployed values. Project commands load `.env` by default, so either keep the
active values there or explicitly load a named profile into the process
environment before running a command.

#### Karam Hussain — ERP 27857

```env
MLFLOW_TRACKING_URI=<AZURE_MLFLOW_URL>
MLFLOW_TRACKING_USERNAME=karam
MLFLOW_TRACKING_PASSWORD=<MEMBER_PASSWORD>
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_TEAM_MEMBER=Karam Hussain
MLFLOW_TEAM_ERP=27857
MLFLOW_EXECUTION_SOURCE=karam-azure-client
```

#### Aadesh Panjwani — ERP 29303

```env
MLFLOW_TRACKING_URI=<AZURE_MLFLOW_URL>
MLFLOW_TRACKING_USERNAME=aadesh
MLFLOW_TRACKING_PASSWORD=<MEMBER_PASSWORD>
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_TEAM_MEMBER=Aadesh Panjwani
MLFLOW_TEAM_ERP=29303
MLFLOW_EXECUTION_SOURCE=aadesh-azure-client
```

#### Muhammad Rayyan Khan — ERP 28410

```env
MLFLOW_TRACKING_URI=<AZURE_MLFLOW_URL>
MLFLOW_TRACKING_USERNAME=rayyan
MLFLOW_TRACKING_PASSWORD=<MEMBER_PASSWORD>
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_TEAM_MEMBER=Muhammad Rayyan Khan
MLFLOW_TEAM_ERP=28410
MLFLOW_EXECUTION_SOURCE=rayyan-azure-client
```

Use each member's personal password from account setup. The `team.member`,
`team.erp`, and `execution.source` tags remain the trace-level attribution used
in the demo. Administrator credentials belong only in the separately ignored
recovery profile created during account setup. Do not use or share that profile
for normal application traces.

### 3. Verify the server without writing a trace (administrator)

The complete readiness command searches shared datasets, evaluation runs, and
online-scorer configuration, so run it with the administrator recovery profile:

```powershell
python -m scripts.check_shared_mlflow_readiness
```

If the server was asleep, this first waits for it to wake (up to four minutes;
change with `--wake-timeout <seconds>`).

Expected result:

- `status` is `ready`;
- health returns HTTP 200;
- experiments `legal-aid-rag` and `legal-aid-rag-shared` are present;
- the held-out dataset contains three records;
- all seven judge versions are present; and
- evaluation run `0a277d0d613546fc917b24aba63ac7b1` is completed with four
  aggregate metrics.

Ordinary member accounts do not need global dataset-search permission. They
verify their access with the attributable connectivity trace in Step 5 and a
real RAG trace in Step 6. A `403 Permission denied` from the dataset-search
stage is therefore expected if the full readiness command is run as a member.

### 4. Enable official automatic evaluation

Before the first official trace, the server administrator enables automatic
evaluation using the recovery profile. This is a one-time shared-server
action; ordinary member accounts should only check readiness and submit
traces:

```powershell
python -m scripts.manage_automatic_judges status
python -m scripts.setup_automatic_judge_gateway
python -m scripts.check_shared_mlflow_readiness --require-automatic-judges
```

The enabled judges are `relevance_to_query`, `retrieval_groundedness`, and
`retrieval_relevance`, filtered to successful traces. A 100% sample rate means
three scorer evaluations per eligible trace. Retrieval relevance judges each
retrieved document, so provider calls can exceed three. `fact_coverage` is not an
automatic live metric because live traces have no approved expected facts; it
remains fractional in controlled evaluation (`supported facts / total facts`).
Strict `correctness` remains an optional all-or-nothing diagnostic.

The setup command creates an encrypted MLflow AI Gateway Groq connection,
model definition, and endpoint before versioning and starting the three online
judges. It is idempotent and never prints the provider key.

If quota must be conserved, disable automatic evaluation with:

```powershell
python -m scripts.manage_automatic_judges disable
```

### 5. Write the member's connectivity trace

Run:

```powershell
python -m scripts.shared_mlflow_client_smoke
```

The command prints a trace ID. Confirm that it reports:

- experiment ID for `legal-aid-rag-shared`;
- state `OK`;
- the correct member name and ERP;
- the member-specific Azure execution source; and
- `test.simulated=false`.

Open `<AZURE_MLFLOW_URL>` in a browser, sign in, open
`legal-aid-rag-shared`, and confirm that the same trace is visible.

### 6. Run a real RAG query

The real application also needs valid `PINECONE_API_KEY` and `GROQ_API_KEY`
values in the member's local `.env`. Keep the MLflow variables above in the
same file, then start the normal API or Gradio application using the README
instructions and submit one approved legal demo question.

Confirm that the new trace contains:

- the `legal_aid_rag_query` chain;
- retrieval and generation spans;
- chunking strategy, retrieval mode, and top-K;
- generation provider/model and latency; and
- the correct member/ERP/source tags.

## Part C: Suggested team verification order

1. Create and verify personal MLflow accounts before sharing client credentials.
2. Aadesh runs his connectivity smoke from his own laptop using `aadesh`.
3. Each member submits one real legal RAG query using their personal login.
4. Verify that those new traces receive automatic judge assessments.
5. Connect the deployed Azure RAG API to shared MLflow and verify that a public
   request produces a shared trace.
6. Capture final evidence, create a post-deployment backup, and optionally return
   MLflow to scale-to-zero.

## Part D: Automatic assessments, public API, and cloud backup

### 1. Verify automatic evaluation on a live trace

Use the updated real-query check:

```powershell
.\.venv\Scripts\python.exe -m src.mlflow_rag_smoke_test
```

Its query runs outside an MLflow run; summary metrics are logged in a separate
run afterward. MLflow online scoring excludes traces with `mlflow.sourceRun`,
so wrapping the query in `start_run` prevents automatic scoring even when all
judges are `STARTED`. The summary must report `online_scoring_eligible=true`.

The default completion buffer is five minutes. Keep the server awake during
verification using Cloud Shell:

```bash
az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 1 --output none
```

After the buffer and next scheduler tick, inspect the trace's assessments for
all three scorer names and source `LLM_JUDGE`. Retrieval relevance may produce
per-document feedback plus `retrieval_relevance/precision`; a negative document
assessment is a quality finding, not an infrastructure failure.

On **2026-12-03**, Aadesh's live trace
`tr-1607a6e5ff746e06486e20052cf19562` received automatic relevance and groundedness
`yes`, four relevant chunks out of five, and retrieval precision `0.8`.
Sanitized evidence is in
`output/shared-mlflow-postdeployment/aadesh-live-automatic-assessments.json`.
Karam and Rayyan's own-device real queries remain pending.

### 2. Connect the deployed Azure API

The service uses its own non-admin `azure-rag-api` login with `EDIT` on the
shared experiment. Provision and package it from the administrator's laptop:

```powershell
.\.venv\Scripts\python.exe -m scripts.setup_shared_mlflow_service --apply
.\.venv\Scripts\python.exe -m scripts.package_shared_mlflow_cloud_tools
```

The Git-ignored archive
`output/shared-mlflow-postdeployment/cloud-shell-private.zip` contains only the
deployment helpers, this guide, and the dedicated API credential file. Upload
it through **Azure Cloud Shell > Manage files > Upload**. It contains a service
password; keep it private and never commit it or attach it to reports.

In Cloud Shell **Bash**, run:

```bash
mkdir -p "$HOME/mlflow-cloud-tools"
unzip -o "$HOME/cloud-shell-private.zip" -d "$HOME/mlflow-cloud-tools"
bash "$HOME/mlflow-cloud-tools/deploy/azure/connect-shared-mlflow.sh" \
  "$HOME/mlflow-cloud-tools/azure-rag-api.env"
```

The script checks the existing single-container, single-revision deployment,
stores the MLflow password as a Container Apps secret, sets the shared tracking
destination, and waits for the new revision and public health endpoint.
It retains the existing image unless `IMAGE=<new-image>` is supplied.
Synchronous trace export also supports the existing image's repeated setup
calls. The service identity is `Azure RAG API` with execution source
`azure-container-app-api`, without a teammate ERP. Laptop `.env` stays personal.

### 3. Verify one public request

After the Cloud Shell connection succeeds, run from the laptop:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_public_shared_mlflow
```

This sends one approved question to public `/predict`, then searches experiment
`2` by the request start time and Azure execution source. It verifies the three
spans and preserves proof at
`output/shared-mlflow-postdeployment/public-api-proof.json`. If prediction
succeeds but tracing fails, retain that timestamp and inspect the deployment;
do not repeatedly submit the question to recover a trace ID. An older image
without team identity support must be updated before source attribution can
pass. Capture the public trace and its later automatic assessments before backup.

### 4. Back up deployed state and optionally let MLflow sleep

After public-trace verification and evidence capture, run in Cloud Shell:

```bash
SCALE_TO_ZERO=1 bash "$HOME/mlflow-cloud-tools/deploy/azure/backup-shared-mlflow.sh"
```

The helper prompts for a separate recovery passphrase, encrypts app configuration
and secrets (including the stable Gateway encryption and Flask keys), and
verifies that encrypted bundle before downtime. It requires `cryptography` in
Cloud Shell's `python3`; its preflight stops before changing any app if missing.

It then stops the API and MLflow, waits for `Stopped`, snapshots the entire
mounted Azure Files share, and restarts previously running apps. It downloads
the immutable snapshot, including `mlflow.db`, `basic_auth.db`, artifacts, and
any SQLite journal files, checks both databases, and records file hashes.
A cleanup handler attempts to restart apps even if the backup fails.

Successful output identifies a timestamped directory under
`$HOME/mlflow-postdeployment-backups/` containing `backup-manifest.json`,
`shared-data/`, `shared-data-sha256.json`, and `recovery-secrets.json.enc`.
Download that directory privately and keep its passphrase separately. The
snapshot also remains in the source storage account. `SCALE_TO_ZERO=1` restores
MLflow's minimum replicas to zero; omit it to preserve the configured minimum.
Do not use the local-host backup script as evidence of an Azure backup.

## Troubleshooting

| Problem | Likely cause | Action |
| --- | --- | --- |
| Browser shows a login prompt | Expected basic authentication | Enter the MLflow username/password |
| HTTP 401 | Missing or incorrect client credentials | Recheck the three MLflow credential variables and restart the terminal |
| Deployment stops: "Azure kept ... in Express mode" or `ExpressEnvironmentResourceNotSupported` | The environment is in Express mode, which cannot mount Azure Files | Use the default `legal-aid-rag-mlflow-env` (never `legal-aid-rag-env`, which hosts the API). If it holds no apps, run the printed `az containerapp env delete` command and rerun the deployment so it is recreated in `WorkloadProfiles` mode |
| Readiness cannot find the server | Wrong tracking URL | Copy the exact HTTPS URL printed by the deployment script |
| First request is slow or the browser waits | The server was asleep (scaled to zero) and is waking | Wait about a minute; the scripts wait automatically |
| Judges did not score a trace | The server went to sleep before scoring it | Keep it awake with `--min-replicas 1` during judging sessions and demos |
| Judges are `STARTED` but a completed trace is skipped | Query was created inside an MLflow run, or its five-minute completion buffer has not elapsed | Use the updated real-query smoke script, check `mlflow.sourceRun` is absent, and keep the server awake through the buffer |
| Trace appears in a local database | Tracking URI was not loaded | Confirm `.env`, close the terminal, reopen it, and retry |
| Trace appears in the wrong experiment | Wrong experiment variable | Set `MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared` |
| Real query logs `Processor is already shutdown` and trace readback says span data is corrupted | Repeated client-side experiment selection reset MLflow 3.17's processor while the parent trace was open | Use the current `src/mlflow_config.py`, which reuses unchanged configuration, then submit a new query; the failed trace's missing spans cannot be restored by flushing |
| Name/ERP is missing | Identity variables were not loaded | Correct `.env` and restart the process |
| Client logs `Failed to send trace to MLflow backend ... too many 500 error responses` for `traces.json` | The share was mounted without `uid=10001,gid=10001`, so the server could not `chmod` uploaded artifacts (the trace's metadata and spans still reach the database) | Redeploy with the current script (no `SEED_DIR`, same admin password); its default mount options fix this |
| Judges remain `STOPPED` | Gateway setup command was not run against the Azure URL | Run `python -m scripts.setup_automatic_judge_gateway` once after deploying the hardened image |
| Enable fails because a scorer does not use a gateway model | The latest registered judge is still a direct `groq:/` version | Run the idempotent Gateway setup command, which registers a new `gateway:/` version without changing historical runs |
| Automatic assessments say `You are not authenticated` | The server-side scoring subprocess lacks credentials for its own protected Gateway | Redeploy with the current Azure script; it maps `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` to the existing admin secret without exposing it |
| Automatic assessments report `Invalid Host header` | The worker inherited MLflow's bind address (`0.0.0.0`) as its Gateway URI | Redeploy with the current script; it pins internal Gateway calls to `127.0.0.1:5000` and permits only that loopback host in addition to the public Azure hostname |
| Browser Overview says `Failed to load chart data` and Traces says no permission, while `/users/current` shows admin | MLflow 3.17 rejected browser POST requests because the Azure `Origin` was not explicitly allowed | Redeploy with the current script; it derives and allows only the app's exact `https://<app>.<environment-domain>` origin, never `*` |
| Relevance and groundedness appear but retrieval relevance is absent | The RETRIEVER span wrapped documents in an object instead of returning the document list directly | Match `src/retrieval.py`: set the RETRIEVER span output to the list of document objects, each with a `text` field |
| Active judge has no assessment | Trace is old, failed the successful-trace filter, or the server lacks its Groq secret | Submit a new successful trace and inspect Container Apps logs |
| Historical artifact download fails | Old absolute Windows artifact URI | Use the trace/run metadata; new shared artifacts remain portable |
| Docker is broken or unavailable | Not relevant to client operation | Continue with Python; the cloud image is already built |

## Security rules

- Never commit or screenshot `.env`, `*.env`, or a recovery profile.
- Use individual member accounts for day-to-day work; reserve the admin
  recovery profile for server administration.
- Never paste the admin password or API keys into chat or reports.
- Do not expose an unauthenticated MLflow server.
- Do not claim simulated traces as teammate-device evidence.
- Use only approved legal demonstration questions when capturing screenshots.
