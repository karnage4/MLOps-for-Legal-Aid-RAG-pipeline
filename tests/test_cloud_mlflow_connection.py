"""Run the Azure connection shell script against offline command substitutes."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONNECT_SCRIPT = PROJECT_ROOT / "deploy" / "azure" / "connect-shared-mlflow.sh"
SYNTHETIC_PASSWORD = "synthetic-test-password-$(must-not-execute)"


def _bash():
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    executable = str(git_bash) if git_bash.is_file() else shutil.which("bash")
    if executable is None:
        pytest.skip("Bash is required for the offline shell integration test")
    return executable


def _connect(
    tmp_path,
    *,
    credential_changes=None,
    extra_line="",
    mode="Single",
    count="1",
    ready_after=1,
):
    settings = {
        "MLFLOW_TRACKING_URI": "https://tracking.example.invalid",
        "MLFLOW_TRACKING_USERNAME": "azure-rag-api",
        "MLFLOW_TRACKING_PASSWORD": SYNTHETIC_PASSWORD,
        "MLFLOW_EXPERIMENT_ID": "42",
        "MLFLOW_EXPERIMENT_NAME": "synthetic shared experiment",
    }
    settings.update(credential_changes or {})
    credentials = tmp_path / "service credentials.env"
    credentials.write_text(
        "".join(f"{key}={value!r}\n" for key, value in settings.items()) + extra_line,
        encoding="utf-8",
    )
    command_log = tmp_path / "command-calls.jsonl"
    driver = tmp_path / "command_driver.py"
    driver.write_text(
        textwrap.dedent(
            """
            import json
            import os
            from pathlib import Path
            import subprocess
            import sys

            sys.stdout.reconfigure(newline="\\n")
            sys.stderr.reconfigure(newline="\\n")
            tool, args = sys.argv[1], sys.argv[2:]
            with Path(os.environ["TEST_CALL_LOG"]).open("a", encoding="utf-8") as output:
                output.write(json.dumps({"tool": tool, "args": args}) + "\\n")
            if tool == "python3":
                # Match Cloud Shell's LF output when the test runs with a
                # native Windows Python behind Git Bash's process substitution.
                result = subprocess.run([sys.executable, *args], capture_output=True)
                sys.stdout.buffer.write(result.stdout.replace(b"\\r\\n", b"\\n"))
                sys.stderr.buffer.write(result.stderr.replace(b"\\r\\n", b"\\n"))
                raise SystemExit(result.returncode)
            if tool == "curl":
                print('{"status":"ok"}')
                raise SystemExit(0)
            if tool == "sleep":
                raise SystemExit(0)
            if tool != "az":
                raise AssertionError(f"Unexpected tool: {tool}")
            if args[:2] == ["account", "show"]:
                raise SystemExit(0)
            if args[:2] == ["containerapp", "show"]:
                query = args[args.index("--query") + 1]
                if query == "properties.configuration.activeRevisionsMode":
                    print(os.environ["TEST_REVISION_MODE"])
                elif query == "length(properties.template.containers)":
                    print(os.environ["TEST_CONTAINER_COUNT"])
                elif query == "properties.configuration.ingress.fqdn":
                    print("fixture-api.example.invalid")
                elif query == "properties.latestRevisionName":
                    print("fixture-api--new")
                elif query == "properties.latestReadyRevisionName":
                    prior_calls = [
                        json.loads(line)
                        for line in Path(os.environ["TEST_CALL_LOG"]).read_text().splitlines()
                    ]
                    attempt = sum(
                        "properties.latestReadyRevisionName" in call["args"]
                        for call in prior_calls
                    )
                    print(
                        "fixture-api--new"
                        if attempt >= int(os.environ["TEST_READY_AFTER"])
                        else "fixture-api--old"
                    )
                elif query.startswith("{apiUrl:"):
                    print(json.dumps({
                        "apiUrl": "fixture-api.example.invalid",
                        "image": "fixture-image",
                        "revision": "fixture-revision",
                        "mlflowPassword": "shared-mlflow-password",
                    }))
                else:
                    raise AssertionError(f"Unexpected Azure query: {query}")
                raise SystemExit(0)
            if args[:2] == ["containerapp", "update"]:
                raise SystemExit(0)
            if args[:3] == ["containerapp", "secret", "set"]:
                raise SystemExit(0)
            raise AssertionError(f"Unexpected Azure call: {args}")
            """
        ),
        encoding="utf-8",
    )
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for tool in ("az", "curl", "python3", "sleep"):
        wrapper = stub_bin / tool
        wrapper.write_text(
            '#!/usr/bin/env bash\nexec "$TEST_PYTHON" "$TEST_COMMAND_DRIVER" '
            + tool
            + ' "$@"\n',
            encoding="utf-8",
            newline="\n",
        )
        wrapper.chmod(0o700)
    environment = os.environ.copy()
    environment.update(
        {
            "TEST_CALL_LOG": command_log.as_posix(),
            "TEST_COMMAND_DRIVER": driver.as_posix(),
            "TEST_PYTHON": Path(sys.executable).as_posix(),
            "TEST_REVISION_MODE": mode,
            "TEST_CONTAINER_COUNT": count,
            "TEST_READY_AFTER": str(ready_after),
            "RESOURCE_GROUP": "fixture-resource-group",
            "API_APP": "fixture-api",
            "MLFLOW_APP": "fixture-mlflow",
            "IMAGE": "example.invalid/api:offline-test",
        }
    )
    # Git Bash needs a POSIX PATH entry; Unix Bash accepts the same command.
    launcher = textwrap.dedent(
        """
        stub_bin="$1"
        if command -v cygpath >/dev/null; then
            stub_bin="$(cygpath -u "$stub_bin")"
        fi
        export PATH="$stub_bin:$PATH"
        exec bash "$2" "$3"
        """
    )
    result = subprocess.run(
        [
            _bash(),
            "--noprofile",
            "--norc",
            "-c",
            launcher,
            "offline-connection-test",
            stub_bin.as_posix(),
            CONNECT_SCRIPT.as_posix(),
            credentials.as_posix(),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    calls = (
        [json.loads(line) for line in command_log.read_text(encoding="utf-8").splitlines()]
        if command_log.exists()
        else []
    )
    return result, calls


def _mutations(calls):
    return [
        call
        for call in calls
        if call["tool"] == "az"
        and (
            call["args"][:2] == ["containerapp", "update"]
            or call["args"][:3] == ["containerapp", "secret", "set"]
        )
    ]


def test_connection_uses_secret_reference_service_identity_and_health_check(tmp_path):
    result, calls = _connect(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert SYNTHETIC_PASSWORD not in result.stdout + result.stderr
    mutations = _mutations(calls)
    assert len(mutations) == 3, calls
    keep_awake, secret, api_update = [call["args"] for call in mutations]
    assert keep_awake[keep_awake.index("-n") + 1] == "fixture-mlflow"
    assert keep_awake[keep_awake.index("--min-replicas") + 1] == "1"
    assert secret[:3] == ["containerapp", "secret", "set"]
    assert secret[secret.index("-n") + 1] == "fixture-api"
    assert secret[secret.index("--secrets") + 1] == (
        f"shared-mlflow-password={SYNTHETIC_PASSWORD}"
    )
    assert api_update[api_update.index("-n") + 1] == "fixture-api"
    assert api_update[api_update.index("--image") + 1] == "example.invalid/api:offline-test"
    assert api_update[api_update.index("--remove-env-vars") + 1] == "MLFLOW_TEAM_ERP"
    assert "MLFLOW_TRACKING_PASSWORD=secretref:shared-mlflow-password" in api_update
    assert SYNTHETIC_PASSWORD not in " ".join(api_update)
    assert "MLFLOW_TRACKING_URI=https://tracking.example.invalid" in api_update
    assert "MLFLOW_TRACKING_USERNAME=azure-rag-api" in api_update
    assert "MLFLOW_EXPERIMENT_ID=42" in api_update
    assert "MLFLOW_EXPERIMENT_NAME=synthetic shared experiment" in api_update
    assert "MLFLOW_TEAM_MEMBER=Azure RAG API" in api_update
    assert "MLFLOW_EXECUTION_SOURCE=azure-container-app-api" in api_update
    assert "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false" in api_update
    assert not any(arg.startswith("MLFLOW_TEAM_ERP=") for arg in api_update)
    health_checks = [call for call in calls if call["tool"] == "curl"]
    assert len(health_checks) == 1
    assert health_checks[0]["args"][-1] == "https://fixture-api.example.invalid/health"


def test_old_healthy_revision_cannot_satisfy_updated_revision_readiness(tmp_path):
    result, calls = _connect(tmp_path, ready_after=2)

    assert result.returncode == 0, result.stdout + result.stderr
    ready_queries = [
        index
        for index, call in enumerate(calls)
        if "properties.latestReadyRevisionName" in call["args"]
    ]
    curl_calls = [index for index, call in enumerate(calls) if call["tool"] == "curl"]
    assert len(ready_queries) == 2
    assert len(curl_calls) == 1
    assert curl_calls[0] > ready_queries[1]
    assert any(call["tool"] == "sleep" for call in calls)


@pytest.mark.parametrize(
    "changes",
    [
        {"MLFLOW_TRACKING_USERNAME": "personal-account"},
        {"MLFLOW_TRACKING_PASSWORD": "too-short"},
        {"MLFLOW_TRACKING_URI": "http://tracking.example.invalid"},
        {"MLFLOW_TRACKING_URI": "https://tracking.example.invalid/#/experiments/42"},
    ],
)
def test_invalid_service_credentials_prevent_all_azure_mutations(tmp_path, changes):
    result, calls = _connect(tmp_path, credential_changes=changes)

    assert result.returncode != 0
    assert "Invalid credentials file" in result.stderr
    assert _mutations(calls) == []
    assert not any(call["tool"] == "curl" for call in calls)
    assert SYNTHETIC_PASSWORD not in result.stdout + result.stderr


def test_credentials_are_parsed_as_literals_and_never_executed(tmp_path):
    marker = tmp_path / "must-not-be-created"
    expression = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    result, calls = _connect(tmp_path, extra_line=f"UNTRUSTED={expression}\n")

    assert result.returncode != 0
    assert not marker.exists()
    assert _mutations(calls) == []


@pytest.mark.parametrize("mode,count", [("Multiple", "1"), ("Single", "2")])
def test_unsupported_api_layout_is_rejected_before_azure_mutations(tmp_path, mode, count):
    result, calls = _connect(tmp_path, mode=mode, count=count)

    assert result.returncode != 0
    assert _mutations(calls) == []
    assert not any(call["tool"] == "curl" for call in calls)
    assert SYNTHETIC_PASSWORD not in result.stdout + result.stderr
