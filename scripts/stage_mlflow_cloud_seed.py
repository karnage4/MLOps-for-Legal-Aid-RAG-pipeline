"""Create a consistent, untracked Docker seed from the live MLflow runtime."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_RUNTIME = WORKSPACE_ROOT / "shared-mlflow-runtime" / "local-proof-2026-11-29"
DEFAULT_SEED = PROJECT_ROOT / "deploy" / "mlflow" / "seed"


def stage_seed(runtime: Path, destination: Path) -> dict[str, int | str]:
    """Use SQLite's online backup API, then copy the small artifact tree."""
    source_database = runtime / "mlflow.db"
    source_artifacts = runtime / "mlruns"
    if not source_database.is_file():
        raise FileNotFoundError(f"Missing runtime database: {source_database}")
    if not source_artifacts.is_dir():
        raise FileNotFoundError(f"Missing runtime artifacts: {source_artifacts}")

    destination.mkdir(parents=True, exist_ok=True)
    staged_database = destination / "mlflow.db"
    staged_artifacts = destination / "mlruns"
    if staged_database.exists():
        staged_database.unlink()
    if staged_artifacts.exists():
        shutil.rmtree(staged_artifacts)

    with sqlite3.connect(source_database) as source, sqlite3.connect(
        staged_database
    ) as target:
        source.backup(target)
        integrity = target.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok":
        raise RuntimeError(f"Staged database integrity check failed: {integrity}")

    shutil.copytree(source_artifacts, staged_artifacts)
    artifact_files = sum(1 for path in staged_artifacts.rglob("*") if path.is_file())
    return {
        "database_bytes": staged_database.stat().st_size,
        "artifact_files": artifact_files,
        "destination": str(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--destination", type=Path, default=DEFAULT_SEED)
    args = parser.parse_args()
    report = stage_seed(args.runtime.resolve(), args.destination.resolve())
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
