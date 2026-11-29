"""MLflow experiment tracking integration for bikesharing demand forecasting."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional
import mlflow


os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def get_git_commit() -> Optional[str]:
    """Get current git commit hash if in a git repository."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


class MLflowTracker:
    """Manages MLflow experiment tracking, runs, metrics, and artifact registration."""

    def __init__(self, tracking_uri: Optional[str] = None):
        if tracking_uri is None:
            # Default to SQLite database backend
            default_db = Path("data/results/mlflow.db").resolve()
            default_db.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{default_db.as_posix()}")
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)

    def log_evaluation_artifact(
        self,
        artifact_path: str | Path,
        experiment_name: str = "bikeshare-demand-experiments",
        run_name: Optional[str] = None,
    ) -> str:
        """Log a validated evaluation artifact JSON into MLflow."""
        p = Path(artifact_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Artifact not found: {p}")

        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)

        model = data.get("model", "unknown")
        config = data.get("configuration", {})
        evaluations = data.get("evaluations", [])

        mlflow.set_experiment(experiment_name)
        active_run_name = run_name or f"{model}-{p.stem}"

        with mlflow.start_run(run_name=active_run_name) as run:
            # Log Parameters
            mlflow.log_param("model", model)
            mlflow.log_param("schema_version", data.get("schema_version", "1.0.0"))
            git_commit = get_git_commit()
            if git_commit:
                mlflow.log_param("git_commit", git_commit)

            for k, v in config.items():
                if v is not None:
                    mlflow.log_param(k, str(v))

            # Aggregate and Log Evaluation Metrics
            maes, rmses, wapes = [], [], []
            for ev in evaluations:
                m = ev.get("metrics", {})
                if "mae" in m and m["mae"] is not None:
                    maes.append(float(m["mae"]))
                if "rmse" in m and m["rmse"] is not None:
                    rmses.append(float(m["rmse"]))
                if "wape" in m and m["wape"] is not None:
                    wapes.append(float(m["wape"]))

            if maes:
                mlflow.log_metric("mean_mae", sum(maes) / len(maes))
            if rmses:
                mlflow.log_metric("mean_rmse", sum(rmses) / len(rmses))
            if wapes:
                mlflow.log_metric("mean_wape", sum(wapes) / len(wapes))

            mlflow.log_metric("evaluation_series_count", len(evaluations))

            # Log Artifact File
            mlflow.log_artifact(str(p), artifact_path="results")
            return run.info.run_id
