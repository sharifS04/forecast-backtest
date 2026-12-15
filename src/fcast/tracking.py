"""Lightweight experiment tracking: every run is saved as JSON; MLflow is used too if requested."""

from __future__ import annotations

import json
import time
from pathlib import Path


def log_run(params: dict, leaderboard: dict, out_dir: str = "runs", use_mlflow: bool = False) -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(out_dir) / f"run-{stamp}.json"
    path.write_text(json.dumps({"params": params, "results": leaderboard}, indent=2))

    if use_mlflow:  # pragma: no cover
        try:
            import mlflow
        except ImportError as e:
            raise SystemExit("pip install mlflow to use --mlflow") from e
        mlflow.set_experiment("fcast")
        for model_name, m in leaderboard.items():
            with mlflow.start_run(run_name=model_name):
                mlflow.log_params({**params, "model": model_name})
                mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})
    return path
