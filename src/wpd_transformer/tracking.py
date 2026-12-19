"""Lightweight zero-dependency experiment tracker (JSONL) with optional MLflow mirror."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def log_experiment(
    output_dir: str | Path,
    run_name: str,
    mode: str,
    cfg_dict: Dict[str, Any],
    metrics: Dict[str, Any],
    use_mlflow: bool = False,
) -> Path:
    """Append a structured experiment record to ``<output_dir>/experiments.jsonl``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "experiments.jsonl"

    cfg_hash = hashlib.sha1(json.dumps(cfg_dict, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "mode": mode,
        "git_sha": _git_sha(),
        "config_hash": cfg_hash,
        "metrics": metrics,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=float) + "\n")

    if use_mlflow:
        _try_log_mlflow(run_name, mode, cfg_dict, metrics)

    return log_path


def _try_log_mlflow(
    run_name: str,
    mode: str,
    cfg_dict: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    try:
        import mlflow
    except ImportError:
        logger.info("mlflow not installed; skipped MLflow logging (JSONL still recorded).")
        return

    try:
        mlflow.set_experiment(f"wpd-transformer-{mode}")
        with mlflow.start_run(run_name=run_name):
            for sec, val in cfg_dict.items():
                if isinstance(val, dict):
                    for k, v in val.items():
                        if isinstance(v, (int, float, str, bool)):
                            mlflow.log_param(f"{sec}.{k}", v)
            for m_name, m_dict in metrics.items():
                if isinstance(m_dict, dict):
                    for k, v in m_dict.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            try:
                                fv = float(v)
                                if fv == fv and abs(fv) < 1e12:
                                    mlflow.log_metric(f"{m_name}.{k}", fv)
                            except Exception:
                                pass
    except Exception as exc:
        logger.warning("MLflow logging failed: %s", exc)
