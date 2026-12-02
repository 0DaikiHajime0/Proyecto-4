"""Publica el run productivo existente en MLflow/DagsHub sin reentrenar.

Útil cuando el artefacto ya fue generado localmente y solo se necesita registrar
métricas, parámetros, artefactos y el modelo en el servidor de tracking.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_detection.config import load_config  # noqa: E402
from fraud_detection.modeling.predict import load_model  # noqa: E402
from fraud_detection.modeling.train import _log_mlflow  # noqa: E402


def _flatten(prefix: str, values: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            flat[f"{prefix}{key}"] = float(value)
        elif isinstance(value, dict):
            flat.update(_flatten(f"{prefix}{key}_", value))
    return flat


def main() -> None:
    config = load_config()
    model_dir = Path(config["paths"]["models"])
    report_dir = Path(config["paths"]["reports"])

    model, metadata = load_model(config)
    metrics = _flatten("validation_", metadata.get("validation_metrics", {}))
    production_path = report_dir / "production_metrics.json"
    if production_path.exists():
        production = json.loads(production_path.read_text(encoding="utf-8"))
        metrics.update(_flatten("production_", production))

    parameters: dict[str, Any] = {
        **(metadata.get("selected_hyperparameters") or {}),
        "development_step": metadata.get("development_step"),
        "validation_step": metadata.get("validation_step"),
        "source_data": metadata.get("source_data"),
        "dataset_dvc_hash": metadata.get("dataset_dvc_hash"),
        "synthetic_demo": metadata.get("synthetic_demo"),
    }
    automl = metadata.get("automl", {})
    if "trials" in automl:
        parameters["automl_trials"] = automl["trials"]
        parameters["optuna_version"] = automl.get("optuna_version")
    parameters["scikit_learn_version"] = metadata.get("environment", {}).get("scikit_learn")

    extra_artifacts = [
        report_dir / "automl_trials.csv",
        report_dir / "production_metrics.json",
        report_dir / "global_feature_importance.csv",
        report_dir / "data_split.json",
        report_dir / "data_validation.json",
        report_dir / "production_predictions.csv",
        model_dir / "reference_stats.json",
    ]

    run_id = _log_mlflow(
        model_name=str(metadata.get("model_name", "random_forest")),
        metrics=metrics,
        threshold=float(metadata["threshold"]),
        model_path=model_dir / "best_model.pkl",
        metadata_path=model_dir / "metadata.json",
        validation_predictions_path=report_dir / "validation_predictions.csv",
        parameters=parameters,
        extra_artifacts=extra_artifacts,
        model=model,
    )
    if not run_id:
        raise SystemExit("No se pudo publicar el run en MLflow/DagsHub.")

    metadata["mlflow_run_id"] = run_id
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"run_id={run_id}")


if __name__ == "__main__":
    main()
