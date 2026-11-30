"""Carga de modelo y scoring sin depender de la etiqueta."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud_detection.data.ingest import read_transactions


def load_model(config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    model_path = Path(config["paths"]["models"]) / "best_model.pkl"
    metadata_path = Path(config["paths"]["models"]) / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("No existe un modelo entrenado. Ejecuta primero el comando train.")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def score_frame(frame: pd.DataFrame, model: Any, threshold: float) -> pd.DataFrame:
    """Devuelve probabilidad y clase sin pasar la etiqueta al pipeline."""
    scores = model.predict_proba(frame)[:, 1]
    result = pd.DataFrame(index=frame.index)
    if "step" in frame:
        result["step"] = frame["step"]
    result["fraud_probability"] = scores
    result["prediction"] = (scores >= threshold).astype(int)
    if "isFraud" in frame:
        result["isFraud"] = frame["isFraud"].astype(int)
    return result.reset_index(drop=True)


def score_csv(path: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    model, metadata = load_model(config)
    frame = read_transactions(path, require_target=False)
    return score_frame(frame, model, float(metadata["threshold"]))
