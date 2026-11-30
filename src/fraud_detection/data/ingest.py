"""Lectura y validaciones del dataset PaySim."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "nameDest",
    "isFraud",
}
NUMERIC_COLUMNS = {
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
}


def validate_frame(frame: pd.DataFrame, require_target: bool = True) -> dict[str, Any]:
    """Valida el esquema básico sin modificar el DataFrame."""
    required = REQUIRED_COLUMNS if require_target else REQUIRED_COLUMNS - {"isFraud"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("El archivo de datos no contiene filas.")
    numeric = NUMERIC_COLUMNS if require_target else NUMERIC_COLUMNS - {"isFraud"}
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().sum() == 0:
            raise ValueError(f"La columna '{column}' no contiene valores numéricos válidos.")
    if require_target:
        target = pd.to_numeric(frame["isFraud"], errors="coerce")
        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError("La columna 'isFraud' debe contener únicamente 0 y 1.")
    step = pd.to_numeric(frame["step"], errors="coerce")
    if step.isna().any():
        raise ValueError("La columna 'step' contiene valores vacíos o no numéricos.")
    summary: dict[str, Any] = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "column_names": list(frame.columns),
        "missing_cells": int(frame.isna().sum().sum()),
        "step_min": float(step.min()),
        "step_max": float(step.max()),
        "unique_steps": int(step.nunique()),
    }
    if require_target:
        counts = pd.to_numeric(frame["isFraud"], errors="coerce").value_counts(dropna=False)
        summary["target_counts"] = {str(key): int(value) for key, value in counts.items()}
        summary["fraud_prevalence"] = float(pd.to_numeric(frame["isFraud"]).mean())
    return summary


def read_transactions(path: str | Path, require_target: bool = True) -> pd.DataFrame:
    """Lee CSV y valida su estructura; no altera el archivo original."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {source}. Descarga PaySim y configura paths.data "
            "en configs/default.yaml o usa --data para indicar su ubicación."
        )
    try:
        frame = pd.read_csv(source, low_memory=False)
    except Exception as exc:
        raise ValueError(f"No se pudo leer el CSV '{source}': {exc}") from exc
    validate_frame(frame, require_target=require_target)
    return frame
