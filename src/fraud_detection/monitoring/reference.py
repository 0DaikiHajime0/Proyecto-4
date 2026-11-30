"""Estadísticas de referencia usadas por la API para detectar drift por petición."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.features.build import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FraudFeatureBuilder


def build_reference_stats(reference: pd.DataFrame, output_path: str | Path) -> Path:
    features = FraudFeatureBuilder().fit_transform(reference)
    stats: dict[str, Any] = {"rows": len(features), "numeric": {}, "categorical": {}}
    for column in NUMERIC_FEATURES:
        if column == "step":
            continue
        values = (
            pd.to_numeric(features[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        mean = float(values.mean()) if not values.empty else 0.0
        std = float(values.std(ddof=0)) if not values.empty else 1.0
        stats["numeric"][column] = {"mean": mean, "std": max(std, 1e-6)}
    for column in CATEGORICAL_FEATURES:
        stats["categorical"][column] = sorted(features[column].astype(str).unique().tolist())
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return destination
