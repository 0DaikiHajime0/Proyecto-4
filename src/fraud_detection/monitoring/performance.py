"""Evaluación del rendimiento y señales de drift supervisado por ventanas temporales."""

from __future__ import annotations

from typing import Any

import pandas as pd

from fraud_detection.modeling.evaluate import compute_metrics


def evaluate_performance_windows(
    current: pd.DataFrame,
    model: Any,
    threshold: float,
    window_steps: int = 24,
    time_column: str = "step",
    target_column: str = "isFraud",
) -> dict[str, Any]:
    """Calcula rendimiento y prevalencia etiquetada por ventanas de tiempo.

    Sin etiquetas reales devuelve explícitamente unavailable; no estima performance
    usando predicciones como si fueran verdad de terreno.
    """
    if target_column not in current.columns:
        return {
            "available": False,
            "reason": "No hay etiquetas actuales para calcular métricas de rendimiento.",
            "window_steps": window_steps,
            "windows": [],
        }
    if current.empty:
        return {
            "available": False,
            "reason": "No hay transacciones para evaluar.",
            "window_steps": window_steps,
            "windows": [],
        }
    if window_steps <= 0:
        raise ValueError("window_steps debe ser mayor que cero.")

    frame = current.copy()
    first_step = int(pd.to_numeric(frame[time_column]).min())
    window_start = (
        (pd.to_numeric(frame[time_column]) - first_step) // window_steps
    ) * window_steps + first_step
    frame["_monitor_window_start"] = window_start.astype(int)
    reports: list[dict[str, Any]] = []
    for start, window in frame.groupby("_monitor_window_start", sort=True):
        probabilities = model.predict_proba(window)[:, 1]
        metrics = compute_metrics(window[target_column], probabilities, threshold)
        reports.append(
            {
                "step_start": int(start),
                "step_end": int(window[time_column].max()),
                "rows": len(window),
                "target_prevalence": float(pd.to_numeric(window[target_column]).mean()),
                "metrics": metrics,
            }
        )
    return {
        "available": True,
        "window_steps": window_steps,
        "windows": reports,
        "interpretation": (
            "Cambios de prevalencia o rendimiento son señales para investigar; "
            "no demuestran por sí solos concept drift ni causalidad."
        ),
    }
