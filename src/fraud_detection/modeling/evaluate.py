"""Métricas y selección de umbral apropiadas para clasificación desbalanceada."""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true: Any, probabilities: Any, objective: str = "f1") -> float:
    """Selecciona el umbral en validación maximizando F1 o recall."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return 0.5
    if objective == "recall":
        eligible = np.flatnonzero(precision[:-1] >= 0.5)
        if eligible.size == 0:
            return float(thresholds[np.argmax(recall[:-1])])
        return float(thresholds[eligible[np.argmax(recall[eligible])]])
    if objective != "f1":
        raise ValueError("threshold_objective debe ser 'f1' o 'recall'.")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true: Any, probabilities: Any, threshold: float) -> dict[str, Any]:
    """Calcula métricas de ranking y de clasificación con umbral explícito."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    predictions = (scores >= threshold).astype(int)
    has_both_classes = len(np.unique(y)) == 2
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    return {
        "rows": len(y),
        "fraud_prevalence": float(y.mean()) if len(y) else None,
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y, scores)) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, scores)) if has_both_classes else None,
        "precision": float(precision_score(y, predictions, zero_division=0)) if len(y) else None,
        "recall": float(recall_score(y, predictions, zero_division=0)) if len(y) else None,
        "f1": float(f1_score(y, predictions, zero_division=0)) if len(y) else None,
        "confusion_matrix": {
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
        },
    }


def save_evaluation_figures(y_true: Any, probabilities: Any, threshold: float, output_dir: Any) -> list[str]:
    """Guarda curvas Precision-Recall y matriz de confusión para el reporte."""
    from pathlib import Path

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    precision, recall, _ = precision_recall_curve(y, scores)
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y, predictions, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#3274a1")
    ax.set(xlabel="Recall", ylabel="Precision", title="Curva Precision-Recall")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    pr_path = output / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicción", ylabel="Real", title="Matriz de confusión")
    ax.set_xticklabels(["Legítima", "Fraude"])
    ax.set_yticklabels(["Legítima", "Fraude"])
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = output / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)
    return [str(pr_path), str(cm_path)]
