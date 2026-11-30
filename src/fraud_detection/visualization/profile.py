"""Perfil de datos y gráficos exploratorios del dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def profile_dataset(frame: pd.DataFrame, output_dir: str | Path) -> dict[str, Any]:
    """Guarda perfil tabular, balance de clases y gráficos de diagnóstico."""
    output = Path(output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    target = "isFraud"
    profile: dict[str, Any] = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_by_column": {key: int(value) for key, value in frame.isna().sum().items()},
        "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
        "numeric_summary": frame.select_dtypes(include="number").describe().to_dict(),
        "fraud_by_type": {},
    }
    if target in frame:
        counts = frame[target].value_counts().sort_index()
        profile["target_counts"] = {str(key): int(value) for key, value in counts.items()}
        profile["fraud_prevalence"] = float(frame[target].mean())
        by_type = frame.groupby("type", dropna=False)[target].agg(["count", "mean"])
        profile["fraud_by_type"] = {
            str(kind): {"count": int(row["count"]), "fraud_rate": float(row["mean"])}
            for kind, row in by_type.iterrows()
        }

        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot.bar(ax=ax, color=["#4c78a8", "#e45756"][: len(counts)])
        ax.set_title("Distribución de la variable objetivo")
        ax.set_xlabel("isFraud")
        ax.set_ylabel("Transacciones")
        fig.tight_layout()
        fig.savefig(figures / "target_balance.png", dpi=140)
        plt.close(fig)

        rates = by_type["mean"].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        rates.plot.bar(ax=ax, color="#f58518")
        ax.set_title("Tasa de fraude por tipo de transacción")
        ax.set_ylabel("Tasa de fraude")
        fig.tight_layout()
        fig.savefig(figures / "fraud_rate_by_type.png", dpi=140)
        plt.close(fig)

    if "amount" in frame:
        fig, ax = plt.subplots(figsize=(8, 4))
        np.log1p(frame["amount"].clip(lower=0)).plot.hist(ax=ax, bins=60, logy=True)
        ax.set_title("Distribución del monto")
        ax.set_xlabel("log1p(amount)")
        fig.tight_layout()
        fig.savefig(figures / "amount_distribution.png", dpi=140)
        plt.close(fig)

    path = output / "data_profile.json"
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return {"profile": str(path), "figures_dir": str(figures), **profile}
