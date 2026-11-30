"""Comparación de referencia y producción con PSI y chi-cuadrado."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from fraud_detection.features.build import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FraudFeatureBuilder,
)

EPSILON = 1e-6


def _psi(reference: pd.Series, current: pd.Series, bins: np.ndarray | None = None) -> float | None:
    ref = pd.to_numeric(reference, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    cur = pd.to_numeric(current, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if ref.empty or cur.empty:
        return None
    if bins is None:
        bins = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        if len(bins) < 2:
            bins = np.array([ref.min() - 1, ref.max() + 1], dtype=float)
        else:
            bins[0] = -np.inf
            bins[-1] = np.inf
    ref_counts = np.histogram(ref, bins=bins)[0].astype(float)
    cur_counts = np.histogram(cur, bins=bins)[0].astype(float)
    ref_pct = (ref_counts + EPSILON) / (ref_counts.sum() + EPSILON * len(ref_counts))
    cur_pct = (cur_counts + EPSILON) / (cur_counts.sum() + EPSILON * len(cur_counts))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _categorical_drift(reference: pd.Series, current: pd.Series) -> dict[str, Any]:
    ref = reference.fillna("__MISSING__").astype(str)
    cur = current.fillna("__MISSING__").astype(str)
    categories = sorted(set(ref) | set(cur))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    ref_pct = (ref_counts + EPSILON) / (ref_counts.sum() + EPSILON * len(categories))
    cur_pct = (cur_counts + EPSILON) / (cur_counts.sum() + EPSILON * len(categories))
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    p_value: float | None = None
    if len(categories) > 1:
        try:
            p_value = float(chi2_contingency(np.vstack([ref_counts, cur_counts]))[1])
        except ValueError:
            p_value = None
    return {"psi": psi, "chi_square_p_value": p_value, "categories": len(categories)}


def compare_distributions(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    psi_threshold: float = 0.2,
    categorical_psi_threshold: float | None = None,
    max_rows: int | None = 100000,
) -> dict[str, Any]:
    """Mide drift de features, scores predichos y prevalencia cuando hay etiquetas."""
    if max_rows:
        reference = reference.sample(n=min(max_rows, len(reference)), random_state=7)
        current = current.sample(n=min(max_rows, len(current)), random_state=7)
    ref_features = FraudFeatureBuilder().fit_transform(reference)
    cur_features = FraudFeatureBuilder().fit_transform(current)
    numeric: dict[str, Any] = {}
    categorical_threshold = (
        psi_threshold if categorical_psi_threshold is None else categorical_psi_threshold
    )
    # step cambia por construcción entre el pasado y el futuro; se reporta aparte para
    # contexto temporal y no se etiqueta como anomalía de distribución inesperada.
    for column in NUMERIC_FEATURES:
        if column == "step":
            continue
        value = _psi(ref_features[column], cur_features[column])
        numeric[column] = {
            "psi": value,
            "drift_detected": bool(value is not None and value >= psi_threshold),
        }
    categorical: dict[str, Any] = {}
    for column in CATEGORICAL_FEATURES:
        result = _categorical_drift(ref_features[column], cur_features[column])
        result["drift_detected"] = result["psi"] >= categorical_threshold
        categorical[column] = result

    target_column = "isFraud"
    target_shift = None
    if target_column in reference and target_column in current:
        target_shift = {
            "reference_prevalence": float(pd.to_numeric(reference[target_column]).mean()),
            "current_prevalence": float(pd.to_numeric(current[target_column]).mean()),
            "available": True,
        }
    else:
        target_shift = {
            "available": False,
            "reason": "No hay etiquetas actuales para evaluar target drift.",
        }
    return {
        "reference_rows_analyzed": len(reference),
        "current_rows_analyzed": len(current),
        "psi_threshold": float(psi_threshold),
        "categorical_psi_threshold": float(categorical_threshold),
        "time_context": {
            "reference_step_range": [
                float(reference["step"].min()),
                float(reference["step"].max()),
            ],
            "current_step_range": [float(current["step"].min()), float(current["step"].max())],
            "expected_temporal_shift": True,
        },
        "numeric_features": numeric,
        "categorical_features": categorical,
        "target_prevalence": target_shift,
        "drifted_features": [name for name, result in numeric.items() if result["drift_detected"]]
        + [name for name, result in categorical.items() if result["drift_detected"]],
    }


def write_drift_report(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "data_drift_report.json"
    html_path = output / "data_drift_report.html"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    rows: list[str] = []
    for group in ("numeric_features", "categorical_features"):
        for name, result in report[group].items():
            rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    html.escape(name),
                    html.escape(str(result.get("psi"))),
                    html.escape(str(result.get("chi_square_p_value", "—"))),
                    "Sí" if result.get("drift_detected") else "No",
                )
            )
    supervised = report.get("supervised_monitoring", {})
    performance_rows = []
    if supervised.get("available"):
        for window in supervised.get("windows", []):
            metrics = window.get("metrics", {})
            performance_rows.append(
                "<tr><td>{}–{}</td><td>{}</td><td>{:.6f}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                    window["step_start"],
                    window["step_end"],
                    window["rows"],
                    window["target_prevalence"],
                    metrics.get("pr_auc", "—"),
                    metrics.get("precision", "—"),
                    metrics.get("recall", "—"),
                )
            )
    performance_section = (
        "<h2>Rendimiento por ventana (requiere etiquetas)</h2>"
        "<table><thead><tr><th>Steps</th><th>Filas</th><th>Prevalencia fraude</th>"
        "<th>PR-AUC</th><th>Precisión</th><th>Recall</th></tr></thead><tbody>{}</tbody></table>"
        "<p>{}</p>"
    ).format(
        "".join(performance_rows)
        if performance_rows
        else "<tr><td colspan='6'>No disponible</td></tr>",
        html.escape(supervised.get("reason", supervised.get("interpretation", ""))),
    )
    document = """<!doctype html><html lang="es"><meta charset="utf-8">
<title>Reporte de drift</title><style>body{{font:16px sans-serif;max-width:1000px;margin:2rem auto}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:.5rem;text-align:left}}
</style><h1>Monitoreo de drift</h1><p>Filas referencia: {ref}; filas actuales: {cur};
umbral PSI numérico/categórico: {threshold} / {categorical_threshold}</p>
<p>Features con drift: {drifted}</p>
<table><thead><tr><th>Feature</th><th>PSI</th><th>p-value (categóricas)</th><th>Drift</th></tr></thead>
<tbody>{rows}</tbody></table><h2>Etiquetas</h2><pre>{target}</pre>
{performance_section}<p>PSI es una señal descriptiva; no confirma por sí sola deterioro del modelo.</p></html>""".format(
        ref=report["reference_rows_analyzed"],
        cur=report["current_rows_analyzed"],
        threshold=report["psi_threshold"],
        categorical_threshold=report["categorical_psi_threshold"],
        drifted=html.escape(", ".join(report["drifted_features"]) or "Ninguna"),
        rows="\n".join(rows),
        target=html.escape(json.dumps(report["target_prevalence"], ensure_ascii=False, indent=2)),
        performance_section=performance_section,
    )
    html_path.write_text(document, encoding="utf-8")
    return json_path, html_path
