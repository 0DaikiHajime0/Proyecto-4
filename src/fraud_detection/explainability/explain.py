"""Importancias globales y contribuciones lineales locales."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def explain_pipeline(
    model: Any,
    frame: pd.DataFrame,
    output_dir: str | Path,
    use_shap: bool = False,
) -> dict[str, Any]:
    """Genera importancia global y, para modelos lineales, contribuciones locales."""
    output = Path(output_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    features = model.named_steps["features"].transform(frame)
    transformed = model.named_steps["preprocessor"].transform(features)
    classifier = model.named_steps["classifier"]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(classifier, "coef_"):
        weights = np.abs(np.asarray(classifier.coef_)[0])
        signed = np.asarray(classifier.coef_)[0]
        kind = "absolute_logistic_coefficient"
    elif hasattr(classifier, "feature_importances_"):
        weights = np.asarray(classifier.feature_importances_)
        signed = weights
        kind = "random_forest_feature_importance"
    else:
        raise ValueError("El modelo no expone coeficientes ni importancias nativas.")
    importance = pd.DataFrame({"feature": names, "importance": weights, "signed_effect": signed})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(output / "global_feature_importance.csv", index=False)
    top = importance.head(20).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, max(4, len(top) * 0.32)))
    ax.barh(top["feature"], top["importance"], color="#3274a1")
    ax.set_title("Importancia global de features")
    ax.set_xlabel(kind)
    fig.tight_layout()
    fig.savefig(figures / "feature_importance.png", dpi=140)
    plt.close(fig)

    local_path: str | None = None
    if hasattr(classifier, "coef_") and len(frame):
        row = transformed[0]
        if hasattr(row, "toarray"):
            row = row.toarray().ravel()
        contribution = np.asarray(row).ravel() * np.asarray(classifier.coef_)[0]
        local = pd.DataFrame({"feature": names, "contribution_to_log_odds": contribution})
        local["absolute_contribution"] = local["contribution_to_log_odds"].abs()
        local = local.sort_values("absolute_contribution", ascending=False)
        local.to_csv(output / "local_explanation_first_row.csv", index=False)
        local_path = str(output / "local_explanation_first_row.csv")
    shap_paths: dict[str, str] = {}
    if use_shap:
        try:
            import shap
        except ImportError as exc:
            raise RuntimeError("Para --shap instala el extra: pip install -e '.[explainability]'") from exc
        background = transformed[: min(100, len(frame))]
        samples = transformed[: min(50, len(frame))]
        if hasattr(background, "toarray"):
            background = background.toarray()
            samples = samples.toarray()
        explainer = shap.Explainer(classifier, background, feature_names=names)
        explanation = explainer(samples)
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[:, :, -1]
        shap_importance = pd.DataFrame(
            {"feature": names, "mean_absolute_shap": np.abs(values).mean(axis=0)}
        ).sort_values("mean_absolute_shap", ascending=False)
        shap_importance.to_csv(output / "shap_global_importance.csv", index=False)
        shap.summary_plot(values, samples, feature_names=names, show=False, plot_type="bar")
        shap_plot = figures / "shap_summary.png"
        plt.gcf().tight_layout()
        plt.savefig(shap_plot, dpi=140, bbox_inches="tight")
        plt.close(plt.gcf())
        pd.DataFrame({"feature": names, "shap_value": values[0]}).assign(
            absolute_shap=lambda data: data["shap_value"].abs()
        ).sort_values("absolute_shap", ascending=False).to_csv(
            output / "shap_local_first_row.csv", index=False
        )
        shap_paths = {
            "global_csv": str(output / "shap_global_importance.csv"),
            "summary_plot": str(shap_plot),
            "local_csv": str(output / "shap_local_first_row.csv"),
        }
    return {
        "method": kind,
        "global_importance_csv": str(output / "global_feature_importance.csv"),
        "plot": str(figures / "feature_importance.png"),
        "local_explanation_csv": local_path,
        "shap": shap_paths or None,
        "rows_explained": len(frame),
    }
