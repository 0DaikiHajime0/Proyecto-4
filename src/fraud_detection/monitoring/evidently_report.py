"""Adaptador opcional para reportes Evidently sobre features del pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraud_detection.features.build import FraudFeatureBuilder


def write_evidently_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Genera HTML con Evidently cuando se solicita explícitamente."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report
        except ImportError as fallback_exc:
            raise RuntimeError(
                "Evidently no está instalado. Ejecuta: python -m pip install -e '.[monitoring]'"
            ) from fallback_exc

    reference_features = FraudFeatureBuilder().fit_transform(reference)
    current_features = FraudFeatureBuilder().fit_transform(current)
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(current_data=current_features, reference_data=reference_features)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_html = getattr(snapshot, "save_html", None) or getattr(report, "save_html", None)
    if save_html is None:
        raise RuntimeError("La versión instalada de Evidently no expone exportación HTML.")
    save_html(str(destination))
    return destination
