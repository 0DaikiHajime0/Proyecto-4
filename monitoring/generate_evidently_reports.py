"""Genera reportes Evidently de drift por periodo de producción."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fraud_detection.monitoring.evidently_report import write_evidently_report

ROOT = Path(__file__).resolve().parents[1]
PERIODS = (("401-500", 401, 500), ("501-600", 501, 600), ("601-743", 601, 743))
COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]
PROJECT = "paysim-fraud"


def main() -> None:
    reference = pd.read_csv(ROOT / "data/interim/reference.csv", usecols=COLUMNS)
    production = pd.read_csv(ROOT / "data/interim/production.csv", usecols=COLUMNS)
    output = ROOT / "reports/evidently"
    output.mkdir(parents=True, exist_ok=True)
    reference_sample = reference.sample(n=min(10000, len(reference)), random_state=7)
    reports = []
    for label, start, end in PERIODS:
        current = production.loc[production["step"].between(start, end)]
        current_sample = current.sample(n=min(10000, len(current)), random_state=7)
        path = write_evidently_report(reference_sample, current_sample, output / f"{label}.html")
        reports.append(
            {
                "project": PROJECT,
                "period": label,
                "steps": [start, end],
                "rows": int(len(current)),
                "file": path.name,
            }
        )
    manifest = {"project": PROJECT, "reports": reports}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
