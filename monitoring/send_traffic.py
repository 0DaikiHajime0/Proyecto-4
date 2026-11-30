"""Genera tráfico de ejemplo contra la API para evidencias de Grafana."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
]


def _payload(row: pd.Series) -> dict:
    return {
        "step": int(row["step"]),
        "type": str(row["type"]),
        "amount": float(row["amount"]),
        "nameOrig": str(row["nameOrig"]),
        "oldbalanceOrg": float(row["oldbalanceOrg"]),
        "newbalanceOrig": float(row["newbalanceOrig"]),
        "nameDest": str(row["nameDest"]),
        "oldbalanceDest": float(row["oldbalanceDest"]),
        "newbalanceDest": float(row["newbalanceDest"]),
        "isFlaggedFraud": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Envía transacciones de ejemplo a /predict.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = ROOT / "data/interim/production.csv"
    if not source.exists():
        raise SystemExit("Ejecuta prepare-data antes de generar tráfico.")
    frame = pd.read_csv(source, usecols=COLUMNS)
    sample = frame.sample(n=min(args.rows, len(frame)), random_state=args.seed)
    requests = 0
    fraud = 0
    drift = 0
    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        for index, (_, row) in enumerate(sample.iterrows()):
            payload = _payload(row)
            if index % 4 == 0:
                payload["type"] = "TRANSFER"
                payload["amount"] = payload["amount"] * 50 + 1_000_000
                payload["oldbalanceOrg"] = payload["amount"]
                payload["newbalanceOrig"] = 0.0
                payload["oldbalanceDest"] = 0.0
                payload["newbalanceDest"] = 0.0
                payload["nameDest"] = "M999999999"
            response = client.post("/predict", json=payload)
            response.raise_for_status()
            body = response.json()
            requests += 1
            fraud += int(body["prediction"])
            drift += int(body["drift_detected"])
    print(
        json.dumps(
            {"requests": requests, "fraud_predictions": fraud, "drift_predictions": drift},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
