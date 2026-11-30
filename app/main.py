"""API de inferencia del modelo de fraude PaySim con métricas y detección de drift."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

from app.schemas import BatchRequest, TransactionRequest
from fraud_detection.config import load_config
from fraud_detection.features.build import FraudFeatureBuilder

SERVICE_VERSION = "1.0.0"
DRIFT_Z_THRESHOLD = float(os.environ.get("DRIFT_Z_THRESHOLD", "4.0"))

PREDICTION_REQUESTS = Counter(
    "prediction_requests_total", "Número total de peticiones de predicción"
)
PREDICTION_FRAUD = Counter(
    "prediction_fraud_total", "Número total de predicciones positivas de fraude"
)
PREDICTION_DRIFT = Counter(
    "prediction_drift_total", "Número total de predicciones con datos fuera de referencia"
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds", "Latencia de la predicción", buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 1.0)
)
MODEL_INFO = Gauge(
    "model_info", "Información del modelo desplegado", ["model_name", "version"]
)

@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_state()
    yield


app = FastAPI(
    title="PaySim Fraud Detection API",
    version=SERVICE_VERSION,
    description="Clasificación supervisada de fraude financiero con monitoreo integrado.",
    lifespan=lifespan,
)

_state: dict[str, Any] = {
    "model": None,
    "metadata": {},
    "reference_stats": None,
    "model_path": None,
    "config": None,
}


def _load_state() -> None:
    config = load_config()
    model_dir = Path(config["paths"]["models"])
    model_path = model_dir / "best_model.pkl"
    metadata_path = model_dir / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No existe el artefacto {model_path}. Ejecuta: fraud-detection train --automl"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    stats_path = model_dir / "reference_stats.json"
    reference_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    _state.update(
        {
            "model": joblib.load(model_path),
            "metadata": metadata,
            "reference_stats": reference_stats,
            "model_path": str(model_path),
            "config": config,
        }
    )
    MODEL_INFO.labels(
        model_name=str(metadata.get("model_name", "unknown")), version=SERVICE_VERSION
    ).set(1)


def _frame_from_request(request: TransactionRequest) -> pd.DataFrame:
    return pd.DataFrame([request.model_dump() if hasattr(request, "model_dump") else request.dict()])


def _detect_drift(frame: pd.DataFrame) -> list[str]:
    stats = _state.get("reference_stats")
    if not stats:
        return []
    features = FraudFeatureBuilder().transform(frame)
    row = features.iloc[0]
    reasons: list[str] = []
    for column, params in stats.get("numeric", {}).items():
        value = pd.to_numeric(row[column], errors="coerce")
        mean = float(params["mean"])
        std = max(float(params["std"]), 1e-6)
        z_score = abs((float(value) - mean) / std) if np.isfinite(value) else float("inf")
        if z_score > DRIFT_Z_THRESHOLD:
            reasons.append(f"{column}:z={z_score:.1f}")
    for column, allowed in stats.get("categorical", {}).items():
        value = str(row[column])
        if value not in allowed:
            reasons.append(f"{column}={value}")
    return reasons[:5]


def _predict_one(request: TransactionRequest) -> dict[str, Any]:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado.")
    metadata = _state["metadata"]
    threshold = float(metadata.get("threshold", 0.5))
    frame = _frame_from_request(request)
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(probability >= threshold)
    drift_reasons = _detect_drift(frame)
    PREDICTION_REQUESTS.inc()
    if prediction:
        PREDICTION_FRAUD.inc()
    if drift_reasons:
        PREDICTION_DRIFT.inc()
    return {
        "fraud_probability": round(probability, 6),
        "prediction": prediction,
        "label": "FRAUDE" if prediction else "LEGITIMA",
        "threshold": threshold,
        "model_name": metadata.get("model_name", "unknown"),
        "drift_detected": bool(drift_reasons),
        "drift_reasons": drift_reasons,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if _state.get("model") is not None else "degraded",
        "service_version": SERVICE_VERSION,
        "model_name": _state["metadata"].get("model_name"),
        "threshold": _state["metadata"].get("threshold"),
        "reference_stats_loaded": _state.get("reference_stats") is not None,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    metadata = dict(_state["metadata"])
    metadata["service_version"] = SERVICE_VERSION
    return metadata


@app.post("/predict")
def predict(request: TransactionRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        return _predict_one(request)
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - started)


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest) -> dict[str, Any]:
    started = time.perf_counter()
    results = [_predict_one(request) for request in batch.transactions]
    PREDICTION_LATENCY.observe(time.perf_counter() - started)
    return {
        "count": len(results),
        "fraud_count": sum(result["prediction"] for result in results),
        "drift_count": sum(bool(result["drift_reasons"]) for result in results),
        "predictions": results,
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
