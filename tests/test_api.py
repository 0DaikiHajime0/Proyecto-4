"""Pruebas del contrato HTTP de la API de inferencia."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.main import _state, app

TRANSACTION = {
    "step": 420,
    "type": "TRANSFER",
    "amount": 350000.0,
    "nameOrig": "C1231006815",
    "oldbalanceOrg": 350000.0,
    "newbalanceOrig": 0.0,
    "nameDest": "M1979787155",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "isFlaggedFraud": 0,
}


class DummyModel:
    def predict_proba(self, frame):
        return np.array([[0.0, 0.9]] * len(frame))


def client() -> TestClient:
    _state.update(
        model=DummyModel(),
        metadata={"threshold": 0.5, "model_name": "random_forest"},
        reference_stats=None,
    )
    return TestClient(app)


def test_health_and_predict_contract():
    api = client()
    assert api.get("/health").json()["status"] == "ok"
    response = api.post("/predict", json=TRANSACTION)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 1
    assert body["label"] == "FRAUDE"
    assert body["fraud_probability"] == 0.9
    assert body["threshold"] == 0.5


def test_type_aliases_are_normalized():
    api = client()
    for value in ("CASH_OUT", "CASH-OUT", "cash_out"):
        response = api.post("/predict", json={**TRANSACTION, "type": value})
        assert response.status_code == 200


def test_predict_rejects_invalid_type_and_amount():
    api = client()
    invalid_type = api.post("/predict", json={**TRANSACTION, "type": "INVALID"})
    assert invalid_type.status_code == 422
    negative_amount = api.post("/predict", json={**TRANSACTION, "amount": -1})
    assert negative_amount.status_code == 422


def test_batch_and_metrics():
    api = client()
    response = api.post("/predict/batch", json={"transactions": [TRANSACTION, TRANSACTION]})
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert response.json()["fraud_count"] == 2
    metrics = api.get("/metrics").text
    assert "prediction_requests_total" in metrics
    assert "prediction_drift_total" in metrics
