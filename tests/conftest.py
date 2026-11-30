from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def transactions() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = 1800
    step = np.linspace(1, 600, rows, dtype=int)
    kind = rng.choice(["PAYMENT", "TRANSFER", "CASH-OUT", "CASH-IN"], rows)
    amount = rng.uniform(50, 100000, rows)
    old_org = rng.uniform(1000, 250000, rows)
    fraud = ((amount > 60000) & np.isin(kind, ["TRANSFER", "CASH-OUT"])).astype(int)
    # Introducir negativos/no fraude para que las métricas y el ajuste no sean triviales.
    flip = rng.choice(rows, size=90, replace=False)
    fraud[flip] = 1 - fraud[flip]
    new_org = np.maximum(old_org - amount, 0)
    new_org = np.where(fraud == 1, 0, new_org)
    old_dest = rng.uniform(0, 90000, rows)
    new_dest = np.where(fraud == 1, old_dest, old_dest + amount)
    return pd.DataFrame(
        {
            "step": step,
            "type": kind,
            "amount": amount,
            "nameOrig": [f"C{i:08d}" for i in range(rows)],
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": [f"M{i:08d}" if i % 7 == 0 else f"C{i:08d}" for i in range(rows)],
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": fraud,
            "isFlaggedFraud": np.zeros(rows, dtype=int),
        }
    )


@pytest.fixture
def app_config(tmp_path):
    return {
        "columns": {"target": "isFraud", "time": "step", "categorical": ["type"]},
        "split": {"development_step": 400, "validation_step": 300},
        "training": {
            "random_state": 42,
            "threshold_objective": "f1",
            "threshold": None,
            "logistic_max_iter": 500,
            "logistic_C": 1.0,
            "forest_estimators": 20,
            "forest_max_samples": 0.25,
            "max_rows": None,
        },
        "monitoring": {"numeric_drift_threshold": 0.2, "max_rows": 10000},
        "paths": {
            "data": tmp_path / "input.csv",
            "interim": tmp_path / "interim",
            "processed": tmp_path / "processed",
            "reference": tmp_path / "reference",
            "models": tmp_path / "models",
            "reports": tmp_path / "reports",
        },
    }
