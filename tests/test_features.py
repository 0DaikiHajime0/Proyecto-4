from __future__ import annotations

import numpy as np

from fraud_detection.features.build import FraudFeatureBuilder


def test_feature_builder_creates_expected_features_and_excludes_identifiers(transactions):
    features = FraudFeatureBuilder().fit_transform(transactions.head(5))
    assert np.isclose(
        features.iloc[0]["errorBalanceOrig"],
        transactions.iloc[0]["oldbalanceOrg"]
        - transactions.iloc[0]["amount"]
        - transactions.iloc[0]["newbalanceOrig"],
    )
    assert features.iloc[0]["isMerchantDest"] == 1
    assert "isFraud" not in features
    assert "nameOrig" not in features
    assert "nameDest" not in features
    assert "isFlaggedFraud" not in features


def test_ratio_is_finite_when_source_balance_is_zero(transactions):
    sample = transactions.head(1).copy()
    sample.loc[:, "oldbalanceOrg"] = 0
    features = FraudFeatureBuilder().fit_transform(sample)
    assert np.isfinite(features["ratioAmountOrig"].dropna()).all()
