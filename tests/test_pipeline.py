from __future__ import annotations

import json

import numpy as np

from fraud_detection.modeling.evaluate import (
    choose_threshold,
    compute_metrics,
    save_evaluation_figures,
)
from fraud_detection.modeling.predict import load_model, score_frame
from fraud_detection.modeling.train import train
from fraud_detection.monitoring.drift import compare_distributions, write_drift_report
from fraud_detection.monitoring.performance import evaluate_performance_windows


def test_threshold_and_metrics_are_computed_for_imbalance(tmp_path):
    y = np.array([0, 0, 0, 1, 1])
    probability = np.array([0.05, 0.1, 0.4, 0.7, 0.9])
    threshold = choose_threshold(y, probability)
    metrics = compute_metrics(y, probability, threshold)
    assert 0 <= threshold <= 1
    assert metrics["pr_auc"] > 0
    assert metrics["confusion_matrix"]["true_positive"] == 2
    figures = save_evaluation_figures(y, probability, threshold, tmp_path)
    assert len(figures) == 2


def test_training_scoring_explanation_inputs_and_drift(transactions, app_config):
    metadata = train(transactions, app_config)
    assert metadata["reference_rows"] > metadata["validation_rows"]
    model, loaded_metadata = load_model(app_config)
    assert loaded_metadata["model_name"] == "logistic_regression"
    production = transactions.loc[transactions.step > 400].head(100)
    predictions = score_frame(production, model, metadata["threshold"])
    assert len(predictions) == len(production)
    assert predictions["fraud_probability"].between(0, 1).all()
    assert "isFraud" in predictions
    unlabeled = score_frame(
        production.drop(columns=["isFraud", "isFlaggedFraud"]), model, metadata["threshold"]
    )
    assert "isFraud" not in unlabeled
    assert len(unlabeled) == len(production)

    reference = transactions.loc[transactions.step <= 400]
    drift = compare_distributions(reference, production, max_rows=1000)
    assert drift["target_prevalence"]["available"] is True
    assert "step" not in drift["drifted_features"]
    assert drift["time_context"]["expected_temporal_shift"] is True
    json_path, html_path = write_drift_report(drift, app_config["paths"]["reports"])
    assert json.loads(json_path.read_text(encoding="utf-8"))["reference_rows_analyzed"] > 0
    assert html_path.exists()


def test_model_comparison_selects_by_temporal_pr_auc(transactions, app_config):
    result = train(transactions, app_config, compare_models=True)
    assert result["selected_by"] == "validation_pr_auc"
    assert set(result["model_comparison_validation_pr_auc"]) == {
        "logistic_regression",
        "random_forest",
    }
    assert result["model_name"] in result["model_comparison_validation_pr_auc"]


def test_automl_search_evaluates_multiple_algorithms(transactions, app_config):
    import pytest

    pytest.importorskip("optuna")
    app_config["modeling"] = {
        "automl": {
            "trials": 3,
            "max_train_rows": 1000,
            "max_validation_rows": 500,
            "final_fit_max_rows": 1200,
        }
    }
    result = train(transactions, app_config, automl=True)
    assert result["automl"]["trials"] == 3
    assert result["automl"]["best_validation_pr_auc"] >= 0
    assert result["model_name"] in result["automl"]["search_space"]
    assert (app_config["paths"]["reports"] / "automl_trials.csv").exists()


def test_performance_monitoring_reports_labeled_windows(transactions):
    class SimpleScorer:
        def predict_proba(self, frame):
            score = np.where(frame["amount"].to_numpy() > 50000, 0.8, 0.1)
            return np.column_stack([1 - score, score])

    production = transactions.loc[transactions.step > 400]
    result = evaluate_performance_windows(production, SimpleScorer(), 0.5, window_steps=24)
    assert result["available"] is True
    assert result["windows"]
    assert result["windows"][0]["step_start"] == int(production.step.min())
    assert all("pr_auc" in window["metrics"] for window in result["windows"])
