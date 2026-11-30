"""Entrenamiento temporal con umbral elegido en validación y evaluación separada."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from fraud_detection.features.build import FraudFeatureBuilder, build_preprocessor
from fraud_detection.modeling.evaluate import choose_threshold, compute_metrics


def make_pipeline(
    model_name: str,
    config: dict[str, Any],
    model_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Crea un pipeline autocontenido para uso idéntico en scoring."""
    training = config["training"]
    model_config = config.get("modeling", {}).get(model_name, {})
    model_params = model_params or {}
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(model_params.get("C", training.get("logistic_C", model_config.get("C", 1.0)))),
            class_weight=model_params.get(
                "class_weight", model_config.get("class_weight", "balanced")
            ),
            solver=model_config.get("solver", "lbfgs"),
            max_iter=int(training.get("logistic_max_iter", 500)),
            random_state=int(training.get("random_state", 42)),
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(
                model_params.get(
                    "n_estimators",
                    training.get("forest_estimators", model_config.get("n_estimators", 250)),
                )
            ),
            max_depth=model_params.get("max_depth", model_config.get("max_depth", 16)),
            min_samples_leaf=int(
                model_params.get("min_samples_leaf", model_config.get("min_samples_leaf", 5))
            ),
            max_samples=float(
                model_params.get("max_samples", training.get("forest_max_samples", 0.25))
            ),
            class_weight=model_params.get(
                "class_weight", model_config.get("class_weight", "balanced_subsample")
            ),
            random_state=int(training.get("random_state", 42)),
            n_jobs=-1,
        )
    elif model_name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=int(model_params.get("max_iter", 150)),
            learning_rate=float(model_params.get("learning_rate", 0.1)),
            max_leaf_nodes=int(model_params.get("max_leaf_nodes", 31)),
            l2_regularization=float(model_params.get("l2_regularization", 0.0)),
            early_stopping=True,
            random_state=int(training.get("random_state", 42)),
        )
    else:
        raise ValueError(f"Modelo desconocido: {model_name}")
    return Pipeline(
        steps=[
            ("features", FraudFeatureBuilder()),
            (
                "preprocessor",
                build_preprocessor(dense_output=model_name == "hist_gradient_boosting"),
            ),
            ("classifier", estimator),
        ]
    )


def _fit_pipeline(model: Pipeline, frame: pd.DataFrame, target: pd.Series) -> None:
    """Ajusta con pesos balanceados cuando el estimador no ofrece class_weight."""
    if isinstance(model.named_steps["classifier"], HistGradientBoostingClassifier):
        weights = compute_sample_weight(class_weight="balanced", y=target)
        model.fit(frame, target.astype(int), classifier__sample_weight=weights)
    else:
        model.fit(frame, target.astype(int))


def _bounded_sample(frame: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows and len(frame) > max_rows:
        return frame.sample(n=max_rows, random_state=seed).sort_values("step")
    return frame


def _load_tracking_environment() -> None:
    """Carga .env local opcional sin sobrescribir variables definidas en el sistema."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    import os

    load_dotenv(override=False)
    if os.environ.get("DAGSHUB_USER_TOKEN"):
        os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", os.environ["DAGSHUB_USER_TOKEN"])


def _dvc_data_hash(data_path: str | Path) -> str | None:
    """Lee el hash del puntero DVC del dataset, si el archivo está versionado."""
    pointer_path = Path(f"{data_path}.dvc")
    if not pointer_path.exists():
        return None
    pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8")) or {}
    outputs = pointer.get("outs", [])
    return str(outputs[0].get("md5")) if outputs else None


def _log_mlflow(
    model_name: str,
    metrics: dict[str, Any],
    threshold: float,
    model_path: Path,
    metadata_path: Path,
    validation_predictions_path: Path,
    parameters: dict[str, Any] | None = None,
    extra_artifacts: list[Path] | None = None,
    model: Any = None,
) -> str | None:
    _load_tracking_environment()
    try:
        import mlflow
    except ImportError as exc:
        import os

        if os.environ.get("MLFLOW_TRACKING_URI"):
            raise RuntimeError(
                "MLflow está configurado pero no instalado; instala el extra [tracking]."
            ) from exc
        return None
    try:
        with mlflow.start_run(run_name=model_name) as active_run:
            mlflow.set_tag("project", "paysim-fraud-detection-mle4")
            mlflow.set_tag("best_model", "true")
            mlflow.log_param("model", model_name)
            mlflow.log_param("threshold", threshold)
            for key, value in (parameters or {}).items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    mlflow.log_param(key, "None" if value is None else value)
            mlflow.log_metrics(
                {
                    key: value
                    for key, value in metrics.items()
                    if isinstance(value, (int, float)) and value is not None
                }
            )
            mlflow.log_artifact(str(model_path), artifact_path="artifacts")
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
            mlflow.log_artifact(str(validation_predictions_path), artifact_path="validation")
            for artifact in extra_artifacts or []:
                if artifact.exists():
                    mlflow.log_artifact(str(artifact), artifact_path="automl")
            if model is not None:
                try:
                    import mlflow.sklearn

                    mlflow.sklearn.log_model(model, artifact_path="model")
                    mlflow.register_model(
                        f"runs:/{active_run.info.run_id}/model", "paysim-fraud-detector"
                    )
                except Exception as exc:
                    mlflow.set_tag("model_registry_error", str(exc)[:250])
            return active_run.info.run_id
    except Exception as exc:
        print(f"Advertencia: no se pudo registrar el experimento en MLflow: {exc}", file=sys.stderr)
        return None


def train(
    frame: pd.DataFrame,
    config: dict[str, Any],
    model_name: str = "logistic_regression",
    optimize: bool = False,
    compare_models: bool = False,
    automl: bool = False,
) -> dict[str, Any]:
    """Entrena, selecciona umbral en holdout temporal y serializa el pipeline final."""
    if sum((optimize, compare_models, automl)) > 1:
        raise ValueError("Usa solo uno de --automl, --optimize o --compare-models.")
    if automl:
        try:
            import optuna
        except ImportError as exc:
            raise RuntimeError(
                "Para --automl instala los extras: pip install -e '.[tuning,tracking]'"
            ) from exc
        return _train_automl(frame, config, optuna)
    if optimize:
        try:
            import optuna
        except ImportError as exc:
            raise RuntimeError(
                "Para --optimize instala el extra: pip install -e '.[tuning]'"
            ) from exc
        return _train_with_optuna(frame, config, optuna)
    if compare_models:
        return _compare_models(frame, config)
    return _train_model(frame, config, model_name)


def _train_automl(frame: pd.DataFrame, config: dict[str, Any], optuna: Any) -> dict[str, Any]:
    """Busca entre varios algoritmos e hiperparámetros con validación temporal."""
    target = config["columns"]["target"]
    time_column = config["columns"]["time"]
    development = frame.loc[frame[time_column] <= int(config["split"]["development_step"])]
    cutoff = int(config["split"]["validation_step"])
    training = development.loc[development[time_column] <= cutoff].copy()
    validation = development.loc[development[time_column] > cutoff].copy()
    if training.empty or validation.empty or training[target].nunique() < 2:
        raise ValueError("No se puede ejecutar AutoML: revisa cortes y clases disponibles.")

    settings = config.get("modeling", {}).get("automl", {})
    seed = int(config["training"].get("random_state", 42))
    training = _bounded_sample(training, int(settings.get("max_train_rows", 200000)), seed)
    validation = _bounded_sample(validation, int(settings.get("max_validation_rows", 75000)), seed)
    if validation[target].nunique() < 2:
        raise ValueError("La muestra temporal de validación debe contener ambas clases.")

    def objective(trial: Any) -> float:
        model_name = trial.suggest_categorical(
            "model_name",
            ["logistic_regression", "random_forest", "hist_gradient_boosting"],
        )
        if model_name == "logistic_regression":
            params = {
                "C": trial.suggest_float("logistic_C", 1e-3, 100.0, log=True),
                "class_weight": trial.suggest_categorical(
                    "logistic_class_weight", ["balanced", None]
                ),
            }
        elif model_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("rf_n_estimators", 100, 250, step=50),
                "max_depth": trial.suggest_categorical("rf_max_depth", [10, 16, 24, None]),
                "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 2, 10),
                "max_samples": trial.suggest_float("rf_max_samples", 0.25, 0.8),
                "class_weight": trial.suggest_categorical(
                    "rf_class_weight", ["balanced", "balanced_subsample"]
                ),
            }
        else:
            params = {
                "max_iter": trial.suggest_int("hgb_max_iter", 75, 200, step=25),
                "learning_rate": trial.suggest_float("hgb_learning_rate", 0.03, 0.2, log=True),
                "max_leaf_nodes": trial.suggest_categorical("hgb_max_leaf_nodes", [15, 31, 63]),
                "l2_regularization": trial.suggest_float(
                    "hgb_l2_regularization", 1e-6, 10.0, log=True
                ),
            }
        candidate = make_pipeline(model_name, config, params)
        _fit_pipeline(candidate, training, training[target])
        probabilities = candidate.predict_proba(validation)[:, 1]
        return float(average_precision_score(validation[target], probabilities))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name="paysim-temporal-automl",
    )
    n_trials = int(settings.get("trials", 12))
    if n_trials < 3:
        raise ValueError("AutoML requiere al menos 3 trials para evaluar cada algoritmo.")
    for candidate_name in (
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    ):
        study.enqueue_trial({"model_name": candidate_name})
    study.optimize(objective, n_trials=n_trials)
    best_trial = study.best_trial
    model_name = str(best_trial.params["model_name"])
    prefix = {
        "logistic_regression": "logistic_",
        "random_forest": "rf_",
        "hist_gradient_boosting": "hgb_",
    }[model_name]
    best_params = {
        key.removeprefix(prefix): value
        for key, value in best_trial.params.items()
        if key.startswith(prefix)
    }

    report_dir = Path(config["paths"]["reports"])
    report_dir.mkdir(parents=True, exist_ok=True)
    trials_path = report_dir / "automl_trials.csv"
    study.trials_dataframe(attrs=("number", "value", "params", "state")).to_csv(
        trials_path, index=False
    )
    automl_result = {
        "selected_by": "temporal_validation_pr_auc",
        "best_validation_pr_auc": float(study.best_value),
        "best_trial_number": int(best_trial.number),
        "trials": len(study.trials),
        "optuna_version": optuna.__version__,
        "search_space": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
        "best_params": best_params,
        "max_train_rows_per_trial": len(training),
        "max_validation_rows_per_trial": len(validation),
    }
    automl_config = {
        **config,
        "training": {
            **config["training"],
            "max_rows": int(settings.get("final_fit_max_rows", 250000)),
        },
    }
    return _train_model(
        frame,
        automl_config,
        model_name,
        model_params=best_params,
        extra_artifact=trials_path,
        metadata_updates={"automl": automl_result},
    )


def _compare_models(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Selecciona regresión logística o Random Forest por PR-AUC temporal."""
    target = config["columns"]["target"]
    time_column = config["columns"]["time"]
    development = frame.loc[frame[time_column] <= int(config["split"]["development_step"])]
    cutoff = int(config["split"]["validation_step"])
    training = development.loc[development[time_column] <= cutoff].copy()
    validation = development.loc[development[time_column] > cutoff].copy()
    if training.empty or validation.empty or training[target].nunique() < 2:
        raise ValueError("No se pueden comparar modelos: revisa cortes y clases disponibles.")
    seed = int(config["training"].get("random_state", 42))
    cap = config["training"].get("comparison_max_rows", 250000)
    training = _bounded_sample(training, cap, seed)
    validation = _bounded_sample(validation, cap, seed)
    scores: dict[str, float] = {}
    for candidate_name in ("logistic_regression", "random_forest"):
        candidate = make_pipeline(candidate_name, config)
        candidate.fit(training, training[target].astype(int))
        probabilities = candidate.predict_proba(validation)[:, 1]
        scores[candidate_name] = float(average_precision_score(validation[target], probabilities))
    selected = max(scores, key=scores.get)
    metadata = _train_model(frame, config, selected)
    metadata["model_comparison_validation_pr_auc"] = scores
    metadata["selected_by"] = "validation_pr_auc"
    model_dir = Path(config["paths"]["models"])
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


def _train_model(
    frame: pd.DataFrame,
    config: dict[str, Any],
    model_name: str,
    model_params: dict[str, Any] | None = None,
    extra_artifact: Path | None = None,
    metadata_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = config["columns"]["target"]
    time_column = config["columns"]["time"]
    development_step = int(config["split"]["development_step"])
    validation_step = int(config["split"]["validation_step"])
    reference = frame.loc[frame[time_column] <= development_step].copy()
    train_frame = reference.loc[reference[time_column] <= validation_step].copy()
    validation_frame = reference.loc[reference[time_column] > validation_step].copy()
    if train_frame.empty or validation_frame.empty:
        raise ValueError(
            "Train o validación están vacíos; revisa los cortes temporales configurados."
        )
    seed = int(config["training"].get("random_state", 42))
    max_rows = config["training"].get("max_rows")
    train_frame = _bounded_sample(train_frame, max_rows, seed)
    if train_frame[target].nunique() < 2:
        raise ValueError("El subconjunto de entrenamiento debe contener ambas clases.")

    validation_model = make_pipeline(model_name, config, model_params)
    _fit_pipeline(validation_model, train_frame, train_frame[target])
    validation_scores = validation_model.predict_proba(validation_frame)[:, 1]
    validation_metrics_at_half = compute_metrics(
        validation_frame[target], validation_scores, threshold=0.5
    )
    threshold = choose_threshold(
        validation_frame[target],
        validation_scores,
        objective=str(config["training"].get("threshold_objective", "f1")),
    )
    validation_metrics = compute_metrics(validation_frame[target], validation_scores, threshold)

    # Refit en todo el periodo de referencia. El periodo posterior no participa en ajustes.
    final_frame = _bounded_sample(reference, max_rows, seed)
    final_model = make_pipeline(model_name, config, model_params)
    _fit_pipeline(final_model, final_frame, final_frame[target])

    paths = config["paths"]
    model_dir = Path(paths["models"])
    report_dir = Path(paths["reports"])
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.pkl"
    joblib.dump(final_model, model_path)
    validation_output = validation_frame[[time_column, target]].copy()
    validation_output["fraud_probability"] = validation_scores
    validation_output["prediction"] = (validation_scores >= threshold).astype(int)
    validation_output.to_csv(report_dir / "validation_predictions.csv", index=False)
    metadata = {
        "model_name": model_name,
        "model_path": model_path.name,
        "threshold": threshold,
        "threshold_objective": config["training"].get("threshold_objective", "f1"),
        "development_step": development_step,
        "validation_step": validation_step,
        "train_rows": len(train_frame),
        "validation_rows": len(validation_frame),
        "reference_rows": len(reference),
        "feature_columns": [
            "step",
            "amount",
            "balances",
            "balance_errors",
            "ratio",
            "type",
            "merchant_destination",
        ],
        "excluded_columns": [target, "nameOrig", "nameDest", "isFlaggedFraud"],
        "source_data": Path(str(paths.get("data", "unknown"))).name,
        "dataset_dvc_hash": _dvc_data_hash(paths.get("data", "")),
        "synthetic_demo": Path(str(paths.get("data", ""))).name == "demo_synthetic.csv",
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_metrics": validation_metrics,
        "validation_metrics_at_0_5": validation_metrics_at_half,
    }
    if model_params:
        metadata["selected_hyperparameters"] = model_params
    metadata.update(metadata_updates or {})
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tracking_metrics = dict(validation_metrics)
    automl_metadata = (metadata_updates or {}).get("automl", {})
    if "best_validation_pr_auc" in automl_metadata:
        tracking_metrics["automl_search_pr_auc"] = automl_metadata["best_validation_pr_auc"]
    tracking_parameters = {
        **(model_params or {}),
        "development_step": development_step,
        "validation_step": validation_step,
        "source_data": Path(str(paths.get("data", "unknown"))).name,
        "dataset_dvc_hash": _dvc_data_hash(paths.get("data", "")),
    }
    if "trials" in automl_metadata:
        tracking_parameters["automl_trials"] = automl_metadata["trials"]
        tracking_parameters["optuna_version"] = automl_metadata.get("optuna_version")
    tracking_parameters["scikit_learn_version"] = sklearn.__version__
    run_id = _log_mlflow(
        model_name,
        tracking_metrics,
        threshold,
        model_path,
        model_dir / "metadata.json",
        report_dir / "validation_predictions.csv",
        parameters=tracking_parameters,
        extra_artifacts=[extra_artifact] if extra_artifact else [],
        model=final_model,
    )
    if run_id:
        metadata["mlflow_run_id"] = run_id
        (model_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return metadata


def _train_with_optuna(frame: pd.DataFrame, config: dict[str, Any], optuna: Any) -> dict[str, Any]:
    """Optimiza C de regresión logística usando exclusivamente validación interna."""
    target = config["columns"]["target"]
    time_column = config["columns"]["time"]
    cutoff = int(config["split"]["validation_step"])
    development = frame.loc[frame[time_column] <= int(config["split"]["development_step"])]
    train_frame = development.loc[development[time_column] <= cutoff].copy()
    validation = development.loc[development[time_column] > cutoff].copy()
    if train_frame.empty or validation.empty or train_frame[target].nunique() < 2:
        raise ValueError("No se puede optimizar: revisa los cortes y las clases disponibles.")
    seed = int(config["training"].get("random_state", 42))
    tuning_rows = config["training"].get("tuning_max_rows", config["training"].get("max_rows"))
    train_frame = _bounded_sample(train_frame, tuning_rows, seed)
    max_rows = tuning_rows
    validation_sample = _bounded_sample(validation, max_rows, seed)
    study_config = config.get("modeling", {}).get("optuna", {})
    low = float(study_config.get("min_log10_C", -3))
    high = float(study_config.get("max_log10_C", 2))

    def objective(trial: Any) -> float:
        candidate = make_pipeline("logistic_regression", config)
        candidate.set_params(classifier__C=trial.suggest_float("C", 10**low, 10**high, log=True))
        candidate.fit(train_frame, train_frame[target].astype(int))
        scores = candidate.predict_proba(validation_sample)[:, 1]
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(validation_sample[target], scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=int(study_config.get("trials", 20)))
    # Guardar el parámetro escogido en el config de esta ejecución y refit con el flujo estándar.
    config["training"]["logistic_C"] = float(study.best_params["C"])
    metadata = _train_model(frame, config, "logistic_regression")
    metadata["optuna_best_params"] = study.best_params
    metadata["optuna_best_validation_pr_auc"] = float(study.best_value)
    model_dir = Path(config["paths"]["models"])
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata
