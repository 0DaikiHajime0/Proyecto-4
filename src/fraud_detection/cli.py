"""Interfaz de línea de comandos del flujo de fraude."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.config import ensure_output_dirs, load_config
from fraud_detection.data.ingest import read_transactions, validate_frame
from fraud_detection.data.split import temporal_split
from fraud_detection.explainability.explain import explain_pipeline
from fraud_detection.modeling.evaluate import compute_metrics, save_evaluation_figures
from fraud_detection.modeling.predict import load_model, score_csv, score_frame
from fraud_detection.modeling.train import train
from fraud_detection.monitoring.drift import compare_distributions, write_drift_report
from fraud_detection.monitoring.evidently_report import write_evidently_report
from fraud_detection.monitoring.performance import evaluate_performance_windows
from fraud_detection.visualization.profile import profile_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-detection",
        description="Flujo temporal reproducible para detección de fraude PaySim.",
    )
    parser.add_argument(
        "--config", help="Ruta YAML de configuración (default: configs/default.yaml)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("validate-data", "Valida esquema, rangos temporales y clases."),
        ("prepare-data", "Guarda particiones temporales y resumen de calidad."),
        ("profile-data", "Genera perfil exploratorio, balance de clases y gráficos."),
        ("train", "Entrena en referencia y selecciona umbral en validación temporal."),
        ("evaluate", "Evalúa el modelo en el periodo posterior reservado."),
        ("monitor", "Compara drift de referencia frente al periodo posterior."),
        ("explain", "Genera importancia global y explicación local lineal."),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data", help="CSV de entrada; por defecto paths.data.")
    train_parser = commands.choices["train"]
    train_parser.add_argument(
        "--model",
        choices=["logistic_regression", "random_forest"],
        default="logistic_regression",
    )
    commands.choices["monitor"].add_argument(
        "--evidently",
        action="store_true",
        help="Genera también un reporte Evidently (extra opcional).",
    )
    commands.choices["explain"].add_argument(
        "--shap", action="store_true", help="Añade explicaciones SHAP (extra opcional)."
    )
    train_parser.add_argument(
        "--optimize", action="store_true", help="Optimiza C con Optuna (requiere el extra tuning)."
    )
    train_parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Compara logística y Random Forest por PR-AUC en validación temporal.",
    )
    train_parser.add_argument(
        "--automl",
        action="store_true",
        help="Busca algoritmo e hiperparámetros con Optuna usando validación temporal.",
    )
    score_parser = commands.add_parser("score", help="Genera scores para un CSV nuevo.")
    score_parser.add_argument("--input", required=True, help="CSV sin target.")
    score_parser.add_argument(
        "--output", help="CSV de salida; por defecto reports/predictions.csv."
    )
    demo_parser = commands.add_parser(
        "make-demo-data", help="Genera datos sintéticos solo para pruebas/demo."
    )
    demo_parser.add_argument(
        "--rows", type=int, default=6000, help="Número de filas sintéticas (mínimo 1000)."
    )
    demo_parser.add_argument(
        "--output", help="Ruta CSV de salida; por defecto data/raw/demo_synthetic.csv."
    )
    return parser


def _source_path(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    return Path(args.data) if args.data else Path(config["paths"]["data"])


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _make_demo_data(rows: int, output: Path) -> None:
    if rows < 1000:
        raise ValueError("Usa al menos 1000 filas para cubrir las particiones temporales.")
    rng = np.random.default_rng(42)
    step = np.linspace(1, 600, num=rows, dtype=int)
    amount = np.clip(rng.lognormal(mean=7.3, sigma=1.15, size=rows), 1, 900000)
    types = rng.choice(
        ["CASH-IN", "CASH-OUT", "DEBIT", "PAYMENT", "TRANSFER"],
        size=rows,
        p=[0.08, 0.32, 0.03, 0.38, 0.19],
    )
    old_org = rng.lognormal(mean=8.2, sigma=1.5, size=rows)
    fraud_probability = np.where(np.isin(types, ["TRANSFER", "CASH-OUT"]), 0.10, 0.008)
    fraud = rng.binomial(1, fraud_probability)
    # Señal sintética: fraude tiende a vaciar el saldo y concentrarse en importes mayores.
    old_org = np.where(fraud == 1, np.maximum(old_org, amount), old_org)
    new_org = np.maximum(old_org - amount, 0)
    new_org = np.where(fraud == 1, 0, new_org)
    old_dest = rng.lognormal(mean=7.8, sigma=1.7, size=rows)
    new_dest = old_dest + amount
    new_dest = np.where(fraud == 1, old_dest, new_dest)
    merchant = rng.binomial(1, 0.18, size=rows)
    dest = [f"M{index:09d}" if merchant[index] else f"C{index:09d}" for index in range(rows)]
    frame = pd.DataFrame(
        {
            "step": step,
            "type": types,
            "amount": amount.round(2),
            "nameOrig": [f"C{index:010d}" for index in range(rows)],
            "oldbalanceOrg": old_org.round(2),
            "newbalanceOrig": new_org.round(2),
            "nameDest": dest,
            "oldbalanceDest": old_dest.round(2),
            "newbalanceDest": new_dest.round(2),
            "isFraud": fraud,
            "isFlaggedFraud": np.zeros(rows, dtype=int),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


def _run(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any] | None:
    ensure_output_dirs(config)
    reports = Path(config["paths"]["reports"])
    development_step = int(config["split"]["development_step"])
    if args.command == "make-demo-data":
        destination = (
            Path(args.output)
            if args.output
            else Path(config["_project_root"]) / "data/raw/demo_synthetic.csv"
        )
        if not destination.is_absolute():
            destination = Path(config["_project_root"]) / destination
        _make_demo_data(args.rows, destination)
        return {"created": str(destination), "rows": args.rows, "synthetic_only": True}

    if args.command == "score":
        model, metadata = load_model(config)
        result = score_csv(args.input, config)
        destination = Path(args.output) if args.output else reports / "predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(destination, index=False)
        return {
            "predictions": str(destination),
            "rows": len(result),
            "threshold": metadata["threshold"],
        }

    data_path = _source_path(args, config)
    config["paths"]["data"] = data_path
    require_target = True
    frame = read_transactions(data_path, require_target=require_target)
    if args.command == "validate-data":
        summary = validate_frame(frame)
        summary["data_path"] = data_path.name
        summary["development_step"] = development_step
        summary["development_rows"] = int((frame["step"] <= development_step).sum())
        summary["production_rows"] = int((frame["step"] > development_step).sum())
        destination = reports / "data_validation.json"
        _write_json(destination, summary)
        summary["report"] = str(destination)
        return summary

    if args.command == "prepare-data":
        reference, production = temporal_split(frame, development_step, config["columns"]["time"])
        interim = Path(config["paths"]["interim"])
        interim.mkdir(parents=True, exist_ok=True)
        reference_path = interim / "reference.csv"
        production_path = interim / "production.csv"
        reference.to_csv(reference_path, index=False)
        production.to_csv(production_path, index=False)
        summary = {
            "data_path": data_path.name,
            "development_step": development_step,
            "reference_rows": len(reference),
            "reference_step_range": [int(reference.step.min()), int(reference.step.max())],
            "production_rows": len(production),
            "production_step_range": [int(production.step.min()), int(production.step.max())],
            "reference_file": str(reference_path.relative_to(config["_project_root"])),
            "production_file": str(production_path.relative_to(config["_project_root"])),
        }
        _write_json(reports / "data_split.json", summary)
        return summary

    if args.command == "profile-data":
        return profile_dataset(frame, reports)

    if args.command == "train":
        reference = frame.loc[frame[config["columns"]["time"]] <= development_step]
        metadata = train(
            reference,
            config,
            args.model,
            optimize=args.optimize,
            compare_models=args.compare_models,
            automl=args.automl,
        )
        metadata["source_data"] = data_path.name
        metadata["synthetic_demo"] = data_path.name == "demo_synthetic.csv"
        _write_json(Path(config["paths"]["models"]) / "metadata.json", metadata)
        reference = frame.loc[frame[config["columns"]["time"]] <= development_step]
        from fraud_detection.monitoring.reference import build_reference_stats

        build_reference_stats(reference, Path(config["paths"]["models"]) / "reference_stats.json")
        return metadata

    if args.command == "evaluate":
        reference, production = temporal_split(frame, development_step, config["columns"]["time"])
        model, metadata = load_model(config)
        predictions = score_frame(production, model, float(metadata["threshold"]))
        report = compute_metrics(
            production[config["columns"]["target"]],
            predictions["fraud_probability"],
            float(metadata["threshold"]),
        )
        report.update(
            {
                "model_name": metadata["model_name"],
                "evaluation_period": f"step > {development_step}",
                "step_min": float(production.step.min()),
                "step_max": float(production.step.max()),
                "reference_rows": len(reference),
                "source_data": data_path.name,
                "synthetic_demo": bool(metadata.get("synthetic_demo", False)),
            }
        )
        report["figures"] = [
            Path(figure).name
            for figure in save_evaluation_figures(
                production[config["columns"]["target"]],
                predictions["fraud_probability"],
                float(metadata["threshold"]),
                reports / "figures",
            )
        ]
        _write_json(reports / "production_metrics.json", report)
        predictions.to_csv(reports / "production_predictions.csv", index=False)
        return report

    if args.command == "monitor":
        reference, production = temporal_split(frame, development_step, config["columns"]["time"])
        monitoring = config.get("monitoring", {})
        report = compare_distributions(
            reference,
            production,
            psi_threshold=float(monitoring.get("numeric_drift_threshold", 0.2)),
            categorical_psi_threshold=float(monitoring.get("categorical_drift_threshold", 0.2)),
            max_rows=monitoring.get("max_rows", 100000),
        )
        report["reference_period"] = f"step <= {development_step}"
        report["current_period"] = f"step > {development_step}"
        model_path = Path(config["paths"]["models"]) / "best_model.pkl"
        if model_path.exists():
            model, metadata = load_model(config)
            report["supervised_monitoring"] = evaluate_performance_windows(
                production,
                model,
                float(metadata["threshold"]),
                window_steps=int(monitoring.get("window_steps", 24)),
                time_column=config["columns"]["time"],
                target_column=config["columns"]["target"],
            )
        else:
            report["supervised_monitoring"] = {
                "available": False,
                "reason": "No hay modelo entrenado; ejecuta train antes del monitoreo supervisado.",
                "windows": [],
            }
        json_path, html_path = write_drift_report(report, reports)
        report["json_report"] = json_path.name
        report["html_report"] = html_path.name
        if args.evidently:
            evidently_rows = int(monitoring.get("evidently_rows", 10000))
            reference_sample = reference.sample(
                n=min(evidently_rows, len(reference)), random_state=7
            )
            production_sample = production.sample(
                n=min(evidently_rows, len(production)), random_state=7
            )
            report["evidently_html_report"] = str(
                write_evidently_report(
                    reference_sample,
                    production_sample,
                    reports / "evidently_data_drift.html",
                ).name
            )
        return report

    if args.command == "explain":
        reference = frame.loc[frame[config["columns"]["time"]] <= development_step]
        model, _ = load_model(config)
        sample = reference.sample(n=min(1000, len(reference)), random_state=42)
        return explain_pipeline(model, sample, reports, use_shap=args.shap)
    raise ValueError(f"Comando sin implementación: {args.command}")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        result = _run(args, config)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
