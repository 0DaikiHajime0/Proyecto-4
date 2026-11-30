"""Carga de configuración y resolución de rutas del proyecto."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga YAML y devuelve rutas absolutas relativas a la raíz del repo."""
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    model_config_path = PROJECT_ROOT / "configs" / "model.yaml"
    if model_config_path.exists():
        with model_config_path.open("r", encoding="utf-8") as stream:
            config["modeling"] = yaml.safe_load(stream) or {}
    config["_project_root"] = PROJECT_ROOT
    config["_config_path"] = config_path
    for key, value in config.get("paths", {}).items():
        resolved = Path(value)
        config["paths"][key] = resolved if resolved.is_absolute() else PROJECT_ROOT / resolved
    data_override = os.environ.get("PAYSIM_DATA_PATH")
    if data_override:
        config["paths"]["data"] = Path(data_override).expanduser().resolve()
    return config


def ensure_output_dirs(config: dict[str, Any]) -> None:
    """Crea únicamente las carpetas de salida configuradas."""
    for name in ("interim", "processed", "reference", "models", "reports"):
        Path(config["paths"][name]).mkdir(parents=True, exist_ok=True)
