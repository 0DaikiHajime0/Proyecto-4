"""Particiones temporales y checks contra solapamiento."""

from __future__ import annotations

import pandas as pd


def temporal_split(
    frame: pd.DataFrame,
    development_step: int = 400,
    time_column: str = "step",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide en referencia/desarrollo y periodo futuro, sin mezclar tiempos."""
    if time_column not in frame:
        raise ValueError(f"No existe la columna temporal '{time_column}'.")
    steps = pd.to_numeric(frame[time_column], errors="coerce")
    if steps.isna().any():
        raise ValueError(f"La columna temporal '{time_column}' contiene valores inválidos.")
    reference = frame.loc[steps <= development_step].copy()
    production = frame.loc[steps > development_step].copy()
    if reference.empty:
        raise ValueError(f"No hay filas con {time_column} <= {development_step}.")
    if production.empty:
        raise ValueError(f"No hay filas con {time_column} > {development_step}.")
    if reference[time_column].max() >= production[time_column].min():
        raise AssertionError("Las particiones temporales se solapan.")
    return reference, production


def development_split(
    reference: pd.DataFrame,
    validation_step: int = 300,
    time_column: str = "step",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa entrenamiento/validación dentro del periodo de desarrollo."""
    train = reference.loc[reference[time_column] <= validation_step].copy()
    validation = reference.loc[reference[time_column] > validation_step].copy()
    if train.empty or validation.empty:
        raise ValueError(
            "La partición interna quedó vacía. Ajusta split.validation_step para que existan "
            "filas antes y después del corte dentro del periodo de desarrollo."
        )
    if train[time_column].max() >= validation[time_column].min():
        raise AssertionError("Entrenamiento y validación temporal se solapan.")
    return train, validation
