from __future__ import annotations

import pytest

from fraud_detection.data.ingest import validate_frame
from fraud_detection.data.split import development_split, temporal_split
from fraud_detection.visualization.profile import profile_dataset


def test_validate_frame_reports_target_and_ranges(transactions):
    summary = validate_frame(transactions)
    assert summary["rows"] == len(transactions)
    assert summary["step_min"] == 1
    assert summary["step_max"] == 600
    assert set(summary["target_counts"]) == {"0", "1"}


def test_validate_frame_rejects_missing_required_column(transactions):
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_frame(transactions.drop(columns="nameDest"))


def test_temporal_partitions_do_not_overlap(transactions):
    reference, production = temporal_split(transactions, development_step=400)
    train, validation = development_split(reference, validation_step=300)
    assert reference.step.max() <= 400
    assert production.step.min() > 400
    assert train.step.max() < validation.step.min()
    assert set(reference.index).isdisjoint(production.index)


def test_temporal_split_rejects_empty_future(transactions):
    with pytest.raises(ValueError, match="No hay filas"):
        temporal_split(transactions[transactions.step <= 400], development_step=400)


def test_profile_writes_class_balance_and_figures(transactions, tmp_path):
    result = profile_dataset(transactions, tmp_path)
    assert result["rows"] == len(transactions)
    assert result["fraud_prevalence"] > 0
    assert (tmp_path / "figures" / "target_balance.png").exists()
    assert (tmp_path / "data_profile.json").exists()
