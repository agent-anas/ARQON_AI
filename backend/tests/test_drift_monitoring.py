import json

import numpy as np
import pandas as pd
import pytest

from app.monitoring import drift_service
from app.monitoring.drift_service import detect_data_drift


@pytest.fixture
def classification_data():
    reference = pd.DataFrame({
        "age": np.arange(100),
        "segment": ["a", "b"] * 50,
    })
    current = pd.DataFrame({
        "age": np.arange(100) + 100,
        "segment": ["a", "b"] * 50,
    })
    return reference, current


@pytest.fixture
def regression_data():
    reference = pd.DataFrame({
        "feature_a": np.linspace(0, 1, 100),
        "feature_b": np.linspace(1, 2, 100),
    })
    current = pd.DataFrame({
        "feature_a": np.linspace(0, 1, 100),
        "feature_b": np.linspace(1, 2, 100),
    })
    return reference, current


def test_classification_feature_drift(classification_data):
    reference, current = classification_data

    result = detect_data_drift(reference, current)

    assert result["status"] == "success"
    assert result["dataset_drift"] is True
    assert "age" in result["drifted_features"]
    assert result["feature_drift"]["age"]["drift_detected"] is True
    assert result["feature_drift"]["segment"]["drift_detected"] is False
    assert result["total_features"] == 2
    assert len(result["drifted_features"]) == sum(
        feature["drift_detected"]
        for feature in result["feature_drift"].values()
    )
    assert result["drift_share"] == (
        len(result["drifted_features"]) / result["total_features"]
    )
    json.dumps(result, allow_nan=False)


def test_regression_features_with_no_drift(regression_data):
    reference, current = regression_data

    result = detect_data_drift(reference, current)

    assert result["dataset_drift"] is False
    assert result["drifted_features"] == []
    assert result["monitoring_engine"] == "Evidently AI"
    assert result["drift_share"] == 0.0
    json.dumps(result, allow_nan=False)


def test_empty_reference_dataset(classification_data):
    _, current = classification_data

    with pytest.raises(ValueError, match="Reference dataset must not be empty"):
        detect_data_drift(pd.DataFrame(), current)


def test_empty_current_dataset(classification_data):
    reference, _ = classification_data

    with pytest.raises(ValueError, match="Current dataset must not be empty"):
        detect_data_drift(reference, pd.DataFrame(columns=reference.columns))


def test_mismatched_columns(classification_data):
    reference, current = classification_data
    current = current.rename(columns={"age": "years"})

    with pytest.raises(ValueError, match="feature columns must match"):
        detect_data_drift(reference, current)


def test_incompatible_input_and_feature_types(classification_data):
    reference, current = classification_data

    with pytest.raises(TypeError, match="reference_data must be a pandas DataFrame"):
        detect_data_drift(reference.to_dict(), current)

    current["age"] = current["age"].astype(str)
    with pytest.raises(ValueError, match="Incompatible data types"):
        detect_data_drift(reference, current)


def test_column_order_does_not_change_feature_matching(classification_data):
    reference, current = classification_data

    result = detect_data_drift(reference, current[["segment", "age"]])

    assert list(result["feature_drift"]) == ["age", "segment"]


def test_inconsistent_dataset_and_feature_counts_are_rejected(
    classification_data,
    monkeypatch,
):
    class Snapshot:
        def dict(self):
            return {
                "metrics": [
                    {
                        "config": {
                            "type": "evidently:metric_v2:DriftedColumnsCount",
                        },
                        "value": {"count": 0.0},
                    },
                    {
                        "config": {
                            "type": "evidently:metric_v2:ValueDrift",
                            "column": "age",
                            "threshold": 0.05,
                            "method": "K-S p_value",
                        },
                        "value": 0.01,
                    },
                    {
                        "config": {
                            "type": "evidently:metric_v2:ValueDrift",
                            "column": "segment",
                            "threshold": 0.05,
                            "method": "Z-test p_value",
                        },
                        "value": 1.0,
                    },
                ]
            }

    class FakeReport:
        def __init__(self, metrics):
            pass

        def run(self, **kwargs):
            return Snapshot()

    monkeypatch.setattr(drift_service, "Report", FakeReport)
    reference, current = classification_data

    with pytest.raises(RuntimeError, match="does not match feature drift"):
        detect_data_drift(reference, current)
