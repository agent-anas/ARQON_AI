import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app.services import monitoring_service


def sample_data():
    reference = pd.DataFrame({"value": np.arange(100)})
    current = pd.DataFrame({"value": np.arange(100) + 100})
    return reference, current


def test_missing_ground_truth_skips_performance(monkeypatch):
    reference, current = sample_data()

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Performance service should not be called")

    monkeypatch.setattr(
        monitoring_service,
        "evaluate_model_performance",
        fail_if_called,
    )

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
    )

    assert result["monitoring_status"] == "completed"
    assert result["drift_status"] == "success"
    assert result["drift"]["dataset_drift"] is True
    assert result["performance"] is None
    assert result["performance_status"] == "unavailable"
    assert result["performance_available"] is False
    assert any("Ground-truth labels" in warning for warning in result["warnings"])
    timestamp = datetime.fromisoformat(result["timestamp"])
    assert timestamp.utcoffset() == timezone.utc.utcoffset(timestamp)
    json.dumps(result, allow_nan=False)


def test_full_monitoring_report():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
        y_true=[0, 1, 1, 0],
        y_pred=[0, 1, 0, 0],
        task_type="classification",
    )

    assert result["monitoring_status"] == "completed"
    assert result["drift_status"] == "success"
    assert result["performance_status"] == "success"
    assert result["performance_available"] is True
    assert result["performance"]["metrics"]["accuracy"] == 0.75
    assert result["warnings"] == []
    json.dumps(result, allow_nan=False)


def test_drift_alone_does_not_report_performance_degradation():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
    )

    assert result["drift"]["dataset_drift"] is True
    assert result["performance"] is None
    assert result["performance_status"] == "unavailable"


def test_baseline_differences_are_descriptive_and_separate_from_drift():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
        y_true=[0, 1, 1, 0],
        y_pred=[0, 1, 0, 0],
        task_type="classification",
        baseline_metrics={"accuracy": 0.9, "f1_weighted": 0.8},
        baseline_task_type="classification",
    )

    comparison = result["baseline_comparison"]
    assert result["drift"]["dataset_drift"] is True
    assert comparison["status"] == "compared"
    assert comparison["metric_differences"]["accuracy"] == pytest.approx(-0.15)
    assert comparison["metric_differences"]["f1_weighted"] == pytest.approx(
        -0.06666666666666665
    )
    assert comparison["degradation_assessed"] is False
    assert any("descriptive only" in warning for warning in result["warnings"])
    json.dumps(result, allow_nan=False)


def test_baseline_with_mismatched_task_is_not_compared():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
        y_true=[0, 1, 1, 0],
        y_pred=[0, 1, 0, 0],
        task_type="classification",
        baseline_metrics={"mae": 1.2},
        baseline_task_type="regression",
    )

    comparison = result["baseline_comparison"]
    assert comparison["status"] == "incompatible"
    assert comparison["metric_differences"] == {}
    assert comparison["degradation_assessed"] is False


def test_baseline_comparison_is_unavailable_without_performance_labels():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
        baseline_metrics={"accuracy": 0.9},
        baseline_task_type="classification",
    )

    comparison = result["baseline_comparison"]
    assert comparison["status"] == "unavailable"
    assert comparison["metric_differences"] == {}
    assert comparison["degradation_assessed"] is False


def test_undefined_current_r2_is_not_compared_to_baseline():
    reference, current = sample_data()

    result = monitoring_service.generate_monitoring_report(
        reference,
        current,
        y_true=[1],
        y_pred=[1],
        task_type="regression",
        baseline_metrics={"r2": 0.9},
        baseline_task_type="regression",
    )

    comparison = result["baseline_comparison"]
    assert result["performance"]["metrics"]["r2"] is None
    assert comparison["status"] == "unavailable"
    assert comparison["metric_differences"] == {}
    assert comparison["degradation_assessed"] is False
