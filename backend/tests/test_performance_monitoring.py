import json

import numpy as np
import pytest

from app.monitoring.performance_service import evaluate_model_performance


def test_classification_metrics():
    result = evaluate_model_performance(
        [0, 1, 1, 0],
        [0, 1, 0, 0],
        "classification",
    )

    assert result == {
        "task_type": "classification",
        "metrics": {
            "accuracy": 0.75,
            "precision": pytest.approx(0.8333333333),
            "recall": 0.75,
            "f1_weighted": pytest.approx(0.7333333333),
        },
    }
    json.dumps(result, allow_nan=False)


def test_classification_zero_division_is_safe():
    result = evaluate_model_performance([0, 0], [1, 1], "classification")

    assert result["metrics"]["precision"] == 0.0
    assert result["metrics"]["recall"] == 0.0
    assert result["metrics"]["f1_weighted"] == 0.0


def test_regression_metrics():
    result = evaluate_model_performance(
        np.array([3, -0.5, 2, 7]),
        np.array([2.5, 0.0, 2, 8]),
        "regression",
    )

    assert result["task_type"] == "regression"
    assert result["metrics"]["mae"] == pytest.approx(0.5)
    assert result["metrics"]["rmse"] == pytest.approx(0.6123724357)
    assert result["metrics"]["r2"] == pytest.approx(0.9486081370)
    json.dumps(result, allow_nan=False)


def test_regression_rejects_non_numeric_values():
    with pytest.raises(TypeError, match="real numeric values"):
        evaluate_model_performance(["low", "high"], ["low", "low"], "regression")


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="y_true must not be empty"):
        evaluate_model_performance([], [], "classification")


def test_mismatched_prediction_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        evaluate_model_performance([0, 1], [0], "classification")


def test_invalid_task_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported task type"):
        evaluate_model_performance([0], [0], "clustering")


def test_regression_r2_undefined_is_json_serializable():
    result = evaluate_model_performance([1], [1], "regression")

    assert result["metrics"]["r2"] is None
    json.dumps(result, allow_nan=False)
