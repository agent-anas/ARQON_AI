from math import sqrt
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)


def _as_target_array(values: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a one-dimensional sequence") from exc

    if array.size == 0:
        raise ValueError(f"{name} must not be empty")

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    return array


def _finite_metric(value: Any) -> float | None:
    converted = float(value)
    return converted if np.isfinite(converted) else None


def evaluate_model_performance(
    y_true: Any,
    y_pred: Any,
    task_type: str | None,
) -> dict[str, Any]:
    if not isinstance(task_type, str) or task_type not in {
        "classification",
        "regression",
    }:
        raise ValueError(
            "Unsupported task type; expected 'classification' or 'regression'"
        )

    actual = _as_target_array(y_true, "y_true")
    predicted = _as_target_array(y_pred, "y_pred")

    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")

    if task_type == "classification":
        precision, recall, f1_weighted, _ = precision_recall_fscore_support(
            actual,
            predicted,
            average="weighted",
            zero_division=0,
        )
        metrics = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision": float(precision),
            "recall": float(recall),
            "f1_weighted": float(f1_weighted),
        }
    else:
        for name, array in (("y_true", actual), ("y_pred", predicted)):
            if (
                not np.issubdtype(array.dtype, np.number)
                or np.issubdtype(array.dtype, np.complexfloating)
            ):
                raise TypeError(
                    f"{name} must contain real numeric values for regression"
                )

            if not np.isfinite(array).all():
                raise ValueError(
                    f"{name} must contain only finite values for regression"
                )

        metrics = {
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": sqrt(mean_squared_error(actual, predicted)),
            "r2": (
                _finite_metric(r2_score(actual, predicted))
                if len(actual) >= 2
                else None
            ),
        }

    return {
        "task_type": task_type,
        "metrics": metrics,
    }
