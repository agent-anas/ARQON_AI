from datetime import datetime, timezone
from math import isfinite
from typing import Any

import pandas as pd

from app.monitoring.drift_service import detect_data_drift
from app.monitoring.performance_service import evaluate_model_performance


_TASK_METRICS = {
    "classification": {
        "accuracy",
        "precision",
        "recall",
        "f1_weighted",
    },
    "regression": {
        "mae",
        "rmse",
        "r2",
    },
}


def _compare_baseline_metrics(
    performance: dict[str, Any] | None,
    baseline_metrics: dict[str, Any] | None,
    baseline_task_type: str | None,
) -> dict[str, Any] | None:
    if baseline_metrics is None:
        return None

    if not baseline_metrics:
        raise ValueError("baseline_metrics must not be empty")

    normalized_baseline = {}
    for metric, value in baseline_metrics.items():
        if not isinstance(metric, str) or isinstance(value, bool):
            raise ValueError("Baseline metrics must contain numeric values")
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Baseline metric '{metric}' must be numeric"
            ) from exc
        if not isfinite(numeric_value):
            raise ValueError(
                f"Baseline metric '{metric}' must be finite"
            )
        normalized_baseline[metric] = numeric_value

    current_task_type = (
        performance["task_type"] if performance is not None else None
    )
    if (
        baseline_task_type is not None
        and baseline_task_type not in _TASK_METRICS
    ):
        raise ValueError("Unsupported baseline task type")

    reason = None
    metric_differences = {}
    unmatched_metrics = []

    if performance is None:
        status = "unavailable"
        reason = (
            "Baseline comparison requires current performance metrics, "
            "which are unavailable without both labels and predictions."
        )
        unmatched_metrics = sorted(normalized_baseline)
    elif (
        baseline_task_type is not None
        and baseline_task_type != current_task_type
    ):
        status = "incompatible"
        reason = "Baseline and current performance task types do not match."
        unmatched_metrics = sorted(normalized_baseline)
    else:
        compatible_metrics = _TASK_METRICS[current_task_type]
        comparable_names = (
            compatible_metrics
            & set(normalized_baseline)
            & set(performance["metrics"])
        )
        unmatched_metrics = sorted(
            set(normalized_baseline) - comparable_names
        )

        for metric in sorted(comparable_names):
            current_value = performance["metrics"][metric]
            if current_value is not None:
                metric_differences[metric] = (
                    float(current_value) - normalized_baseline[metric]
                )

        if metric_differences:
            status = "compared"
        elif comparable_names:
            status = "unavailable"
            reason = (
                "Compatible baseline metrics had no defined current values."
            )
        else:
            status = "incompatible"
            reason = "No compatible, defined metric names were available."

    return {
        "status": status,
        "task_type": current_task_type or baseline_task_type,
        "metric_differences": metric_differences,
        "unmatched_metrics": unmatched_metrics,
        "comparison_semantics": "current_minus_baseline",
        "degradation_assessed": False,
        "reason": reason,
    }


def generate_monitoring_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    y_true: Any = None,
    y_pred: Any = None,
    task_type: str | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    baseline_task_type: str | None = None,
) -> dict[str, Any]:
    drift = detect_data_drift(reference_data, current_data)

    warnings: list[str] = []
    performance = None

    if y_true is not None and y_pred is not None:
        performance = evaluate_model_performance(
            y_true,
            y_pred,
            task_type,
        )
        performance_status = "success"
    else:
        performance_status = "unavailable"
        if y_true is None:
            warnings.append(
                "Ground-truth labels are unavailable; performance monitoring "
                "was skipped."
            )
        if y_pred is None:
            warnings.append(
                "Predictions are unavailable; performance monitoring was skipped."
            )

    baseline_comparison = _compare_baseline_metrics(
        performance,
        baseline_metrics,
        baseline_task_type,
    )
    if baseline_comparison is not None:
        if baseline_comparison["status"] == "compared":
            warnings.append(
                "Baseline metric differences are descriptive only; no "
                "degradation threshold or statistical significance is inferred."
            )
        elif baseline_comparison["reason"]:
            warnings.append(baseline_comparison["reason"])

    return {
        "monitoring_status": "completed",
        "drift_status": drift["status"],
        "drift": drift,
        "performance_status": performance_status,
        "performance": performance,
        "performance_available": performance is not None,
        "baseline_comparison": baseline_comparison,
        "warnings": warnings,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
