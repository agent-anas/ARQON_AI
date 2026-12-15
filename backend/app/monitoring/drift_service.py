from math import isfinite
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def _dtype_kind(dtype: Any) -> str:
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(dtype):
        return "timedelta"
    if (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        return "categorical"
    return "other"


def _validate_dataframes(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(reference_data, pd.DataFrame):
        raise TypeError("reference_data must be a pandas DataFrame")

    if not isinstance(current_data, pd.DataFrame):
        raise TypeError("current_data must be a pandas DataFrame")

    if reference_data.empty:
        raise ValueError("Reference dataset must not be empty")

    if current_data.empty:
        raise ValueError("Current dataset must not be empty")

    if not reference_data.columns.is_unique:
        raise ValueError("Reference dataset feature columns must be unique")

    if not current_data.columns.is_unique:
        raise ValueError("Current dataset feature columns must be unique")

    if set(reference_data.columns) != set(current_data.columns):
        raise ValueError("Reference and current feature columns must match")

    ordered_current = current_data.loc[:, reference_data.columns]

    for column in reference_data.columns:
        reference_dtype = reference_data[column].dtype
        current_dtype = ordered_current[column].dtype
        reference_kind = _dtype_kind(reference_dtype)
        current_kind = _dtype_kind(current_dtype)

        compatible = reference_kind == current_kind
        if reference_kind in {"datetime", "timedelta", "other"}:
            compatible = compatible and pd.api.types.is_dtype_equal(
                reference_dtype,
                current_dtype,
            )

        if not compatible:
            feature_name = str(column)
            raise ValueError(
                f"Incompatible data types for feature '{feature_name}': "
                f"{reference_dtype} and {current_dtype}"
            )

    normalized_columns = [str(column) for column in reference_data.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError(
            "Feature columns must have unique string representations"
        )

    normalized_reference = reference_data.copy()
    normalized_current = ordered_current.copy()
    normalized_reference.columns = normalized_columns
    normalized_current.columns = normalized_columns
    return normalized_reference, normalized_current


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None

    converted = float(value)
    if not isfinite(converted):
        return None
    return converted


def detect_data_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
) -> dict[str, Any]:
    reference_data, current_data = _validate_dataframes(
        reference_data,
        current_data,
    )

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference_data,
        current_data=current_data,
    )
    report_data = snapshot.dict()

    dataset_drift_count: float | None = None
    feature_drift: dict[str, dict[str, Any]] = {}

    for metric in report_data.get("metrics", []):
        config = metric.get("config", {})
        metric_type = config.get("type", "").rsplit(":", 1)[-1]
        value = metric.get("value")

        if metric_type == "DriftedColumnsCount":
            if not isinstance(value, dict) or "count" not in value:
                raise RuntimeError(
                    "Evidently returned an invalid dataset drift result"
                )
            dataset_drift_count = _finite_float(value["count"])
            if dataset_drift_count is None:
                raise RuntimeError(
                    "Evidently returned an invalid dataset drift count"
                )
        elif metric_type == "ValueDrift":
            column = config.get("column")
            if column is None or value is None:
                continue

            p_value = _finite_float(value)
            threshold = _finite_float(config.get("threshold"))
            if p_value is None or threshold is None:
                raise RuntimeError(
                    f"Evidently returned an invalid drift result for '{column}'"
                )

            feature_drift[str(column)] = {
                "drift_detected": p_value < threshold,
                "p_value": p_value,
                "threshold": threshold,
                "method": config.get("method"),
            }

    if dataset_drift_count is None:
        raise RuntimeError(
            "Evidently did not return a dataset-level drift result"
        )

    if len(feature_drift) != len(reference_data.columns):
        raise RuntimeError(
            "Evidently did not return drift results for every feature"
        )

    drifted_features = [
        feature
        for feature, result in feature_drift.items()
        if result["drift_detected"]
    ]
    total_features = len(feature_drift)

    if (
        not dataset_drift_count.is_integer()
        or dataset_drift_count < 0
        or dataset_drift_count > total_features
        or int(dataset_drift_count) != len(drifted_features)
    ):
        raise RuntimeError(
            "Evidently dataset drift count does not match feature drift results"
        )

    return {
        "status": "success",
        "dataset_drift": bool(drifted_features),
        "drifted_features": drifted_features,
        "total_features": total_features,
        "drift_share": float(len(drifted_features) / total_features),
        "feature_drift": feature_drift,
        "monitoring_engine": "Evidently AI",
    }
