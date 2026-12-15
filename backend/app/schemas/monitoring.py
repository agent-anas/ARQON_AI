from datetime import datetime
from math import isfinite
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)


MAX_MONITORING_ROWS = 2_000
MAX_MONITORING_FEATURES = 50
MAX_CELL_STRING_LENGTH = 256

BoundedString = Annotated[
    StrictStr,
    StringConstraints(max_length=MAX_CELL_STRING_LENGTH),
]
TabularScalar = BoundedString | StrictInt | StrictFloat | StrictBool | None


class TabularData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, TabularScalar]] = Field(
        min_length=1,
        max_length=MAX_MONITORING_ROWS,
    )

    @model_validator(mode="after")
    def validate_records(self):
        columns = set(self.records[0])

        if not columns:
            raise ValueError("Records must contain at least one feature")

        if len(columns) > MAX_MONITORING_FEATURES:
            raise ValueError(
                f"At most {MAX_MONITORING_FEATURES} features are allowed"
            )

        if any(len(column) > 128 for column in columns):
            raise ValueError("Feature names must not exceed 128 characters")

        for index, record in enumerate(self.records):
            if set(record) != columns:
                raise ValueError(
                    f"Record {index} must contain the same feature columns"
                )

            if any(
                isinstance(value, str)
                and len(value) > MAX_CELL_STRING_LENGTH
                for value in record.values()
            ):
                raise ValueError(
                    f"String values must not exceed "
                    f"{MAX_CELL_STRING_LENGTH} characters"
                )

        return self


class DataComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_data: TabularData
    current_data: TabularData

    @model_validator(mode="after")
    def validate_matching_columns(self):
        reference_columns = set(self.reference_data.records[0])
        current_columns = set(self.current_data.records[0])
        if reference_columns != current_columns:
            raise ValueError(
                "Reference and current datasets must have matching columns"
            )
        return self


class DriftMonitoringRequest(DataComparisonRequest):
    pass


class PerformanceMonitoringRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    y_true: list[TabularScalar] = Field(
        min_length=1,
        max_length=MAX_MONITORING_ROWS,
    )
    y_pred: list[TabularScalar] = Field(
        min_length=1,
        max_length=MAX_MONITORING_ROWS,
    )
    task_type: Literal["classification", "regression"]


class BaselineMetricsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["classification", "regression"]
    metrics: dict[str, StrictFloat | StrictInt] = Field(
        min_length=1,
        max_length=4,
    )

    @model_validator(mode="after")
    def validate_metrics(self):
        allowed_metrics = {
            "classification": {
                "accuracy",
                "precision",
                "recall",
                "f1_weighted",
            },
            "regression": {"mae", "rmse", "r2"},
        }[self.task_type]

        if set(self.metrics) - allowed_metrics:
            raise ValueError(
                "Baseline metrics must match the declared task type"
            )

        if any(not isfinite(float(value)) for value in self.metrics.values()):
            raise ValueError("Baseline metric values must be finite")

        return self


class MonitoringReportRequest(DataComparisonRequest):
    y_true: list[TabularScalar] | None = Field(
        default=None,
        max_length=MAX_MONITORING_ROWS,
    )
    y_pred: list[TabularScalar] | None = Field(
        default=None,
        max_length=MAX_MONITORING_ROWS,
    )
    task_type: Literal["classification", "regression"] | None = None
    baseline_metrics: BaselineMetricsRequest | None = None

    @model_validator(mode="after")
    def validate_performance_inputs(self):
        if self.y_true is not None and not self.y_true:
            raise ValueError("y_true must not be empty when provided")
        if self.y_pred is not None and not self.y_pred:
            raise ValueError("y_pred must not be empty when provided")
        if (
            self.y_true is not None
            and self.y_pred is not None
            and self.task_type is None
        ):
            raise ValueError(
                "task_type is required when labels and predictions are provided"
            )
        if (
            self.baseline_metrics is not None
            and self.task_type is not None
            and self.baseline_metrics.task_type != self.task_type
        ):
            raise ValueError(
                "Baseline task_type must match the report task_type"
            )
        return self


class DriftFeatureResponse(BaseModel):
    drift_detected: bool
    p_value: float
    threshold: float
    method: str | None


class DriftMonitoringResponse(BaseModel):
    status: Literal["success"]
    dataset_drift: bool
    drifted_features: list[str]
    total_features: int
    drift_share: float
    feature_drift: dict[str, DriftFeatureResponse]
    monitoring_engine: str


class PerformanceMonitoringResponse(BaseModel):
    task_type: Literal["classification", "regression"]
    metrics: dict[str, float | None]


class BaselineComparisonResponse(BaseModel):
    status: Literal["compared", "unavailable", "incompatible"]
    task_type: Literal["classification", "regression"] | None
    metric_differences: dict[str, float]
    unmatched_metrics: list[str]
    comparison_semantics: Literal["current_minus_baseline"]
    degradation_assessed: Literal[False]
    reason: str | None


class MonitoringReportResponse(BaseModel):
    monitoring_status: Literal["completed"]
    drift_status: Literal["success"]
    drift: DriftMonitoringResponse
    performance_status: Literal["success", "unavailable"]
    performance: PerformanceMonitoringResponse | None
    performance_available: bool
    baseline_comparison: BaselineComparisonResponse | None
    warnings: list[str]
    timestamp: datetime


class MonitoringHealthResponse(BaseModel):
    service: Literal["model_monitoring"]
    status: Literal["available"]
    drift_engine: str
    performance_engine: str


class AegisInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drift_assessment: Literal["drift_detected", "no_drift_detected"]
    performance_assessment: Literal[
        "performance_available",
        "performance_unavailable",
    ]
