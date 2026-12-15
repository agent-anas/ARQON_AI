import re
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from typing import Any, Mapping

from pydantic import ValidationError

from app.core.mlflow_config import (
    EXPERIMENT_NAME,
    get_mlflow_client,
)
from app.schemas.experiment_recommendation import (
    ExperimentHistory,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
    ResourceCostEvidence,
)


DEFAULT_HISTORY_LIMIT = 100
MAX_HISTORY_LIMIT = 1_000

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
_SAFE_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,127}$")
_REQUIRED_TAGS = (
    "task_type",
    "objective_metric",
    "metric_source",
    "cv_folds",
    "random_seed",
    "dataset_signature",
    "model_name",
    "configuration_id",
)


class ExperimentRunNormalizationError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _reject(reason: str, message: str) -> None:
    raise ExperimentRunNormalizationError(reason, message)


def _required_tag(tags: Mapping[str, Any], name: str) -> str:
    value = tags.get(name)
    if not isinstance(value, str) or not value.strip():
        _reject("missing_provenance", "Required run provenance is missing")
    return value.strip()


def _parse_integer_tag(
    tags: Mapping[str, Any],
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    value = _required_tag(tags, name)
    if not value.isdecimal():
        _reject("invalid_provenance", "Run provenance contains an invalid integer")
    parsed = int(value)
    if not minimum <= parsed <= maximum:
        _reject("invalid_provenance", "Run provenance integer is out of range")
    return parsed


def _safe_identity(value: str, pattern: re.Pattern[str]) -> bool:
    return (
        bool(pattern.fullmatch(value))
        and "://" not in value
        and not value.lower().startswith("file:")
        and not re.match(r"^[A-Za-z]:", value)
    )


def _read_metrics(raw_metrics: Any) -> dict[str, float]:
    if not isinstance(raw_metrics, Mapping) or not raw_metrics:
        _reject("missing_metrics", "Run has no metrics")

    validated: dict[str, float] = {}
    for name, value in raw_metrics.items():
        if (
            not isinstance(name, str)
            or not _SAFE_IDENTIFIER.fullmatch(name)
            or isinstance(value, bool)
            or not isinstance(value, Real)
        ):
            _reject("invalid_metrics", "Run contains a non-numeric metric")
        numeric_value = float(value)
        if not isfinite(numeric_value):
            _reject("invalid_metrics", "Run contains a non-finite metric")
        validated[name] = numeric_value
    return validated


def _utc_datetime(milliseconds: Any) -> datetime | None:
    if milliseconds is None:
        return None
    if isinstance(milliseconds, bool) or not isinstance(milliseconds, Real):
        _reject("invalid_timing", "Run contains an invalid timestamp")
    value = float(milliseconds)
    if not isfinite(value):
        _reject("invalid_timing", "Run contains an invalid timestamp")
    try:
        return datetime.fromtimestamp(value / 1_000, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        _reject("invalid_timing", "Run contains an invalid timestamp")


def _optional_resource_cost(
    tags: Mapping[str, Any],
) -> ResourceCostEvidence | None:
    resource_tags = (
        "resource_cost",
        "resource_cost_unit",
        "resource_profile_id",
    )
    if not any(name in tags for name in resource_tags):
        return None
    if not all(name in tags for name in resource_tags):
        return None

    raw_value = tags["resource_cost"]
    if not isinstance(raw_value, str):
        _reject("invalid_resource_metadata", "Resource cost is invalid")
    try:
        value = float(raw_value)
        return ResourceCostEvidence(
            value=value,
            unit=tags["resource_cost_unit"],
            resource_profile_id=tags["resource_profile_id"],
        )
    except (TypeError, ValueError, ValidationError):
        _reject("invalid_resource_metadata", "Resource cost metadata is invalid")


def normalize_mlflow_run(run: Any) -> ExperimentRunRecord:
    """Validate one MLflow run and expose only its declared CV objective."""
    try:
        info = run.info
        data = run.data
        status = info.status
        run_id = info.run_id
        experiment_id = info.experiment_id
        tags = data.tags
        raw_metrics = data.metrics
    except AttributeError as exc:
        _reject("invalid_run", "MLflow returned an incomplete run")

    if status != "FINISHED":
        _reject("status_not_finished", "Run is not finished")
    if not isinstance(tags, Mapping):
        _reject("invalid_run", "MLflow returned invalid run tags")
    if not isinstance(run_id, str) or not isinstance(experiment_id, str):
        _reject("invalid_run", "MLflow returned invalid run identifiers")
    if not _SAFE_IDENTIFIER.fullmatch(run_id) or not _SAFE_IDENTIFIER.fullmatch(
        experiment_id
    ):
        _reject("invalid_run", "MLflow returned invalid run identifiers")

    missing_tags = [
        name
        for name in _REQUIRED_TAGS
        if not isinstance(tags.get(name), str) or not tags[name].strip()
    ]
    if missing_tags:
        _reject("missing_provenance", "Required run provenance is missing")

    task_type = _required_tag(tags, "task_type")
    objective_metric = _required_tag(tags, "objective_metric")
    metric_source = _required_tag(tags, "metric_source")
    dataset_signature = _required_tag(tags, "dataset_signature")
    model_name = _required_tag(tags, "model_name")
    configuration_id = _required_tag(tags, "configuration_id")

    if task_type not in METRIC_DIRECTIONS:
        _reject("invalid_provenance", "Run task type is unsupported")
    if metric_source != "training_cv":
        _reject("unverified_metric_source", "Run metric source is not training CV")

    objective_direction = METRIC_DIRECTIONS[task_type].get(objective_metric)
    if objective_direction is None:
        _reject("invalid_provenance", "Run objective metric is unsupported")

    if not _safe_identity(dataset_signature, _SAFE_IDENTIFIER):
        _reject("unsafe_metadata", "Run contains unsafe dataset metadata")
    if not _safe_identity(configuration_id, _SAFE_IDENTIFIER):
        _reject("unsafe_metadata", "Run contains unsafe configuration metadata")
    if not _safe_identity(model_name, _SAFE_MODEL_NAME):
        _reject("unsafe_metadata", "Run contains unsafe model metadata")

    cv_folds = _parse_integer_tag(tags, "cv_folds", 2, 100)
    random_seed = _parse_integer_tag(
        tags,
        "random_seed",
        0,
        4_294_967_295,
    )
    trial_count = None
    if "trial_count" in tags:
        trial_count = _parse_integer_tag(tags, "trial_count", 1, 1_000_000)
    resource_cost = _optional_resource_cost(tags)

    metrics = _read_metrics(raw_metrics)
    if objective_metric not in metrics:
        _reject(
            "missing_objective_metric",
            "Run does not contain its declared objective metric",
        )

    started_at = _utc_datetime(getattr(info, "start_time", None))
    ended_at = _utc_datetime(getattr(info, "end_time", None))
    runtime_seconds = None
    if started_at is not None and ended_at is not None:
        runtime_seconds = (ended_at - started_at).total_seconds()
        if runtime_seconds < 0:
            _reject("invalid_timing", "Run end time precedes start time")

    try:
        return ExperimentRunRecord(
            run_id=run_id,
            experiment_id=experiment_id,
            status="FINISHED",
            task_type=task_type,
            objective_metric=objective_metric,
            objective_direction=objective_direction,
            metric_source="training_cv",
            cv_folds=cv_folds,
            random_seed=random_seed,
            dataset_signature=dataset_signature,
            model_name=model_name,
            configuration_id=configuration_id,
            metrics={objective_metric: metrics[objective_metric]},
            started_at=started_at,
            ended_at=ended_at,
            runtime_seconds=runtime_seconds,
            trial_count=trial_count,
            resource_cost=resource_cost,
        )
    except ValidationError as exc:
        _reject("invalid_run", "MLflow run does not match the history schema")


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= MAX_HISTORY_LIMIT:
        raise ValueError(
            f"limit must be between 1 and {MAX_HISTORY_LIMIT}"
        )


def _empty_history() -> ExperimentHistory:
    return ExperimentHistory(
        eligible_runs=[],
        retrieved_run_count=0,
        excluded_run_count=0,
        exclusion_reasons={},
        run_status_counts={},
    )


def read_experiment_history(
    limit: int = DEFAULT_HISTORY_LIMIT,
    experiment_name: str = EXPERIMENT_NAME,
) -> ExperimentHistory:
    """Read a bounded set of verified runs without loading artifacts."""
    _validate_limit(limit)
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a non-empty string")

    client = get_mlflow_client()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return _empty_history()

    runs = client.search_runs(
        experiment_ids=[str(experiment.experiment_id)],
        max_results=limit,
        order_by=["attributes.start_time DESC"],
    )

    eligible_runs: list[ExperimentRunRecord] = []
    exclusion_reasons: dict[str, int] = {}
    run_status_counts: dict[str, int] = {}
    retrieved_run_count = 0

    for run in runs:
        retrieved_run_count += 1
        try:
            status = run.info.status
        except AttributeError:
            status = "UNKNOWN"
        status = (
            status.upper()
            if isinstance(status, str)
            and status.upper()
            in {"FINISHED", "FAILED", "RUNNING", "KILLED", "SCHEDULED"}
            else "UNKNOWN"
        )
        run_status_counts[status] = run_status_counts.get(status, 0) + 1
        try:
            eligible_runs.append(normalize_mlflow_run(run))
        except ExperimentRunNormalizationError as exc:
            exclusion_reasons[exc.reason] = (
                exclusion_reasons.get(exc.reason, 0) + 1
            )

    eligible_runs.sort(
        key=lambda record: (
            record.started_at is None,
            -record.started_at.timestamp()
            if record.started_at is not None
            else 0,
            record.run_id,
        )
    )
    excluded_run_count = sum(exclusion_reasons.values())

    return ExperimentHistory(
        eligible_runs=eligible_runs,
        retrieved_run_count=retrieved_run_count,
        excluded_run_count=excluded_run_count,
        exclusion_reasons=dict(sorted(exclusion_reasons.items())),
        run_status_counts=dict(sorted(run_status_counts.items())),
    )
