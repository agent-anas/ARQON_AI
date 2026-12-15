from collections import Counter
from math import isfinite
from statistics import fmean, median
from typing import Any

from pydantic import ValidationError

from app.schemas.experiment_recommendation import (
    DatasetCompatibilityInfo,
    ExperimentAnalysisContext,
    ExperimentAnalysisMetadata,
    ExperimentGroupSummary,
    ExperimentHistory,
    ExperimentHistoryAnalysis,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
    NumericSummary,
)


_GROUP_MEAN_METHOD = "within_group_mean_v1"


def _validated_history(history: Any) -> ExperimentHistory:
    data = (
        history.model_dump()
        if isinstance(history, ExperimentHistory)
        else history
    )
    return ExperimentHistory.model_validate(data)


def _validated_context(context: Any) -> ExperimentAnalysisContext:
    if context is None:
        context = {}
    elif isinstance(context, ExperimentAnalysisContext):
        context = context.model_dump()
    return ExperimentAnalysisContext.model_validate(context)


def _validate_record(record: ExperimentRunRecord) -> float:
    if record.status != "FINISHED":
        raise ValueError("Eligible history contains a non-finished run")
    if record.metric_source != "training_cv":
        raise ValueError("Eligible history contains an unverified metric source")

    direction = METRIC_DIRECTIONS.get(record.task_type, {}).get(
        record.objective_metric
    )
    if direction is None:
        raise ValueError(
            "Experiment objective metric is incompatible with its task type"
        )
    if direction != record.objective_direction:
        raise ValueError("Experiment objective direction is inconsistent")

    if set(record.metrics) != {record.objective_metric}:
        raise ValueError(
            "Experiment history must contain only the declared CV objective"
        )
    value = record.metrics[record.objective_metric]
    if not isfinite(value):
        raise ValueError("Experiment CV metric must be finite")
    if record.runtime_seconds is not None and (
        not isfinite(record.runtime_seconds) or record.runtime_seconds < 0
    ):
        raise ValueError("Experiment runtime must be finite and non-negative")
    if record.trial_count is not None and record.trial_count < 1:
        raise ValueError("Experiment trial count must be positive")
    return value


def _record_order(record: ExperimentRunRecord) -> tuple[bool, float, str]:
    return (
        record.started_at is None,
        -record.started_at.timestamp() if record.started_at is not None else 0,
        record.run_id,
    )


def _numeric_summary(values: list[float]) -> NumericSummary:
    if not values:
        return NumericSummary(
            count=0,
            minimum=None,
            mean=None,
            median=None,
            maximum=None,
        )
    try:
        summary_values = (
            min(values),
            fmean(values),
            median(values),
            max(values),
        )
    except (OverflowError, ValueError) as exc:
        raise ValueError("Could not calculate finite history summaries") from exc
    if any(not isfinite(value) for value in summary_values):
        raise ValueError("History summary contains a non-finite value")
    return NumericSummary(
        count=len(values),
        minimum=float(summary_values[0]),
        mean=float(summary_values[1]),
        median=float(summary_values[2]),
        maximum=float(summary_values[3]),
    )


def _finite_mean(values: list[float]) -> float:
    try:
        value = fmean(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Could not calculate a finite CV mean") from exc
    if not isfinite(value):
        raise ValueError("CV mean is non-finite")
    return float(value)


def _group_key(record: ExperimentRunRecord) -> tuple[str, str, str, str]:
    return (
        record.task_type,
        record.model_name,
        record.objective_metric,
        record.dataset_signature,
    )


def _build_group_summary(
    records: list[ExperimentRunRecord],
) -> ExperimentGroupSummary:
    first = records[0]
    values = [record.metrics[first.objective_metric] for record in records]
    direction = first.objective_direction
    best_score = max(values) if direction == "maximize" else min(values)

    return ExperimentGroupSummary(
        task_type=first.task_type,
        model_name=first.model_name,
        objective_metric=first.objective_metric,
        objective_direction=direction,
        dataset_signature=first.dataset_signature,
        eligible_experiment_count=len(records),
        best_cv_score=float(best_score),
        mean_cv_score=_finite_mean(values),
        runtime_summary=_numeric_summary(
            [
                record.runtime_seconds
                for record in records
                if record.runtime_seconds is not None
            ]
        ),
        trial_count_summary=_numeric_summary(
            [
                float(record.trial_count)
                for record in records
                if record.trial_count is not None
            ]
        ),
    )


def _status_counts(history: ExperimentHistory) -> tuple[int, int, int]:
    counts = history.run_status_counts
    failed = counts.get("FAILED", 0) + counts.get("KILLED", 0)
    incomplete = counts.get("RUNNING", 0) + counts.get("SCHEDULED", 0)

    if counts:
        unclassified = counts.get("UNKNOWN", 0)
    else:
        unclassified = history.exclusion_reasons.get(
            "status_not_finished",
            0,
        )
    return failed, incomplete, unclassified


def analyze_experiment_history(
    history: ExperimentHistory,
    context: ExperimentAnalysisContext | dict[str, Any] | None = None,
) -> ExperimentHistoryAnalysis:
    """Summarize verified CV history deterministically, without scoring failures."""
    try:
        validated_history = _validated_history(history)
        validated_context = _validated_context(context)
    except ValidationError as exc:
        raise ValueError("Invalid experiment history or analysis context") from exc

    records = sorted(validated_history.eligible_runs, key=_record_order)
    seen_run_ids: set[str] = set()
    for record in records:
        if record.run_id in seen_run_ids:
            raise ValueError("Experiment history contains duplicate run IDs")
        seen_run_ids.add(record.run_id)
        _validate_record(record)

    requested_signature = validated_context.dataset_signature
    matching_dataset_count = (
        sum(
            record.dataset_signature == requested_signature
            for record in records
        )
        if requested_signature is not None
        else len(records)
    )
    incompatible_dataset_count = (
        len(records) - matching_dataset_count
        if requested_signature is not None
        else 0
    )

    if requested_signature is None:
        compatibility_status = "not_requested"
    elif not matching_dataset_count:
        compatibility_status = "no_match"
    elif validated_context.exact_dataset_match:
        compatibility_status = (
            "exact_match"
        )
    else:
        compatibility_status = (
            "mismatch_present"
            if incompatible_dataset_count
            else "all_match"
        )

    filtered_records: list[ExperimentRunRecord] = []
    added_exclusions: Counter[str] = Counter()
    for record in records:
        if (
            validated_context.task_type is not None
            and record.task_type != validated_context.task_type
        ):
            added_exclusions["context_task_mismatch"] += 1
            continue
        if (
            validated_context.objective_metric is not None
            and record.objective_metric
            != validated_context.objective_metric
        ):
            added_exclusions["context_objective_mismatch"] += 1
            continue
        if (
            validated_context.exact_dataset_match
            and record.dataset_signature != requested_signature
        ):
            added_exclusions["dataset_signature_mismatch"] += 1
            continue
        filtered_records.append(record)

    grouped: dict[tuple[str, str, str, str], list[ExperimentRunRecord]] = {}
    for record in filtered_records:
        grouped.setdefault(_group_key(record), []).append(record)

    successful_run_ids: set[str] = set()
    poor_performing_run_ids: set[str] = set()
    group_summaries: list[ExperimentGroupSummary] = []
    for key in sorted(grouped):
        group_records = grouped[key]
        summary = _build_group_summary(group_records)
        group_summaries.append(summary)
        scores = [
            record.metrics[record.objective_metric]
            for record in group_records
        ]
        group_mean = _finite_mean(scores)
        for record, score in zip(group_records, scores):
            is_successful = (
                score >= group_mean
                if record.objective_direction == "maximize"
                else score <= group_mean
            )
            target = (
                successful_run_ids
                if is_successful
                else poor_performing_run_ids
            )
            target.add(record.run_id)

    successful_records = [
        record
        for record in filtered_records
        if record.run_id in successful_run_ids
    ]
    poor_performing_records = [
        record
        for record in filtered_records
        if record.run_id in poor_performing_run_ids
    ]

    exclusion_summary = Counter(validated_history.exclusion_reasons)
    exclusion_summary.update(added_exclusions)
    failed_count, incomplete_count, unclassified_count = _status_counts(
        validated_history
    )
    model_distribution = dict(
        sorted(Counter(record.model_name for record in filtered_records).items())
    )

    return ExperimentHistoryAnalysis(
        eligible_experiments=filtered_records,
        eligible_experiment_count=len(filtered_records),
        successful_experiments=successful_records,
        poor_performing_experiments=poor_performing_records,
        failed_experiment_count=failed_count,
        incomplete_experiment_count=incomplete_count,
        excluded_experiment_count=sum(exclusion_summary.values()),
        exclusion_summary=dict(sorted(exclusion_summary.items())),
        groups=group_summaries,
        dataset_compatibility=DatasetCompatibilityInfo(
            requested_signature=requested_signature,
            exact_match_requested=validated_context.exact_dataset_match,
            status=compatibility_status,
            compatible_experiment_count=matching_dataset_count,
            incompatible_experiment_count=incompatible_dataset_count,
        ),
        runtime_summary=_numeric_summary(
            [
                record.runtime_seconds
                for record in filtered_records
                if record.runtime_seconds is not None
            ]
        ),
        trial_count_summary=_numeric_summary(
            [
                float(record.trial_count)
                for record in filtered_records
                if record.trial_count is not None
            ]
        ),
        model_distribution=model_distribution,
        analysis_metadata=ExperimentAnalysisMetadata(
            method=_GROUP_MEAN_METHOD,
            retrieved_run_count=validated_history.retrieved_run_count,
            source_eligible_run_count=len(validated_history.eligible_runs),
            source_excluded_run_count=validated_history.excluded_run_count,
            run_status_counts=dict(
                sorted(validated_history.run_status_counts.items())
            ),
            unclassified_status_experiment_count=unclassified_count,
            context=validated_context,
        ),
    )
