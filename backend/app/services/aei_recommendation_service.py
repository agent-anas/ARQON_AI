from collections import Counter
from math import isfinite
from typing import Any, TypeVar

from pydantic import ValidationError

from app.schemas.experiment_recommendation import (
    ExperimentHistoryAnalysis,
    ExperimentRecommendation,
    METRIC_DIRECTIONS,
    RankingPolicy,
    RecommendationRequest,
    RecommendationResult,
)
from app.services.experiment_validation_service import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)


_PREDICTIVE_DIMENSION = "predictive_quality"
_MAX_RANKING_CANDIDATES = 1_000
_ModelT = TypeVar("_ModelT")


def _validated_model(
    model: Any,
    model_type: type[_ModelT],
    error_message: str,
) -> _ModelT:
    value = model.model_dump() if isinstance(model, model_type) else model
    try:
        return model_type.model_validate(value)
    except ValidationError as exc:
        raise ValueError(error_message) from exc


def _validate_historical_candidate(record, request: RecommendationRequest):
    if record.status != "FINISHED" or record.metric_source != "training_cv":
        raise ValueError(
            "Ranking candidates must be finished runs with training CV evidence"
        )
    if (
        record.task_type != request.task_type
        or record.objective_metric != request.objective_metric
    ):
        raise ValueError(
            "Ranking candidate is incompatible with the recommendation request"
        )
    direction = METRIC_DIRECTIONS[record.task_type].get(
        record.objective_metric
    )
    if direction is None or direction != record.objective_direction:
        raise ValueError("Ranking candidate has an invalid metric direction")
    if set(record.metrics) != {record.objective_metric}:
        raise ValueError(
            "Ranking candidate must contain only its validated CV objective"
        )

    score = record.metrics[record.objective_metric]
    if not isfinite(score):
        raise ValueError("Ranking candidate CV metric must be finite")
    if record.runtime_seconds is not None and (
        not isfinite(record.runtime_seconds) or record.runtime_seconds < 0
    ):
        raise ValueError("Ranking candidate runtime must be finite and non-negative")
    if record.trial_count is not None and record.trial_count < 1:
        raise ValueError("Ranking candidate trial count must be positive")
    return score


def _filter_candidates(
    analysis: ExperimentHistoryAnalysis,
    request: RecommendationRequest,
):
    candidates = []
    exclusions: Counter[str] = Counter()
    seen_run_ids: set[str] = set()

    for record in analysis.eligible_experiments:
        if record.task_type != request.task_type:
            exclusions["incompatible_task_type"] += 1
            continue
        if record.objective_metric != request.objective_metric:
            exclusions["incompatible_objective_metric"] += 1
            continue
        if (
            request.exact_dataset_match
            and record.dataset_signature != request.dataset_signature
        ):
            exclusions["dataset_signature_mismatch"] += 1
            continue

        if record.run_id in seen_run_ids:
            raise ValueError("Analysis contains duplicate historical run IDs")
        seen_run_ids.add(record.run_id)
        _validate_historical_candidate(record, request)
        candidates.append(record)

    candidates.sort(key=lambda candidate: candidate.run_id)
    if len(candidates) > _MAX_RANKING_CANDIDATES:
        raise ValueError(
            f"At most {_MAX_RANKING_CANDIDATES} candidates can be ranked"
        )
    return candidates, exclusions


def _resource_comparison(records):
    costs = [record.resource_cost for record in records]
    if not costs or any(cost is None for cost in costs):
        return False, "missing_resource_metadata"

    profiles = {
        (cost.unit, cost.resource_profile_id)
        for cost in costs
        if cost is not None
    }
    if len(profiles) != 1:
        return False, "incomparable_resource_profiles_or_units"
    return True, None


def _active_dimensions(records):
    active = [_PREDICTIVE_DIMENSION]
    omitted: dict[str, str] = {}

    if all(record.runtime_seconds is not None for record in records):
        active.append("runtime")
    else:
        omitted["runtime"] = "missing_runtime_for_candidate_set"

    if all(record.trial_count is not None for record in records):
        active.append("trial_count")
    else:
        omitted["trial_count"] = "missing_trial_count_for_candidate_set"

    resource_active, resource_reason = _resource_comparison(records)
    if resource_active:
        active.append("resource_cost")
    else:
        omitted["resource_cost"] = resource_reason or "unavailable"
    return active, omitted


def _normalized_quality(record, direction: str) -> float:
    score = record.metrics[record.objective_metric]
    return score if direction == "maximize" else -score


def _dominates(left, right, dimensions: list[str], direction: str) -> bool:
    left_score = _normalized_quality(left, direction)
    right_score = _normalized_quality(right, direction)
    comparisons: list[tuple[bool, bool]] = []
    comparisons.append((left_score >= right_score, left_score > right_score))

    if "runtime" in dimensions:
        comparisons.append((
            left.runtime_seconds <= right.runtime_seconds,
            left.runtime_seconds < right.runtime_seconds,
        ))
    if "trial_count" in dimensions:
        comparisons.append((
            left.trial_count <= right.trial_count,
            left.trial_count < right.trial_count,
        ))
    if "resource_cost" in dimensions:
        comparisons.append((
            left.resource_cost.value <= right.resource_cost.value,
            left.resource_cost.value < right.resource_cost.value,
        ))

    return (
        all(no_worse for no_worse, _ in comparisons)
        and any(strictly_better for _, strictly_better in comparisons)
    )


def _identify_pareto_fronts(records, dimensions, direction):
    remaining = sorted(records, key=lambda record: record.run_id)
    fronts: dict[str, int] = {}
    front_number = 1

    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                other.run_id != candidate.run_id
                and _dominates(other, candidate, dimensions, direction)
                for other in remaining
            )
        ]
        if not front:
            raise RuntimeError("Could not identify a Pareto front")

        front_ids = {candidate.run_id for candidate in front}
        for candidate in front:
            fronts[candidate.run_id] = front_number
        remaining = [
            candidate
            for candidate in remaining
            if candidate.run_id not in front_ids
        ]
        front_number += 1
    return fronts


def _stable_candidate_order(record, fronts, active_dimensions, direction):
    quality_key = -_normalized_quality(record, direction)
    runtime_key = (
        record.runtime_seconds
        if "runtime" in active_dimensions
        else 0
    )
    trial_key = (
        record.trial_count
        if "trial_count" in active_dimensions
        else 0
    )
    resource_key = (
        record.resource_cost.value
        if "resource_cost" in active_dimensions
        else 0
    )
    return (
        fronts[record.run_id],
        quality_key,
        runtime_key,
        trial_key,
        resource_key,
        record.run_id,
    )


def _missing_evidence(record):
    missing = []
    if record.runtime_seconds is None:
        missing.append("runtime")
    if record.trial_count is None:
        missing.append("trial_count")
    if record.resource_cost is None:
        missing.append("resource_cost")
    return missing


def _historical_recommendations(
    records,
    request: RecommendationRequest,
    policy: RankingPolicy,
    exclusions: Counter[str],
):
    active_dimensions, omitted_dimensions = _active_dimensions(records)
    direction = METRIC_DIRECTIONS[request.task_type][request.objective_metric]
    fronts = _identify_pareto_fronts(
        records,
        active_dimensions,
        direction,
    )
    ordered = sorted(
        records,
        key=lambda record: _stable_candidate_order(
            record,
            fronts,
            active_dimensions,
            direction,
        ),
    )
    front_count = len(set(fronts.values()))
    recommendations = []

    for rank, record in enumerate(ordered, start=1):
        front = fronts[record.run_id]
        relative_score = (
            1.0
            if front_count == 1
            else 1.0 - (front - 1) / (front_count - 1)
        )
        notes = [
            f"Validated {record.objective_metric} training-CV evidence; "
            f"direction: {direction}.",
            "Relative score reflects Pareto-front order, not expected "
            "performance or probability.",
        ]
        for dimension, reason in omitted_dimensions.items():
            notes.append(f"{dimension} omitted for the candidate set: {reason}.")
        recommendations.append(
            ExperimentRecommendation(
                rank=rank,
                relative_score=relative_score,
                run_id=record.run_id,
                source="historical",
                model_name=record.model_name,
                task_type=record.task_type,
                objective_metric=record.objective_metric,
                objective_direction=record.objective_direction,
                training_cv_score=record.metrics[record.objective_metric],
                runtime_seconds=record.runtime_seconds,
                trial_count=record.trial_count,
                resource_cost=record.resource_cost,
                configuration_id=record.configuration_id,
                configuration=None,
                pareto_front=front,
                evidence_notes=notes,
                missing_evidence=_missing_evidence(record),
                data_provenance="validated_training_cv",
            )
        )

    return RecommendationResult(
        recommendations=recommendations,
        ranking_policy_version=policy.policy_version,
        score_semantics="normalized_pareto_front_rank_not_probability",
        cold_start_status="historical_evidence",
        data_provenance="historical_training_cv",
        active_dimensions=active_dimensions,
        omitted_dimensions=omitted_dimensions,
        excluded_candidate_count=sum(exclusions.values()),
        exclusion_summary=dict(sorted(exclusions.items())),
        pareto_front_count=front_count,
        monitoring_evidence=request.monitoring_evidence,
        explanation=(
            "Historical recommendations use only compatible, validated "
            "training cross-validation evidence. Relative scores encode "
            "Pareto-front order and are not probabilities or performance "
            "estimates."
        ),
    )


def _approved_templates(
    request: RecommendationRequest,
    policy: RankingPolicy,
    exclusions: Counter[str],
):
    catalog = request.approved_template_catalog
    recommendations = []
    if catalog is not None:
        for template in sorted(
            catalog.templates,
            key=lambda item: (item.template_id, item.model_name),
        ):
            if template.task_type != request.task_type:
                exclusions["template_task_type_mismatch"] += 1
                continue
            supported_models = (
                CLASSIFICATION_MODELS
                if template.task_type == "classification"
                else REGRESSION_MODELS
            )
            if template.model_name not in supported_models:
                raise ValueError(
                    "Template model is not supported for its task type"
                )
            recommendations.append(
                ExperimentRecommendation(
                    template_id=template.template_id,
                    source="approved_template",
                    model_name=template.model_name,
                    task_type=template.task_type,
                    objective_metric=request.objective_metric,
                    objective_direction=METRIC_DIRECTIONS[
                        request.task_type
                    ][request.objective_metric],
                    training_cv_score=None,
                    runtime_seconds=None,
                    trial_count=None,
                    resource_cost=None,
                    configuration_id=template.configuration_id,
                    configuration=template.configuration,
                    evidence_notes=[
                        "Approved AutoML template; no historical experiment "
                        "or measured performance is represented."
                    ],
                    missing_evidence=[
                        "training_cv_score",
                        "runtime",
                        "trial_count",
                        "resource_cost",
                    ],
                    data_provenance="approved_automl_template",
                )
            )

    if recommendations:
        return RecommendationResult(
            recommendations=recommendations,
            ranking_policy_version=policy.policy_version,
            score_semantics="normalized_pareto_front_rank_not_probability",
            cold_start_status="approved_templates",
            data_provenance="approved_template",
            active_dimensions=[],
            omitted_dimensions={
                "predictive_quality": "no_historical_cv_evidence",
                "runtime": "no_historical_runtime_evidence",
                "trial_count": "no_historical_trial_evidence",
                "resource_cost": "no_historical_resource_cost_evidence",
            },
            excluded_candidate_count=sum(exclusions.values()),
            exclusion_summary=dict(sorted(exclusions.items())),
            pareto_front_count=0,
            monitoring_evidence=request.monitoring_evidence,
            explanation=(
                "No compatible historical CV runs were available. These "
                "approved AutoML templates are unranked and have no "
                "historical performance scores."
            ),
        )

    return RecommendationResult(
        recommendations=[],
        ranking_policy_version=policy.policy_version,
        score_semantics="normalized_pareto_front_rank_not_probability",
        cold_start_status="no_history_no_templates",
        data_provenance="none",
        active_dimensions=[],
        omitted_dimensions={
            "predictive_quality": "no_historical_cv_evidence",
            "runtime": "no_historical_runtime_evidence",
            "trial_count": "no_historical_trial_evidence",
            "resource_cost": "no_historical_resource_cost_evidence",
        },
        excluded_candidate_count=sum(exclusions.values()),
        exclusion_summary=dict(sorted(exclusions.items())),
        pareto_front_count=0,
        monitoring_evidence=request.monitoring_evidence,
        explanation=(
            "No compatible historical experiments or approved AutoML "
            "templates are available; no recommendation was fabricated."
        ),
    )


def rank_experiment_candidates(
    analysis: ExperimentHistoryAnalysis | dict[str, Any],
    request: RecommendationRequest | dict[str, Any],
    policy: RankingPolicy | dict[str, Any] | None = None,
) -> RecommendationResult:
    """Rank verified historical configurations with deterministic Pareto fronts."""
    validated_analysis = _validated_model(
        analysis,
        ExperimentHistoryAnalysis,
        "Invalid experiment analysis",
    )
    validated_request = _validated_model(
        request,
        RecommendationRequest,
        "Invalid recommendation request",
    )
    validated_policy = (
        RankingPolicy()
        if policy is None
        else _validated_model(
            policy,
            RankingPolicy,
            "Invalid AEI ranking policy",
        )
    )

    candidates, exclusions = _filter_candidates(
        validated_analysis,
        validated_request,
    )
    if not candidates:
        return _approved_templates(
            validated_request,
            validated_policy,
            exclusions,
        )

    return _historical_recommendations(
        candidates,
        validated_request,
        validated_policy,
        exclusions,
    )
