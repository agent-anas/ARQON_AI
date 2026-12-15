import time
from math import isfinite
from typing import Any, Callable, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
from sklearn.model_selection import KFold, StratifiedKFold

from app.benchmarking.config import (
    BenchmarkCandidate,
    BenchmarkConfig,
    BenchmarkDataSplit,
)
from app.schemas.experiment_recommendation import (
    ExperimentAnalysisContext,
    ExperimentHistory,
    METRIC_DIRECTIONS,
    RankingPolicy,
    RecommendationRequest,
    ResourceCostEvidence,
)
from app.services.aei_recommendation_service import (
    rank_experiment_candidates,
)
from app.services.experiment_analysis_service import (
    analyze_experiment_history,
)
from app.services.experiment_history_service import read_experiment_history


class BenchmarkTrialMeasurement(BaseModel):
    """A single trial's training-only CV score and measured costs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    training_cv_score: StrictFloat
    runtime_seconds: StrictFloat | None = Field(default=None, ge=0.0)
    resource_cost: ResourceCostEvidence | None = None

    @field_validator("training_cv_score", "runtime_seconds")
    @classmethod
    def validate_finite_measurements(
        cls,
        value: float | None,
    ) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("benchmark measurements must be finite")
        return value


class BenchmarkHoldoutMeasurement(BaseModel):
    """One final holdout evaluation, performed after CV-based selection."""

    model_config = ConfigDict(extra="forbid", strict=True)

    holdout_test_score: StrictFloat
    runtime_seconds: StrictFloat | None = Field(default=None, ge=0.0)
    resource_cost: ResourceCostEvidence | None = None

    @field_validator("holdout_test_score", "runtime_seconds")
    @classmethod
    def validate_finite_measurements(
        cls,
        value: float | None,
    ) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("benchmark measurements must be finite")
        return value


class BenchmarkTrialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    configuration_id: StrictStr
    status: Literal["completed", "failed"]
    training_cv_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )
    runtime_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    resource_cost: ResourceCostEvidence | None = None
    failure_type: StrictStr | None = None

    @model_validator(mode="after")
    def validate_trial_status(self):
        if self.status == "completed":
            if self.training_cv_score is None or self.failure_type is not None:
                raise ValueError("completed trials require a finite CV score")
        elif self.training_cv_score is not None or not self.failure_type:
            raise ValueError("failed trials require a failure type and no score")
        return self


class BenchmarkArmResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    arm: Literal["baseline", "aei"]
    priority_source: Literal[
        "fixed_catalog_order",
        "historical_aei",
        "cold_start_catalog_order",
    ]
    cold_start: StrictBool
    cold_start_reason: StrictStr | None = None
    ranking_policy_version: StrictStr | None = None
    compute_budget_seconds: StrictFloat = Field(gt=0.0)
    max_trials: StrictInt = Field(ge=1)
    budget_stop_reason: Literal[
        "max_trials",
        "compute_budget",
        "candidate_catalog_exhausted",
    ]
    trials: list[BenchmarkTrialRecord]
    trials_executed: StrictInt = Field(ge=0)
    failed_trials: StrictInt = Field(ge=0)
    wasted_trials: StrictInt = Field(ge=0)
    wasted_trial_definition: Literal["executed_trials_not_selected"]
    selection_runtime_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    selected_configuration_id: StrictStr | None = None
    best_training_cv_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )
    trials_to_target: StrictInt | None = Field(default=None, ge=1)
    time_to_target_seconds: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    selection_resource_usage: ResourceCostEvidence | None = None
    holdout_evaluation_status: Literal["not_run", "completed", "failed"]
    holdout_test_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )
    holdout_evaluation_runtime_seconds: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    holdout_resource_cost: ResourceCostEvidence | None = None
    holdout_failure_type: StrictStr | None = None

    @model_validator(mode="after")
    def validate_arm_consistency(self):
        if self.trials_executed != len(self.trials):
            raise ValueError("trials_executed must match the trial records")
        if self.failed_trials != sum(
            trial.status == "failed" for trial in self.trials
        ):
            raise ValueError("failed_trials must match the failed trial records")
        if self.wasted_trials != self.trials_executed - int(
            self.selected_configuration_id is not None
        ):
            raise ValueError("wasted_trials must match the declared definition")
        if (self.selected_configuration_id is None) != (
            self.best_training_cv_score is None
        ):
            raise ValueError("selection ID and best CV score must be paired")
        if self.holdout_evaluation_status == "completed":
            if self.holdout_test_score is None or self.holdout_failure_type:
                raise ValueError("completed holdout evaluations require a score")
        elif self.holdout_test_score is not None:
            raise ValueError("uncompleted holdout evaluations cannot have a score")
        return self


class BenchmarkSplitMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    split_fingerprint: StrictStr
    random_seed: StrictInt
    train_rows: StrictInt = Field(ge=1)
    holdout_rows: StrictInt = Field(ge=1)
    test_fraction: StrictFloat
    shuffle: Literal[True]


class BenchmarkComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    benchmark_version: Literal["aei-benchmark-v1"]
    benchmark_metadata_fingerprint: StrictStr
    dataset_signature: StrictStr
    task_type: Literal["classification", "regression"]
    target_column: StrictStr
    objective_metric: StrictStr
    objective_direction: Literal["maximize", "minimize"]
    random_seed: StrictInt
    cv_strategy: Literal["stratified_kfold", "kfold"]
    cv_fold_count: StrictInt
    compute_budget_seconds: StrictFloat
    max_trials: StrictInt
    target_cv_score: float | None = Field(default=None, allow_inf_nan=False)
    split: BenchmarkSplitMetadata
    baseline: BenchmarkArmResult
    aei: BenchmarkArmResult
    retrieved_history_count: StrictInt = Field(ge=0)
    eligible_history_count: StrictInt = Field(ge=0)
    history_exclusion_summary: dict[StrictStr, StrictInt]
    selection_uses_training_cv_only: Literal[True] = True
    holdout_used_for_selection: Literal[False] = False
    holdout_usage: Literal["final_evaluation_only"] = "final_evaluation_only"
    archive_explanations_used_for_selection: Literal[False] = False


TrialExecutor = Callable[
    [BenchmarkCandidate, Any, Any, Any, BenchmarkConfig],
    BenchmarkTrialMeasurement | dict[str, Any],
]
HoldoutEvaluator = Callable[
    [BenchmarkCandidate, Any, Any, Any, Any, BenchmarkConfig],
    BenchmarkHoldoutMeasurement | dict[str, Any],
]


def _validate_split(split: BenchmarkDataSplit, config: BenchmarkConfig) -> None:
    if (
        split.dataset_signature != config.dataset_signature
        or split.random_seed != config.random_seed
    ):
        raise ValueError("data split does not match the benchmark config")
    if (
        len(split.X_train) != split.train_rows
        or len(split.y_train) != split.train_rows
        or len(split.X_holdout) != split.holdout_rows
        or len(split.y_holdout) != split.holdout_rows
    ):
        raise ValueError("data split row counts are inconsistent")
    if not split.split_fingerprint:
        raise ValueError("data split must include a reproducibility fingerprint")


def _build_cv_splitter(config: BenchmarkConfig):
    splitter_type = (
        StratifiedKFold
        if config.cv_strategy == "stratified_kfold"
        else KFold
    )
    return splitter_type(
        n_splits=config.cv_fold_count,
        shuffle=True,
        random_state=config.random_seed,
    )


def _trial_runtime(
    reported_runtime: float | None,
    wall_runtime: float,
) -> float:
    runtime = wall_runtime if reported_runtime is None else reported_runtime
    if not isfinite(runtime) or runtime < 0:
        raise ValueError("trial runtime must be finite and non-negative")
    return float(runtime)


def _aggregate_resource_usage(
    trials: list[BenchmarkTrialRecord],
) -> ResourceCostEvidence | None:
    if not trials or any(trial.resource_cost is None for trial in trials):
        return None
    costs = [trial.resource_cost for trial in trials]
    profiles = {
        (cost.unit, cost.resource_profile_id)
        for cost in costs
        if cost is not None
    }
    if len(profiles) != 1:
        return None
    first = costs[0]
    return ResourceCostEvidence(
        value=sum(cost.value for cost in costs if cost is not None),
        unit=first.unit,
        resource_profile_id=first.resource_profile_id,
    )


def _run_arm(
    *,
    arm: Literal["baseline", "aei"],
    candidates: list[BenchmarkCandidate],
    priority_source: Literal[
        "fixed_catalog_order",
        "historical_aei",
        "cold_start_catalog_order",
    ],
    cold_start: bool,
    cold_start_reason: str | None,
    ranking_policy_version: str | None,
    config: BenchmarkConfig,
    split: BenchmarkDataSplit,
    cv_splitter: Any,
    trial_executor: TrialExecutor,
    holdout_evaluator: HoldoutEvaluator,
) -> BenchmarkArmResult:
    started = time.monotonic()
    trial_records: list[BenchmarkTrialRecord] = []
    budget_stop_reason = "candidate_catalog_exhausted"

    for candidate in candidates:
        if len(trial_records) >= config.max_trials:
            budget_stop_reason = "max_trials"
            break
        if time.monotonic() - started >= config.compute_budget_seconds:
            budget_stop_reason = "compute_budget"
            break

        trial_started = time.monotonic()
        try:
            raw_measurement = trial_executor(
                candidate,
                split.X_train,
                split.y_train,
                cv_splitter,
                config,
            )
            measurement = BenchmarkTrialMeasurement.model_validate(
                raw_measurement
            )
            runtime = _trial_runtime(
                measurement.runtime_seconds,
                time.monotonic() - trial_started,
            )
            trial_records.append(
                BenchmarkTrialRecord(
                    configuration_id=candidate.configuration_id,
                    status="completed",
                    training_cv_score=measurement.training_cv_score,
                    runtime_seconds=runtime,
                    resource_cost=measurement.resource_cost,
                )
            )
        except Exception as exc:
            runtime = max(0.0, time.monotonic() - trial_started)
            trial_records.append(
                BenchmarkTrialRecord(
                    configuration_id=candidate.configuration_id,
                    status="failed",
                    training_cv_score=None,
                    runtime_seconds=runtime,
                    failure_type=type(exc).__name__,
                )
            )
    else:
        if len(trial_records) >= config.max_trials:
            budget_stop_reason = "max_trials"

    completed = [
        trial
        for trial in trial_records
        if trial.status == "completed"
    ]
    selected_trial = None
    if completed:
        if config.objective_direction == "maximize":
            selected_trial = min(
                completed,
                key=lambda trial: (
                    -trial.training_cv_score,
                    trial.configuration_id,
                ),
            )
        else:
            selected_trial = min(
                completed,
                key=lambda trial: (
                    trial.training_cv_score,
                    trial.configuration_id,
                ),
            )

    trials_to_target = None
    time_to_target = None
    cumulative_runtime = 0.0
    if config.target_cv_score is not None:
        for trial_number, trial in enumerate(trial_records, start=1):
            cumulative_runtime += trial.runtime_seconds
            if trial.status != "completed":
                continue
            reached_target = (
                trial.training_cv_score >= config.target_cv_score
                if config.objective_direction == "maximize"
                else trial.training_cv_score <= config.target_cv_score
            )
            if reached_target:
                trials_to_target = trial_number
                time_to_target = cumulative_runtime
                break

    holdout_status = "not_run"
    holdout_score = None
    holdout_runtime = None
    holdout_resource = None
    holdout_failure_type = None
    selected_configuration_id = None
    best_training_cv_score = None
    if selected_trial is not None:
        selected_configuration_id = selected_trial.configuration_id
        best_training_cv_score = selected_trial.training_cv_score
        selected_candidate = next(
            candidate
            for candidate in candidates
            if candidate.configuration_id == selected_configuration_id
        )
        holdout_started = time.monotonic()
        try:
            raw_holdout_measurement = holdout_evaluator(
                selected_candidate,
                split.X_train,
                split.y_train,
                split.X_holdout,
                split.y_holdout,
                config,
            )
            evaluation = BenchmarkHoldoutMeasurement.model_validate(
                raw_holdout_measurement
            )
            holdout_score = evaluation.holdout_test_score
            holdout_runtime = _trial_runtime(
                evaluation.runtime_seconds,
                time.monotonic() - holdout_started,
            )
            holdout_resource = evaluation.resource_cost
            holdout_status = "completed"
        except Exception as exc:
            holdout_runtime = max(0.0, time.monotonic() - holdout_started)
            holdout_failure_type = type(exc).__name__
            holdout_status = "failed"

    return BenchmarkArmResult(
        arm=arm,
        priority_source=priority_source,
        cold_start=cold_start,
        cold_start_reason=cold_start_reason,
        ranking_policy_version=ranking_policy_version,
        compute_budget_seconds=config.compute_budget_seconds,
        max_trials=config.max_trials,
        budget_stop_reason=budget_stop_reason,
        trials=trial_records,
        trials_executed=len(trial_records),
        failed_trials=sum(trial.status == "failed" for trial in trial_records),
        wasted_trials=len(trial_records) - int(selected_trial is not None),
        wasted_trial_definition="executed_trials_not_selected",
        selection_runtime_seconds=sum(
            trial.runtime_seconds for trial in trial_records
        ),
        selected_configuration_id=selected_configuration_id,
        best_training_cv_score=best_training_cv_score,
        trials_to_target=trials_to_target,
        time_to_target_seconds=time_to_target,
        selection_resource_usage=_aggregate_resource_usage(trial_records),
        holdout_evaluation_status=holdout_status,
        holdout_test_score=holdout_score,
        holdout_evaluation_runtime_seconds=holdout_runtime,
        holdout_resource_cost=holdout_resource,
        holdout_failure_type=holdout_failure_type,
    )


def run_benchmark_comparison(
    config: BenchmarkConfig,
    split: BenchmarkDataSplit,
    *,
    trial_executor: TrialExecutor,
    holdout_evaluator: HoldoutEvaluator,
    history: ExperimentHistory | dict[str, Any] | None = None,
    policy: RankingPolicy | None = None,
) -> BenchmarkComparisonResult:
    """Run paired, bounded arms; CV chooses candidates and holdout is eval-only.

    The trial executor receives training rows only. The holdout evaluator is
    invoked only after CV selection, separately for the selected candidate.
    """
    _validate_split(split, config)
    validated_history = (
        read_experiment_history(limit=config.history_limit)
        if history is None
        else ExperimentHistory.model_validate(
            history.model_dump() if isinstance(history, ExperimentHistory) else history
        )
    )
    context = ExperimentAnalysisContext(
        task_type=config.task_type,
        objective_metric=config.objective_metric,
        dataset_signature=config.dataset_signature,
        exact_dataset_match=True,
    )
    analysis = analyze_experiment_history(validated_history, context)
    ranking_policy = policy or RankingPolicy()
    recommendation_request = RecommendationRequest(
        task_type=config.task_type,
        objective_metric=config.objective_metric,
        dataset_signature=config.dataset_signature,
        exact_dataset_match=True,
    )
    ranking = rank_experiment_candidates(
        analysis,
        recommendation_request,
        ranking_policy,
    )

    catalog = {
        candidate.configuration_id: candidate
        for candidate in config.model_candidates
    }
    ranked_candidates = []
    seen_candidate_ids: set[str] = set()
    for recommendation in ranking.recommendations:
        candidate = catalog.get(recommendation.configuration_id)
        if (
            recommendation.source == "historical"
            and candidate is not None
            and recommendation.model_name == candidate.model_name
            and candidate.configuration_id not in seen_candidate_ids
        ):
            ranked_candidates.append(candidate)
            seen_candidate_ids.add(candidate.configuration_id)

    historical_priority_available = bool(ranked_candidates)
    cold_start_reason = None
    if not historical_priority_available:
        cold_start_reason = (
            "no_eligible_historical_evidence"
            if not analysis.eligible_experiment_count
            else "no_ranked_candidate_matches_catalog"
        )
    aei_order = (
        ranked_candidates
        + [
            candidate
            for candidate in sorted(
                config.model_candidates,
                key=lambda item: item.configuration_id,
            )
            if candidate.configuration_id not in seen_candidate_ids
        ]
        if historical_priority_available
        else sorted(
            config.model_candidates,
            key=lambda item: item.configuration_id,
        )
    )

    cv_splitter = _build_cv_splitter(config)
    baseline = _run_arm(
        arm="baseline",
        candidates=sorted(
            config.model_candidates,
            key=lambda item: item.configuration_id,
        ),
        priority_source="fixed_catalog_order",
        cold_start=False,
        cold_start_reason=None,
        ranking_policy_version=None,
        config=config,
        split=split,
        cv_splitter=cv_splitter,
        trial_executor=trial_executor,
        holdout_evaluator=holdout_evaluator,
    )
    aei = _run_arm(
        arm="aei",
        candidates=aei_order,
        priority_source=(
            "historical_aei"
            if historical_priority_available
            else "cold_start_catalog_order"
        ),
        cold_start=not historical_priority_available,
        cold_start_reason=cold_start_reason,
        ranking_policy_version=ranking.ranking_policy_version,
        config=config,
        split=split,
        cv_splitter=cv_splitter,
        trial_executor=trial_executor,
        holdout_evaluator=holdout_evaluator,
    )

    return BenchmarkComparisonResult(
        benchmark_version=config.benchmark_version,
        benchmark_metadata_fingerprint=config.metadata_fingerprint,
        dataset_signature=config.dataset_signature,
        task_type=config.task_type,
        target_column=config.target_column,
        objective_metric=config.objective_metric,
        objective_direction=METRIC_DIRECTIONS[config.task_type][
            config.objective_metric
        ],
        random_seed=config.random_seed,
        cv_strategy=config.cv_strategy,
        cv_fold_count=config.cv_fold_count,
        compute_budget_seconds=config.compute_budget_seconds,
        max_trials=config.max_trials,
        target_cv_score=config.target_cv_score,
        split=BenchmarkSplitMetadata(
            split_fingerprint=split.split_fingerprint,
            random_seed=split.random_seed,
            train_rows=split.train_rows,
            holdout_rows=split.holdout_rows,
            test_fraction=config.split.test_fraction,
            shuffle=config.split.shuffle,
        ),
        baseline=baseline,
        aei=aei,
        retrieved_history_count=validated_history.retrieved_run_count,
        eligible_history_count=analysis.eligible_experiment_count,
        history_exclusion_summary=analysis.exclusion_summary,
    )
