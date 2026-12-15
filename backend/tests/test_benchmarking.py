import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from app.benchmarking.config import (
    BenchmarkCandidate,
    BenchmarkConfig,
    BenchmarkDataSplit,
    BenchmarkSplitConfig,
    create_data_split,
)
from app.benchmarking import runner as benchmark_runner
from app.benchmarking.runner import (
    BenchmarkHoldoutMeasurement,
    BenchmarkTrialMeasurement,
    run_benchmark_comparison,
)
from app.core.mlflow_config import EXPERIMENT_NAME
from app.schemas.experiment_recommendation import ExperimentHistory
from app.services import experiment_history_service


def make_candidate(configuration_id, model_name="Decision Tree"):
    return BenchmarkCandidate(
        configuration_id=configuration_id,
        model_name=model_name,
        parameters={"max_depth": 3},
    )


def make_config(
    *,
    candidates=None,
    max_trials=None,
    compute_budget_seconds=60.0,
    target_cv_score=None,
    objective_metric="f1_weighted",
    objective_direction="maximize",
    task_type="classification",
    dataset_signature="dataset-v1",
    random_seed=42,
):
    candidates = candidates or [
        make_candidate("config-b", "Random Forest"),
        make_candidate("config-a", "Decision Tree"),
    ]
    return BenchmarkConfig(
        dataset_signature=dataset_signature,
        task_type=task_type,
        target_column="target",
        random_seed=random_seed,
        split=BenchmarkSplitConfig(test_fraction=0.25),
        cv_strategy=(
            "stratified_kfold"
            if task_type == "classification"
            else "kfold"
        ),
        cv_fold_count=3,
        objective_metric=objective_metric,
        objective_direction=objective_direction,
        compute_budget_seconds=compute_budget_seconds,
        max_trials=max_trials or len(candidates),
        model_candidates=candidates,
        target_cv_score=target_cv_score,
    )


def make_data(config):
    features = [
        {"row_id": index, "value": float(index)}
        for index in range(40)
    ]
    target = [index % 2 for index in range(40)]
    return create_data_split(features, target, config)


def empty_history():
    return ExperimentHistory(
        eligible_runs=[],
        retrieved_run_count=0,
        excluded_run_count=0,
        exclusion_reasons={},
        run_status_counts={},
    )


def make_history_run(
    run_id,
    configuration_id,
    model_name,
    cv_score,
    test_score,
):
    return SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            run_id=run_id,
            experiment_id="1",
            start_time=1_700_000_000_000,
            end_time=1_700_000_005_000,
        ),
        data=SimpleNamespace(
            tags={
                "task_type": "classification",
                "objective_metric": "f1_weighted",
                "metric_source": "training_cv",
                "cv_folds": "3",
                "random_seed": "42",
                "dataset_signature": "dataset-v1",
                "model_name": model_name,
                "configuration_id": configuration_id,
                "trial_count": "3",
            },
            metrics={
                "f1_weighted": cv_score,
                "test_accuracy": test_score,
            },
        ),
    )


class MockMlflowClient:
    def __init__(self, runs):
        self.runs = runs

    def get_experiment_by_name(self, name):
        assert name == EXPERIMENT_NAME
        return SimpleNamespace(experiment_id="1")

    def search_runs(self, *, experiment_ids, max_results, order_by):
        assert experiment_ids == ["1"]
        return self.runs[:max_results]


def test_same_seed_reproduces_split_and_setup_metadata():
    first_config = make_config(random_seed=17)
    second_config = make_config(random_seed=17)
    first_split = make_data(first_config)
    second_split = make_data(second_config)

    assert first_config.metadata_fingerprint == second_config.metadata_fingerprint
    assert first_split.split_fingerprint == second_split.split_fingerprint
    assert first_split.train_indices == second_split.train_indices
    assert first_split.holdout_indices == second_split.holdout_indices


def test_baseline_and_aei_share_training_split_and_cv_seed():
    config = make_config(max_trials=1)
    split = make_data(config)
    seen = []

    def execute(candidate, X_train, y_train, cv, current_config):
        fold_indices = [
            (train.tolist(), validation.tolist())
            for train, validation in cv.split(X_train, y_train)
        ]
        seen.append((candidate.configuration_id, X_train, y_train, fold_indices))
        return BenchmarkTrialMeasurement(
            training_cv_score=0.8,
            runtime_seconds=0.1,
        )

    def evaluate(candidate, X_train, y_train, X_holdout, y_holdout, _config):
        return BenchmarkHoldoutMeasurement(holdout_test_score=0.7)

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert len(seen) == 2
    assert all(item[1] is split.X_train for item in seen)
    assert all(item[2] is split.y_train for item in seen)
    assert seen[0][3] == seen[1][3]
    assert result.baseline.compute_budget_seconds == result.aei.compute_budget_seconds
    assert result.baseline.max_trials == result.aei.max_trials == 1
    assert result.split.split_fingerprint == split.split_fingerprint


def test_holdout_is_only_sent_to_final_evaluation_after_cv_selection():
    config = make_config()
    split = make_data(config)
    holdout_ids = {row["row_id"] for row in split.X_holdout}
    calls = []

    def execute(candidate, X_train, y_train, _cv, _config):
        calls.append(("cv", candidate.configuration_id))
        assert not holdout_ids.intersection(row["row_id"] for row in X_train)
        assert len(y_train) == split.train_rows
        return BenchmarkTrialMeasurement(
            training_cv_score=(
                0.95 if candidate.configuration_id == "config-b" else 0.7
            ),
            runtime_seconds=0.2,
        )

    def evaluate(candidate, X_train, y_train, X_holdout, y_holdout, _config):
        calls.append(("holdout", candidate.configuration_id))
        assert holdout_ids == {row["row_id"] for row in X_holdout}
        assert len(y_holdout) == split.holdout_rows
        return BenchmarkHoldoutMeasurement(
            holdout_test_score=0.1,
            runtime_seconds=0.05,
        )

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert result.baseline.selected_configuration_id == "config-b"
    assert result.baseline.best_training_cv_score == 0.95
    assert result.baseline.holdout_test_score == 0.1
    assert calls[:3] == [
        ("cv", "config-a"),
        ("cv", "config-b"),
        ("holdout", "config-b"),
    ]
    assert result.holdout_used_for_selection is False
    assert result.holdout_usage == "final_evaluation_only"
    assert result.selection_uses_training_cv_only is True


def test_test_metrics_in_mlflow_are_excluded_from_aei_history_ranking(
    monkeypatch,
):
    candidates = [
        make_candidate("config-a", "Decision Tree"),
        make_candidate("config-b", "Random Forest"),
    ]
    config = make_config(candidates=candidates, max_trials=1)
    runs = [
        make_history_run(
            "run-a",
            "config-a",
            "Decision Tree",
            cv_score=0.75,
            test_score=1.0,
        ),
        make_history_run(
            "run-b",
            "config-b",
            "Random Forest",
            cv_score=0.9,
            test_score=0.0,
        ),
    ]
    monkeypatch.setattr(
        experiment_history_service,
        "get_mlflow_client",
        lambda: MockMlflowClient(runs),
    )
    selected_for_aei = []

    def execute(candidate, _X_train, _y_train, _cv, _config):
        selected_for_aei.append(candidate.configuration_id)
        return BenchmarkTrialMeasurement(
            training_cv_score=0.8,
            runtime_seconds=0.1,
        )

    def evaluate(_candidate, _X_train, _y_train, _X_holdout, _y_holdout, _config):
        return BenchmarkHoldoutMeasurement(holdout_test_score=0.5)

    result = run_benchmark_comparison(
        config,
        make_data(config),
        trial_executor=execute,
        holdout_evaluator=evaluate,
    )

    assert selected_for_aei == ["config-a", "config-b"]
    assert result.aei.cold_start is False
    assert result.aei.selected_configuration_id == "config-b"
    assert result.eligible_history_count == 2
    # The history normalizer passes only the declared CV objective to AEI.
    normalized = experiment_history_service.read_experiment_history()
    assert all(
        record.metrics == {"f1_weighted": record.metrics["f1_weighted"]}
        for record in normalized.eligible_runs
    )


def test_missing_history_uses_cold_start_catalog_order():
    config = make_config(max_trials=1)
    split = make_data(config)
    executed = []

    def execute(candidate, *_args):
        executed.append(candidate.configuration_id)
        return {"training_cv_score": 0.8, "runtime_seconds": 0.1}

    def evaluate(*_args):
        return {"holdout_test_score": 0.7}

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert executed == ["config-a", "config-a"]
    assert result.aei.cold_start is True
    assert result.aei.cold_start_reason == "no_eligible_historical_evidence"
    assert result.aei.priority_source == "cold_start_catalog_order"


def test_trial_and_compute_budgets_are_enforced(monkeypatch):
    config = make_config(
        max_trials=2,
        compute_budget_seconds=5.0,
    )
    split = make_data(config)
    clock = {"now": 0.0}
    monkeypatch.setattr(
        benchmark_runner.time,
        "monotonic",
        lambda: clock["now"],
    )
    executed = []

    def execute(candidate, *_args):
        executed.append(candidate.configuration_id)
        clock["now"] += 6.0
        return {"training_cv_score": 0.8, "runtime_seconds": 6.0}

    def evaluate(*_args):
        return {"holdout_test_score": 0.7}

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert len(executed) == 2
    assert result.baseline.trials_executed == 1
    assert result.aei.trials_executed == 1
    assert result.baseline.budget_stop_reason == "compute_budget"
    assert result.aei.budget_stop_reason == "compute_budget"
    assert result.baseline.max_trials == result.aei.max_trials == 2


def test_failed_trials_and_target_time_are_reported_separately(monkeypatch):
    config = make_config(max_trials=2, target_cv_score=0.85)
    split = make_data(config)
    clock = {"now": 0.0}
    monkeypatch.setattr(
        benchmark_runner.time,
        "monotonic",
        lambda: clock["now"],
    )

    def execute(candidate, *_args):
        if candidate.configuration_id == "config-a":
            clock["now"] += 0.1
            raise RuntimeError("details are intentionally not serialized")
        clock["now"] += 0.25
        return BenchmarkTrialMeasurement(
            training_cv_score=0.9,
            runtime_seconds=0.25,
        )

    def evaluate(*_args):
        return BenchmarkHoldoutMeasurement(
            holdout_test_score=0.6,
            runtime_seconds=0.05,
        )

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert result.baseline.failed_trials == 1
    assert result.baseline.trials[0].status == "failed"
    assert result.baseline.trials[0].training_cv_score is None
    assert result.baseline.trials[0].failure_type == "RuntimeError"
    assert result.baseline.selected_configuration_id == "config-b"
    assert result.baseline.trials_to_target == 2
    assert result.baseline.time_to_target_seconds == pytest.approx(0.35)
    assert result.baseline.wasted_trials == 1
    assert "details are intentionally not serialized" not in json.dumps(
        result.model_dump()
    )


def test_resource_cost_is_reported_only_when_comparable():
    config = make_config(max_trials=2)
    split = make_data(config)
    calls = {"count": 0}

    def execute(candidate, *_args):
        calls["count"] += 1
        cost = (
            {"value": 2.0, "unit": "cpu_seconds", "resource_profile_id": "cpu-a"}
            if calls["count"] % 2
            else {"value": 3.0, "unit": "cpu_seconds", "resource_profile_id": "cpu-a"}
        )
        return {
            "training_cv_score": 0.8,
            "runtime_seconds": 0.2,
            "resource_cost": cost,
        }

    def evaluate(*_args):
        return {"holdout_test_score": 0.7}

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert result.baseline.selection_resource_usage.value == 5.0
    assert result.aei.selection_resource_usage.value == 5.0
    assert result.baseline.holdout_resource_cost is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"objective_metric": "rmse"},
        {"objective_direction": "minimize"},
        {"cv_strategy": "kfold"},
        {"dataset_signature": "C:\\private\\dataset.csv"},
        {"target_column": "database_password"},
        {"compute_budget_seconds": float("inf")},
        {"target_cv_score": float("nan")},
        {"max_trials": 3},
        {
            "model_candidates": [
                make_candidate("same"),
                make_candidate("same", "Random Forest"),
            ],
        },
        {
            "model_candidates": [
                make_candidate("unsupported", "Linear Regression"),
                make_candidate("supported", "Decision Tree"),
            ],
        },
    ],
)
def test_invalid_benchmark_configurations_are_rejected(overrides):
    values = {
        "dataset_signature": "dataset-v1",
        "task_type": "classification",
        "target_column": "target",
        "random_seed": 42,
        "split": BenchmarkSplitConfig(test_fraction=0.25),
        "cv_strategy": "stratified_kfold",
        "cv_fold_count": 3,
        "objective_metric": "f1_weighted",
        "objective_direction": "maximize",
        "compute_budget_seconds": 60.0,
        "max_trials": 2,
        "model_candidates": [
            make_candidate("config-a"),
            make_candidate("config-b", "Random Forest"),
        ],
    }
    values.update(overrides)

    with pytest.raises(ValidationError):
        BenchmarkConfig(**values)


def test_result_is_json_serializable_and_keeps_cv_and_holdout_distinct():
    config = make_config(max_trials=1, target_cv_score=0.8)
    split = make_data(config)

    def execute(*_args):
        return {"training_cv_score": 0.9, "runtime_seconds": 0.2}

    def evaluate(*_args):
        return {"holdout_test_score": 0.4, "runtime_seconds": 0.05}

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )
    serialized = result.model_dump_json()
    decoded = json.loads(serialized)

    assert decoded["baseline"]["best_training_cv_score"] == 0.9
    assert decoded["baseline"]["holdout_test_score"] == 0.4
    assert decoded["baseline"]["trials_to_target"] == 1
    assert decoded["holdout_used_for_selection"] is False
    assert decoded["archive_explanations_used_for_selection"] is False


def test_benchmark_result_exposes_reproducibility_metadata_without_timestamps():
    first_config = make_config()
    second_config = make_config()

    def execute(*_args):
        return {"training_cv_score": 0.8, "runtime_seconds": 0.1}

    def evaluate(*_args):
        return {"holdout_test_score": 0.7}

    first = run_benchmark_comparison(
        first_config,
        make_data(first_config),
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )
    second = run_benchmark_comparison(
        second_config,
        make_data(second_config),
        trial_executor=execute,
        holdout_evaluator=evaluate,
        history=empty_history(),
    )

    assert first.benchmark_metadata_fingerprint == second.benchmark_metadata_fingerprint
    assert first.split == second.split
    assert first.benchmark_version == "aei-benchmark-v1"
    assert "created_at" not in first.model_dump()


def test_regression_objective_direction_is_reused_from_aei_metric_definitions():
    candidates = [
        make_candidate("reg-a", "Linear Regression"),
        make_candidate("reg-b", "Random Forest"),
    ]
    config = make_config(
        candidates=candidates,
        max_trials=2,
        task_type="regression",
        objective_metric="rmse",
        objective_direction="minimize",
    )
    split = make_data(config)

    def execute(candidate, *_args):
        return {
            "training_cv_score": (
                2.0 if candidate.configuration_id == "reg-a" else 1.0
            ),
            "runtime_seconds": 0.1,
        }

    result = run_benchmark_comparison(
        config,
        split,
        trial_executor=execute,
        holdout_evaluator=lambda *_args: {"holdout_test_score": 1.5},
        history=empty_history(),
    )

    assert result.objective_direction == "minimize"
    assert result.baseline.selected_configuration_id == "reg-b"
