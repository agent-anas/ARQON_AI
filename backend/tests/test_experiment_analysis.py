from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.experiment_recommendation import (
    ExperimentHistory,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
)
from app.services.experiment_analysis_service import (
    analyze_experiment_history,
)


def make_record(
    run_id,
    *,
    task_type="classification",
    model_name="Random Forest",
    objective_metric="f1_weighted",
    score=0.8,
    dataset_signature="dataset-a",
    runtime_seconds=10.0,
    trial_count=5,
):
    direction = METRIC_DIRECTIONS[task_type][objective_metric]
    return ExperimentRunRecord(
        run_id=run_id,
        experiment_id="1",
        status="FINISHED",
        task_type=task_type,
        objective_metric=objective_metric,
        objective_direction=direction,
        metric_source="training_cv",
        cv_folds=5,
        random_seed=42,
        dataset_signature=dataset_signature,
        model_name=model_name,
        configuration_id=f"config-{run_id}",
        metrics={objective_metric: score},
        started_at=datetime.fromtimestamp(1_700_000_000, timezone.utc),
        ended_at=datetime.fromtimestamp(1_700_000_000 + int(runtime_seconds or 0), timezone.utc)
        if runtime_seconds is not None
        else None,
        runtime_seconds=runtime_seconds,
        trial_count=trial_count,
    )


def make_history(
    records=None,
    *,
    exclusion_reasons=None,
    run_status_counts=None,
):
    records = list(records or [])
    exclusion_reasons = dict(exclusion_reasons or {})
    excluded_count = sum(exclusion_reasons.values())
    if run_status_counts is None:
        run_status_counts = {"FINISHED": len(records) + excluded_count}

    return ExperimentHistory(
        eligible_runs=records,
        retrieved_run_count=len(records) + excluded_count,
        excluded_run_count=excluded_count,
        exclusion_reasons=exclusion_reasons,
        run_status_counts=run_status_counts,
    )


def test_classification_groups_and_relative_performance_labels():
    history = make_history([
        make_record("run-low", score=0.7, runtime_seconds=10, trial_count=4),
        make_record("run-high", score=0.9, runtime_seconds=20, trial_count=6),
        make_record(
            "run-other-model",
            model_name="Decision Tree",
            score=0.6,
        ),
    ])

    result = analyze_experiment_history(history)

    random_forest_group = next(
        group for group in result.groups if group.model_name == "Random Forest"
    )
    assert random_forest_group.objective_direction == "maximize"
    assert random_forest_group.best_cv_score == 0.9
    assert random_forest_group.mean_cv_score == pytest.approx(0.8)
    assert random_forest_group.runtime_summary.mean == 15
    assert random_forest_group.trial_count_summary.mean == 5
    assert {run.run_id for run in result.successful_experiments} == {
        "run-high",
        "run-other-model",
    }
    assert [run.run_id for run in result.poor_performing_experiments] == [
        "run-low",
    ]
    assert result.model_distribution == {
        "Decision Tree": 1,
        "Random Forest": 2,
    }


def test_regression_metric_direction_minimizes_rmse():
    history = make_history([
        make_record(
            "run-good",
            task_type="regression",
            objective_metric="rmse",
            score=2.0,
        ),
        make_record(
            "run-poor",
            task_type="regression",
            objective_metric="rmse",
            score=8.0,
        ),
    ])

    result = analyze_experiment_history(history)

    assert result.groups[0].objective_direction == "minimize"
    assert result.groups[0].best_cv_score == 2.0
    assert result.groups[0].mean_cv_score == 5.0
    assert [run.run_id for run in result.successful_experiments] == ["run-good"]
    assert [run.run_id for run in result.poor_performing_experiments] == [
        "run-poor",
    ]


@pytest.mark.parametrize(
    ("task_type", "metric", "direction"),
    [
        ("classification", "accuracy", "maximize"),
        ("classification", "f1_weighted", "maximize"),
        ("classification", "precision_weighted", "maximize"),
        ("classification", "recall_weighted", "maximize"),
        ("regression", "mae", "minimize"),
        ("regression", "rmse", "minimize"),
        ("regression", "r2", "maximize"),
    ],
)
def test_supported_metric_directions(task_type, metric, direction):
    record = make_record(
        "metric-run",
        task_type=task_type,
        objective_metric=metric,
        score=0.75,
    )

    result = analyze_experiment_history(make_history([record]))

    assert result.groups[0].objective_direction == direction


def test_mixed_task_types_are_grouped_without_cross_task_comparison():
    history = make_history([
        make_record("classification-run"),
        make_record(
            "regression-run",
            task_type="regression",
            objective_metric="r2",
            score=0.5,
        ),
    ])

    result = analyze_experiment_history(history)

    assert {group.task_type for group in result.groups} == {
        "classification",
        "regression",
    }
    assert len(result.successful_experiments) == 2
    assert result.groups[0].eligible_experiment_count == 1
    assert result.groups[1].eligible_experiment_count == 1


def test_incompatible_context_task_and_objective_is_rejected():
    with pytest.raises(
        ValueError,
        match="Invalid experiment history or analysis context",
    ):
        analyze_experiment_history(
            make_history(),
            {"task_type": "classification", "objective_metric": "rmse"},
        )


def test_incompatible_record_task_and_objective_is_rejected():
    record = make_record(
        "bad-run",
        task_type="classification",
        objective_metric="f1_weighted",
    ).model_copy(update={
        "objective_metric": "rmse",
        "metrics": {"rmse": 1.0},
        "objective_direction": "minimize",
    })

    with pytest.raises(ValueError, match="incompatible with its task type"):
        analyze_experiment_history(make_history([record]))


def test_missing_cv_provenance_remains_in_exclusion_summary():
    history = make_history(
        exclusion_reasons={"missing_provenance": 1},
    )

    result = analyze_experiment_history(history)

    assert result.eligible_experiments == []
    assert result.excluded_experiment_count == 1
    assert result.exclusion_summary == {"missing_provenance": 1}


def test_failed_and_incomplete_runs_are_distinct_and_not_scored():
    history = ExperimentHistory(
        eligible_runs=[make_record("finished-run", score=0.5)],
        retrieved_run_count=3,
        excluded_run_count=2,
        exclusion_reasons={"status_not_finished": 2},
        run_status_counts={
            "FAILED": 1,
            "FINISHED": 1,
            "RUNNING": 1,
        },
    )

    result = analyze_experiment_history(history)

    assert result.failed_experiment_count == 1
    assert result.incomplete_experiment_count == 1
    assert result.excluded_experiment_count == 2
    assert [run.run_id for run in result.eligible_experiments] == [
        "finished-run",
    ]
    assert result.poor_performing_experiments == []


def test_missing_runtime_and_trial_count_remain_unavailable():
    record = make_record(
        "unknown-cost",
        runtime_seconds=None,
        trial_count=None,
    )

    result = analyze_experiment_history(make_history([record]))

    assert result.runtime_summary.count == 0
    assert result.runtime_summary.mean is None
    assert result.trial_count_summary.count == 0
    assert result.trial_count_summary.mean is None
    assert result.eligible_experiments[0].runtime_seconds is None
    assert result.eligible_experiments[0].trial_count is None


def test_exact_dataset_matching_excludes_other_signatures():
    history = make_history([
        make_record("matching", dataset_signature="dataset-a"),
        make_record("other", dataset_signature="dataset-b"),
    ])

    result = analyze_experiment_history(
        history,
        {
            "dataset_signature": "dataset-a",
            "exact_dataset_match": True,
        },
    )

    assert [run.run_id for run in result.eligible_experiments] == ["matching"]
    assert result.excluded_experiment_count == 1
    assert result.exclusion_summary == {"dataset_signature_mismatch": 1}
    assert result.dataset_compatibility.status == "exact_match"
    assert result.dataset_compatibility.compatible_experiment_count == 1
    assert result.dataset_compatibility.incompatible_experiment_count == 1


def test_empty_history_returns_valid_empty_analysis():
    result = analyze_experiment_history(make_history())

    assert result.eligible_experiments == []
    assert result.eligible_experiment_count == 0
    assert result.groups == []
    assert result.model_distribution == {}
    assert result.runtime_summary.mean is None
    assert result.trial_count_summary.mean is None
    assert result.dataset_compatibility.status == "not_requested"


def test_non_finite_metric_is_rejected():
    with pytest.raises(ValidationError, match="finite numeric values"):
        make_record("non-finite", score=float("nan"))


def test_analysis_output_is_deterministic_for_unsorted_history():
    records = [
        make_record("run-z", score=0.9),
        make_record("run-b", score=0.7),
        make_record("run-a", score=0.8),
    ]
    history = make_history(records)

    first = analyze_experiment_history(history).model_dump_json()
    second = analyze_experiment_history(history).model_dump_json()
    reversed_input = analyze_experiment_history(
        make_history(list(reversed(records)))
    ).model_dump_json()

    assert first == second == reversed_input


def test_phase_one_records_without_optional_analysis_fields_still_work():
    record = make_record(
        "phase-one-record",
        runtime_seconds=None,
        trial_count=None,
    )
    phase_one_history = ExperimentHistory(
        eligible_runs=[record],
        retrieved_run_count=1,
        excluded_run_count=0,
        exclusion_reasons={},
    )

    result = analyze_experiment_history(phase_one_history)

    assert result.eligible_experiment_count == 1
    assert result.eligible_experiments[0].trial_count is None
    assert result.analysis_metadata.run_status_counts == {}
    assert result.analysis_metadata.unclassified_status_experiment_count == 0
