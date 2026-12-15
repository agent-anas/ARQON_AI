from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas.experiment_recommendation import (
    ApprovedAutoMLTemplateCatalog,
    ExperimentHistory,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
    RankingPolicy,
    ResourceCostEvidence,
)
from app.services.aei_recommendation_service import (
    rank_experiment_candidates,
)
from app.services.experiment_analysis_service import (
    analyze_experiment_history,
)


def make_record(
    run_id,
    *,
    task_type="classification",
    objective_metric="f1_weighted",
    score=0.8,
    runtime_seconds=10.0,
    trial_count=5,
    dataset_signature="dataset-a",
    model_name="Random Forest",
    resource_cost=None,
):
    return ExperimentRunRecord(
        run_id=run_id,
        experiment_id="1",
        status="FINISHED",
        task_type=task_type,
        objective_metric=objective_metric,
        objective_direction=METRIC_DIRECTIONS[task_type][objective_metric],
        metric_source="training_cv",
        cv_folds=5,
        random_seed=42,
        dataset_signature=dataset_signature,
        model_name=model_name,
        configuration_id=f"config-{run_id}",
        metrics={objective_metric: score},
        started_at=datetime.fromtimestamp(1_700_000_000, timezone.utc),
        runtime_seconds=runtime_seconds,
        trial_count=trial_count,
        resource_cost=resource_cost,
    )


def make_analysis(records=None, *, failed=0, incomplete=0, exclusions=None):
    records = list(records or [])
    exclusions = dict(exclusions or {})
    status_counts = {
        "FINISHED": len(records) + sum(exclusions.values()),
    }
    if failed:
        status_counts["FAILED"] = failed
        exclusions["status_not_finished"] = (
            exclusions.get("status_not_finished", 0) + failed
        )
    if incomplete:
        status_counts["RUNNING"] = incomplete
        exclusions["status_not_finished"] = (
            exclusions.get("status_not_finished", 0) + incomplete
        )
    history = ExperimentHistory(
        eligible_runs=records,
        retrieved_run_count=len(records) + sum(exclusions.values()),
        excluded_run_count=sum(exclusions.values()),
        exclusion_reasons=exclusions,
        run_status_counts=status_counts,
    )
    return analyze_experiment_history(history)


def make_request(**overrides):
    request = {
        "task_type": "classification",
        "objective_metric": "f1_weighted",
    }
    request.update(overrides)
    return request


def test_classification_ranking_uses_pareto_quality_runtime_and_trials():
    analysis = make_analysis([
        make_record("quality-first", score=0.9, runtime_seconds=50, trial_count=20),
        make_record("efficient", score=0.85, runtime_seconds=30, trial_count=10),
        make_record("dominated", score=0.8, runtime_seconds=40, trial_count=15),
    ])

    result = rank_experiment_candidates(
        analysis,
        make_request(),
        RankingPolicy(),
    )

    assert [item.run_id for item in result.recommendations] == [
        "quality-first",
        "efficient",
        "dominated",
    ]
    assert [item.pareto_front for item in result.recommendations] == [1, 1, 2]
    assert [item.relative_score for item in result.recommendations] == [
        1.0,
        1.0,
        0.0,
    ]
    assert result.active_dimensions == [
        "predictive_quality",
        "runtime",
        "trial_count",
    ]
    assert result.omitted_dimensions["resource_cost"] == (
        "missing_resource_metadata"
    )


def test_regression_ranking_respects_minimizing_rmse():
    analysis = make_analysis([
        make_record(
            "lower-rmse",
            task_type="regression",
            objective_metric="rmse",
            score=2.0,
            runtime_seconds=30,
            trial_count=8,
        ),
        make_record(
            "higher-rmse",
            task_type="regression",
            objective_metric="rmse",
            score=5.0,
            runtime_seconds=20,
            trial_count=5,
        ),
    ])

    result = rank_experiment_candidates(
        analysis,
        {
            "task_type": "regression",
            "objective_metric": "rmse",
        },
    )

    assert result.recommendations[0].run_id == "lower-rmse"
    assert result.recommendations[0].objective_direction == "minimize"
    assert result.recommendations[0].pareto_front == 1
    assert result.recommendations[1].pareto_front == 1


@pytest.mark.parametrize(
    ("task_type", "metric", "direction", "scores", "expected_first"),
    [
        ("classification", "accuracy", "maximize", [0.7, 0.9], "better"),
        ("classification", "precision_weighted", "maximize", [0.7, 0.9], "better"),
        ("classification", "recall_weighted", "maximize", [0.7, 0.9], "better"),
        ("regression", "mae", "minimize", [5.0, 2.0], "better"),
        ("regression", "rmse", "minimize", [5.0, 2.0], "better"),
        ("regression", "r2", "maximize", [0.2, 0.8], "better"),
    ],
)
def test_direction_normalized_metric_ranking(
    task_type,
    metric,
    direction,
    scores,
    expected_first,
):
    records = [
        make_record(
            "worse",
            task_type=task_type,
            objective_metric=metric,
            score=scores[0],
        ),
        make_record(
            "better",
            task_type=task_type,
            objective_metric=metric,
            score=scores[1],
        ),
    ]
    analysis = make_analysis(records)

    result = rank_experiment_candidates(
        analysis,
        {"task_type": task_type, "objective_metric": metric},
    )

    assert result.recommendations[0].run_id == expected_first
    assert result.recommendations[0].objective_direction == direction


def test_pareto_dominance_creates_multiple_fronts():
    analysis = make_analysis([
        make_record("a", score=0.9, runtime_seconds=40, trial_count=8),
        make_record("b", score=0.8, runtime_seconds=50, trial_count=10),
        make_record("c", score=0.7, runtime_seconds=60, trial_count=12),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert [item.pareto_front for item in result.recommendations] == [1, 2, 3]
    assert result.pareto_front_count == 3
    assert [item.relative_score for item in result.recommendations] == [
        1.0,
        0.5,
        0.0,
    ]


def test_stable_tie_breaking_uses_run_id_and_keeps_equal_front_scores():
    analysis = make_analysis([
        make_record("run-z", score=0.8, runtime_seconds=10, trial_count=3),
        make_record("run-a", score=0.8, runtime_seconds=10, trial_count=3),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert [item.run_id for item in result.recommendations] == [
        "run-a",
        "run-z",
    ]
    assert [item.relative_score for item in result.recommendations] == [
        1.0,
        1.0,
    ]


def test_ranking_is_deterministic_and_input_order_independent():
    records = [
        make_record("run-c", score=0.8, runtime_seconds=30, trial_count=6),
        make_record("run-a", score=0.9, runtime_seconds=40, trial_count=8),
        make_record("run-b", score=0.85, runtime_seconds=20, trial_count=4),
    ]
    first = rank_experiment_candidates(
        make_analysis(records),
        make_request(),
    ).model_dump_json()
    repeated = rank_experiment_candidates(
        make_analysis(records),
        make_request(),
    ).model_dump_json()
    reversed_input = rank_experiment_candidates(
        make_analysis(list(reversed(records))),
        make_request(),
    ).model_dump_json()

    assert first == repeated == reversed_input


def test_missing_runtime_omits_dimension_for_entire_candidate_set():
    analysis = make_analysis([
        make_record("known", runtime_seconds=10),
        make_record("missing", runtime_seconds=None),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert "runtime" not in result.active_dimensions
    assert result.omitted_dimensions["runtime"] == (
        "missing_runtime_for_candidate_set"
    )
    assert "runtime" not in next(
        item for item in result.recommendations if item.run_id == "known"
    ).missing_evidence
    assert "runtime" in next(
        item for item in result.recommendations if item.run_id == "missing"
    ).missing_evidence


def test_missing_trial_count_omits_dimension_without_imputation():
    analysis = make_analysis([
        make_record("known", trial_count=5),
        make_record("missing", trial_count=None),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert "trial_count" not in result.active_dimensions
    assert result.omitted_dimensions["trial_count"] == (
        "missing_trial_count_for_candidate_set"
    )
    assert all(
        item.trial_count is not None
        for item in result.recommendations
        if item.run_id == "known"
    )
    assert next(
        item for item in result.recommendations if item.run_id == "missing"
    ).trial_count is None


def test_missing_resource_metadata_is_reported_not_estimated():
    analysis = make_analysis([
        make_record("cost-known", resource_cost=None),
        make_record("cost-missing", resource_cost=None),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert "resource_cost" not in result.active_dimensions
    assert result.omitted_dimensions["resource_cost"] == (
        "missing_resource_metadata"
    )
    assert all(
        "resource_cost" in item.missing_evidence
        for item in result.recommendations
    )


def test_comparable_resource_metadata_is_a_pareto_dimension():
    expensive = ResourceCostEvidence(
        value=100,
        unit="cpu_seconds",
        resource_profile_id="cpu-v1",
    )
    efficient = ResourceCostEvidence(
        value=50,
        unit="cpu_seconds",
        resource_profile_id="cpu-v1",
    )
    analysis = make_analysis([
        make_record("expensive", score=0.9, resource_cost=expensive),
        make_record("efficient", score=0.8, resource_cost=efficient),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert "resource_cost" in result.active_dimensions
    assert result.recommendations[0].pareto_front == 1
    assert result.recommendations[1].pareto_front == 1


def test_incomparable_resource_profiles_are_omitted_as_a_whole_dimension():
    analysis = make_analysis([
        make_record(
            "cpu-run",
            resource_cost=ResourceCostEvidence(
                value=10,
                unit="cpu_seconds",
                resource_profile_id="cpu-v1",
            ),
        ),
        make_record(
            "gpu-run",
            resource_cost=ResourceCostEvidence(
                value=2,
                unit="gpu_seconds",
                resource_profile_id="gpu-v1",
            ),
        ),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert "resource_cost" not in result.active_dimensions
    assert result.omitted_dimensions["resource_cost"] == (
        "incomparable_resource_profiles_or_units"
    )


def test_incompatible_task_and_objective_candidates_are_not_compared():
    analysis = make_analysis([
        make_record("classification"),
        make_record(
            "regression",
            task_type="regression",
            objective_metric="rmse",
        ),
        make_record(
            "other-objective",
            objective_metric="accuracy",
        ),
    ])

    result = rank_experiment_candidates(analysis, make_request())

    assert [item.run_id for item in result.recommendations] == [
        "classification",
    ]
    assert result.exclusion_summary == {
        "incompatible_objective_metric": 1,
        "incompatible_task_type": 1,
    }


def test_exact_dataset_matching_excludes_different_signatures():
    analysis = make_analysis([
        make_record("same", dataset_signature="dataset-a"),
        make_record("different", dataset_signature="dataset-b"),
    ])

    result = rank_experiment_candidates(
        analysis,
        make_request(
            dataset_signature="dataset-a",
            exact_dataset_match=True,
        ),
    )

    assert [item.run_id for item in result.recommendations] == ["same"]
    assert result.exclusion_summary == {"dataset_signature_mismatch": 1}


def test_monitoring_drift_does_not_change_ranking_or_scores():
    analysis = make_analysis([
        make_record("run-a", score=0.9, runtime_seconds=20, trial_count=4),
        make_record("run-b", score=0.8, runtime_seconds=10, trial_count=3),
    ])
    clear = rank_experiment_candidates(analysis, make_request())
    with_drift = rank_experiment_candidates(
        analysis,
        make_request(
            monitoring_evidence={
                "dataset_drift": True,
                "drifted_features": ["feature_a"],
                "performance_available": False,
            },
        ),
    )

    assert [
        (item.run_id, item.relative_score)
        for item in clear.recommendations
    ] == [
        (item.run_id, item.relative_score)
        for item in with_drift.recommendations
    ]
    assert with_drift.monitoring_evidence.dataset_drift is True
    assert with_drift.monitoring_evidence.performance_available is False


def test_test_set_metrics_are_rejected_from_ranking_records():
    record = make_record("unsafe", score=0.8).model_dump()
    record["metrics"] = {
        "f1_weighted": 0.8,
        "test_accuracy": 0.99,
    }

    with pytest.raises(ValidationError, match="only the declared objective"):
        ExperimentRunRecord.model_validate(record)


def test_approved_cold_start_templates_have_no_historical_scores():
    analysis = make_analysis()
    catalog = ApprovedAutoMLTemplateCatalog(
        catalog_id="arqon-approved",
        catalog_version="v1",
        approval_status="approved",
        templates=[
            {
                "template_id": "rf-default",
                "task_type": "classification",
                "model_name": "Random Forest",
                "configuration_id": "rf-config-v1",
                "configuration": {"n_estimators": 100, "max_depth": 10},
            },
            {
                "template_id": "linear-regression",
                "task_type": "regression",
                "model_name": "Linear Regression",
                "configuration_id": "linear-config-v1",
                "configuration": {"fit_intercept": True},
            },
        ],
    )

    result = rank_experiment_candidates(
        analysis,
        make_request(approved_template_catalog=catalog),
    )

    assert result.cold_start_status == "approved_templates"
    assert result.data_provenance == "approved_template"
    assert len(result.recommendations) == 1
    recommendation = result.recommendations[0]
    assert recommendation.template_id == "rf-default"
    assert recommendation.run_id is None
    assert recommendation.rank is None
    assert recommendation.relative_score is None
    assert recommendation.training_cv_score is None
    assert recommendation.pareto_front is None
    assert "historical" not in recommendation.source
    assert result.explanation.find("unranked") >= 0


def test_cold_start_without_approved_templates_returns_empty_result():
    result = rank_experiment_candidates(make_analysis(), make_request())

    assert result.recommendations == []
    assert result.cold_start_status == "no_history_no_templates"
    assert result.data_provenance == "none"
    assert result.explanation.find("no recommendation was fabricated") >= 0


def test_empty_history_with_only_failed_runs_does_not_create_candidates():
    analysis = make_analysis(
        failed=2,
        incomplete=1,
        exclusions={"missing_provenance": 1},
    )

    result = rank_experiment_candidates(analysis, make_request())

    assert result.recommendations == []
    assert result.excluded_candidate_count == 0
    assert result.cold_start_status == "no_history_no_templates"


def test_invalid_metric_values_are_rejected():
    with pytest.raises(ValidationError, match="finite numeric values"):
        make_record("nan-score", score=float("nan"))


def test_ranking_policy_version_is_consistent():
    result = rank_experiment_candidates(
        make_analysis([make_record("one")]),
        make_request(),
        RankingPolicy(),
    )

    assert RankingPolicy().policy_version == "aei-pareto-v1"
    assert result.ranking_policy_version == "aei-pareto-v1"
    assert result.score_semantics == (
        "normalized_pareto_front_rank_not_probability"
    )


def test_unsupported_automl_template_is_rejected():
    catalog = ApprovedAutoMLTemplateCatalog(
        catalog_id="untrusted-template",
        catalog_version="v1",
        approval_status="approved",
        templates=[
            {
                "template_id": "arbitrary",
                "task_type": "classification",
                "model_name": "Arbitrary Python",
                "configuration_id": "unsafe-config",
                "configuration": {},
            },
        ],
    )

    with pytest.raises(ValueError, match="not supported"):
        rank_experiment_candidates(
            make_analysis(),
            make_request(approved_template_catalog=catalog),
        )
