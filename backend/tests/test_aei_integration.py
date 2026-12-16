import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agents import experiment_memory_agent as archive
from app.api import datasets as datasets_api
from app.automl import optimization_service, training_service
from app.core.mlflow_config import EXPERIMENT_NAME
from app.database.session import get_db
from app.main import app
from app.schemas.experiment_recommendation import (
    ExperimentAnalysisContext,
    RecommendationRequest,
)
from app.services import (
    experiment_analysis_service,
    experiment_history_service,
    mlflow_tracking_service,
    model_registry_service,
)
from app.services.aei_recommendation_service import (
    rank_experiment_candidates,
)


client = TestClient(app)
_PRIVATE_ROW_MARKER = "PRIVATE_DATASET_ROW_SHOULD_NOT_REACH_ARCHIVE"
_PRIVATE_CONNECTION = "postgresql://private-user:private-password@host/db"


def make_run(
    run_id,
    *,
    task_type="classification",
    objective_metric="f1_weighted",
    score=0.8,
    status="FINISHED",
    runtime_seconds=10.0,
    trial_count=5,
    dataset_signature="dataset-a",
    tags=None,
    metrics=None,
    start_time=1_700_000_000_000,
):
    run_tags = {
        "task_type": task_type,
        "objective_metric": objective_metric,
        "metric_source": "training_cv",
        "cv_folds": "5",
        "random_seed": "42",
        "dataset_signature": dataset_signature,
        "model_name": "Random Forest",
        "configuration_id": f"config-{run_id}",
    }
    if trial_count is not None:
        run_tags["trial_count"] = str(trial_count)
    if tags:
        run_tags.update(tags)

    if metrics is None:
        metrics = {
            objective_metric: score,
            "test_accuracy": 0.999,
        }
    end_time = (
        start_time + int(runtime_seconds * 1_000)
        if runtime_seconds is not None
        else None
    )
    return SimpleNamespace(
        info=SimpleNamespace(
            status=status,
            run_id=run_id,
            experiment_id="1",
            start_time=start_time,
            end_time=end_time,
            artifact_uri="file:///C:/private/mlflow-artifacts",
        ),
        data=SimpleNamespace(
            tags=run_tags,
            metrics=metrics,
            params={
                "dataset_row": _PRIVATE_ROW_MARKER,
                "database_url": _PRIVATE_CONNECTION,
                "dataset_path": "C:\\private\\dataset.csv",
            },
        ),
    )


class MockMlflowClient:
    def __init__(self, runs):
        self.runs = list(runs)
        self.search_calls = []
        self.write_calls = []
        self.artifact_calls = []

    def get_experiment_by_name(self, name):
        assert name == EXPERIMENT_NAME
        return SimpleNamespace(experiment_id="1")

    def search_runs(self, *, experiment_ids, max_results, order_by):
        self.search_calls.append({
            "experiment_ids": experiment_ids,
            "max_results": max_results,
            "order_by": order_by,
        })
        return self.runs[:max_results]

    def download_artifacts(self, *args, **kwargs):
        self.artifact_calls.append((args, kwargs))
        raise AssertionError("AEI must not load artifacts")


def archive_json_response(prompt):
    evidence = prompt.split(
        "VALIDATED AGGREGATED EVIDENCE:\n",
        maxsplit=1,
    )[1]
    candidate_count = len(
        json.loads(evidence)["ranking"]["candidates"]
    )
    return json.dumps({
        "summary": "The deterministic Python ranking is explained.",
        "candidate_explanations": [
            {
                "candidate_index": index,
                "explanation": (
                    f"Candidate {index} uses the supplied CV and "
                    "resource evidence."
                ),
            }
            for index in range(1, candidate_count + 1)
        ],
    })


def install_pipeline_mocks(monkeypatch, runs, *, llm_mode="valid"):
    mlflow_client = MockMlflowClient(runs)
    monkeypatch.setattr(
        experiment_history_service,
        "get_mlflow_client",
        lambda: mlflow_client,
    )
    prompts = []

    class MockLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            if llm_mode == "unavailable":
                raise ConnectionError("private Ollama connection detail")
            if llm_mode == "invalid":
                return SimpleNamespace(content=json.dumps({
                    "summary": "Unexpected ranking response.",
                    "candidate_explanations": [],
                    "rank": 999,
                }))
            return SimpleNamespace(content=archive_json_response(prompt))

    monkeypatch.setattr(archive, "llm", MockLLM())
    side_effects = {
        "training": [],
        "optimization": [],
        "tracking": [],
        "registry": [],
    }

    def reject_call(key):
        def unexpected(*args, **kwargs):
            side_effects[key].append((args, kwargs))
            raise AssertionError(f"Unexpected {key} side effect")
        return unexpected

    monkeypatch.setattr(
        training_service,
        "train_and_evaluate_models",
        reject_call("training"),
    )
    monkeypatch.setattr(
        optimization_service,
        "optimize_random_forest",
        reject_call("optimization"),
    )
    monkeypatch.setattr(
        mlflow_tracking_service,
        "log_experiment",
        reject_call("tracking"),
    )
    monkeypatch.setattr(
        model_registry_service,
        "log_model_artifact",
        reject_call("registry"),
    )
    return mlflow_client, prompts, side_effects


def api_request(**overrides):
    payload = {
        "task_type": "classification",
        "objective_metric": "f1_weighted",
        "result_count": 50,
    }
    payload.update(overrides)
    return payload


def test_complete_pipeline_history_analysis_ranking_archive_and_api(monkeypatch):
    runs = [
        make_run("run-c", score=0.7, runtime_seconds=30, trial_count=10),
        make_run("run-a", score=0.9, runtime_seconds=20, trial_count=6),
        make_run("run-b", score=0.8, runtime_seconds=10, trial_count=3),
        make_run("run-failed", status="FAILED"),
        make_run("run-running", status="RUNNING"),
    ]
    snapshots = [
        (dict(run.data.tags), dict(run.data.metrics), dict(run.data.params))
        for run in runs
    ]
    mlflow_client, prompts, side_effects = install_pipeline_mocks(
        monkeypatch,
        runs,
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    body = response.json()
    recommendations = body["recommendations"]
    assert body["historical_experiment_count"] == 5
    assert body["eligible_experiment_count"] == 3
    assert body["excluded_experiment_count"] == 2
    assert body["exclusion_reasons"] == {"status_not_finished": 2}
    assert [item["run_id"] for item in recommendations] == [
        "run-a",
        "run-b",
        "run-c",
    ]
    assert [item["pareto_front"] for item in recommendations] == [1, 1, 2]
    assert [item["rank"] for item in recommendations] == [1, 2, 3]
    assert all(item["archive_explanation"] for item in recommendations)
    assert body["training_started"] is False
    assert mlflow_client.search_calls[0]["max_results"] == 100
    assert mlflow_client.artifact_calls == []
    assert all(not calls for calls in side_effects.values())
    assert [
        (dict(run.data.tags), dict(run.data.metrics), dict(run.data.params))
        for run in runs
    ] == snapshots
    assert len(prompts) == 1
    assert _PRIVATE_ROW_MARKER not in prompts[0]
    assert _PRIVATE_CONNECTION not in prompts[0]
    assert "private-password" not in prompts[0]
    assert "C:\\private" not in prompts[0]
    assert "mlflow-artifacts" not in prompts[0]
    json.dumps(body, allow_nan=False)


def test_empty_history_yields_only_unranked_cold_start_templates(monkeypatch):
    mlflow_client, prompts, _ = install_pipeline_mocks(monkeypatch, [])

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["cold_start"] is True
    assert body["historical_experiment_count"] == 0
    assert body["eligible_experiment_count"] == 0
    assert body["recommendations"]
    assert all(
        item["source"] == "approved_template"
        and item["rank"] is None
        and item["relative_score"] is None
        and item["training_cv_score"] is None
        and item["pareto_front"] is None
        for item in body["recommendations"]
    )
    assert body["explanation_status"] == "generated"
    assert body["training_started"] is False
    assert mlflow_client.search_calls
    assert len(prompts) == 1


def test_exact_dataset_matching_excludes_other_history(monkeypatch):
    runs = [
        make_run("matching-run", dataset_signature="dataset-a"),
        make_run("other-run", dataset_signature="dataset-b"),
    ]
    install_pipeline_mocks(monkeypatch, runs)

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(
            dataset_signature="dataset-a",
            exact_dataset_matching=True,
        ),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["eligible_experiment_count"] == 1
    assert body["excluded_experiment_count"] == 1
    assert body["exclusion_reasons"] == {"dataset_signature_mismatch": 1}
    assert [item["run_id"] for item in body["recommendations"]] == [
        "matching-run"
    ]


@pytest.mark.parametrize(
    ("task_type", "metric", "score", "expected_direction"),
    [
        ("classification", "f1_weighted", 0.91, "maximize"),
        ("regression", "rmse", 1.25, "minimize"),
    ],
)
def test_compatible_classification_and_regression_objectives(
    monkeypatch,
    task_type,
    metric,
    score,
    expected_direction,
):
    run = make_run(
        f"{task_type}-run",
        task_type=task_type,
        objective_metric=metric,
        score=score,
        metrics={metric: score, f"test_{metric}": score / 100},
    )
    install_pipeline_mocks(monkeypatch, [run])

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(task_type=task_type, objective_metric=metric),
    )

    assert response.status_code == 200
    item = response.json()["recommendations"][0]
    assert item["objective_direction"] == expected_direction
    assert item["training_cv_score"] == score
    assert item["data_provenance"] == "validated_training_cv"


@pytest.mark.parametrize(
    ("run_id", "metrics", "tags", "reason"),
    [
        (
            "nan-run",
            {"f1_weighted": float("nan")},
            None,
            "invalid_metrics",
        ),
        (
            "infinite-run",
            {"f1_weighted": float("inf")},
            None,
            "invalid_metrics",
        ),
        (
            "string-run",
            {"f1_weighted": "0.8"},
            None,
            "invalid_metrics",
        ),
        (
            "missing-provenance-run",
            None,
            {"metric_source": ""},
            "missing_provenance",
        ),
    ],
)
def test_invalid_or_non_finite_history_is_excluded(
    monkeypatch,
    run_id,
    metrics,
    tags,
    reason,
):
    valid = make_run("valid-run", score=0.85)
    invalid = make_run(
        run_id,
        metrics=metrics,
        tags=tags,
    )
    install_pipeline_mocks(monkeypatch, [valid, invalid])

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["eligible_experiment_count"] == 1
    assert body["excluded_experiment_count"] == 1
    assert body["exclusion_reasons"] == {reason: 1}
    assert [item["run_id"] for item in body["recommendations"]] == [
        "valid-run"
    ]


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("FAILED", "status_not_finished"),
        ("RUNNING", "status_not_finished"),
        ("SCHEDULED", "status_not_finished"),
    ],
)
def test_failed_and_incomplete_mlflow_runs_are_not_ranked(
    monkeypatch,
    status,
    reason,
):
    runs = [
        make_run("finished-run"),
        make_run(f"{status.lower()}-run", status=status),
    ]
    install_pipeline_mocks(monkeypatch, runs)

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["eligible_experiment_count"] == 1
    assert body["excluded_experiment_count"] == 1
    assert body["exclusion_reasons"] == {reason: 1}
    assert [item["run_id"] for item in body["recommendations"]] == [
        "finished-run"
    ]


def test_missing_runtime_trials_and_resource_cost_remain_missing(monkeypatch):
    run = make_run(
        "incomplete-evidence",
        runtime_seconds=None,
        trial_count=None,
    )
    install_pipeline_mocks(monkeypatch, [run])

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    item = response.json()["recommendations"][0]
    assert item["runtime_seconds"] is None
    assert item["trial_count"] is None
    assert item["resource_cost"] is None
    assert set(item["missing_evidence"]) == {
        "runtime",
        "trial_count",
        "resource_cost",
    }


def test_pareto_ties_and_repeated_requests_are_deterministic(monkeypatch):
    runs = [
        make_run("tie-z", score=0.8, runtime_seconds=10, trial_count=4),
        make_run("tie-a", score=0.8, runtime_seconds=10, trial_count=4),
    ]
    mlflow_client, _, _ = install_pipeline_mocks(monkeypatch, runs)

    first = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )
    mlflow_client.runs.reverse()
    second = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert first.status_code == second.status_code == 200
    first_ranking = [
        (item["run_id"], item["rank"], item["pareto_front"], item["relative_score"])
        for item in first.json()["recommendations"]
    ]
    second_ranking = [
        (item["run_id"], item["rank"], item["pareto_front"], item["relative_score"])
        for item in second.json()["recommendations"]
    ]
    assert first_ranking == second_ranking == [
        ("tie-a", 1, 1, 1.0),
        ("tie-z", 2, 1, 1.0),
    ]


def test_monitoring_evidence_does_not_change_ranker_scores(monkeypatch):
    runs = [
        make_run("monitor-run-a", score=0.9, runtime_seconds=20),
        make_run("monitor-run-b", score=0.8, runtime_seconds=10),
    ]
    mlflow_client, _, _ = install_pipeline_mocks(monkeypatch, runs)
    history = experiment_history_service.read_experiment_history(limit=100)
    context = ExperimentAnalysisContext(
        task_type="classification",
        objective_metric="f1_weighted",
    )
    analysis = experiment_analysis_service.analyze_experiment_history(
        history,
        context,
    )
    plain = rank_experiment_candidates(
        analysis,
        RecommendationRequest(
            task_type="classification",
            objective_metric="f1_weighted",
        ),
    )
    contextual = rank_experiment_candidates(
        analysis,
        RecommendationRequest(
            task_type="classification",
            objective_metric="f1_weighted",
            monitoring_evidence={
                "dataset_drift": True,
                "drifted_features": ["feature-1"],
                "performance_available": False,
            },
        ),
    )

    assert mlflow_client.search_calls
    assert [
        (item.run_id, item.rank, item.relative_score)
        for item in plain.recommendations
    ] == [
        (item.run_id, item.rank, item.relative_score)
        for item in contextual.recommendations
    ]


def test_archive_explanation_does_not_change_candidate_order(monkeypatch):
    runs = [
        make_run("ordered-b", score=0.8),
        make_run("ordered-a", score=0.9),
    ]
    install_pipeline_mocks(monkeypatch, runs)

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    items = response.json()["recommendations"]
    assert [item["run_id"] for item in items] == ["ordered-a", "ordered-b"]
    assert [item["rank"] for item in items] == [1, 2]
    assert all(item["archive_explanation"] for item in items)


@pytest.mark.parametrize("llm_mode", ["unavailable", "invalid"])
def test_archive_failures_preserve_python_ranking(monkeypatch, llm_mode):
    runs = [
        make_run("fallback-a", score=0.9),
        make_run("fallback-b", score=0.8),
    ]
    install_pipeline_mocks(monkeypatch, runs, llm_mode=llm_mode)

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["explanation_status"] == "fallback"
    assert [item["run_id"] for item in body["recommendations"]] == [
        "fallback-a",
        "fallback-b",
    ]
    assert [item["rank"] for item in body["recommendations"]] == [1, 2]
    assert all(item["archive_explanation"] for item in body["recommendations"])


def test_client_scores_and_template_approval_are_rejected_without_echo(
    monkeypatch,
):
    install_pipeline_mocks(monkeypatch, [])
    for extra_fields in (
        {"ranking_score": 0.999},
        {"approved_template_catalog": {"approval_status": "approved"}},
    ):
        response = client.post(
            "/api/v1/experiments/recommendations",
            json=api_request(**extra_fields),
        )
        assert response.status_code == 422
        assert "0.999" not in response.text
        assert "approved" not in response.text


@pytest.mark.parametrize(
    "extra_fields",
    [
        {"dataset_signature": "C:\\private\\dataset.csv"},
        {"tracking_uri": _PRIVATE_CONNECTION},
        {"database_password": "private-password"},
        {"raw_dataset_rows": [{"value": _PRIVATE_ROW_MARKER}]},
    ],
)
def test_paths_credentials_uris_and_raw_rows_are_rejected(
    extra_fields,
):
    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(**extra_fields),
    )

    assert response.status_code == 422
    assert _PRIVATE_CONNECTION not in response.text
    assert "private-password" not in response.text
    assert _PRIVATE_ROW_MARKER not in response.text
    assert "C:\\private" not in response.text


def test_result_limit_and_invalid_policy_are_enforced(monkeypatch):
    install_pipeline_mocks(monkeypatch, [
        make_run("limit-a", score=0.9),
        make_run("limit-b", score=0.8),
        make_run("limit-c", score=0.7),
    ])

    limited = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(result_count=2),
    )
    invalid = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(result_count=51),
    )
    bad_policy = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(ranking_policy="experimental"),
    )

    assert limited.status_code == 200
    assert len(limited.json()["recommendations"]) == 2
    assert invalid.status_code == 422
    assert bad_policy.status_code == 422


def test_training_tracking_registry_and_deployment_side_effects_absent(
    monkeypatch,
):
    mlflow_client, _, side_effects = install_pipeline_mocks(
        monkeypatch,
        [make_run("read-only-run")],
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(explanation_enabled=False),
    )

    assert response.status_code == 200
    assert all(not calls for calls in side_effects.values())
    assert mlflow_client.write_calls == []
    assert mlflow_client.artifact_calls == []
    assert response.json()["training_started"] is False


def test_mlflow_exception_details_are_not_returned(monkeypatch):
    class BrokenClient:
        def get_experiment_by_name(self, name):
            raise RuntimeError(_PRIVATE_CONNECTION)

    monkeypatch.setattr(
        experiment_history_service,
        "get_mlflow_client",
        BrokenClient,
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=api_request(),
    )

    assert response.status_code == 503
    assert _PRIVATE_CONNECTION not in response.text
    assert "private-password" not in response.text


def test_existing_dataset_api_and_health_route_remain_available(monkeypatch):
    class FakeQuery:
        def filter(self, condition):
            return self

        def first(self):
            return SimpleNamespace(
                id=7,
                original_filename="sample.csv",
                file_path="C:\\private\\sample.csv",
                file_format="csv",
                file_size_bytes=128,
                status="uploaded",
                created_at="2026-12-16T00:00:00Z",
            )

    class FakeDatabase:
        def query(self, model):
            return FakeQuery()

    app.dependency_overrides[get_db] = lambda: FakeDatabase()
    monkeypatch.setattr(
        datasets_api,
        "profile_dataset",
        lambda path: {
            "total_rows": 2,
            "total_columns": 1,
            "total_missing_values": 0,
            "duplicate_rows": 0,
            "columns": {
                "x": {
                    "data_type": "int64",
                    "missing_values": 0,
                    "unique_values": 2,
                    "statistics": {
                        "mean": 1.5,
                        "median": 1.5,
                        "minimum": 1.0,
                        "maximum": 2.0,
                    },
                },
            },
        },
    )
    monkeypatch.setattr(
        datasets_api,
        "calculate_data_quality",
        lambda profile: {
            "completeness_score": 100,
            "uniqueness_score": 100,
            "overall_quality_score": 100,
        },
    )
    try:
        dataset_response = client.get("/api/v1/datasets/7/profile")
        health_response = client.get("/api/v1/health")
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert dataset_response.status_code == 200
    assert dataset_response.json()["dataset_id"] == 7
    assert health_response.status_code == 200
