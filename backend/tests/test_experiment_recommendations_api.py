import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agents import experiment_memory_agent as archive
from app.api import experiment_recommendations as recommendations_api
from app.automl import training_service
from app.main import app
from app.schemas.experiment_recommendation import (
    ExperimentRecommendationAPIResponse,
    ExperimentHistory,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
    RecommendationResult,
)
from app.services import mlflow_tracking_service
from app.services import experiment_history_service
from app.services.experiment_validation_service import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)


client = TestClient(app)


def make_record(
    run_id="run-historical-1",
    *,
    task_type="classification",
    objective_metric="f1_weighted",
    score=0.9,
    dataset_signature="dataset-signature-1",
):
    return ExperimentRunRecord(
        run_id=run_id,
        experiment_id="experiment-1",
        status="FINISHED",
        task_type=task_type,
        objective_metric=objective_metric,
        objective_direction=METRIC_DIRECTIONS[task_type][objective_metric],
        metric_source="training_cv",
        cv_folds=5,
        random_seed=42,
        dataset_signature=dataset_signature,
        model_name="Random Forest",
        configuration_id=f"config-{run_id}",
        metrics={objective_metric: score},
        started_at=datetime.fromtimestamp(1_700_000_000, timezone.utc),
        runtime_seconds=8.5,
        trial_count=6,
    )


def make_history(records=None, excluded=0):
    records = list(records or [])
    reasons = {"missing_provenance": excluded} if excluded else {}
    retrieved = len(records) + excluded
    status_counts = {"FINISHED": retrieved} if retrieved else {}
    return ExperimentHistory(
        eligible_runs=records,
        retrieved_run_count=retrieved,
        excluded_run_count=excluded,
        exclusion_reasons=reasons,
        run_status_counts=status_counts,
    )


def make_request(**overrides):
    payload = {
        "task_type": "classification",
        "objective_metric": "f1_weighted",
    }
    payload.update(overrides)
    return payload


def llm_response(count):
    return json.dumps({
        "summary": "Python ranked the eligible training-CV evidence.",
        "candidate_explanations": [
            {
                "candidate_index": index,
                "explanation": (
                    f"Candidate {index} reflects its Pareto position and "
                    "available evidence."
                ),
            }
            for index in range(1, count + 1)
        ],
    })


def mock_history(monkeypatch, history):
    calls = []

    def read_history(*, limit):
        calls.append(limit)
        return history

    monkeypatch.setattr(
        recommendations_api,
        "read_experiment_history",
        read_history,
    )
    return calls


def mock_archive(monkeypatch, content=None, error=None):
    class MockLLM:
        def invoke(self, prompt):
            if error is not None:
                raise error
            return SimpleNamespace(content=content or llm_response(1))

    monkeypatch.setattr(archive, "llm", MockLLM())


def test_valid_historical_recommendations_and_bounded_mlflow_read(monkeypatch):
    history = make_history([make_record()], excluded=1)
    original_run = history.eligible_runs[0].model_dump()
    calls = mock_history(monkeypatch, history)
    mock_archive(monkeypatch, llm_response(1))
    training_calls = []
    write_calls = []

    def unexpected_training(*args, **kwargs):
        training_calls.append((args, kwargs))
        raise AssertionError("Training must not start")

    def unexpected_write(*args, **kwargs):
        write_calls.append((args, kwargs))
        raise AssertionError("MLflow writes are forbidden")

    monkeypatch.setattr(
        training_service,
        "train_and_evaluate_models",
        unexpected_training,
    )
    monkeypatch.setattr(
        mlflow_tracking_service,
        "log_experiment",
        unexpected_write,
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(ranking_policy="aei-pareto-v1"),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["data_source"] == "mlflow_experiment_history"
    assert body["historical_experiment_count"] == 2
    assert body["eligible_experiment_count"] == 1
    assert body["excluded_experiment_count"] == 1
    assert body["exclusion_reasons"] == {"missing_provenance": 1}
    assert body["cold_start"] is False
    assert body["ranking_policy_version"] == "aei-pareto-v1"
    assert body["explanation_status"] == "generated"
    assert body["recommendations"][0]["source"] == "historical"
    assert body["recommendations"][0]["training_cv_score"] == 0.9
    assert body["training_started"] is False
    assert calls == [recommendations_api.DEFAULT_HISTORY_LIMIT]
    assert training_calls == []
    assert write_calls == []
    assert history.eligible_runs[0].model_dump() == original_run
    json.dumps(body, allow_nan=False)


def test_route_uses_bounded_read_only_mock_mlflow_client(monkeypatch):
    tags = {
        "task_type": "classification",
        "objective_metric": "f1_weighted",
        "metric_source": "training_cv",
        "cv_folds": "5",
        "random_seed": "42",
        "dataset_signature": "dataset-signature-1",
        "model_name": "Random Forest",
        "configuration_id": "config-mlflow-run",
    }
    metrics = {"f1_weighted": 0.88}
    run = SimpleNamespace(
        info=SimpleNamespace(
            status="FINISHED",
            run_id="mlflow-run",
            experiment_id="1",
            start_time=1_700_000_000_000,
            end_time=1_700_000_009_000,
        ),
        data=SimpleNamespace(tags=tags, metrics=metrics),
    )
    run_snapshot = (dict(run.data.tags), dict(run.data.metrics))
    client_calls = []

    class MockMlflowClient:
        def get_experiment_by_name(self, name):
            assert name == experiment_history_service.EXPERIMENT_NAME
            return SimpleNamespace(experiment_id="1")

        def search_runs(self, *, experiment_ids, max_results, order_by):
            client_calls.append((experiment_ids, max_results, order_by))
            return [run]

    monkeypatch.setattr(
        experiment_history_service,
        "get_mlflow_client",
        MockMlflowClient,
    )
    mock_archive(monkeypatch, llm_response(1))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 200
    assert response.json()["recommendations"][0]["run_id"] == "mlflow-run"
    assert client_calls == [
        (["1"], recommendations_api.DEFAULT_HISTORY_LIMIT,
         ["attributes.start_time DESC"])
    ]
    assert (run.data.tags, run.data.metrics) == run_snapshot


def test_empty_history_returns_only_server_approved_templates(monkeypatch):
    calls = mock_history(monkeypatch, make_history())
    mock_archive(monkeypatch, llm_response(4))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["historical_experiment_count"] == 0
    assert body["eligible_experiment_count"] == 0
    assert body["excluded_experiment_count"] == 0
    assert body["cold_start"] is True
    assert body["explanation_status"] == "generated"
    assert body["training_started"] is False
    assert body["recommendations"]
    assert all(
        item["source"] == "approved_template"
        and item["rank"] is None
        and item["relative_score"] is None
        and item["training_cv_score"] is None
        for item in body["recommendations"]
    )
    assert {
        item["model_name"] for item in body["recommendations"]
    } <= CLASSIFICATION_MODELS
    assert calls == [recommendations_api.DEFAULT_HISTORY_LIMIT]


def test_server_template_catalog_uses_task_supported_model_definitions():
    classification = recommendations_api._server_approved_template_catalog(
        "classification"
    )
    regression = recommendations_api._server_approved_template_catalog(
        "regression"
    )

    assert classification.approval_status == "approved"
    assert {
        item.model_name for item in classification.templates
    } == CLASSIFICATION_MODELS
    assert {
        item.model_name for item in regression.templates
    } == REGRESSION_MODELS
    assert all(not item.configuration for item in classification.templates)
    assert all(not item.configuration for item in regression.templates)


def test_client_supplied_templates_are_rejected_without_echoing_values(
    monkeypatch,
):
    mock_history(monkeypatch, make_history())
    payload = make_request(
        approved_template_catalog={
            "catalog_id": "client-owned",
            "catalog_version": "v1",
            "approval_status": "approved",
            "templates": [],
            "api_key": "client-secret-must-not-be-echoed",
        },
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=payload,
    )

    assert response.status_code == 422
    assert "client-secret-must-not-be-echoed" not in response.text
    assert "client-owned" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        make_request(task_type="forecasting"),
        make_request(objective_metric="unknown_metric"),
        make_request(task_type="classification", objective_metric="rmse"),
        make_request(dataset_signature=""),
        make_request(dataset_signature="C:\\private\\dataset"),
        make_request(dataset_signature="x" * 257),
        make_request(result_count=51),
        make_request(result_count=True),
        make_request(ranking_policy="unapproved-policy"),
        make_request(exact_dataset_matching=True),
        make_request(explanation_enabled=1),
        make_request(tracking_uri="postgresql://user:password@host/db"),
        make_request(dataset_rows=[{"secret": "raw-data"}]),
        make_request(ranking_score=0.95),
    ],
)
def test_invalid_requests_return_sanitized_422(payload):
    response = client.post(
        "/api/v1/experiments/recommendations",
        json=payload,
    )

    assert response.status_code == 422
    assert "Traceback" not in response.text
    assert "postgresql://" not in response.text
    assert "password" not in response.text
    assert "raw-data" not in response.text


@pytest.mark.parametrize(
    ("task_type", "metric"),
    [
        ("classification", "accuracy"),
        ("regression", "r2"),
    ],
)
def test_supported_task_and_metric_combinations(
    monkeypatch,
    task_type,
    metric,
):
    calls = mock_history(monkeypatch, make_history())
    mock_archive(monkeypatch, llm_response(4))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(
            task_type=task_type,
            objective_metric=metric,
            result_count=4,
        ),
    )

    assert response.status_code == 200
    assert response.json()["task_type"] == task_type
    assert response.json()["objective_metric"] == metric
    assert calls == [recommendations_api.DEFAULT_HISTORY_LIMIT]


def test_exact_dataset_matching_filters_history(monkeypatch):
    history = make_history([
        make_record("matching-run"),
        make_record(
            "different-dataset-run",
            dataset_signature="other-dataset",
        ),
    ])
    mock_history(monkeypatch, history)
    mock_archive(monkeypatch, llm_response(1))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(
            dataset_signature="dataset-signature-1",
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


def test_result_count_limits_returned_recommendations(monkeypatch):
    history = make_history([
        make_record("run-one", score=0.95),
        make_record("run-two", score=0.85),
        make_record("run-three", score=0.75),
    ])
    mock_history(monkeypatch, history)
    mock_archive(monkeypatch, llm_response(2))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(result_count=2),
    )

    assert response.status_code == 200
    assert len(response.json()["recommendations"]) == 2
    assert [item["rank"] for item in response.json()["recommendations"]] == [
        1,
        2,
    ]


def test_ollama_unavailable_uses_deterministic_archive_fallback(monkeypatch):
    mock_history(monkeypatch, make_history([make_record()]))
    mock_archive(
        monkeypatch,
        error=ConnectionError("private Ollama connection details"),
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["explanation_status"] == "fallback"
    assert body["recommendations"][0]["rank"] == 1
    assert body["recommendations"][0]["archive_explanation"]
    assert body["training_started"] is False
    assert "private Ollama connection details" not in response.text


def test_invalid_archive_response_uses_fallback_without_reordering(
    monkeypatch,
):
    mock_history(monkeypatch, make_history([
        make_record("run-one", score=0.95),
        make_record("run-two", score=0.75),
    ]))
    mock_archive(monkeypatch, json.dumps({
        "summary": "Incorrect order.",
        "candidate_explanations": [
            {"candidate_index": 2, "explanation": "Second"},
            {"candidate_index": 1, "explanation": "First"},
        ],
    }))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["explanation_status"] == "fallback"
    assert [item["run_id"] for item in body["recommendations"]] == [
        "run-one",
        "run-two",
    ]
    assert [item["rank"] for item in body["recommendations"]] == [1, 2]


def test_explanations_can_be_disabled(monkeypatch):
    mock_history(monkeypatch, make_history([make_record()]))
    calls = []

    class UnexpectedLLM:
        def invoke(self, prompt):
            calls.append(prompt)
            raise AssertionError("ARCHIVE must not run when disabled")

    monkeypatch.setattr(archive, "llm", UnexpectedLLM())

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(explanation_enabled=False),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["explanation_status"] == "disabled"
    assert body["explanation_summary"] is None
    assert body["recommendations"][0]["archive_explanation"] is None
    assert body["training_started"] is False
    assert calls == []


def test_empty_recommendations_are_json_serializable(monkeypatch):
    mock_history(monkeypatch, make_history())
    empty_result = RecommendationResult(
        recommendations=[],
        ranking_policy_version="aei-pareto-v1",
        score_semantics="normalized_pareto_front_rank_not_probability",
        cold_start_status="no_history_no_templates",
        data_provenance="none",
        active_dimensions=[],
        omitted_dimensions={"predictive_quality": "no_history"},
        excluded_candidate_count=0,
        exclusion_summary={},
        pareto_front_count=0,
        explanation="No candidates available.",
    )
    monkeypatch.setattr(
        recommendations_api,
        "rank_experiment_candidates",
        lambda analysis, request, policy: empty_result,
    )
    mock_archive(monkeypatch, llm_response(0))

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["cold_start"] is True
    assert body["recommendations"] == []
    assert body["training_started"] is False
    json.dumps(body, allow_nan=False)


def test_mlflow_failure_returns_generic_error_without_internal_details(
    monkeypatch,
):
    def fail_history(*, limit):
        raise RuntimeError("postgres://user:secret@local/path")

    monkeypatch.setattr(
        recommendations_api,
        "read_experiment_history",
        fail_history,
    )

    response = client.post(
        "/api/v1/experiments/recommendations",
        json=make_request(),
    )

    assert response.status_code == 503
    assert "postgres://" not in response.text
    assert "secret" not in response.text
    assert "local/path" not in response.text


def test_existing_api_routes_remain_operational():
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/monitoring/health").status_code == 200


def test_training_started_cannot_be_true_in_response_schema():
    with pytest.raises(ValueError):
        ExperimentRecommendationAPIResponse(
            status="success",
            task_type="classification",
            objective_metric="f1_weighted",
            data_source="mlflow_experiment_history",
            historical_experiment_count=0,
            eligible_experiment_count=0,
            excluded_experiment_count=0,
            exclusion_reasons={},
            cold_start=True,
            ranking_policy_version="aei-pareto-v1",
            recommendations=[],
            explanation_status="disabled",
            training_started=True,
        )
