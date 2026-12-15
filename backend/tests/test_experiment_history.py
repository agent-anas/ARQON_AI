from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.schemas.experiment_recommendation import ExperimentRunRecord
from app.services import experiment_history_service as history_service
from app.services.experiment_history_service import (
    ExperimentRunNormalizationError,
    normalize_mlflow_run,
    read_experiment_history,
)


def make_run(
    run_id="run-a",
    status="FINISHED",
    started_at=1_700_000_000_000,
    ended_at=1_700_000_010_000,
    tags=None,
    metrics=None,
):
    run_tags = {
        "task_type": "classification",
        "objective_metric": "f1_weighted",
        "metric_source": "training_cv",
        "cv_folds": "5",
        "random_seed": "42",
        "dataset_signature": "sha256:0123456789abcdef",
        "model_name": "Random Forest",
        "configuration_id": "sha256:abcdef0123456789",
    }
    if tags is not None:
        run_tags.update(tags)

    return SimpleNamespace(
        info=SimpleNamespace(
            run_id=run_id,
            experiment_id="1",
            status=status,
            start_time=started_at,
            end_time=ended_at,
            artifact_uri="file:///C:/private/mlflow-artifacts",
        ),
        data=SimpleNamespace(
            tags=run_tags,
            params={
                "database_password": "must-not-be-exposed",
                "dataset_path": "C:\\private\\dataset.csv",
            },
            metrics=(
                {"f1_weighted": 0.875, "test_accuracy": 0.99}
                if metrics is None
                else metrics
            ),
        ),
    )


class FakeMlflowClient:
    def __init__(self, runs=None, experiment=True):
        self.runs = list(runs or [])
        self.experiment = (
            SimpleNamespace(experiment_id="1") if experiment else None
        )
        self.search_arguments = None
        self.artifact_calls = 0

    def get_experiment_by_name(self, name):
        return self.experiment

    def search_runs(self, **kwargs):
        self.search_arguments = kwargs
        return self.runs[:kwargs["max_results"]]

    def download_artifacts(self, *args, **kwargs):
        self.artifact_calls += 1
        raise AssertionError("Experiment history must not load artifacts")


def test_normalizes_completed_cross_validation_run():
    record = normalize_mlflow_run(make_run())

    assert isinstance(record, ExperimentRunRecord)
    assert record.status == "FINISHED"
    assert record.metric_source == "training_cv"
    assert record.objective_direction == "maximize"
    assert record.metrics == {"f1_weighted": 0.875}
    assert record.runtime_seconds == 10.0
    assert record.started_at == datetime.fromtimestamp(
        1_700_000_000,
        tz=timezone.utc,
    )


def test_optional_trial_count_tag_is_preserved():
    record = normalize_mlflow_run(
        make_run(tags={"trial_count": "12"}),
    )

    assert record.trial_count == 12


def test_complete_resource_cost_tags_are_preserved():
    record = normalize_mlflow_run(
        make_run(tags={
            "resource_cost": "25.5",
            "resource_cost_unit": "cpu_seconds",
            "resource_profile_id": "cpu-profile-v1",
        }),
    )

    assert record.resource_cost.value == 25.5
    assert record.resource_cost.unit == "cpu_seconds"
    assert record.resource_cost.resource_profile_id == "cpu-profile-v1"


def test_partial_resource_cost_tags_remain_unavailable():
    record = normalize_mlflow_run(
        make_run(tags={"resource_cost": "25.5"}),
    )

    assert record.resource_cost is None


def test_missing_provenance_is_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(tags={"metric_source": ""}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.eligible_runs == []
    assert result.excluded_run_count == 1
    assert result.exclusion_reasons == {"missing_provenance": 1}


@pytest.mark.parametrize("status", ["FAILED", "RUNNING", "KILLED"])
def test_non_finished_runs_are_excluded(monkeypatch, status):
    client = FakeMlflowClient([make_run(status=status)])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.eligible_runs == []
    assert result.exclusion_reasons == {"status_not_finished": 1}


def test_history_preserves_failed_and_incomplete_status_counts(monkeypatch):
    client = FakeMlflowClient([
        make_run(run_id="finished"),
        make_run(run_id="failed", status="FAILED"),
        make_run(run_id="running", status="RUNNING"),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.run_status_counts == {
        "FAILED": 1,
        "FINISHED": 1,
        "RUNNING": 1,
    }


def test_missing_objective_metric_is_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(metrics={"accuracy": 0.9}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.excluded_run_count == 1
    assert result.exclusion_reasons == {"missing_objective_metric": 1}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_metrics_are_excluded(monkeypatch, value):
    client = FakeMlflowClient([
        make_run(metrics={"f1_weighted": value}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.eligible_runs == []
    assert result.exclusion_reasons == {"invalid_metrics": 1}


def test_non_numeric_metrics_are_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(metrics={"f1_weighted": "0.875"}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.exclusion_reasons == {"invalid_metrics": 1}


def test_invalid_task_type_is_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(tags={"task_type": "forecasting"}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.exclusion_reasons == {"invalid_provenance": 1}


def test_unsupported_objective_for_task_is_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(tags={"objective_metric": "rmse"}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.exclusion_reasons == {"invalid_provenance": 1}


def test_regression_objective_direction_is_minimize():
    run = make_run(
        tags={
            "task_type": "regression",
            "objective_metric": "rmse",
        },
        metrics={"rmse": 12.5, "test_rmse": 1.0},
    )

    record = normalize_mlflow_run(run)

    assert record.objective_direction == "minimize"
    assert record.metrics == {"rmse": 12.5}


def test_non_cv_metric_source_is_excluded(monkeypatch):
    client = FakeMlflowClient([
        make_run(tags={"metric_source": "test_set"}),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.exclusion_reasons == {"unverified_metric_source": 1}


def test_stable_ordering_uses_start_time_then_run_id(monkeypatch):
    client = FakeMlflowClient([
        make_run(run_id="run-z", started_at=1_700_000_000_000),
        make_run(run_id="run-b", started_at=1_700_000_010_000),
        make_run(run_id="run-a", started_at=1_700_000_000_000),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert [record.run_id for record in result.eligible_runs] == [
        "run-b",
        "run-a",
        "run-z",
    ]


def test_missing_experiment_returns_empty_history(monkeypatch):
    client = FakeMlflowClient(experiment=False)
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.eligible_runs == []
    assert result.retrieved_run_count == 0
    assert result.excluded_run_count == 0
    assert result.exclusion_reasons == {}
    assert client.search_arguments is None


def test_retrieval_is_bounded(monkeypatch):
    client = FakeMlflowClient([
        make_run(run_id="run-c"),
        make_run(run_id="run-b"),
        make_run(run_id="run-a"),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history(limit=2)

    assert client.search_arguments["max_results"] == 2
    assert result.retrieved_run_count == 2
    assert len(result.eligible_runs) == 2


def test_history_does_not_read_or_expose_artifacts(monkeypatch):
    client = FakeMlflowClient([make_run()])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()
    serialized = result.model_dump_json()

    assert client.artifact_calls == 0
    assert "artifact_uri" not in serialized
    assert "mlflow-artifacts" not in serialized
    assert "C:\\private" not in serialized
    assert "must-not-be-exposed" not in serialized
    assert "database_password" not in serialized


def test_history_exposes_only_declared_objective_not_other_metrics(monkeypatch):
    client = FakeMlflowClient([
        make_run(metrics={
            "f1_weighted": 0.875,
            "test_accuracy": 0.99,
        }),
    ])
    monkeypatch.setattr(history_service, "get_mlflow_client", lambda: client)

    result = read_experiment_history()

    assert result.eligible_runs[0].metrics == {"f1_weighted": 0.875}
    assert "test_accuracy" not in result.model_dump_json()


def test_history_rejects_unsafe_provenance_without_echoing_value():
    run = make_run(tags={"dataset_signature": "C:\\private\\dataset.csv"})

    with pytest.raises(
        ExperimentRunNormalizationError,
        match="unsafe dataset metadata",
    ):
        normalize_mlflow_run(run)


@pytest.mark.parametrize("limit", [0, -1, 1_001, True, 1.5])
def test_invalid_history_limit_is_rejected(limit):
    with pytest.raises((TypeError, ValueError)):
        read_experiment_history(limit=limit)
