from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest

from app.main import app


client = TestClient(app)


def make_dataset(start=0):
    return {
        "records": [
            {"value": value + start, "segment": "a" if value % 2 else "b"}
            for value in range(100)
        ]
    }


def test_drift_api_success():
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": make_dataset(),
            "current_data": make_dataset(100),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "success"
    assert result["dataset_drift"] is True
    assert "value" in result["drifted_features"]


def test_performance_api_success():
    response = client.post(
        "/api/v1/monitoring/performance",
        json={
            "y_true": [0, 1, 1, 0],
            "y_pred": [0, 1, 0, 0],
            "task_type": "classification",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "task_type": "classification",
        "metrics": {
            "accuracy": 0.75,
            "precision": 0.8333333333333333,
            "recall": 0.75,
            "f1_weighted": 0.7333333333333334,
        },
    }


def test_regression_performance_api_success():
    response = client.post(
        "/api/v1/monitoring/performance",
        json={
            "y_true": [1.0, 2.0, 3.0],
            "y_pred": [1.0, 2.5, 2.5],
            "task_type": "regression",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["task_type"] == "regression"
    assert result["metrics"]["mae"] == 1 / 3
    assert result["metrics"]["rmse"] > 0
    assert result["metrics"]["r2"] < 1


def test_full_monitoring_report_api():
    response = client.post(
        "/api/v1/monitoring/report",
        json={
            "reference_data": make_dataset(),
            "current_data": make_dataset(100),
            "y_true": [0, 1, 1, 0],
            "y_pred": [0, 1, 0, 0],
            "task_type": "classification",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["monitoring_status"] == "completed"
    assert result["drift_status"] == "success"
    assert result["performance_status"] == "success"
    assert result["performance_available"] is True
    assert result["performance"]["metrics"]["accuracy"] == 0.75
    timestamp = datetime.fromisoformat(
        result["timestamp"].replace("Z", "+00:00")
    )
    assert timestamp.utcoffset() == timezone.utc.utcoffset(timestamp)


def test_full_report_compares_supplied_baseline_metrics():
    response = client.post(
        "/api/v1/monitoring/report",
        json={
            "reference_data": make_dataset(),
            "current_data": make_dataset(100),
            "y_true": [0, 1, 1, 0],
            "y_pred": [0, 1, 0, 0],
            "task_type": "classification",
            "baseline_metrics": {
                "task_type": "classification",
                "metrics": {"accuracy": 0.9},
            },
        },
    )

    assert response.status_code == 200
    result = response.json()
    comparison = result["baseline_comparison"]
    assert comparison["status"] == "compared"
    assert comparison["metric_differences"]["accuracy"] == pytest.approx(-0.15)
    assert comparison["comparison_semantics"] == "current_minus_baseline"
    assert comparison["degradation_assessed"] is False


def test_monitoring_report_without_labels_returns_warning():
    response = client.post(
        "/api/v1/monitoring/report",
        json={
            "reference_data": make_dataset(),
            "current_data": make_dataset(),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["performance"] is None
    assert result["performance_available"] is False
    assert result["performance_status"] == "unavailable"
    assert any("Ground-truth labels" in warning for warning in result["warnings"])


def test_monitoring_health_endpoint():
    response = client.get("/api/v1/monitoring/health")

    assert response.status_code == 200
    assert response.json()["status"] == "available"
    assert response.json()["drift_engine"] == "Evidently AI"


def test_invalid_input_returns_422_without_internal_details():
    response = client.post(
        "/api/v1/monitoring/performance",
        json={
            "y_true": [0, 1],
            "y_pred": [0],
            "task_type": "classification",
        },
    )

    assert response.status_code == 422
    assert "Traceback" not in response.text


def test_mismatched_columns_return_422():
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": make_dataset(),
            "current_data": {
                "records": [{"different_feature": value} for value in range(2)]
            },
        },
    )

    assert response.status_code == 422


def test_empty_datasets_return_422():
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": {"records": []},
            "current_data": make_dataset(),
        },
    )

    assert response.status_code == 422


def test_invalid_task_type_returns_422():
    response = client.post(
        "/api/v1/monitoring/performance",
        json={
            "y_true": [0, 1],
            "y_pred": [0, 1],
            "task_type": "forecasting",
        },
    )

    assert response.status_code == 422


def test_missing_required_fields_return_422():
    response = client.post(
        "/api/v1/monitoring/performance",
        json={"y_true": [0, 1]},
    )

    assert response.status_code == 422


def test_excessive_rows_return_422():
    too_many_rows = {"records": [{"value": index} for index in range(2_001)]}
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": too_many_rows,
            "current_data": too_many_rows,
        },
    )

    assert response.status_code == 422


def test_excessive_features_return_422():
    too_many_features = {"records": {
        f"feature_{index}": index for index in range(51)
    }}
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": {"records": [too_many_features]},
            "current_data": {"records": [too_many_features]},
        },
    )

    assert response.status_code == 422


def test_invalid_cell_values_return_422():
    invalid_data = {"records": [{"value": {"nested": "object"}}]}
    response = client.post(
        "/api/v1/monitoring/drift",
        json={
            "reference_data": invalid_data,
            "current_data": invalid_data,
        },
    )

    assert response.status_code == 422
