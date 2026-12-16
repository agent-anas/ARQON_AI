from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import datasets as datasets_api
from app.database.session import get_db
from app.main import app
from app.models.dataset import Dataset


@pytest.fixture
def catalog_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Dataset.__table__.create(engine)

    def override_get_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client, engine
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _dataset(dataset_id: int, created_at: datetime) -> Dataset:
    return Dataset(
        id=dataset_id,
        filename=f"stored-{dataset_id}.csv",
        original_filename=f"dataset-{dataset_id}.csv",
        file_path=f"C:\\private\\uploads\\stored-{dataset_id}.csv",
        file_format="csv",
        file_size_bytes=100 + dataset_id,
        status="uploaded",
        created_at=created_at,
    )


def test_dataset_catalog_returns_persisted_metadata_without_file_path(
    catalog_client,
):
    client, engine = catalog_client
    with Session(engine) as session:
        session.add(_dataset(1, datetime(2026, 12, 1, tzinfo=timezone.utc)))
        session.commit()

    response = client.get("/api/v1/datasets")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": 1,
            "filename": "stored-1.csv",
            "original_filename": "dataset-1.csv",
            "file_format": "csv",
            "file_size_bytes": 101,
            "status": "uploaded",
            "created_at": "2026-12-01T00:00:00",
        }
    ]
    assert "file_path" not in response.text
    assert "C:\\private" not in response.text


def test_dataset_catalog_returns_empty_list(catalog_client):
    client, _ = catalog_client

    response = client.get("/api/v1/datasets")

    assert response.status_code == 200
    assert response.json() == []


def test_dataset_catalog_orders_newest_first_and_applies_pagination(
    catalog_client,
):
    client, engine = catalog_client
    with Session(engine) as session:
        session.add_all(
            [
                _dataset(1, datetime(2026, 12, 1, tzinfo=timezone.utc)),
                _dataset(2, datetime(2026, 12, 2, tzinfo=timezone.utc)),
                _dataset(3, datetime(2026, 12, 3, tzinfo=timezone.utc)),
                _dataset(4, datetime(2026, 12, 3, tzinfo=timezone.utc)),
            ]
        )
        session.commit()

    full_catalog = client.get("/api/v1/datasets?limit=4").json()
    page = client.get("/api/v1/datasets?limit=2&offset=1").json()

    assert [dataset["id"] for dataset in full_catalog] == [4, 3, 2, 1]
    assert [dataset["id"] for dataset in page] == [3, 2]


@pytest.mark.parametrize(
    "query",
    ["?limit=0", "?limit=101", "?offset=-1"],
)
def test_dataset_catalog_rejects_invalid_pagination(catalog_client, query):
    client, _ = catalog_client

    response = client.get(f"/api/v1/datasets{query}")

    assert response.status_code == 422


def test_profile_endpoint_returns_the_requested_dataset_profile_and_metadata(
    catalog_client,
    monkeypatch,
):
    client, engine = catalog_client
    with Session(engine) as session:
        session.add_all(
            [
                _dataset(10, datetime(2026, 12, 10, tzinfo=timezone.utc)),
                _dataset(11, datetime(2026, 12, 11, tzinfo=timezone.utc)),
            ]
        )
        session.commit()

    profile_rows = {
        "stored-10.csv": 10,
        "stored-11.csv": 20,
    }

    def profile_dataset(file_path):
        rows = profile_rows[file_path.split("\\")[-1]]
        return {
            "total_rows": rows,
            "total_columns": 1,
            "total_missing_values": 0,
            "duplicate_rows": 0,
            "columns": {},
        }

    monkeypatch.setattr(datasets_api, "profile_dataset", profile_dataset)

    first = client.get("/api/v1/datasets/10/profile")
    second = client.get("/api/v1/datasets/11/profile")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["dataset_id"] == 10
    assert first.json()["profiling"]["total_rows"] == 10
    assert first.json()["original_filename"] == "dataset-10.csv"
    assert first.json()["file_format"] == "csv"
    assert first.json()["file_size_bytes"] == 110
    assert second.json()["dataset_id"] == 11
    assert second.json()["profiling"]["total_rows"] == 20
    assert "file_path" not in first.json()


def test_profile_endpoint_returns_not_found_for_missing_dataset_id(
    catalog_client,
):
    client, _ = catalog_client

    response = client.get("/api/v1/datasets/999/profile")

    assert response.status_code == 404
    assert response.json()["detail"] == "Dataset not found"
