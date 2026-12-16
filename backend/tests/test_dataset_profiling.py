import csv
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import datasets as datasets_api
from app.database.session import get_db
from app.main import app
from app.services import profiling_service
from app.services.profiling_service import (
    DatasetProfileLimitExceeded,
    profile_dataset,
)


@pytest.fixture
def uploads_root(tmp_path, monkeypatch):
    root = tmp_path
    uploads = root / "datasets" / "uploads"
    uploads.mkdir(parents=True)
    monkeypatch.setattr(profiling_service, "PROJECT_ROOT", root)
    monkeypatch.delenv(
        profiling_service.PROFILE_MAX_FILE_SIZE_ENV,
        raising=False,
    )
    return root, uploads


def _mock_reported_file_size(monkeypatch, dataset_path, size):
    resolved_path = dataset_path.resolve()
    path_type = type(resolved_path)
    original_stat = path_type.stat

    def stat_with_reported_size(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path == resolved_path:
            return SimpleNamespace(st_mode=result.st_mode, st_size=size)
        return result

    monkeypatch.setattr(path_type, "stat", stat_with_reported_size)


def test_profile_limit_defaults_to_exactly_64_mib(uploads_root, monkeypatch):
    monkeypatch.delenv(
        profiling_service.PROFILE_MAX_FILE_SIZE_ENV,
        raising=False,
    )

    assert profiling_service._profile_size_limit() == 64 * 1024 * 1024


def test_profile_accepts_file_below_default_limit(uploads_root, monkeypatch):
    root, uploads = uploads_root
    dataset = uploads / "below-limit.csv"
    dataset.write_text("value\n1\n", encoding="utf-8")
    default_limit = profiling_service._profile_size_limit()
    _mock_reported_file_size(monkeypatch, dataset, default_limit - 1)

    profile = profile_dataset(str(dataset.relative_to(root)))

    assert profile["total_rows"] == 1


def test_profile_accepts_file_exactly_at_default_limit(uploads_root, monkeypatch):
    root, uploads = uploads_root
    dataset = uploads / "at-limit.csv"
    dataset.write_text("value\n1\n", encoding="utf-8")
    default_limit = profiling_service._profile_size_limit()
    _mock_reported_file_size(monkeypatch, dataset, default_limit)

    profile = profile_dataset(str(dataset.relative_to(root)))

    assert profile["total_rows"] == 1


def test_profile_rejects_file_one_byte_above_default_limit(
    uploads_root,
    monkeypatch,
):
    root, uploads = uploads_root
    dataset = uploads / "above-limit.csv"
    dataset.write_text("value\n1\n", encoding="utf-8")
    default_limit = profiling_service._profile_size_limit()
    _mock_reported_file_size(monkeypatch, dataset, default_limit + 1)
    monkeypatch.setattr(
        profiling_service.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail(
            "oversized dataset must be rejected before parsing"
        ),
    )

    with pytest.raises(
        DatasetProfileLimitExceeded,
        match="64 MiB profiling limit",
    ):
        profile_dataset(str(dataset.relative_to(root)))


def test_profile_computes_missing_duplicates_and_numeric_statistics(
    uploads_root,
):
    root, uploads = uploads_root
    dataset = uploads / "profile.csv"
    dataset.write_text(
        "value,group\n1,a\n2,b\n2,b\n,c\n4,d\n",
        encoding="utf-8",
    )

    profile = profile_dataset(str(dataset.relative_to(root)))

    assert profile["total_rows"] == 5
    assert profile["total_columns"] == 2
    assert profile["total_missing_values"] == 1
    assert profile["duplicate_rows"] == 1
    assert profile["columns"]["value"]["statistics"] == {
        "mean": 2.25,
        "median": 2.0,
        "minimum": 1.0,
        "maximum": 4.0,
    }


def test_profile_rejects_file_over_configured_limit_before_pandas_read(
    uploads_root,
    monkeypatch,
):
    root, uploads = uploads_root
    dataset = uploads / "too-large.csv"
    dataset.write_text("value\n12345\n", encoding="utf-8")
    monkeypatch.setenv(
        profiling_service.PROFILE_MAX_FILE_SIZE_ENV,
        "5",
    )
    monkeypatch.setattr(
        profiling_service.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail(
            "oversized dataset must be rejected before parsing"
        ),
    )

    with pytest.raises(
        DatasetProfileLimitExceeded,
        match="profiling limit",
    ):
        profile_dataset(str(dataset.relative_to(root)))

    assert dataset.exists()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "header row"),
        ("value,group\n", "no data rows"),
        ("value,group\n1,a,extra\n", "same number of fields"),
        ("value,group\n1,\"a\n", "Invalid CSV"),
        ("value,,other\n1,a,b\n", "column names must not be empty"),
        ("value,value\n1,2\n", "column names must be unique"),
    ],
)
def test_profile_rejects_empty_or_invalid_csv(
    uploads_root,
    content,
    message,
):
    root, uploads = uploads_root
    dataset = uploads / "invalid.csv"
    dataset.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        profile_dataset(str(dataset.relative_to(root)))


def test_profile_accepts_bounded_large_csv(uploads_root, monkeypatch):
    root, uploads = uploads_root
    dataset = uploads / "large.csv"
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "value"])
        writer.writerows((index, index * 2) for index in range(5_000))
    monkeypatch.setenv(
        profiling_service.PROFILE_MAX_FILE_SIZE_ENV,
        str(dataset.stat().st_size),
    )

    profile = profile_dataset(str(dataset.relative_to(root)))

    assert profile["total_rows"] == 5_000
    assert profile["columns"]["value"]["statistics"]["mean"] == 4_999.0


def test_profile_rejects_paths_outside_upload_directory(
    uploads_root,
):
    root, _ = uploads_root
    outside = root / "outside.csv"
    outside.write_text("value\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid dataset file path"):
        profile_dataset(str(outside))


def test_profile_limit_is_returned_as_http_413(monkeypatch):
    class FakeDatabase:
        def query(self, model):
            return self

        def filter(self, condition):
            return self

        def first(self):
            return SimpleNamespace(
                id=1,
                file_path="datasets/uploads/large.csv",
                original_filename="large.csv",
            )

    def reject_profile(file_path):
        raise DatasetProfileLimitExceeded(
            "Dataset exceeds the 0 MiB profiling limit."
        )

    monkeypatch.setattr(datasets_api, "profile_dataset", reject_profile)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_db,
        lambda: FakeDatabase(),
    )
    try:
        response = TestClient(app).get("/api/v1/datasets/1/profile")
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Dataset exceeds the 0 MiB profiling limit."
    )


def test_profile_response_model_preserves_optional_statistics(
    monkeypatch,
):
    class FakeDatabase:
        def query(self, model):
            return self

        def filter(self, condition):
            return self

        def first(self):
            return SimpleNamespace(
                id=1,
                file_path="datasets/uploads/profile.csv",
                original_filename="profile.csv",
                file_format="csv",
                file_size_bytes=12,
                status="uploaded",
                created_at="2026-12-16T00:00:00Z",
            )

    monkeypatch.setattr(
        datasets_api,
        "profile_dataset",
        lambda file_path: {
            "total_rows": 2,
            "total_columns": 2,
            "total_missing_values": 0,
            "duplicate_rows": 0,
            "columns": {
                "value": {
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
                "category": {
                    "data_type": "object",
                    "missing_values": 0,
                    "unique_values": 2,
                },
            },
        },
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_db,
        lambda: FakeDatabase(),
    )
    try:
        response = TestClient(app).get("/api/v1/datasets/1/profile")
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 200
    columns = response.json()["profiling"]["columns"]
    assert "statistics" in columns["value"]
    assert "statistics" not in columns["category"]
