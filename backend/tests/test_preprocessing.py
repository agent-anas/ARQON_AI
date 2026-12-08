import numpy as np
import pandas as pd
import pytest

from app.services import preprocessing_service
from app.services.preprocessing_service import preprocess_dataset


@pytest.fixture
def sample_dataset(tmp_path, monkeypatch):

    project_root = tmp_path

    uploads_directory = (
        project_root / "datasets" / "uploads"
    )

    uploads_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset_path = uploads_directory / "test.csv"

    dataframe = pd.DataFrame({
        "age": [22, 25, 28, 35, 42, 50, 24, 27],
        "salary": [25000, 35000, 45000, 60000, 80000, 95000, 28000, 40000],
        "department": [
            "IT", "HR", "IT", "Finance",
            "IT", "Finance", "IT", "HR"
        ],
        "experience": [1, 3, 5, 10, 15, 20, 2, 4],
        "target": [0, 0, 1, 1, 1, 1, 0, 0]
    })

    dataframe.loc[0, "age"] = np.nan
    dataframe.loc[1, "salary"] = np.nan

    dataframe.to_csv(
        dataset_path,
        index=False
    )

    monkeypatch.setattr(
        preprocessing_service,
        "PROJECT_ROOT",
        project_root
    )

    return "datasets/uploads/test.csv"


def test_train_test_split(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    assert result["train_rows"] == 6
    assert result["test_rows"] == 2


def test_processed_feature_count(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    assert result["train_shape"] == (6, 6)
    assert result["test_shape"] == (2, 6)


def test_no_missing_values_after_preprocessing(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    X_train = result["X_train"]

    X_test = result["X_test"]

    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()

    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray()

    assert np.isnan(X_train).sum() == 0
    assert np.isnan(X_test).sum() == 0


def test_target_not_in_features(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    assert "target" not in result["feature_names"]


def test_preprocessor_is_preserved(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    assert result["preprocessor"] is not None

    assert hasattr(
        result["preprocessor"],
        "transform"
    )


def test_unseen_category(sample_dataset):

    result = preprocess_dataset(
        sample_dataset,
        "target"
    )

    new_data = pd.DataFrame([{
        "age": 29,
        "salary": 50000,
        "department": "Legal",
        "experience": 6
    }])

    transformed = result["preprocessor"].transform(
        new_data
    )

    assert transformed.shape == (1, 6)


def test_invalid_target_column(sample_dataset):

    with pytest.raises(ValueError, match="Target column not found"):

        preprocess_dataset(
            sample_dataset,
            "invalid_target"
        )