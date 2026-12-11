import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from app.automl.optimization_service import (
    optimize_random_forest
)


@pytest.fixture
def sample_preprocessor():

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )


def test_classification_optimization(sample_preprocessor):

    X = pd.DataFrame({
        "feature": np.arange(1, 21)
    })

    y = pd.Series(
        [0] * 10 + [1] * 10
    )

    result = optimize_random_forest(
        X,
        y,
        sample_preprocessor,
        "classification",
        n_trials=2
    )

    assert result["task_type"] == "classification"
    assert result["model_name"] == "Random Forest"
    assert result["total_trials"] == 2
    assert 0 <= result["best_cv_score"] <= 1
    assert "n_estimators" in result["best_parameters"]


def test_regression_optimization(sample_preprocessor):

    X = pd.DataFrame({
        "feature": np.arange(1, 21)
    })

    y = pd.Series(
        np.arange(100, 2100, 100)
    )

    result = optimize_random_forest(
        X,
        y,
        sample_preprocessor,
        "regression",
        n_trials=2
    )

    assert result["task_type"] == "regression"
    assert result["model_name"] == "Random Forest"
    assert result["total_trials"] == 2
    assert result["best_cv_score"] >= 0
    assert "n_estimators" in result["best_parameters"]


def test_invalid_task_type(sample_preprocessor):

    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(ValueError, match="Unsupported task type"):

        optimize_random_forest(
            X,
            y,
            sample_preprocessor,
            "invalid",
            n_trials=2
        )


def test_mismatched_data(sample_preprocessor):

    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = pd.Series([0, 1])

    with pytest.raises(
        ValueError,
        match="Training feature and target sizes do not match"
    ):

        optimize_random_forest(
            X,
            y,
            sample_preprocessor,
            "classification",
            n_trials=2
        )