import numpy as np
import pandas as pd
import pytest

from app.automl.training_service import train_and_evaluate_models


def test_classification_training():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40],
        [5, 50],
        [6, 60],
        [7, 70],
        [8, 80],
        [9, 90],
        [10, 100]
    ])

    y = pd.Series([
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1
    ])

    result = train_and_evaluate_models(
        X[:8],
        X[8:],
        y[:8],
        y[8:],
        "classification"
    )

    assert result["task_type"] == "classification"

    assert len(result["results"]) == 4

    assert result["best_model"] is not None

    assert result["best_metric"] == "f1_score"


def test_regression_training():

    X = np.arange(1, 11).reshape(-1, 1)

    y = pd.Series(
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    )

    result = train_and_evaluate_models(
        X[:8],
        X[8:],
        y[:8],
        y[8:],
        "regression"
    )

    assert result["task_type"] == "regression"

    assert len(result["results"]) == 4

    assert result["best_model"] is not None

    assert result["best_metric"] == "rmse"


def test_invalid_task_type():

    with pytest.raises(ValueError, match="Unsupported task type"):

        train_and_evaluate_models(
            np.array([[1], [2]]),
            np.array([[3]]),
            np.array([0, 1]),
            np.array([1]),
            "invalid"
        )


def test_mismatched_training_data():

    with pytest.raises(
        ValueError,
        match="Training feature and target sizes do not match"
    ):

        train_and_evaluate_models(
            np.array([[1], [2], [3]]),
            np.array([[4]]),
            np.array([0, 1]),
            np.array([1]),
            "classification"
        )