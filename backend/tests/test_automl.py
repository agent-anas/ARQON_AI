import numpy as np
import pandas as pd
import pytest

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.tree import DecisionTreeClassifier

from app.automl import training_service
from app.automl.training_service import (
    _candidate_models,
    _cross_validation_splitter,
    train_and_evaluate_models,
)


class ConstantClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, model_name, prediction=0):
        self.model_name = model_name
        self.prediction = prediction

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.prediction)


class ConstantRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, model_name, prediction=0.0):
        self.model_name = model_name
        self.prediction = prediction

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.prediction, dtype=float)


class FinalFitFailureClassifier(ConstantClassifier):
    def fit(self, X, y):
        raise ValueError("sensitive underlying detail")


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

    assert len(result["trained_models"]) == 1
    assert len(result["results"]) == 1

    assert result["best_model"] is not None

    assert result["best_metric"] == "f1_score"
    assert result["best_cv_score"] is not None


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

    assert len(result["trained_models"]) == 1
    assert len(result["results"]) == 1

    assert result["best_model"] is not None

    assert result["best_metric"] == "rmse"
    assert result["best_cv_score"] is not None


def test_invalid_task_type():

    with pytest.raises(ValueError, match="Unsupported task type"):

        train_and_evaluate_models(
            np.array([[1], [2]]),
            np.array([[3]]),
            np.array([0, 1]),
            np.array([1]),
            "invalid"
        )


def test_classification_selection_uses_weighted_f1_and_training_rows(
    monkeypatch,
):
    X_train = np.arange(12).reshape(-1, 1)
    X_test = np.array([[1000], [1001]])
    y_train = np.array([0] * 8 + [1] * 4)
    y_test = np.array([1, 1])
    selection_calls = []
    holdout_predictions = []
    final_fit_calls = []
    events = []

    class RecordingClassifier(ConstantClassifier):
        def fit(self, X, y):
            final_fit_calls.append(self.model_name)
            return super().fit(X, y)

        def predict(self, X):
            holdout_predictions.append(np.asarray(X).copy())
            events.append("holdout_evaluation")
            return super().predict(X)

    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "lower-score": RecordingClassifier("lower-score", 0),
            "higher-score": RecordingClassifier("higher-score", 1),
        },
    )

    def fake_cross_val_score(estimator, X, y, **kwargs):
        events.append(f"selection:{estimator.model_name}")
        selection_calls.append((np.asarray(X).copy(), np.asarray(y).copy()))
        assert kwargs["scoring"] == "f1_weighted"
        return (
            np.array([0.6, 0.6])
            if estimator.model_name == "lower-score"
            else np.array([0.9, 0.9])
        )

    monkeypatch.setattr(training_service, "cross_val_score", fake_cross_val_score)
    result = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        "classification",
    )

    assert result["best_model_name"] == "higher-score"
    assert result["best_cv_score"] == pytest.approx(0.9)
    assert list(result["results"]) == ["higher-score"]
    assert final_fit_calls == ["higher-score"]
    assert list(result["trained_models"]) == ["higher-score"]
    assert len(selection_calls) == 2
    assert all(np.array_equal(features, X_train) for features, _ in selection_calls)
    assert all(np.array_equal(targets, y_train) for _, targets in selection_calls)
    assert len(holdout_predictions) == 1
    assert np.array_equal(holdout_predictions[0], X_test)
    assert events[:2] == [
        "selection:lower-score",
        "selection:higher-score",
    ]
    assert events[-1] == "holdout_evaluation"


def test_regression_selection_uses_rmse(monkeypatch):
    X_train = np.arange(12).reshape(-1, 1)
    X_test = np.array([[1000], [1001]])
    y_train = np.arange(12, dtype=float)
    y_test = np.array([10.0, 11.0])
    seen_scoring = []

    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "higher-error": ConstantRegressor("higher-error"),
            "lower-error": ConstantRegressor("lower-error"),
        },
    )

    def fake_cross_val_score(estimator, X, y, **kwargs):
        seen_scoring.append(kwargs["scoring"])
        return (
            np.array([-4.0, -4.0])
            if estimator.model_name == "higher-error"
            else np.array([-1.0, -1.0])
        )

    monkeypatch.setattr(training_service, "cross_val_score", fake_cross_val_score)
    result = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        "regression",
    )

    assert result["best_model_name"] == "lower-error"
    assert result["best_cv_score"] == pytest.approx(1.0)
    assert seen_scoring == ["neg_root_mean_squared_error"] * 2


def test_preprocessor_is_refit_inside_each_cv_fold(monkeypatch):
    class RecordingTransformer(BaseEstimator):
        fitted_rows = []

        def fit(self, X, y=None):
            type(self).fitted_rows.append(tuple(np.asarray(X)[:, 0]))
            return self

        def transform(self, X):
            return np.asarray(X)

    X_train = pd.DataFrame({"value": np.arange(18, dtype=float)})
    X_test = pd.DataFrame({"value": [1000.0, 1001.0]})
    y_train = np.array([0, 1] * 9)
    y_test = np.array([0, 1])
    RecordingTransformer.fitted_rows = []
    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "tree": DecisionTreeClassifier(random_state=random_state),
        },
    )

    result = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        "classification",
        cv_folds=3,
        preprocessor=RecordingTransformer(),
    )

    fold_fits = RecordingTransformer.fitted_rows[:-1]
    final_fit = RecordingTransformer.fitted_rows[-1]
    assert len(fold_fits) == 3
    assert all(len(rows) == 12 for rows in fold_fits)
    assert all(max(rows) < 1000 for rows in RecordingTransformer.fitted_rows)
    assert set(final_fit) == set(X_train["value"])
    assert isinstance(result["best_model"], training_service.Pipeline)


def test_cross_validation_splits_are_seeded_and_task_appropriate():
    X = np.arange(24).reshape(-1, 1)
    classification_y = np.array([0, 1] * 12)

    def classification_splits(seed):
        splitter = _cross_validation_splitter(
            "classification",
            classification_y,
            4,
            seed,
        )
        return [
            (train.tolist(), validation.tolist())
            for train, validation in splitter.split(X, classification_y)
        ]

    assert classification_splits(13) == classification_splits(13)
    assert classification_splits(13) != classification_splits(21)
    assert isinstance(
        _cross_validation_splitter(
            "classification",
            classification_y,
            4,
            13,
        ),
        training_service.StratifiedKFold,
    )
    assert isinstance(
        _cross_validation_splitter(
            "regression",
            np.arange(24),
            4,
            13,
        ),
        training_service.KFold,
    )


def test_candidate_failure_does_not_abort_remaining_models(monkeypatch):
    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "broken": ConstantClassifier("broken"),
            "working": ConstantClassifier("working"),
        },
    )

    def fake_cross_val_score(estimator, X, y, **kwargs):
        if estimator.model_name == "broken":
            raise ValueError("sensitive underlying detail")
        return np.array([0.8, 0.8])

    monkeypatch.setattr(training_service, "cross_val_score", fake_cross_val_score)
    result = train_and_evaluate_models(
        np.arange(12).reshape(-1, 1),
        np.array([[100]]),
        np.array([0] * 6 + [1] * 6),
        np.array([1]),
        "classification",
    )

    assert result["best_model_name"] == "working"
    assert result["failed_models"] == {
        "broken": "cross_validation_failed:ValueError",
    }


def test_final_fit_failure_does_not_abort_remaining_models(monkeypatch):
    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "higher-cv-but-fit-fails": FinalFitFailureClassifier(
                "higher-cv-but-fit-fails",
            ),
            "lower-cv-but-fits": ConstantClassifier("lower-cv-but-fits"),
        },
    )
    monkeypatch.setattr(
        training_service,
        "cross_val_score",
        lambda estimator, *args, **kwargs: (
            np.array([0.9, 0.9])
            if estimator.model_name == "higher-cv-but-fit-fails"
            else np.array([0.8, 0.8])
        ),
    )

    result = train_and_evaluate_models(
        np.arange(12).reshape(-1, 1),
        np.array([[100]]),
        np.array([0] * 6 + [1] * 6),
        np.array([1]),
        "classification",
    )

    assert result["best_model_name"] == "lower-cv-but-fits"
    assert result["failed_models"] == {
        "higher-cv-but-fit-fails": "final_fit_failed:ValueError",
    }


def test_all_candidate_failures_raise_clear_error(monkeypatch):
    monkeypatch.setattr(
        training_service,
        "_candidate_models",
        lambda task_type, random_state: {
            "broken-a": ConstantClassifier("broken-a"),
            "broken-b": ConstantClassifier("broken-b"),
        },
    )
    monkeypatch.setattr(
        training_service,
        "cross_val_score",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("failure")),
    )

    with pytest.raises(
        RuntimeError,
        match="All candidate models failed during cross-validation",
    ):
        train_and_evaluate_models(
            np.arange(12).reshape(-1, 1),
            np.array([[100]]),
            np.array([0] * 6 + [1] * 6),
            np.array([1]),
            "classification",
        )


def test_supported_model_catalog_is_unchanged():
    assert set(_candidate_models("classification", 42)) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }
    assert set(_candidate_models("regression", 42)) == {
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }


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