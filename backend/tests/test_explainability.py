import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from app.services.explainability_service import explain_model


@pytest.fixture
def classification_data():

    X = pd.DataFrame({
        "age": np.arange(20, 40),
        "salary": np.arange(20000, 40000, 1000)
    })

    y = pd.Series(
        [0] * 10 + [1] * 10
    )

    model = RandomForestClassifier(
        n_estimators=20,
        random_state=42
    )

    model.fit(X, y)

    return X, y, model


@pytest.fixture
def regression_data():

    X = pd.DataFrame({
        "experience": np.arange(1, 21),
        "age": np.arange(20, 40)
    })

    y = pd.Series(
        np.arange(20000, 40000, 1000)
    )

    model = RandomForestRegressor(
        n_estimators=20,
        random_state=42
    )

    model.fit(X, y)

    return X, y, model


def test_classification_explanation(classification_data):

    X, y, model = classification_data

    result = explain_model(
        model,
        X.iloc[:10],
        X.iloc[10:],
        list(X.columns)
    )

    assert "feature_importance" in result
    assert "shap_values" in result
    assert len(result["feature_importance"]) == 2


def test_regression_explanation(regression_data):

    X, y, model = regression_data

    result = explain_model(
        model,
        X.iloc[:10],
        X.iloc[10:],
        list(X.columns)
    )

    assert "feature_importance" in result
    assert len(result["feature_importance"]) == 2


def test_empty_background(classification_data):

    X, y, model = classification_data

    with pytest.raises(ValueError, match="Background dataset is empty"):

        explain_model(
            model,
            X.iloc[:0],
            X.iloc[10:],
            list(X.columns)
        )


def test_empty_explanation_data(classification_data):

    X, y, model = classification_data

    with pytest.raises(ValueError, match="Explanation dataset is empty"):

        explain_model(
            model,
            X.iloc[:10],
            X.iloc[:0],
            list(X.columns)
        )


def test_feature_name_mismatch(classification_data):

    X, y, model = classification_data

    with pytest.raises(ValueError, match="Feature names do not match"):

        explain_model(
            model,
            X.iloc[:10],
            X.iloc[10:],
            ["wrong_feature"]
        )