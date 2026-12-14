import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)


TREE_MODELS = (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    DecisionTreeClassifier,
    DecisionTreeRegressor
)


LINEAR_MODELS = (
    LogisticRegression,
    LinearRegression
)


def explain_model(
    model,
    X_background,
    X_explain,
    feature_names
):

    if len(X_background) == 0:
        raise ValueError("Background dataset is empty")

    if len(X_explain) == 0:
        raise ValueError("Explanation dataset is empty")

    if X_background.shape[1] != len(feature_names):
        raise ValueError("Feature names do not match input columns")

    if X_explain.shape[1] != len(feature_names):
        raise ValueError("Feature names do not match input columns")

    background = pd.DataFrame(
        X_background,
        columns=feature_names
    )

    explain_data = pd.DataFrame(
        X_explain,
        columns=feature_names
    )

    if isinstance(model, TREE_MODELS):

        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(
            explain_data
        )

        base_values = explainer.expected_value

    elif isinstance(model, LINEAR_MODELS):

        explainer = shap.LinearExplainer(
            model,
            background
        )

        shap_values = explainer.shap_values(
            explain_data
        )

        base_values = explainer.expected_value

    else:

        raise ValueError(
            "Unsupported model type for SHAP explanation"
        )

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        global_importance = np.abs(
            shap_array
        ).mean(axis=(0, 2))

    else:
        global_importance = np.abs(
            shap_array
        ).mean(axis=0)

    feature_importance = {
        feature: float(importance)
        for feature, importance in zip(
            feature_names,
            global_importance
        )
    }

    feature_importance = dict(
        sorted(
            feature_importance.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    return {
        "feature_importance": feature_importance,
        "shap_values": shap_values,
        "base_values": base_values,
        "feature_names": feature_names
    }