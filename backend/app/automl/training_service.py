import numpy as np

from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_and_evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type: str
):

    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing data is empty")

    if len(y_train) != len(X_train):
        raise ValueError("Training feature and target sizes do not match")

    if len(y_test) != len(X_test):
        raise ValueError("Testing feature and target sizes do not match")

    if task_type == "classification":

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            )
        }

    else:

        models = {
            "Linear Regression": LinearRegression(),

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),

            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            )
        }

    results = {}

    trained_models = {}

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        if task_type == "classification":

            metrics = {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),

                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),

                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),

                "f1_score": float(
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
                )
            }

        else:

            mse = mean_squared_error(
                y_test,
                predictions
            )

            metrics = {
                "mae": float(
                    mean_absolute_error(y_test, predictions)
                ),

                "rmse": float(
                    np.sqrt(mse)
                ),

                "r2": float(
                    r2_score(y_test, predictions)
                )
            }

        results[model_name] = metrics

        trained_models[model_name] = model

    if task_type == "classification":

        best_model_name = max(
            results,
            key=lambda name: results[name]["f1_score"]
        )

        best_metric = "f1_score"

    else:

        best_model_name = min(
            results,
            key=lambda name: results[name]["rmse"]
        )

        best_metric = "rmse"

    return {
        "task_type": task_type,
        "results": results,
        "trained_models": trained_models,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "best_metric": best_metric,
        "best_score": results[best_model_name][best_metric]
    }