import numpy as np

from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _candidate_models(task_type: str, random_state: int) -> dict:
    if task_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=random_state,
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=random_state,
            ),
        }

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=random_state,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=random_state,
        ),
    }


def _cross_validation_splitter(
    task_type: str,
    y_train,
    cv_folds: int,
    random_state: int,
):
    if task_type == "classification":
        _, class_counts = np.unique(
            np.asarray(y_train),
            return_counts=True,
        )
        if len(class_counts) < 2:
            raise ValueError("Classification requires at least two classes")
        n_splits = min(cv_folds, int(class_counts.min()))
        if n_splits < 2:
            raise ValueError(
                "Each class needs at least two samples for cross-validation"
            )
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        )

    n_splits = min(cv_folds, len(y_train))
    if n_splits < 2:
        raise ValueError("Insufficient training samples for cross-validation")
    return KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def _make_estimator(model, preprocessor):
    if preprocessor is None:
        return clone(model)
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model)),
        ]
    )


def _failure_reason(stage: str, error: Exception) -> str:
    return f"{stage}_failed:{type(error).__name__}"


def _holdout_metrics(y_test, predictions, task_type: str) -> dict:
    if task_type == "classification":
        return {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

    mse = mean_squared_error(y_test, predictions)
    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, predictions)),
    }


def train_and_evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type: str,
    random_state: int = 42,
    cv_folds: int = 5,
    preprocessor=None,
):
    """Select on training-only CV; evaluate only the selected model on holdout.

    When preprocessing is required, pass raw training and test features plus
    the unfitted (or fitted) preprocessor returned by ``preprocess_dataset``.
    Existing callers without a preprocessor continue to use their supplied
    feature matrices directly.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type")
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError("cv_folds must be an integer of at least 2")
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
        or random_state < 0
    ):
        raise ValueError("random_state must be a non-negative integer")
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing data is empty")
    if len(y_train) != len(X_train):
        raise ValueError("Training feature and target sizes do not match")
    if len(y_test) != len(X_test):
        raise ValueError("Testing feature and target sizes do not match")

    cv = _cross_validation_splitter(
        task_type,
        y_train,
        cv_folds,
        random_state,
    )
    scoring = (
        "f1_weighted"
        if task_type == "classification"
        else "neg_root_mean_squared_error"
    )
    selection_metric = "f1_weighted" if task_type == "classification" else "rmse"
    models = _candidate_models(task_type, random_state)
    cv_results = {}
    failed_models = {}

    for model_name, model in models.items():
        try:
            estimator = _make_estimator(model, preprocessor)
            fold_scores = cross_val_score(
                estimator,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                error_score="raise",
            )
            if not np.isfinite(fold_scores).all():
                raise ValueError("non-finite CV score")
            positive_scores = (
                fold_scores
                if task_type == "classification"
                else -fold_scores
            )
            cv_results[model_name] = {
                "selection_metric": selection_metric,
                "fold_scores": [float(score) for score in positive_scores],
                "mean_score": float(np.mean(positive_scores)),
                "std_score": float(np.std(positive_scores)),
            }
        except Exception as exc:
            failed_models[model_name] = _failure_reason(
                "cross_validation",
                exc,
            )

    if not cv_results:
        raise RuntimeError("All candidate models failed during cross-validation")

    ranked_names = sorted(
        cv_results,
        key=lambda name: (
            -cv_results[name]["mean_score"]
            if task_type == "classification"
            else cv_results[name]["mean_score"],
            name,
        ),
    )

    trained_models = {}
    best_model_name = None
    for model_name in ranked_names:
        try:
            estimator = _make_estimator(models[model_name], preprocessor)
            estimator.fit(X_train, y_train)
            trained_models[model_name] = estimator
            best_model_name = model_name
            break
        except Exception as exc:
            failed_models[model_name] = _failure_reason("final_fit", exc)

    if best_model_name is None:
        raise RuntimeError("All candidate models failed during final training")

    best_model = trained_models[best_model_name]
    try:
        predictions = best_model.predict(X_test)
        selected_metrics = _holdout_metrics(
            y_test,
            predictions,
            task_type,
        )
    except Exception as exc:
        raise RuntimeError("Final holdout evaluation failed") from exc

    best_metric = "f1_score" if task_type == "classification" else "rmse"
    return {
        "task_type": task_type,
        "results": {best_model_name: selected_metrics},
        "cv_results": cv_results,
        "failed_models": failed_models,
        "trained_models": trained_models,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_metric": best_metric,
        "best_cv_score": cv_results[best_model_name]["mean_score"],
        "best_score": selected_metrics[best_metric],
    }
