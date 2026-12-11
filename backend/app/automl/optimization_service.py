import optuna

from sklearn.base import clone

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    cross_val_score
)

from sklearn.pipeline import Pipeline


def optimize_random_forest(
    X_train,
    y_train,
    preprocessor,
    task_type: str,
    n_trials: int = 20,
    random_state: int = 42
):

    if task_type not in {
        "classification",
        "regression"
    }:
        raise ValueError("Unsupported task type")

    if len(X_train) < 2:
        raise ValueError("Insufficient training samples")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training feature and target sizes do not match"
        )

    if n_trials < 1:
        raise ValueError("n_trials must be positive")

    if task_type == "classification":

        class_counts = y_train.value_counts()

        minimum_class_count = int(
            class_counts.min()
        )

        if minimum_class_count < 2:
            raise ValueError(
                "Each class needs at least 2 samples for cross-validation"
            )

        n_splits = min(5, minimum_class_count)

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

        scoring = "f1_weighted"

        model_class = RandomForestClassifier

    else:

        n_splits = min(5, len(y_train))

        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

        scoring = "neg_root_mean_squared_error"

        model_class = RandomForestRegressor

    def objective(trial):

        parameters = {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                50,
                300
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                2,
                20
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                2,
                10
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                1,
                5
            ),

            "random_state": random_state,

            "n_jobs": -1
        }

        model = model_class(**parameters)

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    clone(preprocessor)
                ),
                (
                    "model",
                    model
                )
            ]
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        return float(scores.mean())

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(
        objective,
        n_trials=n_trials
    )

    best_score = study.best_value

    if task_type == "regression":
        best_score = -best_score

    return {
        "task_type": task_type,
        "model_name": "Random Forest",
        "best_parameters": study.best_params,
        "best_cv_score": float(best_score),
        "total_trials": len(study.trials)
    }