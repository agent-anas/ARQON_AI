from app.schemas.experiment import ExperimentPlan


CLASSIFICATION_MODELS = {
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting"
}

REGRESSION_MODELS = {
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "Linear Regression"
}

CLASSIFICATION_METRICS = {
    "accuracy",
    "f1_weighted"
}

REGRESSION_METRICS = {
    "rmse",
    "mae",
    "r2"
}


def validate_experiment_plan(
    plan: ExperimentPlan,
    actual_task_type: str,
    training_rows: int,
    class_counts: dict = None
):

    errors = []

    if actual_task_type not in {
        "classification",
        "regression"
    }:
        errors.append(
            "Unsupported actual task type"
        )

    if plan.task_type != actual_task_type:
        errors.append(
            "Task type mismatch"
        )

    if actual_task_type == "classification":

        if plan.primary_metric not in CLASSIFICATION_METRICS:
            errors.append(
                "Invalid metric for classification"
            )

        invalid_models = (
            set(plan.candidate_models)
            - CLASSIFICATION_MODELS
        )

        if not class_counts:
            errors.append(
                "Classification class distribution is required"
            )

        elif any(
            not isinstance(count, int) or count < 1
            for count in class_counts.values()
        ):
            errors.append(
                "Invalid class distribution"
            )

        elif sum(class_counts.values()) != training_rows:
            errors.append(
                "Class distribution does not match training rows"
            )

        elif min(class_counts.values()) < plan.cross_validation_folds:
            errors.append(
                "Insufficient samples in minority class for cross-validation"
            )

    elif actual_task_type == "regression":

        if plan.primary_metric not in REGRESSION_METRICS:
            errors.append(
                "Invalid metric for regression"
            )

        invalid_models = (
            set(plan.candidate_models)
            - REGRESSION_MODELS
        )

    else:
        invalid_models = set()

    if invalid_models:
        errors.append(
            f"Invalid models for task: {sorted(invalid_models)}"
        )

    if training_rows < 2:
        errors.append(
            "Insufficient training samples"
        )

    if plan.cross_validation_folds > training_rows:
        errors.append(
            "Cross-validation folds exceed training samples"
        )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "validated_task_type": (
            actual_task_type
            if not errors
            else None
        )
    }