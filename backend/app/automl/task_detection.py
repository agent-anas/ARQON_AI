import pandas as pd


def detect_task_type(
    target: pd.Series,
    task_type: str = "auto"
):

    supported_tasks = {
        "auto",
        "classification",
        "regression"
    }

    if task_type not in supported_tasks:
        raise ValueError("Unsupported task type")

    if target.empty:
        raise ValueError("Target column is empty")

    if target.isna().any():
        raise ValueError("Target contains missing values")

    unique_count = target.nunique()

    if unique_count < 2:
        raise ValueError(
            "Target must contain at least two unique values"
        )

    if task_type != "auto":

        if (
            task_type == "regression"
            and not pd.api.types.is_numeric_dtype(target)
        ):
            raise ValueError(
                "Regression requires a numeric target"
            )

        return task_type

    if not pd.api.types.is_numeric_dtype(target):
        return "classification"

    if (
        pd.api.types.is_integer_dtype(target)
        and unique_count <= 20
    ):
        return "classification"

    return "regression"