from typing import Literal

from pydantic import BaseModel, Field


class ExperimentPlan(BaseModel):

    task_type: Literal[
        "classification",
        "regression"
    ]

    candidate_models: list[
        Literal[
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "Linear Regression"
        ]
    ] = Field(min_length=1)

    primary_metric: Literal[
        "accuracy",
        "f1_weighted",
        "rmse",
        "mae",
        "r2"
    ]

    cross_validation_folds: int = Field(
        ge=2,
        le=5
    )

    optimization_required: bool

    optimization_trials: int = Field(
        ge=1,
        le=100
    )

    reasoning: str = Field(
        min_length=20,
        max_length=1000
    )