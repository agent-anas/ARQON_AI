import logging

from langchain_ollama import ChatOllama

from app.agents.state import AgentState
from app.schemas.experiment import ExperimentPlan

from app.services.experiment_validation_service import (
    validate_experiment_plan
)


logger = logging.getLogger("ARQON_AI")


# ARQON STRATOS - Experiment Planner Agent

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    format="json"
)


def experiment_planner_agent(
    state: AgentState
) -> dict:

    try:

        profile = state["dataset_profile"]

        task_type = state["task_type"]

        target_column = state["target_column"]

        dataset_analysis = state["dataset_analysis"]

        training_rows = state.get("training_rows")

        class_counts = state.get("class_counts")

        if task_type not in {
            "classification",
            "regression"
        }:
            raise ValueError(
                "A valid task type is required"
            )

        if not target_column:
            raise ValueError(
                "Target column is required"
            )

        if training_rows is None:
            raise ValueError(
                "Training row count is required"
            )

        if task_type == "classification":

            allowed_models = [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "Gradient Boosting"
            ]

            allowed_metrics = [
                "accuracy",
                "f1_weighted"
            ]

            primary_metric = "f1_weighted"

        else:

            allowed_models = [
                "Decision Tree",
                "Random Forest",
                "Gradient Boosting",
                "Linear Regression"
            ]

            allowed_metrics = [
                "rmse",
                "mae",
                "r2"
            ]

            primary_metric = "rmse"

        prompt = f"""
You are ARQON STRATOS,
the Experiment Planner Agent of ARQON AI.

Generate one complete machine learning experiment plan.

DATASET PROFILE:
{profile}

DATASET ANALYSIS:
{dataset_analysis}

TARGET COLUMN:
{target_column}

TASK TYPE:
{task_type}

TRAINING ROWS:
{training_rows}

ALLOWED MODELS:
{allowed_models}

ALLOWED METRICS:
{allowed_metrics}

REQUIREMENTS:

1. Use exactly this task type: {task_type}.
2. Select at least one allowed model.
3. Select only models from the allowed model list.
4. Use this primary metric: {primary_metric}.
5. Select cross-validation folds between 2 and 5.
6. Use optimization_trials between 1 and 20.
7. Set optimization_required to true.
8. Provide meaningful technical reasoning.
9. Never return empty strings.
10. Never return empty candidate_models.
11. Never return a JSON template.
12. Return one complete JSON object.
13. Do not include Markdown code fences.

REQUIRED JSON STRUCTURE:

{{
    "task_type": "{task_type}",
    "candidate_models": ["Random Forest"],
    "primary_metric": "{primary_metric}",
    "cross_validation_folds": 5,
    "optimization_required": true,
    "optimization_trials": 10,
    "reasoning": "Explain why the selected models and evaluation metric suit this task."
}}
"""

        response = llm.invoke(prompt)

        # Pydantic structural validation
        plan = ExperimentPlan.model_validate_json(
            response.content
        )

        # Python semantic validation
        validation = validate_experiment_plan(
            plan=plan,
            actual_task_type=task_type,
            training_rows=training_rows,
            class_counts=class_counts
        )

        if not validation["is_valid"]:

            return {
                "experiment_plan": plan.model_dump(),
                "plan_validation": validation,
                "agent_messages": [
                    "ARQON STRATOS generated an invalid experiment plan."
                ],
                "error": "Experiment plan validation failed"
            }

        return {
            "experiment_plan": plan.model_dump(),
            "plan_validation": validation,
            "agent_messages": [
                "ARQON STRATOS generated and validated an experiment plan."
            ],
            "error": None
        }

    except Exception:

        logger.exception(
            "ARQON STRATOS experiment planning failed"
        )

        return {
            "experiment_plan": None,
            "plan_validation": {
                "is_valid": False,
                "errors": [
                    "Experiment plan generation or validation failed"
                ],
                "validated_task_type": None
            },
            "agent_messages": [
                "ARQON STRATOS experiment planning failed."
            ],
            "error": "Experiment planning failed"
        }