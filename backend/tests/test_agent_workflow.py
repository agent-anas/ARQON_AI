from types import SimpleNamespace

from app.workflows.agent_workflow import build_agent_workflow

from app.agents import (
    dataset_analyst,
    experiment_planner
)


def create_test_state():

    return {
        "dataset_id": 4,

        "dataset_profile": {
            "total_rows": 4,
            "total_columns": 3,
            "total_missing_values": 1,
            "duplicate_rows": 1,

            "columns": {
                "name": {
                    "data_type": "object",
                    "missing_values": 0,
                    "unique_values": 3
                },
                "age": {
                    "data_type": "float64",
                    "missing_values": 1,
                    "unique_values": 2
                },
                "salary": {
                    "data_type": "int64",
                    "missing_values": 0,
                    "unique_values": 3
                }
            }
        },

        "data_quality": {
            "completeness_score": 91.67,
            "uniqueness_score": 75.0,
            "overall_quality_score": 83.33
        },

        "target_column": "salary",
        "task_type": "classification",

        "dataset_analysis": None,
        "experiment_plan": None,
        "plan_validation": None,

        "training_rows": 4,

        "class_counts": {
            0: 2,
            1: 2
        },

        "approval_status": None,
        "execution_result": None,

        "agent_messages": [],
        "error": None
    }


def test_multi_agent_workflow_execution(monkeypatch):

    class MockSpectraLLM:

        def invoke(self, prompt):

            return SimpleNamespace(
                content="Dataset contains 4 rows and 3 columns."
            )

    class MockStratosLLM:

        def invoke(self, prompt):

            return SimpleNamespace(
                content=(
                    '{"task_type":"classification",'
                    '"candidate_models":["Random Forest"],'
                    '"primary_metric":"f1_weighted",'
                    '"cross_validation_folds":2,'
                    '"optimization_required":true,'
                    '"optimization_trials":5,'
                    '"reasoning":"Random Forest provides a suitable '
                    'baseline for this classification experiment."}'
                )
            )

    monkeypatch.setattr(
        dataset_analyst,
        "llm",
        MockSpectraLLM()
    )

    monkeypatch.setattr(
        experiment_planner,
        "llm",
        MockStratosLLM()
    )

    workflow = build_agent_workflow()

    result = workflow.invoke(
        create_test_state()
    )

    assert result["error"] is None

    assert "4 rows" in result["dataset_analysis"]

    assert (
        result["experiment_plan"]["task_type"]
        == "classification"
    )

    assert (
        result["experiment_plan"]["primary_metric"]
        == "f1_weighted"
    )

    assert result["plan_validation"]["is_valid"] is True


def test_spectra_error_handling(monkeypatch):

    class MockLLM:

        def invoke(self, prompt):

            raise RuntimeError("Test LLM failure")

    monkeypatch.setattr(
        dataset_analyst,
        "llm",
        MockLLM()
    )

    result = dataset_analyst.dataset_analyst_agent(
        create_test_state()
    )

    assert result["error"] == "Test LLM failure"

    assert (
        "ARQON SPECTRA analysis failed."
        in result["agent_messages"]
    )


def test_stratos_error_handling(monkeypatch):

    class MockLLM:

        def invoke(self, prompt):

            raise RuntimeError("Test LLM failure")

    monkeypatch.setattr(
        experiment_planner,
        "llm",
        MockLLM()
    )

    state = create_test_state()

    state["dataset_analysis"] = (
        "Dataset contains 4 rows and 3 columns."
    )

    result = experiment_planner.experiment_planner_agent(
        state
    )

    assert result["error"] == "Experiment planning failed"

    assert result["experiment_plan"] is None

    assert result["plan_validation"]["is_valid"] is False