import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.agents import dataset_analyst, experiment_planner
from app.agents import model_monitoring_agent as aegis
from app.workflows.agent_workflow import build_agent_workflow
from app.workflows.monitoring_workflow import build_monitoring_workflow


def monitoring_state():
    return {
        "reference_data": pd.DataFrame({
            "value": np.arange(100),
            "category": ["PRIVATE_RAW_VALUE"] * 100,
        }),
        "current_data": pd.DataFrame({
            "value": np.arange(100) + 100,
            "category": ["PRIVATE_RAW_VALUE"] * 100,
        }),
    }


def test_aegis_success_uses_aggregates_only(monkeypatch):
    prompts = []

    class MockLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(content=json.dumps({
                "drift_assessment": "drift_detected",
                "performance_assessment": "performance_unavailable",
            }))

    monkeypatch.setattr(aegis, "llm", MockLLM())

    result = aegis.model_monitoring_agent(monitoring_state())

    assert result["monitoring_status"] == "completed"
    assert result["monitoring_report"]["drift"]["dataset_drift"] is True
    assert result["monitoring_summary"]["drift_warnings"]
    assert result["monitoring_summary"]["interpretation_source"] == "ollama"
    assert "PRIVATE_RAW_VALUE" not in prompts[0]
    assert result["error"] is None


def test_aegis_monitoring_failure_is_reported_without_raw_details(monkeypatch):
    def fail_monitoring(*args, **kwargs):
        raise RuntimeError("internal implementation detail")

    monkeypatch.setattr(aegis, "generate_monitoring_report", fail_monitoring)
    monkeypatch.setattr(
        aegis,
        "llm",
        SimpleNamespace(invoke=lambda prompt: (_ for _ in ()).throw(
            AssertionError("LLM must not run when monitoring failed")
        )),
    )

    result = aegis.model_monitoring_agent(monitoring_state())

    assert result["monitoring_status"] == "failed"
    assert result["monitoring_report"] is None
    assert result["error"] == "Monitoring calculations failed"
    assert "internal implementation detail" not in str(result)


def test_ollama_unavailable_preserves_monitoring_report(monkeypatch):
    class UnavailableLLM:
        def invoke(self, prompt):
            raise ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(aegis, "llm", UnavailableLLM())

    result = aegis.model_monitoring_agent(monitoring_state())

    assert result["monitoring_status"] == "completed"
    assert result["monitoring_report"] is not None
    assert (
        result["monitoring_summary"]["interpretation_source"]
        == "deterministic_fallback"
    )
    assert result["error"] is None


def test_invalid_llm_interpretation_cannot_change_report_metrics(monkeypatch):
    class InvalidLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content=json.dumps({
                "drift_assessment": "no_drift_detected",
                "performance_assessment": "performance_available",
            }))

    state = monitoring_state()
    state.update({
        "y_true": [0, 1, 1, 0],
        "y_pred": [0, 1, 0, 0],
        "task_type": "classification",
    })
    monkeypatch.setattr(aegis, "llm", InvalidLLM())

    result = aegis.model_monitoring_agent(state)

    assert result["monitoring_status"] == "completed"
    assert result["monitoring_summary"]["interpretation_source"] == (
        "deterministic_fallback"
    )
    assert result["monitoring_report"]["performance"]["metrics"]["accuracy"] == 0.75
    assert result["monitoring_report"]["drift"]["dataset_drift"] is True


def test_monitoring_workflow_rejects_missing_datasets(monkeypatch):
    def fail_llm(prompt):
        raise AssertionError("LLM must not run without datasets")

    monkeypatch.setattr(
        aegis,
        "llm",
        SimpleNamespace(invoke=fail_llm),
    )

    result = build_monitoring_workflow().invoke({})

    assert result["monitoring_status"] == "failed"
    assert result["monitoring_report"] is None


def test_existing_spectra_stratos_workflow_remains_operational(monkeypatch):
    class MockSpectraLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content="Dataset has four rows.")

    class MockStratosLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content=json.dumps({
                "task_type": "classification",
                "candidate_models": ["Random Forest"],
                "primary_metric": "f1_weighted",
                "cross_validation_folds": 2,
                "optimization_required": True,
                "optimization_trials": 5,
                "reasoning": (
                    "Random Forest provides a suitable baseline model."
                ),
            }))

    monkeypatch.setattr(dataset_analyst, "llm", MockSpectraLLM())
    monkeypatch.setattr(experiment_planner, "llm", MockStratosLLM())

    result = build_agent_workflow().invoke({
        "dataset_id": 1,
        "dataset_profile": {
            "total_rows": 4,
            "total_columns": 2,
            "total_missing_values": 0,
            "duplicate_rows": 0,
            "columns": {},
        },
        "data_quality": {
            "completeness_score": 100,
            "uniqueness_score": 100,
            "overall_quality_score": 100,
        },
        "target_column": "target",
        "task_type": "classification",
        "dataset_analysis": None,
        "experiment_plan": None,
        "plan_validation": None,
        "training_rows": 4,
        "class_counts": {0: 2, 1: 2},
        "approval_status": None,
        "execution_result": None,
        "agent_messages": [],
        "error": None,
    })

    assert result["error"] is None
    assert result["experiment_plan"]["task_type"] == "classification"
