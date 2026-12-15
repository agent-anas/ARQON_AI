import json
from datetime import datetime, timezone
from types import SimpleNamespace

from app.agents import experiment_memory_agent as archive
from app.schemas.experiment_recommendation import (
    ExperimentHistory,
    ExperimentRunRecord,
    METRIC_DIRECTIONS,
)
from app.services.aei_recommendation_service import (
    rank_experiment_candidates,
)
from app.services.experiment_analysis_service import (
    analyze_experiment_history,
)
from app.workflows.experiment_memory_workflow import (
    build_experiment_memory_workflow,
)


def make_record(run_id, score, runtime, trials):
    return ExperimentRunRecord(
        run_id=run_id,
        experiment_id="experiment-1",
        status="FINISHED",
        task_type="classification",
        objective_metric="f1_weighted",
        objective_direction=METRIC_DIRECTIONS["classification"]["f1_weighted"],
        metric_source="training_cv",
        cv_folds=5,
        random_seed=42,
        dataset_signature="private-dataset-signature",
        model_name="Random Forest",
        configuration_id=f"config-{run_id}",
        metrics={"f1_weighted": score},
        started_at=datetime.fromtimestamp(1_700_000_000, timezone.utc),
        runtime_seconds=runtime,
        trial_count=trials,
    )


def make_analysis(records=None):
    records = list(records or [])
    history = ExperimentHistory(
        eligible_runs=records,
        retrieved_run_count=len(records),
        excluded_run_count=0,
        exclusion_reasons={},
        run_status_counts={"FINISHED": len(records)} if records else {},
    )
    return analyze_experiment_history(history)


def make_ranked():
    analysis = make_analysis([
        make_record("private-run-alpha", 0.9, 10.0, 5),
        make_record("private-run-beta", 0.8, 20.0, 10),
    ])
    result = rank_experiment_candidates(
        analysis,
        {
            "task_type": "classification",
            "objective_metric": "f1_weighted",
        },
    )
    return analysis, result


def llm_response(count):
    return json.dumps({
        "summary": "The fixed Python ranking is summarized here.",
        "candidate_explanations": [
            {
                "candidate_index": index,
                "explanation": f"Candidate {index} reflects its supplied evidence.",
            }
            for index in range(1, count + 1)
        ],
    })


def test_agent_explains_without_changing_python_rankings_or_prompting_raw_data(
    monkeypatch,
):
    analysis, result = make_ranked()
    original_result = result.model_dump(mode="json")
    prompts = []

    class MockLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(content=llm_response(2))

    monkeypatch.setattr(archive, "llm", MockLLM())
    state = {
        "experiment_analysis": analysis,
        "recommendation_result": result,
    }

    output = archive.experiment_memory_agent(state)

    assert output["archive_status"] == "completed"
    assert output["archive_explanation"]["explanation_source"] == "ollama"
    assert [item["run_id"] for item in (
        output["archive_explanation"]["candidate_explanations"]
    )] == ["private-run-alpha", "private-run-beta"]
    assert [item["rank"] for item in (
        output["archive_explanation"]["candidate_explanations"]
    )] == [1, 2]
    assert [item["pareto_front"] for item in (
        output["archive_explanation"]["candidate_explanations"]
    )] == [1, 2]
    assert "private-run-alpha" not in prompts[0]
    assert "private-dataset-signature" not in prompts[0]
    assert "configuration_id" not in prompts[0]
    assert "dataset rows" not in prompts[0]
    assert result.model_dump(mode="json") == original_result
    assert "recommendation_result" not in output


def test_reordered_llm_output_uses_safe_fallback_and_preserves_order(monkeypatch):
    analysis, result = make_ranked()

    class ReorderingLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content=json.dumps({
                "summary": "Reordered output.",
                "candidate_explanations": [
                    {"candidate_index": 2, "explanation": "Second."},
                    {"candidate_index": 1, "explanation": "First."},
                ],
            }))

    monkeypatch.setattr(archive, "llm", ReorderingLLM())

    output = archive.experiment_memory_agent({
        "experiment_analysis": analysis,
        "recommendation_result": result,
    })

    explanations = output["archive_explanation"]["candidate_explanations"]
    assert output["archive_status"] == "completed_fallback"
    assert output["archive_explanation"]["explanation_source"] == (
        "deterministic_fallback"
    )
    assert [item["run_id"] for item in explanations] == [
        "private-run-alpha",
        "private-run-beta",
    ]
    assert [item["candidate_index"] for item in explanations] == [1, 2]


def test_ollama_failure_preserves_recommendations(monkeypatch):
    analysis, result = make_ranked()
    original_result = result.model_dump(mode="json")

    class UnavailableLLM:
        def invoke(self, prompt):
            raise ConnectionError("Ollama is unavailable")

    monkeypatch.setattr(archive, "llm", UnavailableLLM())

    output = archive.experiment_memory_agent({
        "experiment_analysis": analysis,
        "recommendation_result": result,
    })

    assert output["archive_status"] == "completed_fallback"
    assert output["error"] is None
    assert [item["rank"] for item in (
        output["archive_explanation"]["candidate_explanations"]
    )] == [1, 2]
    assert result.model_dump(mode="json") == original_result


def test_invalid_evidence_does_not_invoke_llm(monkeypatch):
    called = False

    class UnexpectedLLM:
        def invoke(self, prompt):
            nonlocal called
            called = True
            raise AssertionError("LLM must not receive invalid evidence")

    monkeypatch.setattr(archive, "llm", UnexpectedLLM())

    output = archive.experiment_memory_agent({
        "experiment_analysis": {},
        "recommendation_result": {},
    })

    assert output["archive_status"] == "failed"
    assert output["error"] == (
        "Invalid experiment analysis or recommendation result"
    )
    assert not called


def test_cold_start_template_explanation_has_no_historical_score(monkeypatch):
    analysis = make_analysis()
    result = rank_experiment_candidates(
        analysis,
        {
            "task_type": "classification",
            "objective_metric": "f1_weighted",
            "approved_template_catalog": {
                "catalog_id": "approved-catalog-v1",
                "catalog_version": "1",
                "approval_status": "approved",
                "templates": [
                    {
                        "template_id": "random-forest-template",
                        "task_type": "classification",
                        "model_name": "Random Forest",
                        "configuration_id": "rf-config-v1",
                        "configuration": {"n_estimators": 100},
                    }
                ],
            },
        },
    )
    prompts = []

    class MockLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(content=llm_response(1))

    monkeypatch.setattr(archive, "llm", MockLLM())

    output = archive.experiment_memory_agent({
        "experiment_analysis": analysis,
        "recommendation_result": result,
    })

    candidate = output["archive_explanation"]["candidate_explanations"][0]
    assert output["archive_status"] == "completed"
    assert candidate["source"] == "approved_template"
    assert candidate["rank"] is None
    assert candidate["pareto_front"] is None
    assert "training_cv_score" not in candidate
    assert "100" not in prompts[0]
    assert "n_estimators" not in prompts[0]
    assert "private-dataset-signature" not in prompts[0]


def test_isolated_langgraph_workflow_preserves_ranking(monkeypatch):
    analysis, result = make_ranked()
    original_result = result.model_dump(mode="json")

    class MockLLM:
        def invoke(self, prompt):
            return SimpleNamespace(content=llm_response(2))

    monkeypatch.setattr(archive, "llm", MockLLM())

    output = build_experiment_memory_workflow().invoke({
        "experiment_analysis": analysis.model_dump(mode="json"),
        "recommendation_result": result.model_dump(mode="json"),
    })

    assert output["archive_status"] == "completed"
    assert output["recommendation_result"] == original_result
    assert [item["rank"] for item in (
        output["archive_explanation"]["candidate_explanations"]
    )] == [1, 2]
