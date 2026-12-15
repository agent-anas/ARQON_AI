import json
import logging
from typing import Any

import pandas as pd
from langchain_ollama import ChatOllama

from app.agents.state import MonitoringAgentState
from app.schemas.monitoring import AegisInterpretation
from app.services.monitoring_service import generate_monitoring_report


logger = logging.getLogger("ARQON_AI")


# ARQON AEGIS - Model Monitoring Agent
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    format="json",
)


def _expected_interpretation(
    monitoring_report: dict[str, Any],
) -> AegisInterpretation:
    return AegisInterpretation(
        drift_assessment=(
            "drift_detected"
            if monitoring_report["drift"]["dataset_drift"]
            else "no_drift_detected"
        ),
        performance_assessment=(
            "performance_available"
            if monitoring_report["performance_available"]
            else "performance_unavailable"
        ),
    )


def _build_summary(
    monitoring_report: dict[str, Any],
    interpretation: AegisInterpretation,
    interpretation_source: str,
) -> dict[str, Any]:
    drift = monitoring_report["drift"]
    drifted_features = drift["drifted_features"]
    warnings = monitoring_report["warnings"]

    if drifted_features:
        drift_warnings = [
            "Statistical drift detected for features: "
            + ", ".join(drifted_features)
            + "."
        ]
        recommendations = [
            "Investigate upstream data changes for the affected features. "
            "Review model performance against ground-truth labels before "
            "deciding on remediation."
        ]
        summary_text = (
            f"Statistical drift was detected in {len(drifted_features)} of "
            f"{drift['total_features']} monitored features."
        )
    else:
        drift_warnings = []
        recommendations = []
        summary_text = (
            f"No statistical drift was detected across "
            f"{drift['total_features']} monitored features."
        )

    if monitoring_report["performance_available"]:
        baseline = monitoring_report["baseline_comparison"]
        if baseline is None:
            performance_warnings = [
                "No baseline metrics were supplied; performance metrics alone "
                "do not establish degradation."
            ]
            recommendations.append(
                "Compare performance metrics with an approved historical "
                "baseline before assessing degradation."
            )
        elif baseline["status"] == "compared":
            performance_warnings = [
                "Baseline differences are descriptive only and do not prove "
                "statistically significant degradation."
            ]
            recommendations.append(
                "Review metric differences using model-specific acceptance "
                "criteria; no default threshold was applied."
            )
        else:
            performance_warnings = [
                baseline["reason"]
                or "Baseline metrics were not compatible with this evaluation."
            ]
            recommendations.append(
                "Provide a baseline with matching task type and metric names "
                "to compare performance."
            )
        summary_text += " Ground-truth performance metrics were calculated."
    else:
        performance_warnings = list(warnings)
        recommendations.append(
            "Collect both ground-truth labels and predictions before "
            "assessing model performance."
        )
        summary_text += " Performance could not be evaluated."

    return {
        "summary": summary_text,
        "drift_warnings": drift_warnings,
        "performance_warnings": performance_warnings,
        "recommendations": recommendations,
        "interpretation": interpretation.model_dump(),
        "interpretation_source": interpretation_source,
    }


def model_monitoring_agent(
    state: MonitoringAgentState,
) -> dict[str, Any]:
    reference_data = state.get("reference_data")
    current_data = state.get("current_data")

    if (
        not isinstance(reference_data, pd.DataFrame)
        or reference_data.empty
        or not isinstance(current_data, pd.DataFrame)
        or current_data.empty
    ):
        return {
            "monitoring_report": None,
            "monitoring_summary": None,
            "monitoring_status": "failed",
            "agent_messages": [
                "ARQON AEGIS requires non-empty reference and current datasets."
            ],
            "error": "Reference and current datasets are required",
        }

    try:
        monitoring_report = generate_monitoring_report(
            reference_data=reference_data,
            current_data=current_data,
            y_true=state.get("y_true"),
            y_pred=state.get("y_pred"),
            task_type=state.get("task_type"),
            baseline_metrics=state.get("baseline_metrics"),
            baseline_task_type=state.get("baseline_task_type"),
        )
    except Exception:
        logger.error("ARQON AEGIS monitoring calculations failed")
        return {
            "monitoring_report": None,
            "monitoring_summary": None,
            "monitoring_status": "failed",
            "agent_messages": [
                "ARQON AEGIS could not complete monitoring calculations."
            ],
            "error": "Monitoring calculations failed",
        }

    expected = _expected_interpretation(monitoring_report)
    interpretation_source = "ollama"

    try:
        prompt = f"""
You are ARQON AEGIS, the Model Monitoring Agent of ARQON AI.

Review only the aggregated monitoring report below and return one JSON object
with exactly these fields:
- drift_assessment: "drift_detected" or "no_drift_detected"
- performance_assessment: "performance_available" or "performance_unavailable"

Do not calculate or restate metrics. Do not invent findings, thresholds,
warnings, or recommendations. Do not request or infer raw data records.

AGGREGATED MONITORING REPORT:
{json.dumps(monitoring_report, allow_nan=False, sort_keys=True)}
"""
        response = llm.invoke(prompt)
        if not isinstance(response.content, str):
            raise ValueError("AEGIS returned a non-text response")

        interpretation = AegisInterpretation.model_validate_json(
            response.content
        )
        if interpretation != expected:
            raise ValueError("AEGIS interpretation did not match report status")
    except Exception:
        logger.warning(
            "ARQON AEGIS interpretation unavailable; using validated report "
            "status instead"
        )
        interpretation = expected
        interpretation_source = "deterministic_fallback"

    return {
        "monitoring_report": monitoring_report,
        "monitoring_summary": _build_summary(
            monitoring_report,
            interpretation,
            interpretation_source,
        ),
        "monitoring_status": "completed",
        "agent_messages": [
            "ARQON AEGIS completed model monitoring."
        ],
        "error": None,
    }
