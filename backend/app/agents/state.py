from typing import Any, TypedDict, Optional

from app.schemas.experiment_recommendation import (
    ExperimentHistoryAnalysis,
    RecommendationResult,
)


class AgentState(TypedDict):

    # Dataset information
    dataset_id: int
    dataset_profile: dict
    data_quality: dict

    # ML task information
    target_column: Optional[str]
    task_type: Optional[str]

    # Dataset analysis
    dataset_analysis: Optional[str]

    # Experiment planning
    experiment_plan: Optional[dict]
    plan_validation: Optional[dict]

    # Cross-validation information
    training_rows: Optional[int]
    class_counts: Optional[dict]

    # Approval control
    approval_status: Optional[str]

    # Execution results
    execution_result: Optional[dict]

    # Workflow monitoring
    agent_messages: list[str]
    error: Optional[str]


class MonitoringAgentState(TypedDict, total=False):

    reference_data: Any
    current_data: Any
    y_true: Any
    y_pred: Any
    task_type: Optional[str]
    baseline_metrics: Optional[dict]
    baseline_task_type: Optional[str]

    monitoring_report: Optional[dict]
    monitoring_summary: Optional[dict]
    monitoring_status: Optional[str]
    agent_messages: list[str]
    error: Optional[str]


class ExperimentMemoryAgentState(TypedDict, total=False):

    experiment_analysis: ExperimentHistoryAnalysis | dict[str, Any]
    recommendation_result: RecommendationResult | dict[str, Any]

    archive_explanation: dict[str, Any] | None
    archive_status: str
    agent_messages: list[str]
    error: str | None