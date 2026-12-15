from typing import TypedDict, Optional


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