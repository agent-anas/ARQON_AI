from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState

from app.agents.dataset_analyst import (
    dataset_analyst_agent
)

from app.agents.experiment_planner import (
    experiment_planner_agent
)


# ARQON AI Multi-Agent Workflow

def build_agent_workflow():

    # Initialize workflow
    workflow = StateGraph(AgentState)

    # Register ARQON SPECTRA - Dataset Analyst Agent
    workflow.add_node(
        "spectra",
        dataset_analyst_agent
    )

    # Register ARQON STRATOS - Experiment Planner Agent
    workflow.add_node(
        "stratos",
        experiment_planner_agent
    )

    # Workflow entry
    workflow.add_edge(
        START,
        "spectra"
    )

    # SPECTRA -> STRATOS
    workflow.add_edge(
        "spectra",
        "stratos"
    )

    # Workflow exit
    workflow.add_edge(
        "stratos",
        END
    )

    # Compile workflow
    app = workflow.compile()

    return app