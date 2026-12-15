from langgraph.graph import END, START, StateGraph

from app.agents.experiment_memory_agent import experiment_memory_agent
from app.agents.state import ExperimentMemoryAgentState


def build_experiment_memory_workflow():
    workflow = StateGraph(ExperimentMemoryAgentState)
    workflow.add_node("archive", experiment_memory_agent)
    workflow.add_edge(START, "archive")
    workflow.add_edge("archive", END)
    return workflow.compile()
