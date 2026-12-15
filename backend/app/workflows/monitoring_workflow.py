from langgraph.graph import END, START, StateGraph

from app.agents.model_monitoring_agent import model_monitoring_agent
from app.agents.state import MonitoringAgentState


def build_monitoring_workflow():
    workflow = StateGraph(MonitoringAgentState)

    workflow.add_node(
        "aegis",
        model_monitoring_agent,
    )
    workflow.add_edge(START, "aegis")
    workflow.add_edge("aegis", END)

    return workflow.compile()
