from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agents.state import AgentState
from agents.router import router_node
from agents.retrieval import retrieval_node
from agents.generator import generator_node
from agents.evaluator import evaluator_node
from agents.clarification import clarification_node


def _router_edge(state: AgentState) -> str:
    intent = state.get("intent") or "answer"
    return "clarification" if intent == "clarify" else "retrieval"


def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("generator", generator_node)
    builder.add_node("evaluator", evaluator_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", _router_edge, ["clarification", "retrieval"])
    builder.add_edge("clarification", END)
    builder.add_edge("retrieval", "generator")
    builder.add_edge("generator", "evaluator")
    builder.add_edge("evaluator", END)

    return builder


def get_agent_graph():
    """Return compiled graph with optional in-memory checkpointer."""
    return build_graph().compile(checkpointer=MemorySaver())
