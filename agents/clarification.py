from agents.state import AgentState

CLARIFY_MESSAGE = "Your question is unclear or not related to the knowledge base. Please rephrase or ask a specific question about the uploaded documents."


def clarification_node(state: AgentState) -> dict:
    """Return a fixed message asking the user to clarify."""
    return {"clarification_message": CLARIFY_MESSAGE}
