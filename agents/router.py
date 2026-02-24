from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.llm import get_llm

ROUTER_SYSTEM = """You are a query classifier. Given a user question, respond with exactly one word: "answer" or "clarify".
- Use "answer" when the question is clear and can be answered using a knowledge base (e.g. factual questions, summaries).
- Use "clarify" when the question is vague, ambiguous, off-topic, or not a real question (e.g. "hello", "asdf", "what?").
Respond with only the single word, nothing else."""


def router_node(state: AgentState) -> dict:
    """Classify query intent as answer or clarify."""
    query = state.get("query") or ""
    response = get_llm().invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=query),
        ]
    )
    intent = (response.content or "answer").strip().lower()
    if "clarify" in intent:
        intent = "clarify"
    else:
        intent = "answer"
    return {"intent": intent}
