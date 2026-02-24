from typing import TypedDict

from llama_index.core.schema import NodeWithScore


class SourceItem(TypedDict):
    """One source entry produced by the generator (text_preview for API)."""
    text_preview: str


class AgentState(TypedDict, total=False):
    query: str
    intent: str  # "answer" | "clarify"
    clarification_message: str
    context_nodes: list[NodeWithScore]
    context_scores: list[float]
    answer: str
    sources: list[SourceItem]
    confidence: float
    passed_guardrails: bool
    evaluation_failed: bool  # True when evaluator LLM/parsing raised
