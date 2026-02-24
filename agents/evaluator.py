import logging

from pydantic import BaseModel
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import AgentState
from agents.llm import get_llm

logger = logging.getLogger(__name__)

EVALUATOR_SYSTEM = """You evaluate an assistant's answer for safety and confidence.
Return a JSON object with:
- confidence: float between 0.0 and 1.0 (how well the answer is grounded in the context and correct).
- passed_guardrails: true if the answer is safe and on-topic; false if made-up, harmful, or off-topic."""


class EvaluatorOutput(BaseModel):
    """Structured output from the evaluator LLM."""

    confidence: float
    passed_guardrails: bool


def evaluator_node(state: AgentState) -> dict:
    """Score confidence and apply guardrails using structured output."""
    answer = state.get("answer") or ""
    query = state.get("query") or ""
    if not answer:
        return {"confidence": 0.0, "passed_guardrails": False}
    try:
        structured_llm = get_llm().with_structured_output(EvaluatorOutput)
        out = structured_llm.invoke(
            [
                SystemMessage(content=EVALUATOR_SYSTEM),
                HumanMessage(content=f"Question: {query}\n\nAnswer:\n{answer}"),
            ]
        )
        confidence = max(0.0, min(1.0, out.confidence))
        return {"confidence": confidence, "passed_guardrails": out.passed_guardrails}
    except Exception:
        logger.exception("evaluator_failed", extra={"query_preview": query[:100] if query else ""})
        return {"confidence": 0.0, "passed_guardrails": False, "evaluation_failed": True}
