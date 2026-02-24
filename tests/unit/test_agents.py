import pytest
from unittest.mock import MagicMock, patch

from agents.state import AgentState
from agents.router import router_node
from agents.clarification import clarification_node
from agents.evaluator import evaluator_node


@patch("agents.router.get_llm")
def test_router_node_answer(mock_get_llm):
    mock_llm = MagicMock()
    mock_get_llm.return_value = mock_llm
    mock_llm.invoke.return_value = MagicMock(content="answer")
    out = router_node({"query": "What is the capital of France?"})
    assert out["intent"] == "answer"


@patch("agents.router.get_llm")
def test_router_node_clarify(mock_get_llm):
    mock_llm = MagicMock()
    mock_get_llm.return_value = mock_llm
    mock_llm.invoke.return_value = MagicMock(content="clarify")
    out = router_node({"query": "asdf"})
    assert out["intent"] == "clarify"


def test_clarification_node():
    out = clarification_node({"query": "x"})
    assert "clarification_message" in out
    assert len(out["clarification_message"]) > 0


def test_evaluator_node_empty_answer():
    out = evaluator_node({"answer": "", "query": "q"})
    assert out["confidence"] == 0.0
    assert out["passed_guardrails"] is False


@patch("agents.evaluator.get_llm")
def test_evaluator_node_with_answer(mock_get_llm):
    from agents.evaluator import EvaluatorOutput
    mock_llm = MagicMock()
    mock_get_llm.return_value = mock_llm
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = EvaluatorOutput(confidence=0.9, passed_guardrails=True)
    mock_llm.with_structured_output.return_value = mock_structured
    out = evaluator_node({"answer": "Paris is the capital.", "query": "Capital of France?"})
    assert out["confidence"] == 0.9
    assert out["passed_guardrails"] is True
