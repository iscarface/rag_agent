from langchain_core.messages import SystemMessage, HumanMessage

from llama_index.core.schema import NodeWithScore

from agents.state import AgentState, SourceItem
from agents.llm import get_llm

GENERATOR_SYSTEM = """You are a precise assistant. Answer the user's question using ONLY the provided context. 
If the context does not contain enough information, say so. Do not invent facts. 
Cite which part of the context supports your answer when relevant."""


def _context_from_nodes(nodes: list[NodeWithScore]) -> str:
    parts = []
    for i, n in enumerate(nodes, 1):
        text = getattr(getattr(n, "node", n), "text", str(n))
        parts.append(f"[{i}]\n{text}")
    return "\n\n".join(parts) if parts else "(No context provided)"


def generator_node(state: AgentState) -> dict:
    """Generate answer from retrieved context and query."""
    query = state.get("query") or ""
    context_nodes = state.get("context_nodes") or []
    context_text = _context_from_nodes(context_nodes)
    sources: list[SourceItem] = []
    for n in context_nodes:
        node = getattr(n, "node", n)
        text = getattr(node, "text", str(node))[:200]
        sources.append({"text_preview": text})
    prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
    response = get_llm().invoke(
        [
            SystemMessage(content=GENERATOR_SYSTEM),
            HumanMessage(content=prompt),
        ]
    )
    answer = (response.content or "").strip()
    return {"answer": answer, "sources": sources}
