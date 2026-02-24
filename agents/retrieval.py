from rag.pipeline import get_retriever
from agents.state import AgentState


def retrieval_node(state: AgentState) -> dict:
    """Retrieve top-k nodes with scores from the RAG pipeline."""
    query = state.get("query") or ""
    retriever = get_retriever()  # top_k from config
    nodes_with_scores = retriever.retrieve(query)
    context_nodes = list(nodes_with_scores)
    context_scores = [float(getattr(n, "score", 0.0)) for n in nodes_with_scores]
    return {"context_nodes": context_nodes, "context_scores": context_scores}
