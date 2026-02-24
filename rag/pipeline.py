from llama_index.core import VectorStoreIndex, Document
from llama_index.core.retrievers import VectorIndexRetriever

from rag.embeddings import configure_settings
from rag.vectorstore import get_vector_store, get_storage_context


def _ensure_settings_configured() -> None:
    """Configure LlamaIndex settings lazily (avoids import-time side effects)."""
    configure_settings()


def insert_documents(documents: list[Document]) -> None:
    """Embed and upsert documents into the default Qdrant collection."""
    _ensure_settings_configured()
    vector_store = get_vector_store()
    storage_context = get_storage_context(vector_store=vector_store)
    VectorStoreIndex.from_documents(documents, storage_context=storage_context)


def _get_index():
    """Build VectorStoreIndex over the default Qdrant collection."""
    _ensure_settings_configured()
    vector_store = get_vector_store()
    storage_context = get_storage_context(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)


def get_retriever(top_k: int | None = None):
    """Return a retriever that yields top_k nodes with scores."""
    from config import get_settings
    if top_k is None:
        top_k = get_settings().retrieval_top_k
    index = _get_index()
    return VectorIndexRetriever(index=index, similarity_top_k=top_k)
