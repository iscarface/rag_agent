from qdrant_client import QdrantClient
from llama_index.core import StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore

from config import get_settings


def _get_qdrant_client() -> QdrantClient:
    s = get_settings()
    return QdrantClient(host=s.qdrant_host, port=s.qdrant_port)


def get_vector_store(
    *,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """Build QdrantVectorStore for the given collection."""
    if client is None:
        client = _get_qdrant_client()
    if collection_name is None:
        collection_name = get_settings().qdrant_collection_name
    return QdrantVectorStore(client=client, collection_name=collection_name)


def get_storage_context(
    vector_store: QdrantVectorStore | None = None,
) -> StorageContext:
    """Build StorageContext from the default vector store."""
    if vector_store is None:
        vector_store = get_vector_store()
    return StorageContext.from_defaults(vector_store=vector_store)
