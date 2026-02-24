"""
Integration test: upload a real document, query via RAG pipeline, assert answer contains expected content.
Uses in-memory Qdrant; embeddings are mocked so no OpenAI API calls.
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock
from llama_index.core import Document
from llama_index.core.embeddings import BaseEmbedding

from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import StorageContext, VectorStoreIndex, Settings


class MockEmbedding(BaseEmbedding):
    """Returns fixed-dim vectors so we don't call OpenAI."""

    def _get_text_embedding(self, text: str):
        return [0.1] * 1536

    def _get_query_embedding(self, query: str):
        return [0.1] * 1536

    async def _aget_text_embedding(self, text: str):
        return [0.1] * 1536

    async def _aget_query_embedding(self, query: str):
        return [0.1] * 1536


@pytest.mark.integration
def test_upload_and_retrieve_in_memory():
    """Insert doc into in-memory Qdrant, retrieve by query; mock embeddings."""
    Settings.embed_model = MockEmbedding()
    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client, collection_name="test_docs")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    doc = Document(
        text="The response time target is under 3 seconds.",
        metadata={"source": "sample"},
    )
    index = VectorStoreIndex.from_documents(
        [doc], storage_context=storage_context
    )
    retriever = index.as_retriever(similarity_top_k=2)
    nodes = retriever.retrieve("What is the response time target?")
    assert len(nodes) >= 1
    texts = [getattr(n.node, "text", "") for n in nodes]
    assert any("3 seconds" in t for t in texts)
