import pytest
from unittest.mock import MagicMock, patch
from llama_index.core import Document

from rag.embeddings import get_embed_model, configure_settings
from rag.vectorstore import get_vector_store, get_storage_context
from rag.pipeline import get_retriever, insert_documents


def test_get_embed_model():
    model = get_embed_model()
    assert model is not None
    assert "embedding" in str(type(model).__name__).lower() or "openai" in str(model.model).lower()


def test_configure_settings():
    configure_settings()
    from llama_index.core import Settings
    assert Settings.embed_model is not None


@patch("rag.vectorstore._get_qdrant_client")
def test_get_vector_store(mock_client):
    mock_client.return_value = MagicMock()
    vs = get_vector_store(client=mock_client.return_value)
    assert vs is not None
    assert vs.collection_name == "documents"


@patch("rag.vectorstore._get_qdrant_client")
def test_get_storage_context(mock_client):
    mock_client.return_value = MagicMock()
    vs = get_vector_store(client=mock_client.return_value)
    ctx = get_storage_context(vector_store=vs)
    assert ctx is not None


@patch("rag.pipeline.get_vector_store")
@patch("rag.pipeline.VectorStoreIndex")
def test_get_retriever(mock_index_cls, mock_get_vs):
    mock_index = MagicMock()
    mock_index_cls.from_vector_store.return_value = mock_index
    mock_get_vs.return_value = MagicMock()
    retriever = get_retriever(top_k=3)
    assert retriever is not None
    assert retriever.similarity_top_k == 3


