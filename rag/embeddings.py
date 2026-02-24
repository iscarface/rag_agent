from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding

from config import get_settings


def get_embed_model() -> OpenAIEmbedding:
    """OpenAI embedding model for indexing and retrieval (from config)."""
    return OpenAIEmbedding(model=get_settings().embedding_model)


def configure_settings() -> None:
    """Set global LlamaIndex Settings with embed model and chunking from config."""
    s = get_settings()
    Settings.embed_model = get_embed_model()
    Settings.chunk_size = s.chunk_size
    Settings.chunk_overlap = s.chunk_overlap
