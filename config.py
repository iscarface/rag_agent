"""Centralized configuration from environment variables and tunable parameters."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from env and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    openai_api_key: str = ""
    langchain_api_key: str = ""
    api_key: str = ""  # Optional API key for auth; empty = no auth

    # LangSmith
    langchain_tracing_v2: str = "false"
    langchain_project: str = "prod-rag-agent"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # LLM (router, generator, evaluator)
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.0
    openai_max_retries: int = 3

    # Embeddings
    embedding_model: str = "text-embedding-3-small"

    # Vector store
    qdrant_collection_name: str = "documents"

    # Retrieval
    retrieval_top_k: int = 5

    # Chunking (LlamaIndex)
    chunk_size: int = 1024
    chunk_overlap: int = 20

    # Input limits
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_question_length: int = 10_000  # characters


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
