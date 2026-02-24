"""LLM factory using centralized config; supports dependency injection and retries."""

from functools import lru_cache

from langchain_openai import ChatOpenAI

from config import get_settings


@lru_cache
def get_llm() -> ChatOpenAI:
    """Return a cached ChatOpenAI instance configured from settings."""
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_retries=settings.openai_max_retries,
    )
