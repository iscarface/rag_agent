import pytest
from pathlib import Path

from qdrant_client import QdrantClient


@pytest.fixture(scope="module")
def qdrant_client():
    """In-memory Qdrant for integration tests (no Docker)."""
    return QdrantClient(":memory:")


@pytest.fixture
def sample_txt_path():
    return Path(__file__).parent.parent / "fixtures" / "sample.txt"
