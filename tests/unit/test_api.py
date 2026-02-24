import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Set env before importing app (so agents don't fail on missing key)
import os
os.environ.setdefault("OPENAI_API_KEY", "sk-test")

from api.main import app

client = TestClient(app)


@patch("rag.vectorstore._get_qdrant_client")
def test_health(mock_get_client):
    mock_get_client.return_value.get_collections.return_value = []
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_query_empty():
    r = client.post("/query", json={"question": ""})
    assert r.status_code == 422 or r.status_code == 400


def test_query_missing_question():
    r = client.post("/query", json={})
    assert r.status_code == 422


def test_query_returns_structure():
    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "answer": "Test answer",
        "confidence": 0.85,
        "sources": [{"text_preview": "s1"}],
    }
    client.app.state.agent_graph = mock_graph
    r = client.post("/query", json={"question": "What is X?"})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert "confidence" in data
    assert "sources" in data
    assert "latency_ms" in data


@patch("api.main.insert_documents")
def test_upload_txt(mock_insert):
    mock_insert.return_value = None
    r = client.post(
        "/upload",
        files={"file": ("doc.txt", b"Hello world content", "text/plain")},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["filename"] == "doc.txt"


def test_upload_unsupported():
    r = client.post(
        "/upload",
        files={"file": ("doc.xlsx", b"binary", "application/octet-stream")},
    )
    assert r.status_code == 400
