import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, HTTPException, Request, Depends
from pydantic import BaseModel, Field

from llama_index.core import Document
from pypdf import PdfReader
import io

from config import get_settings
from rag.pipeline import insert_documents
from rag.embeddings import configure_settings
from rag.vectorstore import _get_qdrant_client as _get_qdrant_client_fn
from agents.graph import get_agent_graph
from api.middleware import (
    RequestLoggingMiddleware,
    get_request_id,
    api_key_auth_dependency,
)

logger = logging.getLogger(__name__)


# Response models for OpenAPI
class UploadResponse(BaseModel):
    status: str = "ok"
    filename: str


class SourcePreview(BaseModel):
    text_preview: str


class QueryResponse(BaseModel):
    answer: str
    confidence: float = Field(ge=0, le=1)
    sources: list[SourcePreview] = Field(default_factory=list)
    latency_ms: float
    clarification: bool = False
    evaluation_failed: bool = Field(
        default=False,
        description="True when the evaluator LLM or parsing failed; answer is still returned but confidence is 0.",
    )


class HealthResponse(BaseModel):
    status: str = "ok"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build agent graph once at startup; configure RAG settings and logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    configure_settings()
    app.state.agent_graph = get_agent_graph()
    logger.info("app_started")
    yield
    logger.info("app_shutdown")


app = FastAPI(title="Production RAG Agent", version="0.1.0", lifespan=lifespan)
app.add_middleware(RequestLoggingMiddleware)


def _load_upload_as_documents_from_content(content: bytes, filename: str | None) -> list[Document]:
    """Load file content (PDF or TXT) into LlamaIndex Documents."""
    fn = (filename or "").lower()
    if fn.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
        return [Document(text=text, metadata={"filename": filename})]
    if fn.endswith(".txt"):
        text = content.decode("utf-8", errors="replace")
        return [Document(text=text, metadata={"filename": filename})]
    raise HTTPException(400, "Only .pdf and .txt files are supported.")


@app.post("/upload", response_model=UploadResponse, dependencies=[Depends(api_key_auth_dependency)])
async def upload(request: Request, file: UploadFile):
    """Accept a PDF or TXT file, chunk and embed, upsert to Qdrant. Heavy work runs in thread pool."""
    if not file.filename:
        raise HTTPException(400, "Missing filename")
    settings = get_settings()
    try:
        content = await asyncio.to_thread(
            lambda: file.file.read(settings.max_upload_bytes + 1)
        )
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(400, f"File too large; max {settings.max_upload_bytes} bytes")
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("upload_read_error", extra={"request_id": get_request_id(request)})
        raise HTTPException(500, str(e))
    try:
        documents = await asyncio.to_thread(
            _load_upload_as_documents_from_content, content, file.filename
        )
        if not documents or not (documents[0].text or "").strip():
            raise HTTPException(400, "File is empty or could not be parsed.")
        await asyncio.to_thread(insert_documents, documents)
        logger.info(
            "upload_ok",
            extra={"request_id": get_request_id(request), "filename": file.filename},
        )
        return UploadResponse(status="ok", filename=file.filename)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("upload_error", extra={"request_id": get_request_id(request)})
        raise HTTPException(500, str(e))


class QueryRequest(BaseModel):
    question: str


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(api_key_auth_dependency)])
async def query(req: QueryRequest, request: Request):
    """Run the agent graph and return answer, confidence, sources, latency_ms. Heavy work runs in thread pool."""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(400, "question is required")
    settings = get_settings()
    if len(question) > settings.max_question_length:
        raise HTTPException(400, f"question too long; max {settings.max_question_length} characters")
    start = time.perf_counter()
    request_id = get_request_id(request)
    try:
        graph = request.app.state.agent_graph
        result = await asyncio.to_thread(graph.invoke, {"query": question})
        latency_ms = (time.perf_counter() - start) * 1000
        if result.get("clarification_message"):
            logger.info(
                "query_clarification",
                extra={"request_id": request_id, "latency_ms": round(latency_ms, 2)},
            )
            return QueryResponse(
                answer=result["clarification_message"],
                confidence=0.0,
                sources=[],
                latency_ms=round(latency_ms, 2),
                clarification=True,
            )
        confidence = result.get("confidence", 0.0)
        evaluation_failed = result.get("evaluation_failed", False)
        logger.info(
            "query_ok",
            extra={
                "request_id": request_id,
                "latency_ms": round(latency_ms, 2),
                "confidence": confidence,
                "passed_guardrails": result.get("passed_guardrails"),
                "evaluation_failed": evaluation_failed,
            },
        )
        sources = [SourcePreview(text_preview=s.get("text_preview", "")) for s in (result.get("sources") or [])]
        return QueryResponse(
            answer=result.get("answer") or "",
            confidence=confidence,
            sources=sources,
            latency_ms=round(latency_ms, 2),
            evaluation_failed=evaluation_failed,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("query_error", extra={"request_id": request_id})
        raise HTTPException(500, str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness and readiness: returns 200 if app and Qdrant are reachable, 503 if Qdrant is down."""
    try:
        client = _get_qdrant_client_fn()
        await asyncio.to_thread(client.get_collections)
        return HealthResponse(status="ok")
    except Exception as e:
        logger.warning("health_check_failed", extra={"error": str(e)})
        raise HTTPException(status_code=503, detail="Qdrant unavailable")
