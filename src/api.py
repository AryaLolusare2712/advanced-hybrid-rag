import hmac
import json
import logging
import os
import tempfile
import threading
import time
from collections import defaultdict
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.config import settings
from src.pipeline import RAGPipeline
from src.security import SUPPORTED_UPLOAD_EXTENSIONS, check_prompt_security, sanitize_upload_filename

logger = logging.getLogger(__name__)


def _public_api_error_message(exc: Exception, fallback: str) -> str:
    """Returns a static client-safe error message without exposing internal exception details or stack traces."""
    msg_lower = str(exc).lower()
    if "invalid_api_key" in msg_lower or "invalid api key" in msg_lower or ("401" in msg_lower and "auth" in msg_lower):
        return "Upstream LLM authentication failed. Verify server GROQ_API_KEY configuration."
    if "rate_limit_exceeded" in msg_lower or "429" in msg_lower:
        return "Upstream LLM rate limit exceeded. Please try again shortly."
    return fallback


SUPPORTED_EXTENSIONS = SUPPORTED_UPLOAD_EXTENSIONS
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming read chunk size

app = FastAPI(
    title="Advanced Production Hybrid RAG Engine API",
    description="Open-source REST & SSE Streaming API for document-grounded hybrid Q&A.",
    version="1.2.0",
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
)

_allowed_origins = [o.strip() for o in settings.CORS_ALLOW_ORIGINS.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory pipeline registry: doc_id -> RAGPipeline
_PIPELINE_REGISTRY: dict[str, RAGPipeline] = {}
DATA_DIR = os.path.normpath(os.path.abspath("data"))
_REGISTRY_FILE = os.path.join(DATA_DIR, ".registry.json")
_REGISTRY_LOCK = threading.Lock()


def _is_within_data_dir(candidate_path: str) -> bool:
    """Checks containment inside DATA_DIR using os.path.commonpath to prevent prefix bypasses."""
    abs_data = os.path.abspath(DATA_DIR)
    abs_target = os.path.abspath(candidate_path)
    try:
        return os.path.commonpath([abs_data, abs_target]) == abs_data
    except ValueError:
        return False


def _read_registry_unlocked() -> dict[str, list[str]]:
    if not os.path.isfile(_REGISTRY_FILE):
        return {}
    with open(_REGISTRY_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _write_registry_atomic_unlocked(payload: dict[str, list[str]]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".registry_", suffix=".tmp", dir=DATA_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, _REGISTRY_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _persist_registry_entry(doc_id: str, paths: list[str]) -> None:
    """Persists indexed workspace paths atomically so doc_id lookups survive API restarts."""
    try:
        with _REGISTRY_LOCK:
            payload = _read_registry_unlocked()
            payload[doc_id] = paths
            _write_registry_atomic_unlocked(payload)
    except Exception as exc:
        logger.debug("Skipping registry persistence write: %s", exc)


def _remove_persisted_registry_entry(doc_id: str) -> bool:
    """Removes a persisted workspace entry if present; returns True when removed."""
    try:
        with _REGISTRY_LOCK:
            payload = _read_registry_unlocked()
            if doc_id in payload:
                payload.pop(doc_id, None)
                _write_registry_atomic_unlocked(payload)
                return True
    except Exception as exc:
        logger.debug("Skipping registry persistence delete: %s", exc)
    return False


def _restore_persisted_pipeline(doc_id: str) -> RAGPipeline | None:
    try:
        with _REGISTRY_LOCK:
            payload = _read_registry_unlocked()
            saved_paths = payload.get(doc_id)
        if not saved_paths or not all(os.path.isfile(p) for p in saved_paths):
            return None
        restored = RAGPipeline(saved_paths[0] if len(saved_paths) == 1 else saved_paths)
        _PIPELINE_REGISTRY[restored.doc_id] = restored
        return restored
    except Exception as exc:
        logger.debug("Failed to rehydrate persisted pipeline %s: %s", doc_id, exc)
        return None


# Thread-safe rate limit and telemetry state
_RATE_LOCK = threading.Lock()
_REQUEST_WINDOWS: dict[str, list[float]] = defaultdict(list)

_METRICS_LOCK = threading.Lock()
_API_METRICS = {
    "total_requests": 0,
    "total_queries": 0,
    "cache_hits": 0,
    "total_uploads": 0,
    "query_latency_sum_ms": 0.0,
}


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    with _METRICS_LOCK:
        _API_METRICS["total_requests"] += 1
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


def verify_api_auth(request: Request) -> None:
    """Validates Bearer or X-API-Key credentials when API_AUTH_TOKEN is configured."""
    expected_token = (settings.API_AUTH_TOKEN or "").strip()
    if not expected_token:
        return

    provided = ""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    elif request.headers.get("x-api-key"):
        provided = request.headers.get("x-api-key", "").strip()

    if not provided or not hmac.compare_digest(provided, expected_token):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid API authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def enforce_rate_limit(request: Request) -> None:
    """Enforces sliding-window per-IP RPM limits when API_RATE_LIMIT_RPM > 0."""
    rpm_limit = int(getattr(settings, "API_RATE_LIMIT_RPM", 0) or 0)
    if rpm_limit <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        recent = [ts for ts in _REQUEST_WINDOWS[client_ip] if ts > cutoff]
        if len(recent) >= rpm_limit:
            _REQUEST_WINDOWS[client_ip] = recent
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({rpm_limit} requests per minute).",
                headers={"Retry-After": "60"},
            )
        recent.append(now)
        _REQUEST_WINDOWS[client_ip] = recent


def get_safe_data_path(user_input_path: str) -> str:
    """
    Validates user-provided document paths to eliminate path traversal vulnerabilities (CWE-22 / CWE-73).
    Extracts the basename and matches it strictly against verified files present in DATA_DIR.
    """
    clean_name = os.path.basename(user_input_path.strip())
    ext = os.path.splitext(clean_name)[1].lower()
    if not clean_name or ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid document path. Supported formats in data/: .pdf, .txt, .md, .csv, .tsv, .docx, .xlsx.",
        )

    if os.path.isdir(DATA_DIR):
        for existing_file in os.listdir(DATA_DIR):
            if existing_file == clean_name:
                verified_path = os.path.normpath(os.path.join(DATA_DIR, existing_file))
                if _is_within_data_dir(verified_path):
                    return verified_path

    raise HTTPException(
        status_code=404,
        detail=f"Document '{clean_name}' not found in data directory.",
    )


class Message(BaseModel):
    role: Literal["user", "assistant"] = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., min_length=1, max_length=4000, description="Message text")


class QueryRequest(BaseModel):
    question: str = Field(..., description="User query about the document")
    doc_id: str | None = Field(None, description="Document ID returned during upload")
    document_path: str | None = Field(None, description="Path or filename inside data/")
    document_paths: list[str] | None = Field(
        None, description="Optional list of filenames inside data/ for multi-doc Q&A"
    )
    chat_history: list[Message] = Field(
        default_factory=list,
        max_length=20,
        description="Prior conversation turns (capped at 20 turns)",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Question cannot be empty or whitespace.")
        sec_result = check_prompt_security(clean, max_length=settings.MAX_QUERY_LENGTH)
        if not sec_result.is_safe:
            raise ValueError(sec_result.reason)
        return clean


class SourceItem(BaseModel):
    file: str
    page: int
    score: Optional[float] = None
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    doc_id: str
    cached: bool = False


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    files: list[str] = Field(default_factory=list)
    path: str
    pages: int
    chunks: int


class DocumentEvictionResponse(BaseModel):
    doc_id: str
    evicted: bool
    detail: str


def _get_or_create_pipeline(
    doc_id: str | None,
    doc_path: str | None,
    doc_paths: list[str] | None = None,
) -> RAGPipeline:
    if doc_id and doc_id in _PIPELINE_REGISTRY:
        return _PIPELINE_REGISTRY[doc_id]

    if doc_id and not doc_path and not doc_paths:
        restored = _restore_persisted_pipeline(doc_id)
        if restored is not None:
            return restored

    if doc_paths:
        safe_targets = [get_safe_data_path(p) for p in doc_paths]
        pipeline = RAGPipeline(safe_targets)
        _PIPELINE_REGISTRY[pipeline.doc_id] = pipeline
        _persist_registry_entry(pipeline.doc_id, safe_targets)
        return pipeline

    if not doc_path:
        raise HTTPException(
            status_code=400,
            detail="Document not found. Please provide a valid doc_id, document_path, or document_paths.",
        )

    safe_target_path = get_safe_data_path(doc_path)
    pipeline = RAGPipeline(safe_target_path)
    _PIPELINE_REGISTRY[pipeline.doc_id] = pipeline
    _persist_registry_entry(pipeline.doc_id, [safe_target_path])
    return pipeline


@app.get("/health")
def healthcheck():
    return {
        "status": "ok",
        "provider": settings.LLM_PROVIDER,
        "model": settings.active_model_name,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chroma_dir": settings.CHROMA_DB_DIR,
        "loaded_documents": len(_PIPELINE_REGISTRY),
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "adaptive_retrieval": settings.ENABLE_ADAPTIVE_RETRIEVAL,
        "query_cache": settings.ENABLE_QUERY_CACHE,
        "auth_enabled": bool(settings.API_AUTH_TOKEN),
    }


@app.get("/metrics", dependencies=[Depends(verify_api_auth)])
def get_metrics():
    with _METRICS_LOCK:
        total_q = _API_METRICS["total_queries"]
        avg_ms = round(_API_METRICS["query_latency_sum_ms"] / total_q, 2) if total_q else 0.0
        snapshot = {
            "total_requests": _API_METRICS["total_requests"],
            "total_queries": total_q,
            "cache_hits": _API_METRICS["cache_hits"],
            "cache_hit_rate": round(_API_METRICS["cache_hits"] / total_q, 4) if total_q else 0.0,
            "total_uploads": _API_METRICS["total_uploads"],
            "avg_query_latency_ms": avg_ms,
            "loaded_documents": len(_PIPELINE_REGISTRY),
            "cache_stats": RAGPipeline._shared_cache.stats(),
        }
    return snapshot


def _build_document_info(doc_id: str, pipe: RAGPipeline) -> DocumentInfo:
    source_paths = list(getattr(pipe, "document_paths", None) or [pipe.document_path])
    filenames = [os.path.basename(p) for p in source_paths]
    primary_name = filenames[0] if filenames else os.path.basename(pipe.document_path)
    return DocumentInfo(
        doc_id=doc_id,
        filename=primary_name,
        files=filenames,
        path=f"data/{primary_name}",
        pages=pipe.metrics.get("document_pages", 0),
        chunks=pipe.metrics.get("chunks_created", 0),
    )


@app.get("/documents", response_model=list[DocumentInfo], dependencies=[Depends(verify_api_auth)])
def list_documents():
    return [_build_document_info(doc_id, pipe) for doc_id, pipe in _PIPELINE_REGISTRY.items()]


@app.delete(
    "/documents/{doc_id}",
    response_model=DocumentEvictionResponse,
    dependencies=[Depends(verify_api_auth)],
)
def delete_document(doc_id: str):
    in_memory = _PIPELINE_REGISTRY.pop(doc_id, None) is not None
    on_disk = _remove_persisted_registry_entry(doc_id)
    if not in_memory and not on_disk:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found in pipeline registry.",
        )
    return DocumentEvictionResponse(
        doc_id=doc_id,
        evicted=True,
        detail=f"Document '{doc_id}' evicted from pipeline registry.",
    )


@app.post(
    "/upload",
    response_model=DocumentInfo,
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def upload_document(file: UploadFile = File(...)):
    raw_filename = file.filename or "upload.pdf"
    try:
        clean_name = sanitize_upload_filename(raw_filename, SUPPORTED_EXTENSIONS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    os.makedirs(DATA_DIR, exist_ok=True)
    destination_path = os.path.normpath(os.path.join(DATA_DIR, clean_name))
    if not _is_within_data_dir(destination_path):
        raise HTTPException(status_code=400, detail="Security error: Invalid target destination.")

    total_bytes = 0
    fd, temp_upload_path = tempfile.mkstemp(prefix=".upload_", suffix=".tmp", dir=DATA_DIR)
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds maximum 50 MB upload limit.")
                tmp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        os.replace(temp_upload_path, destination_path)
    except Exception:
        if os.path.exists(temp_upload_path):
            os.unlink(temp_upload_path)
        raise

    try:
        pipeline = RAGPipeline(destination_path)
        _PIPELINE_REGISTRY[pipeline.doc_id] = pipeline
        _persist_registry_entry(pipeline.doc_id, [destination_path])
        with _METRICS_LOCK:
            _API_METRICS["total_uploads"] += 1
        return _build_document_info(pipeline.doc_id, pipeline)
    except Exception as exc:
        logger.exception("Failed to process uploaded document")
        raise HTTPException(
            status_code=500,
            detail=_public_api_error_message(exc, "Failed to process uploaded document."),
        )


def _record_query_metric(elapsed_ms: float, cached: bool) -> None:
    with _METRICS_LOCK:
        _API_METRICS["total_queries"] += 1
        _API_METRICS["query_latency_sum_ms"] += elapsed_ms
        if cached:
            _API_METRICS["cache_hits"] += 1


@app.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
def query_document(req: QueryRequest):
    pipeline = _get_or_create_pipeline(req.doc_id, req.document_path, req.document_paths)
    history_dicts = [{"role": m.role, "content": m.content} for m in req.chat_history]

    start = time.perf_counter()
    try:
        res = pipeline.generate_answer(req.question, history_dicts)
    except Exception as exc:
        logger.exception("Query execution failed")
        raise HTTPException(
            status_code=502,
            detail=_public_api_error_message(exc, "Query processing failed."),
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    is_cached = bool(res.get("cached", False))
    _record_query_metric(elapsed_ms, is_cached)

    sources = [
        SourceItem(
            file=s["file"],
            page=s["page"],
            score=s["score"],
            text=s["text"],
        )
        for s in res["sources"]
    ]

    return QueryResponse(
        question=req.question,
        answer=res["answer"],
        sources=sources,
        doc_id=pipeline.doc_id,
        cached=is_cached,
    )


@app.post(
    "/stream",
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
def stream_document_query(req: QueryRequest):
    pipeline = _get_or_create_pipeline(req.doc_id, req.document_path, req.document_paths)
    history_dicts = [{"role": m.role, "content": m.content} for m in req.chat_history]
    start = time.perf_counter()

    get_cached = getattr(pipeline, "get_cached_answer", None)
    cached_res = get_cached(req.question, history_dicts) if callable(get_cached) else None
    if cached_res is not None:

        def cached_event_generator():
            answer_text = str(cached_res.get("answer", ""))
            if answer_text:
                yield f"data: {json.dumps({'token': answer_text})}\n\n"
            sources_payload = [
                {
                    "file": s.get("file", "Document"),
                    "page": int(s.get("page", 1) or 1),
                    "score": s.get("score"),
                }
                for s in cached_res.get("sources", [])
            ]
            elapsed_ms = (time.perf_counter() - start) * 1000
            _record_query_metric(elapsed_ms, cached=True)
            yield f"data: {json.dumps({'sources': sources_payload, 'doc_id': pipeline.doc_id, 'cached': True, 'retrieval_meta': getattr(pipeline, 'last_retrieval_meta', {})})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(cached_event_generator(), media_type="text/event-stream")

    try:
        retrieved_docs = pipeline.retrieve_chunks(req.question, history_dicts)
    except Exception as exc:
        logger.exception("Streaming retrieval failed")
        raise HTTPException(
            status_code=502,
            detail=_public_api_error_message(exc, "Query retrieval failed."),
        )

    def event_generator():
        streamed_parts: list[str] = []
        try:
            for token in pipeline.stream_answer(req.question, retrieved_docs, history_dicts):
                streamed_parts.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"

            sources_payload = []
            structured_sources = []
            for doc in retrieved_docs:
                file_name = doc.metadata.get("source_file", "Document")
                page_num = int(doc.metadata.get("page_number", 1) or 1)
                score = getattr(doc, "relevance_score", None)
                sources_payload.append({"file": file_name, "page": page_num, "score": score})
                structured_sources.append(
                    {"file": file_name, "page": page_num, "score": score, "text": doc.page_content}
                )

            full_answer = "".join(streamed_parts).strip()
            store_cached = getattr(pipeline, "store_cached_answer", None)
            if retrieved_docs and full_answer and callable(store_cached):
                store_cached(
                    req.question,
                    {
                        "answer": full_answer,
                        "sources": structured_sources,
                        "retrieved_chunks": retrieved_docs,
                        "query": req.question,
                        "cached": False,
                    },
                    history_dicts,
                )

            elapsed_ms = (time.perf_counter() - start) * 1000
            _record_query_metric(elapsed_ms, cached=False)
            yield f"data: {json.dumps({'sources': sources_payload, 'doc_id': pipeline.doc_id, 'cached': False, 'retrieval_meta': getattr(pipeline, 'last_retrieval_meta', {})})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.exception("Streaming generation failed")
            err_msg = _public_api_error_message(exc, "Streaming generation failed due to an internal error.")
            yield f"data: {json.dumps({'error': err_msg})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
