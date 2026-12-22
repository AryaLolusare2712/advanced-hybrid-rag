"""Bounded in-memory background ingestion job registry and workspace persistence."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

from fastapi.concurrency import run_in_threadpool

from src.api_metrics import _API_METRICS, _METRICS_LOCK
from src.api_schemas import DocumentInfo, IngestionJobInfo
from src.api_security import public_api_error_message
from src.config import settings

logger = logging.getLogger(__name__)

_INGEST_JOBS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_INGEST_JOBS_LOCK = threading.RLock()
_MAX_TRACKED_JOBS = 200
_REGISTRY_LOCK = threading.Lock()
_TERMINAL_JOB_STATUSES = frozenset({"completed", "failed"})


def read_registry_unlocked(registry_file: str) -> dict[str, list[str]]:
    if not os.path.isfile(registry_file):
        return {}
    with open(registry_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def write_registry_atomic_unlocked(payload: dict[str, list[str]], data_dir: str, registry_file: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".registry_", suffix=".tmp", dir=data_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, registry_file)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def persist_registry_entry(doc_id: str, paths: list[str], data_dir: str, registry_file: str) -> None:
    """Persists indexed workspace paths atomically so doc_id lookups survive API restarts."""
    try:
        with _REGISTRY_LOCK:
            payload = read_registry_unlocked(registry_file)
            payload[doc_id] = paths
            write_registry_atomic_unlocked(payload, data_dir, registry_file)
    except Exception as exc:
        logger.debug("Skipping registry persistence write: %s", exc)


def remove_persisted_registry_entry(doc_id: str, data_dir: str, registry_file: str) -> bool:
    """Removes a persisted workspace entry if present; returns True when removed."""
    try:
        with _REGISTRY_LOCK:
            payload = read_registry_unlocked(registry_file)
            if doc_id in payload:
                payload.pop(doc_id, None)
                write_registry_atomic_unlocked(payload, data_dir, registry_file)
                return True
    except Exception as exc:
        logger.debug("Skipping registry persistence delete: %s", exc)
    return False


def build_document_info(doc_id: str, pipe: Any) -> DocumentInfo:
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


def prune_expired_jobs(max_age_seconds: float | None = None, now: float | None = None) -> int:
    """Removes finished ingestion jobs older than MAX_JOB_AGE_SECONDS and returns the pruned count."""
    ttl = float(settings.MAX_JOB_AGE_SECONDS if max_age_seconds is None else max_age_seconds)
    if ttl <= 0.0:
        return 0
    current = time.time() if now is None else float(now)
    with _INGEST_JOBS_LOCK:
        stale_ids = [
            jid
            for jid, job in _INGEST_JOBS.items()
            if job.get("status") in _TERMINAL_JOB_STATUSES
            and (current - float(job.get("updated_at") or job.get("created_at") or current)) > ttl
        ]
        for jid in stale_ids:
            _INGEST_JOBS.pop(jid, None)
        return len(stale_ids)


def create_queued_job(target_paths: list[str]) -> dict[str, Any]:
    prune_expired_jobs()
    now = time.time()
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    filenames = [os.path.basename(p) for p in target_paths]
    job = {
        "job_id": job_id,
        "status": "queued",
        "files": filenames,
        "doc_id": None,
        "filename": filenames[0] if filenames else None,
        "pages": 0,
        "chunks": 0,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    with _INGEST_JOBS_LOCK:
        _INGEST_JOBS[job_id] = job
        _INGEST_JOBS.move_to_end(job_id)
        while len(_INGEST_JOBS) > _MAX_TRACKED_JOBS:
            _INGEST_JOBS.popitem(last=False)
    return job


def list_jobs_snapshot() -> list[IngestionJobInfo]:
    prune_expired_jobs()
    with _INGEST_JOBS_LOCK:
        items = list(_INGEST_JOBS.values())
    return [IngestionJobInfo(**item) for item in reversed(items)]


def get_job_snapshot(job_id: str) -> IngestionJobInfo | None:
    prune_expired_jobs()
    with _INGEST_JOBS_LOCK:
        item = _INGEST_JOBS.get(job_id)
    return IngestionJobInfo(**item) if item is not None else None


def delete_job(job_id: str) -> tuple[bool, str | None]:
    """Deletes a finished ingestion job entry, refusing active queued/processing jobs."""
    with _INGEST_JOBS_LOCK:
        job = _INGEST_JOBS.get(job_id)
        if job is None:
            return False, None
        status = str(job.get("status", ""))
        if status not in _TERMINAL_JOB_STATUSES:
            return False, status
        _INGEST_JOBS.pop(job_id, None)
        return True, status


async def execute_ingestion_job(
    job_id: str,
    target_paths: list[str],
    count_upload: bool,
    pipeline_factory: Any,
    register_cb: Any,
) -> None:
    with _INGEST_JOBS_LOCK:
        job = _INGEST_JOBS.get(job_id)
        if job is None:
            return
        job["status"] = "processing"
        job["updated_at"] = time.time()

    try:
        arg = target_paths[0] if len(target_paths) == 1 else target_paths
        pipeline = await run_in_threadpool(pipeline_factory, arg)
        register_cb(pipeline, target_paths)
        if count_upload:
            with _METRICS_LOCK:
                _API_METRICS["total_uploads"] += 1
        info = build_document_info(pipeline.doc_id, pipeline)
        with _INGEST_JOBS_LOCK:
            job = _INGEST_JOBS[job_id]
            job.update(
                {
                    "status": "completed",
                    "doc_id": info.doc_id,
                    "filename": info.filename,
                    "files": info.files,
                    "pages": info.pages,
                    "chunks": info.chunks,
                    "updated_at": time.time(),
                }
            )
    except Exception as exc:
        logger.exception("Async ingestion job %s failed", job_id)
        safe_msg = public_api_error_message(exc, "Failed to process uploaded document.")
        with _INGEST_JOBS_LOCK:
            job = _INGEST_JOBS[job_id]
            job.update({"status": "failed", "error": safe_msg, "updated_at": time.time()})
