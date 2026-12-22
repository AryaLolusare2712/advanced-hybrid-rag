"""Telemetry state, latency quantiles, and Prometheus exposition formatting."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

_QUERY_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)
_QUERY_LATENCY_WINDOW_SIZE = 1000

_METRICS_LOCK = threading.Lock()
_API_METRICS: dict[str, Any] = {
    "total_requests": 0,
    "total_queries": 0,
    "cache_hits": 0,
    "total_uploads": 0,
    "query_latency_sum_ms": 0.0,
    "query_latencies_ms": deque(maxlen=_QUERY_LATENCY_WINDOW_SIZE),
    "query_latency_bucket_counts": [0 for _ in _QUERY_LATENCY_BUCKETS_MS],
}


def compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute a percentile (0-100) via linear interpolation over sorted latency samples."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return round(sorted_values[0], 2)
    rank = (percentile / 100.0) * (n - 1)
    lower = int(rank)
    upper = min(lower + 1, n - 1)
    weight = rank - lower
    value = sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    return round(value, 2)


def record_query_metric(
    elapsed_ms: float,
    cached: bool,
    metrics: dict[str, Any] | None = None,
) -> None:
    target = _API_METRICS if metrics is None else metrics
    clamped_ms = max(0.0, float(elapsed_ms))
    with _METRICS_LOCK:
        target["total_queries"] += 1
        target["query_latency_sum_ms"] += clamped_ms
        target["query_latencies_ms"].append(clamped_ms)
        bucket_counts = target["query_latency_bucket_counts"]
        for idx, bound in enumerate(_QUERY_LATENCY_BUCKETS_MS):
            if clamped_ms <= bound:
                bucket_counts[idx] += 1
        if cached:
            target["cache_hits"] += 1


def build_metrics_snapshot(
    loaded_documents: int,
    cache_stats: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = _API_METRICS if metrics is None else metrics
    with _METRICS_LOCK:
        total_q = target["total_queries"]
        latency_sum_ms = round(target["query_latency_sum_ms"], 2)
        avg_ms = round(target["query_latency_sum_ms"] / total_q, 2) if total_q else 0.0
        sorted_latencies = sorted(target["query_latencies_ms"])
        p50_ms = compute_percentile(sorted_latencies, 50.0)
        p90_ms = compute_percentile(sorted_latencies, 90.0)
        p99_ms = compute_percentile(sorted_latencies, 99.0)
        bucket_counts = list(target["query_latency_bucket_counts"])
        return {
            "total_requests": target["total_requests"],
            "total_queries": total_q,
            "cache_hits": target["cache_hits"],
            "cache_hit_rate": round(target["cache_hits"] / total_q, 4) if total_q else 0.0,
            "total_uploads": target["total_uploads"],
            "avg_query_latency_ms": avg_ms,
            "query_latency_sum_ms": latency_sum_ms,
            "query_latency_p50_ms": p50_ms,
            "query_latency_p90_ms": p90_ms,
            "query_latency_p99_ms": p99_ms,
            "query_latency_percentiles_ms": {"p50": p50_ms, "p90": p90_ms, "p99": p99_ms},
            "query_latency_histogram_buckets": bucket_counts,
            "loaded_documents": loaded_documents,
            "cache_stats": cache_stats,
        }


def format_prometheus_metrics(snapshot: dict[str, Any]) -> str:
    """Render API telemetry snapshot in Prometheus text exposition format (0.0.4)."""
    lines = [
        "# HELP rag_api_requests_total Total HTTP requests handled by the RAG API.",
        "# TYPE rag_api_requests_total counter",
        f"rag_api_requests_total {snapshot['total_requests']}",
        "# HELP rag_api_queries_total Total RAG queries executed.",
        "# TYPE rag_api_queries_total counter",
        f"rag_api_queries_total {snapshot['total_queries']}",
        "# HELP rag_api_cache_hits_total Total RAG query cache hits.",
        "# TYPE rag_api_cache_hits_total counter",
        f"rag_api_cache_hits_total {snapshot['cache_hits']}",
        "# HELP rag_api_cache_hit_rate Fraction of queries served from cache.",
        "# TYPE rag_api_cache_hit_rate gauge",
        f"rag_api_cache_hit_rate {snapshot['cache_hit_rate']}",
        "# HELP rag_api_uploads_total Total document uploads processed.",
        "# TYPE rag_api_uploads_total counter",
        f"rag_api_uploads_total {snapshot['total_uploads']}",
        "# HELP rag_api_avg_query_latency_ms Average query latency in milliseconds.",
        "# TYPE rag_api_avg_query_latency_ms gauge",
        f"rag_api_avg_query_latency_ms {snapshot['avg_query_latency_ms']}",
        "# HELP rag_api_query_latency_ms Query latency summary quantiles in milliseconds.",
        "# TYPE rag_api_query_latency_ms summary",
        f'rag_api_query_latency_ms{{quantile="0.5"}} {snapshot["query_latency_p50_ms"]}',
        f'rag_api_query_latency_ms{{quantile="0.9"}} {snapshot["query_latency_p90_ms"]}',
        f'rag_api_query_latency_ms{{quantile="0.99"}} {snapshot["query_latency_p99_ms"]}',
        f"rag_api_query_latency_ms_sum {snapshot['query_latency_sum_ms']}",
        f"rag_api_query_latency_ms_count {snapshot['total_queries']}",
        "# HELP rag_api_query_duration_ms Query duration histogram in milliseconds.",
        "# TYPE rag_api_query_duration_ms histogram",
    ]
    for bound, count in zip(_QUERY_LATENCY_BUCKETS_MS, snapshot["query_latency_histogram_buckets"]):
        bound_label = int(bound) if float(bound).is_integer() else bound
        lines.append(f'rag_api_query_duration_ms_bucket{{le="{bound_label}"}} {count}')
    lines.extend(
        [
            f'rag_api_query_duration_ms_bucket{{le="+Inf"}} {snapshot["total_queries"]}',
            f"rag_api_query_duration_ms_sum {snapshot['query_latency_sum_ms']}",
            f"rag_api_query_duration_ms_count {snapshot['total_queries']}",
            "# HELP rag_api_loaded_documents Number of currently loaded document pipelines.",
            "# TYPE rag_api_loaded_documents gauge",
            f"rag_api_loaded_documents {snapshot['loaded_documents']}",
        ]
    )
    return "\n".join(lines) + "\n"
