"""Custom exception hierarchy for Advanced Hybrid RAG Engine."""

from __future__ import annotations


class HybridRAGError(Exception):
    """Base exception for Advanced Hybrid RAG Engine errors."""


class IngestionError(HybridRAGError, ValueError):
    """Raised when document loading, parsing, or validation fails.

    Inherits from ``ValueError`` for backward compatibility with existing callers.
    """


__all__ = ["HybridRAGError", "IngestionError"]
