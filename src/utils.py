"""Small helpers shared across pipeline modules."""

from __future__ import annotations

import functools
import logging
import re
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

PAGE_TAG_PREFIX_RE = re.compile(r"\[Page\s+(\d+)", re.IGNORECASE)


def find_page_tag_spans(text: str) -> list[tuple[int, int, int]]:
    """Finds (start, end, page_num) spans for '[Page X]' or '[Page X - file]' in O(n) time."""
    if not text:
        return []
    spans: list[tuple[int, int, int]] = []
    pos = 0
    for match in PAGE_TAG_PREFIX_RE.finditer(text):
        if match.start() < pos:
            continue
        close_idx = text.find("]", match.end())
        if close_idx == -1:
            continue
        suffix = text[match.end() : close_idx]
        if "[" in suffix or "\n" in suffix:
            continue
        if suffix == "" or suffix.lstrip().startswith("-"):
            spans.append((match.start(), close_idx + 1, int(match.group(1))))
            pos = close_idx + 1
    return spans


def strip_page_citations(text: str) -> str:
    """Removes '[Page X]' and '[Page X - file]' citation tags without backtracking regexes."""
    if not text:
        return ""
    spans = find_page_tag_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, _ in spans:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def time_execution(func: Callable[P, R]) -> Callable[P, R]:
    """Log how long ``func`` took without changing what it returns.

    The duration is recorded in a ``finally`` block, so a slow failure is
    visible too. ``functools.wraps`` keeps the name, docstring and signature
    available to callers and to introspection.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info("%s took %.2f ms", func.__qualname__, elapsed_ms)

    return cast(Callable[P, R], wrapper)
