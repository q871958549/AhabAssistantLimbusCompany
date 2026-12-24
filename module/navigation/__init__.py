"""Pure-Python page recognition and safe return-navigation graph."""

from .navigator import NavResult, return_to_lobby
from .page_graph import (
    CORE_PAGES,
    PAGES,
    NavStep,
    PageMatch,
    PageSpec,
    classify_page,
    next_return_step,
    normalize,
)

__all__ = [
    "CORE_PAGES",
    "NavResult",
    "NavStep",
    "PAGES",
    "PageMatch",
    "PageSpec",
    "classify_page",
    "next_return_step",
    "normalize",
    "return_to_lobby",
]
