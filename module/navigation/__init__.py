"""Pure-Python page recognition and safe return-navigation graph."""

from .navigator import NavResult, return_to_lobby
from .page_graph import (
    CORE_PAGES,
    PAGES,
    NavStep,
    PageMatch,
    PageSpec,
    ReturnPlan,
    classify_page,
    is_return_action_allowed,
    is_settings_overlay,
    next_return_step,
    normalize,
    plan_return_action,
)

__all__ = [
    "CORE_PAGES",
    "NavResult",
    "NavStep",
    "PAGES",
    "PageMatch",
    "PageSpec",
    "ReturnPlan",
    "classify_page",
    "is_return_action_allowed",
    "is_settings_overlay",
    "next_return_step",
    "normalize",
    "plan_return_action",
    "return_to_lobby",
]
