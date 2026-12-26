"""Dependency-inversion hooks allowing `tasks/*` to bind combat/event callbacks into `module/expert`.

Eliminates reverse imports (`module/expert/extreme_battle.py -> tasks.battle / tasks.event`)
so `module/expert` stays 100% pure domain logic while `tasks/` registers concrete UI/task
handlers upon import.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_on_defeat_hook: Callable[[], None] | None = None
_on_decision_event_hook: Callable[[], Any] | None = None
_on_choice_event_hook: Callable[[], bool] | None = None
_on_defeat_retry_controls_hook: Callable[[Any], tuple[tuple[int, int], tuple[int, int]] | None] | None = None


def register_battle_hooks(
    *,
    on_defeat: Callable[[], None] | None = None,
    on_decision_event: Callable[[], Any] | None = None,
    on_choice_event: Callable[[], bool] | None = None,
    on_defeat_retry_controls: Callable[[Any], tuple[tuple[int, int], tuple[int, int]] | None] | None = None,
) -> None:
    """Register task-layer callbacks without introducing upward imports in `module/`."""
    global _on_defeat_hook, _on_decision_event_hook, _on_choice_event_hook, _on_defeat_retry_controls_hook
    if on_defeat is not None:
        _on_defeat_hook = on_defeat
    if on_decision_event is not None:
        _on_decision_event_hook = on_decision_event
    if on_choice_event is not None:
        _on_choice_event_hook = on_choice_event
    if on_defeat_retry_controls is not None:
        _on_defeat_retry_controls_hook = on_defeat_retry_controls


def find_defeat_retry_controls(shot: Any) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Resolve defeat-retry button coordinates via registered task hook or pure perception fallback."""
    if callable(_on_defeat_retry_controls_hook):
        return _on_defeat_retry_controls_hook(shot)
    from module.perception.mirror_gate import defeat_retry_controls

    return defeat_retry_controls(shot)


def notify_battle_defeat() -> bool:
    """Invoke the registered defeat counter hook if bound."""
    if callable(_on_defeat_hook):
        _on_defeat_hook()
        return True
    return False


def run_decision_event() -> bool:
    """Invoke the registered mid-battle abnormality check handler if bound."""
    if callable(_on_decision_event_hook):
        _on_decision_event_hook()
        return True
    return False


def run_choice_event() -> bool:
    """Invoke the registered mid-battle choice handler if bound."""
    if callable(_on_choice_event_hook):
        return bool(_on_choice_event_hook())
    return False


__all__ = [
    "notify_battle_defeat",
    "register_battle_hooks",
    "run_choice_event",
    "run_decision_event",
]
