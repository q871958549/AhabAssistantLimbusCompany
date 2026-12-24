"""Dependency-injected return-to-lobby state-machine navigator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .page_graph import NavStep, classify_page, next_return_step

Observation = list[tuple[str, int, int]]
ObserveFn = Callable[[], Observation]
ActFn = Callable[[NavStep, Observation], bool]


@dataclass(frozen=True)
class NavResult:
    """Outcome of a guarded return-to-lobby run."""

    ok: bool
    path: list[str]
    reason: str


def return_to_lobby(
    observe: ObserveFn,
    act: ActFn,
    *,
    max_steps: int = 6,
    max_same_page: int = 2,
) -> NavResult:
    """Step back to `lobby` only along recognized safe clicks, stopping on danger/stuck."""
    path: list[str] = []
    last_page: str | None = None
    same_count = 0
    actions_taken = 0

    while True:
        items = observe()
        match = classify_page([item[0] for item in items])
        page = match.name
        path.append(page)

        if page == "lobby":
            return NavResult(ok=True, path=path, reason="reached_lobby")

        if page in ("danger", "battle", "unknown"):
            return NavResult(ok=False, path=path, reason=page)

        step = next_return_step(page)
        if step is None:
            return NavResult(ok=False, path=path, reason=f"no_return_step:{page}")

        if page == last_page:
            same_count += 1
        else:
            last_page = page
            same_count = 1
        if same_count > max_same_page:
            return NavResult(ok=False, path=path, reason="stuck")

        if actions_taken >= max_steps:
            return NavResult(ok=False, path=path, reason="max_steps")

        if not act(step, items):
            return NavResult(ok=False, path=path, reason=f"act_failed:{page}")
        actions_taken += 1
