"""Domain values shared by the Schemacraft recognizer and rules."""

from __future__ import annotations

from dataclasses import dataclass

from module.navigation.page_graph import normalize


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int
    score: float


@dataclass(frozen=True)
class Observation:
    page: str
    words: tuple[Word, ...]
    detail: str = ""
    selected: tuple[int, ...] | None = None
    eligible: tuple[tuple[int, int], ...] = ()
    ineligible: tuple[tuple[int, int], ...] = ()
    offers: tuple[tuple[int, int, int], ...] = ()

    def button(self, label: str) -> Word | None:
        matches = [w for w in self.words if normalize(w.text) == label]
        return matches[0] if len(matches) == 1 and matches[0].score >= 0.90 else None


@dataclass(frozen=True)
class Action:
    kind: str
    x: int
    y: int

    def matches(self, other: Action | None) -> bool:
        return (
            other is not None and self.kind == other.kind and abs(self.x - other.x) <= 6 and abs(self.y - other.y) <= 6
        )
