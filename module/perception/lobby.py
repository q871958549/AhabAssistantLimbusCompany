"""Lobby bottom-bar resource token parsing and ambiguous-G digit recovery.

Pure functions with zero screen/process I/O so both `tasks/*` and `scripts/ops/*`
share a single tested implementation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

DIGIT_TRANS = str.maketrans({"G": "6", "O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8"})
_AMBIGUOUS_G_RE = re.compile(r"(?=.*G)[1-9G][0-9G]{0,3}")
_NUMERIC_OR_G_RE = re.compile(r"[0-9G]{1,4}")
_EXACT_DIGITS_RE = re.compile(r"[0-9]{1,4}")


def parse_module_token(raw_txt: str) -> int | None:
    """Parse an OCR module balance token (tolerating common digit lookalikes) into [0, 9999]."""
    for part in re.split(r"[^0-9A-Za-z]+", str(raw_txt).strip()):
        if not part:
            continue
        if re.fullmatch(r"[0-9GOoIlSB]{1,4}", part):
            cleaned = part.translate(DIGIT_TRANS)
            if cleaned.isdigit():
                val = int(cleaned)
                if 0 <= val <= 9999:
                    return val
    return None


def parse_stamina_ratio(text: Any) -> tuple[int | None, int | None]:
    """Extract `(current, cap)` from a `'120/136'` or `'17 / 136'` stamina string."""
    if not isinstance(text, str):
        return None, None
    match = re.search(r"(\d+)\s*/\s*(\d+)", text)
    if not match:
        return None, None
    cur, cap = int(match.group(1)), int(match.group(2))
    if cur < 0 or cap <= 0:
        return None, None
    return cur, cap


def is_ambiguous_g_token(token: str) -> bool:
    """Return True when `token` is a 1–4 char digit string where at least one `6` read as `G`."""
    return bool(_AMBIGUOUS_G_RE.fullmatch(str(token).strip()))


def resolve_ambiguous_g_candidate(
    balance_tokens: Sequence[tuple[str, float, float, float]],
    *,
    min_score: float = 0.80,
    min_peak_score: float = 0.86,
    min_hits: int = 2,
    conflict_score: float = 0.75,
) -> str | None:
    """Identify a consistent G->6 candidate across multi-pass OCR tokens before binary verification."""
    g_hits = [
        (tok.replace("G", "6"), float(score))
        for tok, _cx, _cy, score in balance_tokens
        if float(score) >= min_score and is_ambiguous_g_token(tok)
    ]
    g_vals = {val for val, _ in g_hits}
    if len(g_hits) < min_hits or len(g_vals) != 1:
        return None
    if max(s for _, s in g_hits) < min_peak_score:
        return None
    cand_g = next(iter(g_vals))
    has_conflict = any(
        float(score) >= conflict_score
        and bool(_NUMERIC_OR_G_RE.fullmatch(str(tok)))
        and str(tok).replace("G", "6") != cand_g
        for tok, _cx, _cy, score in balance_tokens
    )
    return None if has_conflict else cand_g


def resolve_subthreshold_module_candidate(
    balance_tokens: Sequence[tuple[str, float, float, float]],
    *,
    min_hit_score: float = 0.70,
    min_peak_digit_score: float = 0.82,
    min_hits: int = 2,
    conflict_score: float = 0.65,
) -> str | None:
    """Identify a unanimous sub-0.90 module candidate across multi-pass OCR before binary verification.

    Requires >= `min_hits` (2) unanimous `[0-9G]{1,4}` reads (after `G->6`) at score >= 0.70,
    at least one exact-digit `[0-9]{1,4}` read with peak score >= 0.82 strictly exceeding any
    `G`-lookalike score, and zero conflicting or non-numeric tokens at score >= 0.65.
    """
    unanimous_hits: list[str] = []
    digit_scores: list[float] = []
    max_g_score = 0.0
    for tok, _cx, _cy, score in balance_tokens:
        s = str(tok).strip()
        sc = float(score)
        if sc < conflict_score:
            continue
        if not _NUMERIC_OR_G_RE.fullmatch(s):
            return None
        norm = s.replace("G", "6")
        if sc >= min_hit_score:
            unanimous_hits.append(norm)
        if _EXACT_DIGITS_RE.fullmatch(s):
            digit_scores.append(sc)
        elif is_ambiguous_g_token(s):
            max_g_score = max(max_g_score, sc)
    if len(unanimous_hits) < min_hits or len(set(unanimous_hits)) != 1 or not digit_scores:
        return None
    candidate = unanimous_hits[0]
    # Also ensure lower-band tokens in [conflict_score, min_hit_score) agree with candidate.
    for tok, _cx, _cy, score in balance_tokens:
        s = str(tok).strip()
        if float(score) >= conflict_score and s.replace("G", "6") != candidate:
            return None
    peak_digit = max(digit_scores)
    if peak_digit < min_peak_digit_score or max_g_score >= peak_digit:
        return None
    return candidate
