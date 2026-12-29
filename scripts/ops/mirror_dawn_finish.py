"""Finish the optional-floor prompt after a verified three-wave farm recovery."""

from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path

from scripts.ops.mirror_state import read_json

TITLE = "黎明后贯穿而来之楔"
CANDIDATES = {TITLE, TITLE[:-1], TITLE[:-1] + "楼"}
KIND = "dawn_extension"


def stopped(s: dict) -> bool:
    return (
        s.get("outcome") == "recovery_denied"
        and s.get("mode") == "farm_hard"
        and s.get("team") == 2
        and s.get("error_detail") == "五层加层提示或原局已变化，保留现场"
        and set(s) == {"mode", "team", "outcome", "error_detail", "timestamp"}
    )


def exact_title(path: Path) -> bool:
    """The last character of the full-frame OCR can change with map lighting."""
    from PIL import Image, ImageOps

    from scripts.ops.inspect_screen import _run_ocr_on_image

    try:
        with Image.open(path) as img:
            if img.size != (2560, 1440):
                return False
            # Five archived views read .933–.965 after inverting the dim title band.
            band = ImageOps.invert(ImageOps.autocontrast(img.crop((80, 235, 427, 307)).convert("L")))
            rows = _run_ocr_on_image(band.resize((694, 144)), quiet=False)
        return len(rows) == 1 and rows[0]["text"] == TITLE and 0.90 <= rows[0]["score"] <= 1
    except (OSError, TypeError, KeyError, ValueError, RuntimeError):
        return False


def read_prompt(display: str, path: Path | None = None) -> tuple:
    """Preserve the existing full dialog, hazard, ownership, position and balance checks."""
    from scripts.ops import mirror_recovery as rc

    if path is None:
        with tempfile.TemporaryDirectory(prefix="aalc-floor-choice-") as tmp:
            return read_prompt(display, Path(tmp) / "prompt.png")
    screen, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
    prompt = None if code else rc._farm_extension(screen)
    if prompt and prompt[0] in CANDIDATES and screen.get("image_size") == [2560, 1440]:
        if not exact_title(path):
            raise rc.RecoveryDenied("五层卡包标题未得到独立确认")
        prompt = (TITLE, *prompt[1:])
    return screen, prompt


def end_marker(h: dict, rec: dict, stop: float) -> list[int] | None:
    """A real third wave followed by the original battle returning to the map."""
    rows = h["recent_transitions"]
    before, last = rows[-2:]
    match = re.fullmatch(r"floor 5 observed wave=3/3 game_turn=(\d{1,3}) #\d+", before["detail"])
    if (
        not match
        or int(match[1]) < 3
        or not last["scene"] == before["scene"] == h["scene"] == "battle"
        or not last["floor"] == before["floor"] == h["floor"] == 5
        or not last["detail"] == h["detail"] == "floor 5"
        or not before["seq"] + 1 == last["seq"] == h["progress_seq"]
        or h["modules_before"] != rec["modules_before"]
        or h.get("battle")
        or not rec["confirmed_at"]
        <= h["started_at"]
        <= before["timestamp"]
        < last["timestamp"]
        == h["last_progress_at"]
        <= stop
        or stop - last["timestamp"] > 45
        or not 0 < last["duration_sec"] <= 1805
    ):
        return None
    return [3, 3, int(match[1])]


def describe(source: Path, s: dict, h: dict) -> dict:
    from scripts.ops import mirror_dawn_handoff as dawn
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    try:
        stop = (source / "cycle_summary.json").stat().st_mtime
        rec = read_json(source / "recovery.json")
        old = rec["repair"]
        marker = end_marker(h, rec, stop)
        if (
            not stopped(s)
            or not marker
            or not 0 <= rr.now() - stop <= 3600
            or source.is_symlink()
            or source not in rr._files(source, False)
            or any(
                (source / name).is_symlink() for name in ("cycle_summary.json", "recovery.json", "last_progress.json")
            )
            or old["kind"] != "dawn_retry"
            or old["game"] != rr.game_start()
            or rec["attempt"] != 1
            or rec["resumed_scene"] != "battle"
            or rec["verified_hud"] != list(dawn.HUD)
            or not re.fullmatch(r"farm_\d{8}_\d{6}", rec["source"])
            or not re.fullmatch(r"farm_\d{8}_\d{6}", old["origin"])
        ):
            raise ValueError
        ledger = source.parent / rec["source"]
        saved, beat = (read_json(ledger / name) for name in ("cycle_summary.json", "last_progress.json"))
        base = rc._describe_interruption(ledger, "farm_hard", 2, "value", saved, beat)
        path = rr._path(old)
        token = read_json(path) if not path.is_symlink() else {}
        if (
            token.get("target") != source.name
            or token["checkpoint"] != dict(base, repair=old)
            or not token["at"] <= rec["confirmed_at"] <= token["at"] + 180
            or any(rec.get(k) != v for k, v in token["checkpoint"].items())
            or dawn.evidence(ledger, saved, beat, base) != old
            or type(saved["last_map_starlight"]) is not int
            or saved["last_map_starlight"] <= 0
        ):
            raise ValueError
        repair = dict(
            kind=KIND,
            origin=old["origin"],
            ledger=ledger.name,
            pack=TITLE,
            team=2,
            floor=5,
            game=old["game"],
            map_stars=saved["last_map_starlight"],
        )
        return dict(
            mode="farm_hard",
            team=2,
            preset="value",
            source=source.name,
            attempt=rec["attempt"] + 1,
            floor=5,
            modules_before=rec["modules_before"],
            entry_starlight=rec["entry_starlight"],
            started_at=h["started_at"],
            last_progress_at=h["last_progress_at"],
            interrupted_at=stop,
            last_scene="mirror_map",
            last_wave_turn=marker,
            skip_skill_floor=None,
            repair=repair,
        )
    except rr.ERRORS:
        raise rc.RecoveryDenied("五层战后无法对应同一局三波战凭据") from None


def checkpoint(source: Path, s: dict, h: dict, mode: str, team: int, preset: str) -> dict:
    from scripts.ops import managed_display
    from scripts.ops import mirror_repair as rr

    rr._require((mode, team, preset) == ("farm_hard", 2, "value"))
    info = describe(source, s, h)
    path = rr._path(info["repair"])
    rr._require(not path.exists() and not path.is_symlink(), "五层加层提示已有交接记录")
    if rr._files(source, False)[-1:] == [source]:
        display = managed_display.required()
        rr._require(rr._owned(info, display))
        _, p = read_prompt(display)
        rr._require(
            p and p[:2] == (TITLE, info["repair"]["map_stars"]) and rr._owned(info, display), "未确认原局加层提示或星芒"
        )
    return info


def land(source: Path, out: Path, info: dict, initial: dict, display: str, minimum: int) -> tuple[bool, int]:
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    stars = info["repair"]["map_stars"]
    first = rc._farm_extension(initial)
    rr._require(info["modules_before"] >= max(20, minimum) and first and first[0] in CANDIDATES and first[1] == stars)
    for n in (1, 2):
        _, p = read_prompt(display, out / f"recover_extension_{n}.png")
        rr._require(p and p[:2] == (TITLE, stars) and math.dist(first[2], p[2]) <= 5 and rr._owned(info, display))
    # Only the mirror's existing decline hook may click Cancel. It will read the full panel twice again.
    rr._reserve(source, out, info, display)
    info["verified_extension"] = [TITLE, stars]
    rc.record_resume(info, out, "mirror_map")
    return True, info["modules_before"]


def restore(advisor, source: Path, s: dict, h: dict, info: dict, original: dict) -> bool:
    from scripts.ops import mirror_recovery as rc

    plan = info["repair"]
    if (
        original != describe(source, s, h)
        or info["resumed_scene"] != "mirror_map"
        or info["verified_extension"] != [TITLE, plan["map_stars"]]
    ):
        return False
    saved = read_json(source.parent / plan["ledger"] / "cycle_summary.json")
    if not rc._restore_history(advisor, saved):
        return False
    advisor.current_pack_name = TITLE
    advisor.confirmed_pack = (5, TITLE)
    return True
