"""Reconcile a full farm reward when the final balance was still animating."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from PIL import Image

from scripts.ops.mirror_report import _receipt_dialog
from scripts.ops.mirror_state import read_json, write_json


def capture_offer(run: Path, shot) -> None:
    """Keep the existing claim frame. Saving evidence must not trigger another input."""
    try:
        if shot is not None:
            shot.save(run / "reward_offer.png")
    except OSError as exc:
        logging.warning("未能保存领取前的星芒和模块报价 %s", exc)


def _frames(run, following, private, opening):
    offer = run / "reward_offer.png"
    award = run / "reward_pending_total.png"
    if not offer.exists():
        # Older live controllers can have an independent, read-only observer.
        record = read_json(private / "observation.json")
        if record.get("run") != run.name:
            return None
        rows = record.get("observations", [])
        earned = next((row for row in rows if row.get("kind") == "award"), None)
        if not earned:
            return None
        price = next((row for row in reversed(rows)
                      if row.get("kind") == "offer" and row["at"] < earned["at"]), None)
        if not price:
            return None
        for row in (price, earned):
            if not re.fullmatch(rf"{row['kind']}-[0-9]+\.png", row["path"]):
                return None
            if _digest(private / row["path"]) != row["sha256"]:
                return None
        offer = private / price["path"]
        if not award.exists():
            award = private / earned["path"]
    return (opening / "starlight_entry.png", offer, award, following / "starlight_entry.png")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ocr(path):
    from scripts.ops.inspect_screen import _run_ocr_on_image

    with Image.open(path) as shot:
        return _run_ocr_on_image(shot, quiet=False), shot.size


def _field(screen, cx, cy, rx, ry):
    items, (width, height) = screen
    matches = [i for i in items if abs(i["cx"] * 2560 / width - cx) < rx
               and abs(i["cy"] * 1440 / height - cy) < ry]
    if len(matches) == 1 and (matches[0].get("score") or 0) >= .85:
        return matches[0]["text"].replace(" ", "").replace("−", "-")
    return None


def _opening(screen, balance):
    tokens = {item["text"].replace(" ", "") for item in screen[0]}
    return ({"西西弗的星之恩惠", "拥有", "可用"} <= tokens
            and _field(screen, 1667, 94, 106, 32) == str(balance))


def _opening_run(run, summary, earlier, window):
    """Follow only adjacent, verified saves back to the original bonus screen."""
    from scripts.ops.mirror_recovery import checkpoint

    while resume := summary.get("recovery"):
        # Use the directory from the report inventory, never a path from a save.
        source = next(earlier, None)
        if not source or source.parent != run.parent or source.name != resume.get("source"):
            return None
        expected = checkpoint(source, "farm_hard", summary["team"], "value")
        if (resume != read_json(run / "recovery.json")
                or any(resume.get(k) != v for k, v in expected.items())
                or resume.get("resumed_scene") not in {"mirror_map", "shop", "battle"}
                or summary.get("start_floor") != expected["floor"]
                or summary.get("starlight_preset") != "value" or summary.get("opening_cost") != 0
                or summary.get("entry_starlight") != expected["entry_starlight"]
                or summary["modules_before"] < expected["modules_before"]):
            return None
        finished = (source / "cycle_summary.json").stat().st_mtime
        resumed = read_json(run / "last_progress.json")["started_at"]
        if not (window["start"] <= expected["started_at"] <= expected["last_progress_at"]
                <= finished <= resume["confirmed_at"] <= resumed <= window["end"]):
            return None
        run, summary = source, read_json(source / "cycle_summary.json")
    if summary.get("start_floor") or (run / "resume_before.png").exists():
        return None
    return run


def farm_credit(run, following, window, state, *, save=False, earlier=()):
    """For reporting only. Never use a map value or adjacent balance alone."""
    if not following:
        return None
    try:
        prior, nxt = (read_json(p / "cycle_summary.json") for p in (run, following))
        if (prior.get("mode") != "farm_hard" or prior.get("team") not in (1, 2)
                or nxt.get("recovery") or nxt.get("start_floor") or (following / "resume_before.png").exists()):
            return None
        if (prior.get("outcome") != "completed" or prior.get("max_floor") != 5
                or prior.get("starlight_after") is not None):
            return None
        start, end = prior.get("entry_starlight"), nxt.get("entry_starlight")
        before, after = prior.get("modules_before"), prior.get("modules_after")
        if any(type(v) is not int or v < 0 for v in (start, end, before, after)) or before <= after:
            return None
        # At 1100 the managed handoff starts team 2 regardless of the farming
        # team. Require its additional opening confirmation before crediting the farm.
        full = nxt.get("mode") == "endless_15f"
        if full:
            if (following.parent != run.parent / "mirror_loop"
                    or not re.fullmatch(r"farm_[0-9]{8}_[0-9]{6}", run.name)
                    or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", following.name)
                    or prior.get("starlight_preset") != "value" or nxt.get("starlight_preset") != "full_3"
                    or nxt.get("start_floor") != 0 or nxt.get("team") != 2
                    or end < 1100 or type(nxt.get("modules_before")) is not int
                    or not 10 <= after <= nxt["modules_before"]):
                return None
        elif (nxt.get("mode") != "farm_hard" or following.parent != run.parent
              or nxt.get("team") != 3 - prior["team"]):
            return None
        private = state / run.name
        opening = _opening_run(run, prior, iter(earlier), window)
        if not opening:
            return None
        paths = _frames(run, following, private, opening)
        if not paths or not all(p.is_file() for p in paths):
            return None
        timing = read_json(run / "last_progress.json")
        origin = timing if opening == run else read_json(opening / "last_progress.json")
        new_start = read_json(following / "last_progress.json")["started_at"]
        finished = (run / "cycle_summary.json").stat().st_mtime
        opened, offered, received, reopened = (p.stat().st_mtime for p in paths)
        if not (window["start"] <= origin["started_at"] <= opened <= origin["last_progress_at"]
                and origin["started_at"] <= timing["started_at"] <= timing["last_progress_at"]
                <= offered <= received <= finished < new_start <= reopened <= window["end"]
                and new_start - finished <= 90):
            return None
        if full:
            verified = following / "verified_opening.png"
            if not verified.is_file() or not reopened < verified.stat().st_mtime <= window["end"]:
                return None
            paths = (*paths, verified)
        delta, cost = end - start, before - after
        # Reuse a successful OCR pass only for the same four image contents
        # and the same expected values. Re-evaluate the timing guards every time.
        cache = private / "verified_credit.json"
        proof = dict(version=1, run=run.name, following=following.name, opening=start, closing=end,
                     cost=cost, delta=delta, hashes=[_digest(p) for p in paths])
        if opening != run:
            proof["source"] = opening.name
        if read_json(cache) == proof:
            return delta
        entry, offer, award, *next_entries = map(_ocr, paths)
        if not (_opening(entry, start) and all(_opening(frame, end) for frame in next_entries)
                and _receipt_dialog(*award, pending_total=True)
                and _field(offer, 994, 872, 90, 30) == "星芒"
                and _field(offer, 994, 940, 90, 28) in (str(delta), f"{delta:+d}")
                and _field(offer, 1723, 1090, 90, 40) == "领取"
                and _field(offer, 1938, 1090, 50, 40) == str(-cost)):
            return None
        if proof["hashes"] != [_digest(p) for p in paths]:
            return None
        if save:
            write_json(cache, proof)
        return delta
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        logging.warning("跳过无法核对的镜牢收支 %s %s", run.name, exc)
        return None
