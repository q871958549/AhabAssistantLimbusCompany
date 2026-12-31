"""Reconcile a full farm reward when the final balance was still animating."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

from PIL import Image

from scripts.ops.mirror_report import _receipt_dialog, receipt_balance
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import push_matches  # noqa: E402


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


def moved_award(mirror, run, first, auto):
    """A shifting checkmark invalidates both positions. Never press the background claim."""
    from scripts.ops.inspect_screen import _run_ocr_on_image

    entry = getattr(mirror, "entry_starlight", None)
    if (getattr(mirror, "floor", None) != 15 or type(entry) is not int or entry < 1100
            or getattr(mirror, "_receipt_submitted", False)):
        return None
    try:
        for key, shot in (("first", first), ("next", auto.screenshot)):
            if shot is not None:
                with (run / f"reward_shift_{key}.png").open("xb") as stream:
                    shot.save(stream, format="PNG", compress_level=1)
        previous = auto.screenshot
        last = None
        for _ in range(2):
            auto.sleep(.25)
            pos = auto.find_element("mirror/claim_reward/rewards_acquired_assets.png", take_screenshot=True,
                                    model="normal", threshold=.90)
            fresh = auto.screenshot
            if (not pos or fresh is None or fresh is first or fresh is previous or fresh.size != (2560, 1440)
                    or abs(pos[0]-1233) > 40 or abs(pos[1]-941) > 18
                    or (last and max(abs(a-b) for a,b in zip(last,pos,strict=True)) > 5)):
                return None
            items = _run_ocr_on_image(fresh, quiet=False)
            page = items, fresh.size
            if (not _receipt_dialog(*page)
                    or _field(page, 471, 843, 125, 33) != "15层[EXTREME]"
                    or _field(page, 474, 974, 90, 40) != "总进度"
                    or _field(page, 470, 1075, 90, 40) != "100%"
                    or _field(page, 1311, 944, 56, 30) != "确认"
                    or (receipt_balance(*page, entry) is None and not _receipt_dialog(*page, pending_total=True))):
                return None
            last, previous = pos, fresh
        # The normal receipt observer must still validate and archive this exact frame.
        return last if auto.screenshot is previous else None
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        logging.warning("十五层移动回执核验失败，未确认 %s", exc)
        return None


def _opening(screen, balance):
    tokens = {item["text"].replace(" ", "") for item in screen[0]}
    return ({"西西弗的星之恩惠", "拥有", "可用"} <= tokens
            and (_field(screen, 1667, 94, 106, 32) or "").replace(",", "") == str(balance))


_OWNED_CROPS = ((1560, 60, 1775, 125), (1608, 53, 1742, 131))


def _owned_field_visible(path, screen, balance, *, report_icon=False):
    """Check the anchors and reject numeric conflicts before any cropped reads."""
    items, (width, height) = screen
    if (type(balance) is not int or not 100 <= balance <= 9999 or path.is_symlink()
            or height < 720 or abs(width / height - 16 / 9) > .02):
        return False
    if (any(word in i["text"] for i in items for word in ("确认", "取消", "是否", "放弃", "购买"))
            or _field(screen, 495, 89, 175, 35) != "西西弗的星之恩惠"
            or _field(screen, 1488, 95, 62, 30) != "拥有" or _field(screen, 1885, 96, 62, 30) != "可用"):
        return False
    candidates = [i for i in items if abs(i["cx"] * 2560 / width - 1667) < 106
                  and abs(i["cy"] * 1440 / height - 94) < 32]
    if len(candidates) != 1:
        return False
    token = candidates[0]
    if report_icon:
        return (100 <= balance <= 999 and (width, height) == (2560, 1440)
                and token.get("text") == f"本{balance}" and 0 < (token.get("score") or 0) < .85
                and abs(token["cx"]-1669) <= 10 and abs(token["cy"]-98) <= 6)
    clean = str(token.get("text") or "").replace(" ", "").replace(",", "")
    return (_opening(screen, balance)
            or (0 < (token.get("score") or 0) < .85 and abs(token["cx"] * 2560 / width - 1667) <= 25
                and len(clean) == len(str(balance))
                and bool(re.fullmatch(r"[A-Za-z0-9]{3,4}", clean))
                and any(ch.isdigit() for ch in clean)
                and any(ch.isalpha() for ch in clean)))


def _archived_opening(path, screen, balance):
    """Offline accounting only. Never replace a numeric reading or authorize game input."""
    if _opening(screen, balance):
        return True
    if not _owned_field_visible(path, screen, balance):
        return (type(balance) is int and 1000 <= balance < 1100
                and _narrow_owned(path, screen, balance, farm_archive=True))
    width, height = screen[1]

    # Full-page OCR read the upright 784 as h82. Use
    # two independent crops of the owned balance, never the available bonus.
    import numpy as np

    from module.ocr import ocr
    from scripts.ops.mirror_recovery import upright_digits

    with Image.open(path) as image:
        if image.size != (width, height):
            return False
        for box in _OWNED_CROPS:
            digits = image.crop(tuple(round(x * height / 1440) for x in box)).convert("RGB")
            if upright_digits(ocr.engine, np.asarray(digits)) != str(balance):
                return False
    return True


def _final_six(token, balance):
    """Only the last glyph may be ambiguous. Never discard a competing digit."""
    if re.fullmatch(r"11[02-9]6", str(balance)):
        # Two leading ones shift the star and the first digits. In this layout
        # OCR split the last 6 into G6. Require *all* four digits to agree.
        return (token["text"] == str(balance)[:3] + "G6" and .80 <= (token.get("score") or 0) <= 1
                and abs(token["cx"] - 1666) <= 3 and abs(token["cy"] - 97) <= 3)
    return (re.fullmatch(r"1[02-9]{2}6", str(balance)) is not None
            and token["text"] == str(balance)[:3] + "G" and .80 <= (token.get("score") or 0) <= 1
            and abs(token["cx"] - 1663) <= 3 and abs(token["cy"] - 98) <= 3)


def _narrow_owned(path: Path, screen: tuple, balance: int, *, farm_archive=False) -> bool:
    """Check the exact glyph layout and two crops. Never replace a conflicting digit."""
    items, size = screen
    if (type(balance) is not int or not (1000 <= balance < 1100 if farm_archive else 1100 <= balance <= 9999)
            or size != (2560, 1440)
            or not path.is_file() or path.is_symlink()
            or _field(screen, 495, 89, 175, 35) != "西西弗的星之恩惠"
            or _field(screen, 1488, 95, 62, 30) != "拥有" or _field(screen, 1885, 96, 62, 30) != "可用"
            or _field(screen, 2392, 1340, 106, 65) != "完成"
            or any(word in i["text"] for i in items for word in ("确认", "取消", "是否", "放弃", "购买", "确定"))):
        return False
    tokens = [i for i in items if 1560 <= i["cx"] <= 1775 and 60 <= i["cy"] <= 125]
    if farm_archive:
        # The top border can be decoded as a faint C above a completely
        # missed number. No token inside the field can be discarded.
        border = [i for i in items if 1560 <= i["cx"] <= 1775 and 53 <= i["cy"] < 60]
        if tokens or (border and (len(border) != 1 or border[0]["text"] != "C"
                or abs(border[0]["cx"] - 1650) > 4 or not 0 < (border[0].get("score") or 0) < .75)):
            return False
        six = False
    else:
        if len(tokens) != 1:
            return False
        six = _final_six(tokens[0], balance)
        if not six and (tokens[0]["text"] != str(balance)
                or not .80 <= (tokens[0].get("score") or 0) < .85
                or abs(tokens[0]["cx"] - 1670) > 4 or abs(tokens[0]["cy"] - 97) > 4):
            return False
    from copy import copy

    import cv2
    import numpy as np

    from module.ocr import ocr

    with Image.open(path) as im:
        if im.size != size:
            return False
        band = np.asarray(im.crop((1590, 60, 1745, 125)).convert("L"))
        ink = (band > 120).astype(np.uint8)
        parts = sorted((x,y,w,h) for x,y,w,h,area in cv2.connectedComponentsWithStats(ink)[2][1:] if area > 80)
        if len(parts) != 5:
            return False
        if six and str(balance).startswith("11"):
            star, starts = (21, 18, 35, 36), (65, 79, 94, 114)
        elif six or farm_archive:
            star, starts = (14, 20, 36, 35), (59, 73, 94, 114)
        else:
            star, starts = (28, 18, 35, 36), (72, 86, 99, 114)
        if any(abs(a-b) > 2 for a, b in zip(parts[0], star, strict=True)):
            return False
        for (x,y,w,h), start, digit in zip(parts[1:], starts, str(balance), strict=True):
            if (abs(x-start) > 2 or abs(y-19) > 2 or abs(h-34) > 2
                    or abs(w - (9 if digit=="1" else 14)) > 1):
                return False
        # A 6 has an open upper right, a solid middle bar and a closed lower counter.
        if six:
            glyph = ink[y:y+h, x:x+w]
            if (glyph[9:14, 8:].any() or not glyph[17:19, 2:-2].all()
                    or glyph[22:27, 6:9].any() or not glyph[22:27, -3:-1].all()):
                return False
        crops = (((1648,63,1736,127), (1650,63,1731,126)) if six
                 else ((1656,69,1725,122), (1654,66,1727,125)))
        if farm_archive:
            crops = _OWNED_CROPS
        for box in crops:
            read = copy(ocr.engine)(np.asarray(im.crop(box).convert("RGB")), use_cls=False)
            if (tuple(read.txts or ()) != (str(balance),) or len(read.scores or ()) != 1
                    or not .98 <= float(read.scores[0]) <= 1):
                return False
    return True


def matched_push_opening(run: Path, screen: dict, balance: int) -> bool:
    """Require two chronological captures and independent reads of the original opening."""
    first, second = run/"starlight_entry.png", run/"verified_opening.png"
    try:
        if (screen.get("saved_path") != str(second) or run.is_symlink()
                or any(p.is_symlink() or not p.is_file() for p in (first, second)) or first.samefile(second)
                or not 0 < second.stat().st_mtime - first.stat().st_mtime <= 15):
            return False
        hashes = [_digest(p) for p in (first, second)]
        # The surrounding animation may move, but the complete numeric field must not.
        items = screen["ocr_items"]
        six = any(_final_six(i, balance) for i in items)
        box = (1590, 60, 1745, 127) if six else (1654, 66, 1727, 125)
        with Image.open(first) as left, Image.open(second) as right:
            if left.crop(box).convert("RGB").tobytes() != right.crop(box).convert("RGB").tobytes():
                return False
        original = _ocr(first)
        return (six == any(_final_six(i, balance) for i in original[0])
                and _narrow_owned(second, (items, tuple(screen["image_size"])), balance)
                and _narrow_owned(first, original, balance)
                and hashes == [_digest(p) for p in (first, second)])
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logging.warning("入口星芒局部核验失败，保留现场 %s", exc)
        return False


def _report_opening(path, screen, balance):
    """Reporting only. A star merged into 本809 needs both the artwork and two numeric reads."""
    if _archived_opening(path, screen, balance) or _narrow_owned(path, screen, balance):
        return True
    if not _owned_field_visible(path, screen, balance, report_icon=True):
        return False

    import cv2
    import numpy as np

    from module.ocr import ocr
    from scripts.ops.mirror_recovery import upright_digits

    with Image.open(path) as image:
        if image.size != screen[1]:
            return False
        band = np.asarray(image.crop((1590, 60, 1745, 125)).convert("L"))
        parts = sorted((x, y, w, h, area) for x, y, w, h, area in
                       cv2.connectedComponentsWithStats((band > 120).astype(np.uint8))[2][1:] if area > 15)
        if not parts:
            return False
        x, y, w, h, area = parts[0]
        if (abs(x-28) > 2 or abs(y-18) > 2 or abs(w-35) > 2 or abs(h-36) > 2 or not 230 <= area <= 340):
            return False
        digits = [p for p in parts if p[0] >= x+w]
        if len(digits) != 3 or any(abs(left-center) > 2 or abs(top-19) > 2 or not 9 <= width <= 17
                                   or not 32 <= height <= 36
                                   for (left, top, width, height, _), center in zip(digits, (74, 94, 114), strict=True)):
            return False
        for box in ((1560, 60, 1775, 125), (1647, 64, 1733, 125)):
            if upright_digits(ocr.engine, np.asarray(image.crop(box).convert("RGB"))) != str(balance):
                return False
    return True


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
                or (resume.get("resumed_scene") not in {"mirror_map", "shop", "battle"}
                    and not (expected.get("event_stop") and resume.get("resumed_scene") == "event"))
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


def push_clear_candidate(summary: dict) -> bool:
    """Only an eligible paid push above the farming floor can lead to another entrance."""
    return _paid_push_candidate(summary) and summary["modules_after"] >= 10


def _paid_push_candidate(summary: dict) -> bool:
    """Separate the conditions at entry from the balance required to keep playing."""
    before, after = summary.get("modules_before"), summary.get("modules_after")
    entry, paid = summary.get("entry_starlight"), summary.get("starlight_after")
    return (push_matches(summary)
            and summary.get("starlight_preset") == "full_3" and summary.get("max_floor") == 15
            and summary.get("outcome") == "completed" and not summary.get("error_detail")
            and type(before) is int and type(after) is int and before >= 10 and before - after == 5
            and type(entry) is int and entry >= 1100
            and (paid is None or (type(paid) is int and paid >= max(30, entry - 930))))


_LINGERING_RECEIPT = "奖励确认后回执仍在，停止重复提交"


def allows_entrance_probe(summary: dict, expected: int) -> bool:
    from scripts.ops.mirror_animated_balance import allowed

    return farm_debit_candidate(summary) or allowed(summary, expected)


def farm_debit_candidate(summary):
    """A missing or lingering receipt may warrant a balance check, never another claim."""
    before, after = summary.get("modules_before"), summary.get("modules_after")
    start = summary.get("entry_starlight")
    resume = summary.get("recovery")
    fresh = not resume and summary.get("start_floor") == 0 and summary.get("opening_cost") == 30
    shop = (isinstance(resume, dict) and resume.get("farm_quote_hashes") and summary.get("team") == 2
            and summary.get("start_floor") == 4 and summary.get("opening_cost") == 0
            and summary.get("error_detail") == _LINGERING_RECEIPT)
    resumed = (isinstance(resume, dict) and resume.get("resumed_scene") == "battle"
               and summary.get("team") == 1 and summary.get("formation_number") == 3
               and summary.get("start_floor") == 5 and summary.get("opening_cost") == 0
               and summary.get("gift_systems") == ["charge", "tremor"] and summary.get("farm_policy") == "dual-v4"
               and summary.get("noir_dyehouse") is True and summary.get("noir_faust") == "10212"
               and summary.get("error_detail") == _LINGERING_RECEIPT and type(after) is int and after >= 20)
    return (summary.get("mode") == "farm_hard" and summary.get("team") in (1, 2)
            and summary.get("starlight_preset") == "value" and summary.get("max_floor") == 5
            and summary.get("outcome") == "exception:cannotOperateGameError"
            and summary.get("error_detail") in ("无法核实奖励回执，保留当前画面", _LINGERING_RECEIPT)
            and type(start) is int and (((fresh or bool(shop)) and 30 <= start < 1100) or (resumed and start >= 1100))
            and summary.get("starlight_after") is None and type(before) is int and type(after) is int
            and before - after == 5 and after >= 10)


def _offer_region(path, box, *, strict=False):
    from scripts.ops.inspect_screen import _run_ocr_on_image

    with Image.open(path) as image:
        scale = image.height / 1440
        if image.height < 720 or abs(image.width / image.height - 16/9) > .02:
            return []
        region = image.crop(tuple(round(v * scale) for v in box))
        items = _run_ocr_on_image(region, quiet=False)
        words = [i["text"].replace(" ", "").replace("−", "-")
                 for i in items if .90 <= (i.get("score") or 0) <= 1]
        return [] if strict and len(words) != len(items) else words


def _claim_price(path, page, cost):
    """Only fill an absent five-module quote. Never override weak or conflicting text."""
    if _field(page, 1723, 1090, 90, 40) != "领取":
        return False
    if _field(page, 1938, 1090, 50, 40) == str(-cost):
        return True
    items, (w, h) = page
    if (cost != 5 or path.is_symlink()
            or any(abs(i["cx"] * 2560 / w - 1938) < 50 and abs(i["cy"] * 1440 / h - 1090) < 40 for i in items)):
        return False
    return (sorted(_offer_region(path, (1530, 1030, 2010, 1150), strict=True)) == ["-5", "领取"]
            and _offer_region(path, (1890, 1030, 1999, 1155), strict=True) == ["-5"])


def _debit_origin(run, summary):
    """Bind the resumed fight to its sole paid opening before using either segment."""
    from scripts.ops.mirror_farm_history import farm_history

    if not summary.get("recovery"):
        return run, ()
    history = farm_history(run, summary)
    if len(history) != 1 or any((run / f).exists() or (run / f).is_symlink() for f in
                                ("lobby_before.png", "starlight_entry.png", "reward_after_receipt.png")):
        raise ValueError("无法核实原商店或存在重复开局和结算证据")
    first, _ = history[0]
    old = read_json(first / "cycle_summary.json")
    if (old.get("opening_cost") != 30 or old.get("start_floor") != 0 or old.get("recovery")
            or old.get("modules_after") is not None or any(first.glob("reward*.png"))
            or any((first / f).exists() for f in ("verified_reward.png", "lobby_after.png"))):
        raise ValueError("原局开销或结算状态不符")
    extra = (first / "recover_menu.png", first / "recover_empty.png", first / "last_progress.json",
             first / "cycle_summary.json", run / "recovery.json", run / "resume_before.png")
    return first, extra


def _shop_opening(menus, opening, amount):
    """Two prior empty menus, the opening labels and two independent owned-balance crops must agree."""
    from scripts.ops.inspect_screen import classify_screen
    from scripts.ops.mirror_recovery import empty_menu_value

    for p in menus:
        items, size = _ocr(p)
        panel = classify_screen(items)
        if panel.get("danger_flags") or empty_menu_value(dict(panel, ocr_items=items, image_size=size)) != amount:
            return False
    return (_owned_field_visible(opening, _ocr(opening), amount)
            and all(_offer_region(opening, box) == [str(amount)] for box in _OWNED_CROPS))


def _item_only_receipt(page, award, receipt):
    """A complete item overlay with no star panel can support a probe, never a star credit."""
    items, (w, h) = award
    token = _field(page, 1936, 728, 60, 32)
    if (not re.fullmatch(r"[1-9][0-9]{1,2}", token or "")
            or _field(award, 1310, 749, 72, 38) != token
            or any(1920 <= i["cx"] * 2560 / w <= 2430 and 330 <= i["cy"] * 1440 / h <= 1040 for i in items)
            or _offer_region(receipt, (1210, 705, 1410, 800)) != [token]):
        return False
    # Never reinterpret a partially drawn, unreadable star amount as an absent panel.
    with Image.open(receipt) as image:
        if image.size != (w, h) or h < 720 or abs(w / h - 16/9) > .02:
            return False
        box = tuple(round(x * h / 1440) for x in (2000, 340, 2300, 980))
        return image.crop(box).convert("L").getextrema()[1] <= 50


def _pass_frame(run: Path) -> tuple[Path, ...]:
    """Include the optional second frame in both runtime and historical fingerprints."""
    path = run / "reward_after_receipt.png"
    return (path,) if path.exists() or path.is_symlink() else ()


def _zero_star_counter(path: Path, frame: tuple) -> bool:
    """The single dim 0 can be missed by text detection. Require the entire outlined digit."""
    items, size = frame
    if size != (2560, 1440) or _field(frame, 2175, 357, 105, 38) != "星芒奖励":
        return False
    seen = [i["text"] for i in items if 2070 <= i["cx"] <= 2280 and 589 <= i["cy"] <= 729]
    if seen not in ([], ["0"]):
        return False
    with Image.open(path) as image:
        if image.size != size:
            return False
        mask = image.crop((2080, 600, 2270, 719)).convert("L").point(lambda v: 255 if v > 65 else 0)
    # A second glyph, partial digit or filled centre must never count as a zero.
    bars = ((81, 32, 88, 84), (100, 32, 107, 84), (88, 25, 100, 32), (88, 84, 100, 91))
    return (mask.getbbox() == (79, 23, 109, 93) and mask.crop((91, 36, 97, 80)).getbbox() is None
            and all(mask.crop(box).getextrema()[0] == 255 for box in bars))


def _pass_after_zero(page, award, receipt, late, after, start, delta):
    """Match the paid item and a distinct level-up frame before probing the next entrance."""
    token = _field(page, 1936, 728, 60, 32)
    stamp = receipt.stat().st_mtime
    if (not stamp < late.stat().st_mtime <= stamp + 5 or late.stat().st_mtime >= after.stat().st_mtime
            or not re.fullmatch(r"[1-9][0-9]{1,2}", token or "")
            or _field(award, 1310, 749, 72, 38) != token or not _zero_star_counter(receipt, award)
            or _offer_region(receipt.with_name("reward_offer.png"), (1870, 683, 2010, 775), strict=True) != [token]
            or _offer_region(receipt, (1210, 705, 1410, 800), strict=True) != [token]):
        return False
    update = _ocr(late)
    return (update[1] == award[1] and _field(update, 1019, 886, 90, 32) == "已拥有量"
            and _field(update, 1030, 971, 90, 42) == str(start)
            and _delayed_delta(update, start, late, debit=True) in (str(int(delta)), f"+{int(delta)}"))


def _upright_region(image, box):
    """Read one tightly bounded number directly, without rotation or text detection."""
    from copy import copy

    import numpy as np

    from module.ocr import ocr

    result = copy(ocr.engine)(np.asarray(image.crop(box).convert("RGB")), use_det=False, use_cls=False)
    if (result.txts is not None and result.scores is not None and len(result.txts) == len(result.scores) == 1
            and .95 <= result.scores[0] <= 1):
        return result.txts[0]
    return None


def _lobby_modules(path, frame, amount):
    """Confirm the reported module count, never replace a conflicting full-page number."""
    items, size = frame
    if _field(frame, 1963, 1311, 70, 35) != "驾驶席":
        return False
    if _field(frame, 922, 1282, 80, 36) == str(amount):
        return True
    if (size != (2560, 1440) or not 20 <= amount <= 99 or path.is_symlink()
            or any(t in i["text"] for i in items for t in ("确认", "购买", "取消", "是否", "放弃", "退出游戏"))):
        return False
    row = [i for i in items if 842 <= i["cx"] <= 1002 and 1246 <= i["cy"] <= 1318]
    if row and (len(row) != 1 or row[0]["text"] != str(amount) or not .75 <= (row[0].get("score") or 0) < .85
                or abs(row[0]["cx"] - 928) > 10 or abs(row[0]["cy"] - 1282) > 6):
        return False
    # Reject leading digits outside the tighter crop. Both boundaries must
    # independently reproduce the debit, including when the full page missed 71.
    with Image.open(path) as image:
        if image.size != size or image.crop((845, 1260, 907, 1302)).convert("L").getextrema()[1] > 162:
            return False
        return all(_upright_region(image, box) == str(amount)
                   for box in ((882, 1257, 970, 1310), (892, 1258, 968, 1308)))


def farm_debit_balance(run, summary, session_start):
    """Re-read both lobbies and the actual offer. The predicted balance is for comparison only."""
    if summary.get("outcome") == "completed":
        from scripts.ops.mirror_animated_balance import estimate

        return estimate(run, summary, session_start)
    if not session_start or not farm_debit_candidate(summary):
        return None
    try:
        from scripts.ops.mirror_farm_history import battle_debit_origin

        def origin_files():
            if summary["entry_starlight"] >= 1100:
                return battle_debit_origin(run, summary, session_start)
            return _debit_origin(run, summary)

        verified = origin_files()
        if not verified:
            return None
        origin, extra = verified
        shop = bool(extra) and summary["entry_starlight"] < 1100
        files = (origin / "lobby_before.png", origin / "starlight_entry.png", run / "last_progress.json",
                 run / "reward_offer.png", run / "lobby_after.png", run / "cycle_summary.json")
        before, opening, progress, offer, after, report = files
        files += extra
        receipt = run / "reward_pending_total.png"
        lingering = summary["error_detail"] == _LINGERING_RECEIPT
        if lingering:
            late = _pass_frame(run)
            files = (*files, receipt, *late)
        if (run.is_symlink() or any(p.is_symlink() or not p.is_file() for p in files)
                or (not lingering and (receipt.exists() or receipt.is_symlink()))
                or (run / "verified_reward.png").exists() or (origin / "resume_before.png").exists()):
            return None
        beat = read_json(progress)
        started = read_json(origin / "last_progress.json")["started_at"]
        if (read_json(report) != summary or beat.get("floor") != 5
                or beat.get("modules_before") != summary["modules_before"]
                or not (session_start <= before.stat().st_mtime <= started
                        <= opening.stat().st_mtime <= beat["last_progress_at"] <= progress.stat().st_mtime
                        <= offer.stat().st_mtime < after.stat().st_mtime <= report.stat().st_mtime)):
            return None
        fingerprints = [(_digest(p), p.stat().st_mtime_ns) for p in files]
        if shop and not (before.stat().st_mtime < extra[0].stat().st_mtime < extra[1].stat().st_mtime <= started
                          and _shop_opening(extra[:2], opening, summary["entry_starlight"])):
            return None
        page = _ocr(offer)
        delta = _field(page, 994, 940, 85, 30) or ""
        if (not re.fullmatch(r"[+]?[1-9][0-9]{0,2}", delta) or int(delta) > 250
                or _field(page, 1280, 244, 100, 32) != "探索结束奖励"
                or _field(page, 995, 874, 85, 30) != "星芒"
                or _field(page, 1723, 1090, 80, 38) != "领取"
                or _field(page, 1938, 1090, 50, 38) not in (None, "-5")
                or sorted(_offer_region(offer, (1530, 1030, 2010, 1150))) != ["-5", "领取"]
                or _offer_region(offer, (626, 673, 802, 988))[:3] != ["CLEAR", "5层", "[HARD]"]
                or (not extra and not _archived_opening(opening, _ocr(opening), summary["entry_starlight"]))
                or (extra and not shop and (late or not _opening(_ocr(opening), summary["entry_starlight"])))):
            return None
        if lingering:
            # The claim was already sent. Require this run's complete award
            # between the matching offer and the debited lobby, even on replay.
            if not offer.stat().st_mtime < receipt.stat().st_mtime < after.stat().st_mtime:
                return None
            award = _ocr(receipt)
            stars = (_field(award, 2175, 357, 105, 38) == "星芒奖励"
                     and _field(award, 2175, 659, 105, 70) in (str(int(delta)), f"+{int(delta)}"))
            if (not _receipt_dialog(*award, pending_total=True)
                    or _field(award, 471, 843, 98, 32) != "5层[HARD]"):
                return None
            if not (stars or (shop and _item_only_receipt(page, award, receipt))
                    or (not extra and late and _pass_after_zero(
                        page, award, receipt, late[0], after, summary["entry_starlight"], delta))):
                return None
        for shot, key in ((before, "modules_before"), (after, "modules_after")):
            home = _ocr(shot)
            if not _lobby_modules(shot, home, summary[key]):
                return None
        if (read_json(report) == summary and origin_files() == (origin, extra)
                and all(not p.is_symlink() for p in files)
                and fingerprints == [(_digest(p), p.stat().st_mtime_ns) for p in files]):
            return summary["entry_starlight"] + int(delta)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        logging.warning("无法核对五层报价和扣款，停止交接 %s", exc)
    return None


def _drive_only_files(refused, following, report, menu):
    """An unsuccessful trip to Drive must end before any Mirror menu or opening."""
    files = tuple(refused / f for f in ("lobby_before.png", "recover_lobby.png", "recover_drive.png",
                                        "cycle_summary.json"))
    if set(refused.iterdir()) != set(files):
        raise ValueError("导航核验目录含其他操作")
    paths = (*files, following / "lobby_before.png")
    times = [p.stat().st_mtime_ns for p in (report, *paths, menu)]
    if times != sorted(set(times)):
        raise ValueError("导航画面与下一局时间不符")
    return paths


def _unchanged_drive_balance(paths, modules):
    from scripts.ops.inspect_screen import classify_screen

    for p in paths:
        if p.suffix != ".png":
            continue
        shot = _ocr(p)
        screen = classify_screen(shot[0])
        if (screen["scene"] != "lobby" or screen["danger_flags"]
                or _field(shot, 1648, 1322, 70, 35) != "玻璃窗"
                or _field(shot, 1963, 1311, 70, 35) != "驾驶席"
                or _offer_region(p, (845, 1230, 1022, 1331)) != [str(modules)]):
            return False
    return True


def verified_debit_interval(run, following, window, state, *, save=False, refused=None):
    """Reconcile a failed receipt only after two empty menus and the next actual opening."""
    from scripts.ops.inspect_screen import classify_screen
    from scripts.ops.mirror_recovery import RecoveryDenied, empty_menu_value

    try:
        prior, nxt = (read_json(p / "cycle_summary.json") for p in (run, following))
        if (not farm_debit_candidate(prior) or following.parent != run.parent or following.is_symlink()
                or not run.name < following.name or not following.name.startswith("farm_")
                or nxt.get("mode") != "farm_hard" or nxt.get("team") != 3 - prior["team"]
                or nxt.get("start_floor") != 0 or nxt.get("recovery") or nxt.get("starlight_preset") != "value"
                or (following / "resume_before.png").exists() or type(nxt.get("modules_before")) is not int
                or nxt["modules_before"] < prior["modules_after"]):
            return None
        start, end = prior["entry_starlight"], nxt.get("entry_starlight")
        if type(end) is not int or not start < end < 1100:
            return None
        origin, extra = _debit_origin(run, prior)
        files = (origin / "starlight_entry.png", run / "reward_offer.png", origin / "lobby_before.png",
                 run / "lobby_after.png", run / "last_progress.json", *extra, run / "cycle_summary.json")
        if prior["error_detail"] == _LINGERING_RECEIPT:
            files = (*files[:-1], run / "reward_pending_total.png", *_pass_frame(run), files[-1])
        menu, empty, opening = (following / f for f in ("recover_menu.png", "recover_empty.png", "starlight_entry.png"))
        menus = (menu, empty)
        drive = ()
        if extra:
            middle = [p for p in run.parent.glob("farm_*") if p.is_dir() and run < p < following]
            if middle != ([refused] if refused else []):
                return None
        if refused is not None:
            # Distinguish a failed navigation (never entered) from a rejected
            # empty-menu reading, which must also corroborate the balance.
            rejection = read_json(refused / "cycle_summary.json")
            if (refused.parent != run.parent or refused.is_symlink() or not run.name < refused.name < following.name
                    or rejection.get("mode") != "farm_hard" or rejection.get("team") != nxt["team"]
                    or rejection.get("outcome") != "recovery_denied"
                    or any((refused / f).exists() for f in ("last_progress.json", "starlight_entry.png",
                                                           "reward_offer.png", "recover_empty.png"))):
                return None
            if rejection.get("error_detail") == "五层入口余额与扣款前报价不符，停止换队":
                attempt = refused / "recover_menu.png"
                if not (files[-1].stat().st_mtime < attempt.stat().st_mtime
                        <= (refused / "cycle_summary.json").stat().st_mtime < menu.stat().st_mtime):
                    return None
                menus = (attempt, *menus)
            elif (extra and rejection.get("error_detail") == "未确认导航按钮 home/mirror_dungeons_assets.png"
                  and set(rejection) == {"mode", "team", "outcome", "error_detail", "timestamp"}):
                drive = _drive_only_files(refused, following, files[-1], menu)
            else:
                return None
        paths = (*files, *drive, *menus, opening)
        if any(p.is_symlink() or not p.is_file() for p in paths):
            return None
        first, final = files[0].stat().st_mtime, opening.stat().st_mtime
        new_start = read_json(following / "last_progress.json")["started_at"]
        if not (window["start"] <= first < files[-1].stat().st_mtime < menu.stat().st_mtime
                < empty.stat().st_mtime <= new_start <= final <= window["end"]):
            return None
        cache = state / run.name / "debit_credit.json"
        hashes = [_digest(p) for p in paths]
        proof = dict(version=3, run=run.name, following=following.name, opening=start, closing=end,
                     next_modules=nxt["modules_before"],
                     hashes=hashes, times=[p.stat().st_mtime_ns for p in paths])
        if read_json(cache) != proof:
            if (not _unchanged_drive_balance(drive, nxt["modules_before"])
                    or farm_debit_balance(run, prior, window["start"]) != end
                    or not _archived_opening(opening, _ocr(opening), end)):
                return None
            for p in menus:
                items, size = _ocr(p)
                panel = classify_screen(items)
                frame = dict(panel, ocr_items=items, image_size=size)
                if panel.get("danger_flags") or empty_menu_value(frame, expected=end, image=p) != end:
                    return None
            if (hashes != [_digest(p) for p in paths] or proof["times"] != [p.stat().st_mtime_ns for p in paths]
                    or any(p.is_symlink() for p in paths)
                    or (drive and _drive_only_files(refused, following, files[-1], menu) != drive)):
                return None
            if save:
                write_json(cache, proof)
        return dict(source=origin.name, run=run.name, following=following.name, team=prior["team"], cost=5,
                    cancelled_quote_source=(prior.get("recovery") or {}).get("cancelled_quote_source"),
                    opened=first, reopened=final, opening=start, closing=end, delta=end-start,
                    first_hash=hashes[0], next_hash=hashes[-1])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, RecoveryDenied) as exc:
        logging.warning("未核实回执缺失的五层结算 %s %s", run.name, exc)
        return None


def fusion_predecessor(run: Path, summary: dict, final: dict) -> tuple[Path, list[Path]] | None:
    """Resolve one verified paid fusion handoff without authorizing input."""
    from scripts.ops.mirror_recovery import _previous_run, checkpoint

    receipt = summary["recovery"]
    checks = []
    prior = _previous_run(run)
    for _ in range(2):
        if not prior or prior.name == receipt["source"]:
            break
        # A refusal before any action may leave an initial image but no heartbeat.
        denied = read_json(prior / "cycle_summary.json")
        if (prior.is_symlink() or set(denied) != {"mode", "team", "outcome", "error_detail", "timestamp"}
                or (denied["mode"], denied["team"], denied["outcome"]) != ("endless_15f", final["team"], "recovery_denied")
                or denied["error_detail"] not in ("没有确认回到大厅，保留当前画面", "游戏、控制权或本局进度已变化",
                                                 "历史画面无法核实为同一暂停商店")
                or {p.name for p in prior.iterdir()} - {"cycle_summary.json", "review-case.json",
                                                        "cycle_review.json", "unverified_before.png"}):
            return None
        checks.append(prior)
        prior = _previous_run(prior)
    if (not prior or prior.is_symlink() or prior.name != receipt["source"]
            or any((run / name).is_symlink() for name in ("last_progress.json", "recovery.json", "cycle_summary.json"))
            or summary.get("advisor_source") != prior.name or summary.get("opening_cost") != 0
            or receipt != read_json(run / "recovery.json") or receipt.get("resumed_scene") != "shop"
            or receipt.get("fusion_stop") is not True or summary["start_floor"] != receipt["floor"]):
        return None
    expected = checkpoint(prior, "endless_15f", final["team"], "full_3")
    start = read_json(run / "last_progress.json")["started_at"]
    if (any(receipt.get(k) != v for k, v in expected.items())
            or not 0 <= start - receipt["confirmed_at"] <= 30
            or not 0 <= receipt["confirmed_at"] - (prior / "cycle_summary.json").stat().st_mtime <= 1800
            or any(expected[k] != final[k] for k in ("modules_before", "entry_starlight"))):
        return None
    return prior, checks[::-1]


def _paid_push_origin(run: Path, summary: dict, session_start: float) -> bool:
    """Bind a debited end to the actual first lobby and bonus page, including verified shop reloads."""
    from scripts.ops.mirror_report import _reload_chain

    if (run.is_symlink() or run.parent.name != "mirror_loop" or not re.fullmatch(r"run_\d{8}_\d{6}", run.name)
            or any(p.name > run.name and p.is_dir() and re.fullmatch(r"run_\d{8}_\d{6}", p.name)
                   for p in run.parent.glob("run_*"))):
        return False
    final = summary
    while summary.get("recovery"):
        link = fusion_predecessor(run, summary, final)
        if not link:
            return False
        prior, _ = link
        run, summary = prior, read_json(prior / "cycle_summary.json")
    chain = _reload_chain(run, summary)
    if chain:
        run = chain[0]
        summary = read_json(run / "cycle_summary.json")
    first, opening, beat_file, log = (run / "lobby_before.png", run / "starlight_entry.png",
                                      run / "last_progress.json", run.with_suffix(".log"))
    files = (first, opening, beat_file, log, run / "cycle_summary.json")
    if (run.is_symlink() or any(p.is_symlink() or not p.is_file() for p in files)
            or summary.get("start_floor") != 0 or summary.get("advisor_source") or summary.get("recovery")
            or (run / "resume_before.png").exists() or any(summary[k] != final[k] for k in
                ("mode", "team", "starlight_preset", "entry_starlight", "modules_before", "gift_systems"))):
        return False
    stamps = [_digest(p) for p in files]
    beat = read_json(beat_file)
    if (not session_start <= first.stat().st_mtime <= beat["started_at"] <= opening.stat().st_mtime
            <= beat["last_progress_at"] or beat["modules_before"] != summary["modules_before"]
            or log.read_text(encoding="utf-8").count(
                f"[CYCLE_START] mode=endless_15f team={summary['team']} preset=full_3 opening_cost=930 "
                f"gift_systems={'+'.join(summary['gift_systems'])} "
                f"observe_gift=False modules_before={summary['modules_before']} ") != 1):
        return False
    home = _ocr(first)
    return (_field(home, 922, 1282, 80, 36) == str(summary["modules_before"])
            and _field(home, 1963, 1311, 70, 35) == "驾驶席"
            and _field(home, 1648, 1322, 70, 35) == "玻璃窗"
            and _opening(_ocr(opening), summary["entry_starlight"]) and stamps == [_digest(p) for p in files])


def explicit_defeat(event: dict, floor: int) -> bool:
    """Recognize only a confirmed terminal battle. This never proves payment or an empty save."""
    from scripts.ops.mirror_review import _valid_battle_budget

    return (event.get("outcome") == "defeat" and event.get("floor") == floor
            and event.get("stalled") is False and event.get("deadline_reached") is False
            and event.get("fallback_recovered") is False and "exit_scene" in event and event["exit_scene"] is None
            and "interrupted_by" not in event and type(event.get("attempt_advances")) is int
            and event["attempt_advances"] > 0 and _valid_battle_budget(event)
            and type(event.get("hard_limit_remaining_sec")) in (float, int)
            and event["hard_limit_remaining_sec"] > 0)


def paid_defeat_candidate(summary: dict) -> bool:
    """This signature directs a stopped run to review, never a retry of the claim."""
    events = summary.get("battle_events") or summary.get("battles")
    floor = summary.get("max_floor")
    return (summary.get("outcome") == "exception:cannotOperateGameError"
            and summary.get("error_detail", summary.get("detail")) == "无法核实奖励回执，保留当前画面"
            and type(floor) is int and 11 <= floor < 15 and isinstance(events, list) and bool(events)
            and isinstance(events[-1], dict) and events[-1].get("floor") == floor
            and events[-1].get("battle_restarts") == 1
            and (explicit_defeat(events[-1], floor) if "outcome" in events[-1] else events[-1].get("stalled") is True))


def confirmed_paid_defeat(run: Path, summary: dict, session_start: float) -> bool:
    """A same-game loss and a five-module debit permit only a double empty-menu check."""
    from scripts.ops.mirror_recovery import RecoveryDenied

    stats = summary.get("telemetry")
    before, after = summary.get("modules_before"), summary.get("modules_after")
    start, last = summary.get("entry_starlight"), summary.get("last_map_starlight")
    if (not session_start or not paid_defeat_candidate(summary) or summary.get("mode") != "endless_15f"
            or not push_matches(summary, exact=True) or summary.get("starlight_preset") != "full_3"
            or not isinstance(stats, dict)
            or type(stats.get("defeats")) is not int or stats["defeats"] != 1
            or type(stats.get("hopeless_aborts")) is not int or stats["hopeless_aborts"] != 0
            or type(start) is not int or start < 1100 or type(last) is not int or not start-930 <= last < 1100
            or summary.get("starlight_after") is not None or type(before) is not int or type(after) is not int
            or before - after != 5 or after < 10 or type(summary.get("pass_coins")) is not int
            or not 0 < summary["pass_coins"] < 1000 or not summary.get("battle_events")):
        return False
    try:
        return (_paid_push_origin(run, summary, session_start)
                and _confirmed_stop(run, summary, session_start, paid=True))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError, RecoveryDenied):
        return False


def confirmed_fallback_stop(run, summary, session_start):
    """Corroborate a controller stop after ExtremeBattle handed off to Battle.fight.

    The expert's telemetry ends at the handoff. Neither the MVP nor the retries
    establish a loss, a reward or an empty save. Only allow the entrance probe.
    """
    return _confirmed_stop(run, summary, session_start, paid=False)


def _verified_shop_start(run: Path, summary: dict, session_start: float, started: float,
                         heartbeat: float, log: str) -> bool:
    """Only after _paid_push_origin has verified the entire fusion chain and original opening."""
    receipt = summary.get("recovery")
    if (not isinstance(receipt, dict) or receipt.get("poise_bonus") is not True
            or receipt.get("fusion_stop") is not True or receipt.get("resumed_scene") != "shop"
            or summary["team"] != 3 or summary["start_floor"] != 2 or summary["opening_cost"] != 0
            or not re.fullmatch(r"run_\d{8}_\d{6}", receipt["source"])
            or receipt["source"] != summary["advisor_source"]):
        return False

    # The runner starts its timer before OCR. In the F2 bonus replay that costs 3.66 s,
    # then restoring shop history costs 1.74 s. Bound both intervals independently.
    launch = time.mktime(time.strptime(run.name, "run_%Y%m%d_%H%M%S"))
    confirmed = receipt["confirmed_at"]
    prior = run.parent / receipt["source"] / "unverified_after.png"
    record, frame = run / "recovery.json", run / "resume_before.png"
    if (any(p.is_symlink() or not p.is_file() for p in (prior, record, frame))
            or not session_start <= prior.stat().st_mtime == receipt["pause_at"] <= launch <= started <= launch + 3
            or not started <= confirmed <= started + 6
            or not confirmed <= record.stat().st_mtime <= frame.stat().st_mtime <= heartbeat <= confirmed + 3
            or receipt != read_json(record) or _digest(prior) != _digest(frame)):
        return False
    restored = f"[RECOVERY] restored advisor history from {receipt['source']}\n"
    opening = ("[CYCLE_START] mode=endless_15f team=3 preset=full_3 opening_cost=0 "
               f"gift_systems=charge+tremor observe_gift=False modules_before={summary['modules_before']} ")
    return log.count("[CYCLE_START]") == 1 and log.count(restored + opening) == 1


def _confirmed_stop(run: Path, summary: dict, session_start: float, *, paid: bool) -> bool:
    from scripts.ops.mirror_review import _valid_battle_budget

    if not session_start or run.is_symlink():
        return False
    try:
        last = summary["battle_events"][-1]
        floor = summary["max_floor"]
        if (type(floor) is not int or not 11 <= floor <= 15 or last["floor"] != floor
                or (last["stalled"] is not True and not (paid and explicit_defeat(last, floor)))
                or last["exit_scene"] is not None
                or last["fallback_recovered"] is not False or last["deadline_reached"] is not False
                or not _valid_battle_budget(last) or not (last["battle_restarts"] == 1 if paid
                                                          else 2 <= last["battle_restarts"] <= 4)
                or last["attempt_advances"] < 1 or summary.get("modules_consumed") is not None
                or any((run / f).exists() for f in ("verified_reward.png", "reward_pending_total.png",
                                                    "reward_offer.png"))):
            return False
        progress, mvp, lobby, report = (run / name for name in (
            "last_progress.json", "unverified_receipt.png", "lobby_after.png", "cycle_summary.json"))
        log = run.with_suffix(".log")
        paths = (progress, mvp, lobby, report, log)
        if any(p.is_symlink() or not p.is_file() for p in paths):
            return False
        fingerprints = [_digest(p) for p in paths]
        beat = read_json(progress)
        end = time.mktime(time.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S"))
        at, stats, home, saved, logged = (p.stat().st_mtime for p in paths)
        if (read_json(report) != summary or beat["scene"] != "extreme_battle" or beat["floor"] != floor
                or beat["modules_before"] != summary["modules_before"]
                or not session_start <= beat["started_at"] < beat["last_progress_at"] <= at < stats < home <= saved
                or not (at - beat["last_progress_at"] < 2 and saved - at < 120 and home - stats < 30)
                or max(abs(end - saved), abs(end - logged)) > 3):
            return False
        text, separator, raw = log.read_text(encoding="utf-8").rpartition("[CYCLE_SUMMARY] ")
        fallback = f"[ExtremeBattle] 第 {floor} 层极难控制结束(stalled)，退回常规 battle.fight() 破局一次"
        stop = "[HopelessSettle] 常规战斗失利且开启止损直接结算，跳过重开并进入结算"
        if not separator or json.loads(raw) != summary or text.count("[HopelessSettle]") != 1:
            return False
        if not abs(saved - beat["started_at"] - summary["elapsed_sec"]) <= 3:
            started = saved - summary["elapsed_sec"]
            if (not paid or not explicit_defeat(last, floor)
                    or not _verified_shop_start(run, summary, session_start, started, beat["started_at"], text)):
                return False
        if paid:
            steps = (f"[ExtremeBattle F{floor}] 已申请重试，等待原时限内的新战局",
                     f"第 {floor} 层极难战斗检测到 DEFEAT（不放弃镜牢，交由外层重试判定）",
                     "[HopelessSettle] 极难战斗 outcome=defeat，触发放弃镜牢直接结算",
                     "开始进行镜牢奖励领取", f"镜牢奖励页显示通行证经验 {summary['pass_coins']}",
                     "结束执行 返回主界面")
            if (any(text.count(step) != 1 for step in steps[:-1])
                    or not all(text.rfind(a) < text.rfind(b) for a, b in zip(steps, steps[1:]))):
                return False
        elif not 0 <= text.rfind(fallback) < text.rfind(stop) < text.rfind("开始进行镜牢奖励领取"):
            return False
        result, after = _ocr(mvp), _ocr(lobby)
        blockers = ("放弃", "取消", "购买", "消耗", "领取", "退出", "是否", "确定", "探索完成", "获得奖励")
        if any(word in item["text"].replace(" ", "") for frame in (result, after)
               for item in frame[0] for word in blockers):
            return False
        labels = (("优秀员工", 195, 258), ("累计造成伤害", 188, 330), ("战斗胜利", 2126, 267), ("确认", 2295, 1141))
        for label, x, y in labels:
            matches = [i for i in result[0] if i["text"].replace(" ", "") == label]
            if (len(matches) != 1 or not .90 <= matches[0]["score"] <= 1
                    or _field(result, x, y, 70, 35) != label):
                return False
        return (result[1] == after[1]
                and _field(after, 922, 1282, 80, 36) == str(summary["modules_after"])
                and _field(after, 1963, 1311, 70, 35) == "驾驶席"
                and _field(after, 1648, 1322, 70, 35) == "玻璃窗"
                and fingerprints == [_digest(p) for p in paths])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, IndexError, OverflowError):
        return False


def _defeat_and_lobby(result: tuple, after: tuple, amount: int) -> bool:
    blockers = ("战斗胜利", "探索完成", "获得奖励", "购买", "是否", "取消", "放弃", "消耗", "领取", "退出")
    tip = "当敌人的理智值被消耗至陷入恐慌时，他们将会受到各种"
    for frame in (result, after):
        for item in frame[0]:
            text = item["text"].replace(" ", "")
            if (frame is result and text == tip and item["score"] >= .95
                    and abs(item["cx"] - 1926) < 40 and abs(item["cy"] - 749) < 24):
                continue
            if any(word in text for word in blockers):
                return False
    for name, x, y in (("战斗失败", 2130, 331), ("确认", 2295, 1141)):
        matches = [item for item in result[0] if item["text"].replace(" ", "") == name]
        if (len(matches) != 1 or not .90 <= matches[0]["score"] <= 1 or _field(result, x, y, 70, 35) != name):
            return False
    return (result[1] == after[1] == (2560, 1440) and _field(after, 922, 1282, 80, 36) == str(amount)
            and _field(after, 1963, 1311, 70, 35) == "驾驶席" and _field(after, 1648, 1322, 70, 35) == "玻璃窗")


def confirmed_second_floor_loss(run: Path, summary: dict, game: float) -> bool:
    """A fresh formation 9 loss with no claim can permit a new empty-menu check only."""
    from scripts.ops.inspect_screen import classify_screen
    from scripts.ops.mirror_recovery import empty_menu_value
    from scripts.ops.mirror_review import _valid_battle_budget

    try:
        amount, stars = summary["modules_before"], summary["entry_starlight"]
        if (not game or run.is_symlink() or run.parent.name != "ops"
                or not re.fullmatch(r"farm_\d{8}_\d{6}", run.name)
                or summary["outcome"] != "hopeless_forfeit_failed" or summary.get("error_detail")
                or summary["mode"] != "farm_hard" or summary["team"] != 1 or summary["starlight_preset"] != "value"
                or summary["farm_profile"] != "hollow" or summary["formation_number"] != 9
                or summary["gift_systems"] != ["poise", "sinking"] or summary["opening_cost"] != 30
                or summary["start_floor"] != 0 or summary.get("recovery") or summary["max_floor"] != 2
                or type(amount) is not int or amount < 10 or summary["modules_after"] != amount
                or summary.get("modules_consumed") is not None or summary.get("starlight_after") is not None
                or summary.get("pass_coins") is not None or type(stars) is not int or not 30 <= stars < 1100
                or summary["lineup_actions"][0] != dict(action="roster_verified", floor=0, ego=None)):
            return False
        fights = summary["battle_events"]
        last = fights[-1]
        if (not any(e["floor"] == 1 and e.get("exit_scene") == "reward_card" for e in fights[:-1])
                or last["floor"] != 2 or last["stalled"] is not True or last["exit_scene"] is not None
                or not _valid_battle_budget(last) or last["deadline_reached"] is not False
                or last["fallback_recovered"] is not False or last.get("interrupted_by")
                or last["farm_opening"]["floor"] != 2 or last["farm_opening"]["ego"] != "空洞"
                or last["farm_opening"]["actions"][-1] != "submitted"):
            return False

        def conflicting() -> bool:
            prohibited = ("verified_reward.png", "lobby_stop.png", "resume_before.png", "recovery.json")
            return (any((run / f).exists() or (run / f).is_symlink() for f in prohibited)
                    or any(run.glob("reward*.png"))
                    or any(p > run and p.is_dir() and (p / "cycle_summary.json").exists()
                           for p in run.parent.glob("farm_*")))

        files = [run / f for f in ("lobby_before.png", "recover_menu.png", "recover_empty.png",
                                    "hollow_roster_verified.png", "starlight_entry.png", "last_progress.json",
                                    "unverified_receipt.png", "lobby_after.png", "cycle_summary.json")]
        if conflicting() or any(p.is_symlink() or not p.is_file() for p in files):
            return False
        stamps = [(_digest(p), p.stat().st_mtime_ns) for p in files]
        home, menu, empty, roster, entry, final, loss, lobby, saved = [p.stat().st_mtime for p in files]
        beat = read_json(files[5])
        if (read_json(files[-1]) != summary or beat["floor"] != 2 or beat["scene"] != "battle"
                or beat["modules_before"] != amount or not game <= home < menu < empty <= beat["started_at"]
                <= roster <= entry < beat["last_progress_at"] <= final < loss < lobby <= saved
                or final - beat["last_progress_at"] > 2 or saved - final > 120 or lobby - loss > 30
                or abs(time.mktime(time.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S")) - saved) > 3):
            return False
        if (not _opening(_ocr(files[4]), stars)
                or not _unchanged_drive_balance((files[0], files[7]), amount)):
            return False
        for path in files[1:3]:
            items, size = _ocr(path)
            info = classify_screen(items)
            if info["danger_flags"] or empty_menu_value(dict(info, ocr_items=items, image_size=size)) != stars:
                return False
        return (_defeat_and_lobby(_ocr(files[6]), _ocr(files[7]), amount)
                and not conflicting() and not any(p.is_symlink() for p in files)
                and stamps == [(_digest(p), p.stat().st_mtime_ns) for p in files])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, IndexError, OverflowError):
        return False


def confirmed_first_boss_loss(run: Path, summary: dict, game: float) -> bool:
    """Verify the defeat page and the unchanged post-login balance. No reward is inferred."""
    from scripts.ops.mirror_review import _valid_battle_budget

    try:
        r = summary["recovery"]
        amount, stars = summary["modules_before"], summary["entry_starlight"]
        fight = summary["battle_events"][-1]
        if (not game or run.is_symlink() or not re.fullmatch(r"farm_\d{8}_\d{6}", run.name)
                or summary["outcome"] != "hopeless_forfeit_failed" or summary.get("error_detail")
                or summary["mode"] != "farm_hard" or summary["team"] != 1 or summary["starlight_preset"] != "value"
                or summary["farm_profile"] != "hollow" or summary["formation_number"] != 9
                or summary["start_floor"] != 1 or summary["max_floor"] != 1
                or type(amount) is not int or amount < 10 or summary["modules_after"] != amount
                or summary.get("modules_consumed") is not None or summary.get("starlight_after") is not None
                or type(stars) is not int or not 30 <= stars < 1100 or stars != r["entry_starlight"]
                or not r["confirmed_pack"] or r["hollow_restart"] is not True or r["resumed_scene"] != "mirror_map"
                or r["landing_game"] != game or r["landing_modules"] != amount or r["team"] != 1 or r["floor"] != 1
                or fight["floor"] != 1 or fight["stalled"] is not True or fight["exit_scene"] is not None
                or not _valid_battle_budget(fight) or fight["deadline_reached"] or fight["battle_restarts"] != 4
                or fight["attempt_advances"] < 1 or fight.get("interrupted_by")
                or any((run / name).exists() for name in ("verified_reward.png", "reward_pending_total.png",
                                                          "reward_offer.png", "lobby_stop.png"))):
            return False
        files = [run / name for name in ("recover_menu.png", "recover_dialog.png", "recovery.json",
                                         "last_progress.json", "unverified_receipt.png", "lobby_after.png",
                                         "cycle_summary.json")]
        if any(p.is_symlink() or not p.is_file() for p in files):
            return False
        hashes = [_digest(p) for p in files]
        menu, dialog, landed, beat, loss, lobby, report = (p.stat().st_mtime for p in files)
        h = read_json(files[3])
        if (read_json(files[2]) != r or read_json(files[-1]) != summary
                or h["scene"] != "battle" or h["floor"] != 1 or h["modules_before"] != amount
                or not game <= menu < dialog <= r["confirmed_at"] <= landed <= h["started_at"]
                  < h["last_progress_at"] <= beat < loss < lobby <= report
                or beat - h["last_progress_at"] > 2 or report - beat > 120 or lobby - loss > 30):
            return False
        if abs(time.mktime(time.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S")) - report) > 3:
            return False
        for path in files[:2]:
            page = _ocr(path)
            if (page[1] != (2560, 1440) or _field(page, 2315, 229, 84, 38) != str(stars)
                    or _field(page, 2215, 316, 135, 35) != "西西弗之镜第1层"
                    or _field(page, 2105, 402, 170, 36) != r["confirmed_pack"].replace(" ", "") + "[HARD]"):
                return False
        result, after = _ocr(files[4]), _ocr(files[5])
        return (_defeat_and_lobby(result, after, amount)
                and hashes == [_digest(p) for p in files])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, IndexError, OverflowError):
        return False


def confirmed_push_clear(run, summary, session_start):
    """Require the same session's 15F receipt and lobby debit before probing an empty entrance."""
    if not session_start or not push_clear_candidate(summary):
        return False
    from scripts.ops import mirror_final_result as final

    if isinstance(summary, final.PaidFinal):
        restored = final.reconcile(run, read_json(run / "cycle_summary.json"), session_start)
        return isinstance(restored, final.PaidFinal) and restored == summary
    return _push_receipt(run, summary, session_start)


def archived_push_clear(run: Path, summary: dict, window: dict) -> bool:
    """Historical measurement only. A receipt never grants permission to resume."""
    if (not _paid_push_candidate(summary) or summary.get("manual_settlement")
            or summary.get("early_settlement")):
        return False
    start, end = window.get("start"), window.get("end")
    crash = window.get("crash_at")
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or not 0 < start < end < float("inf")):
        return False
    if crash is not None:
        if type(crash) not in (int, float) or not start < crash < float("inf"):
            return False
        end = min(end, crash)
    return _push_receipt(run, summary, start, end)


def _push_receipt(run: Path, summary: dict, session_start: float, session_end: float | None = None) -> bool:
    try:
        paid = summary.get("starlight_after")
        report, progress = run / "cycle_summary.json", run / "last_progress.json"
        receipt = run / ("reward_pending_total.png" if paid is None else "verified_reward.png")
        lobby = run / "lobby_after.png"
        paths = (progress, receipt, lobby, report)
        if run.is_symlink() or any(p.is_symlink() or not p.is_file() for p in paths):
            return False
        fingerprints = [_digest(p) for p in paths]
        beat = read_json(progress)
        if (read_json(report) != summary or beat.get("floor") != 15
                or (session_end is not None and lobby.stat().st_mtime > session_end)
                or beat.get("modules_before") != summary["modules_before"]
                or not (session_start <= beat["started_at"] <= beat["last_progress_at"]
                        <= progress.stat().st_mtime <= receipt.stat().st_mtime
                        < lobby.stat().st_mtime <= report.stat().st_mtime)):
            return False
        award = _ocr(receipt)
        if (not _receipt_dialog(*award, pending_total=paid is None)
                or _field(award, 471, 843, 125, 33) != "15层[EXTREME]"
                or _field(award, 474, 974, 90, 40) != "总进度"
                or _field(award, 470, 1075, 90, 40) != "100%"
                or (paid is not None and receipt_balance(*award, summary["entry_starlight"]) != paid)):
            return False
        home = _ocr(lobby)
        return (_field(home, 922, 1282, 80, 36) == str(summary["modules_after"])
                and _field(home, 1963, 1311, 70, 35) == "驾驶席"
                and fingerprints == [_digest(p) for p in paths])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        logging.warning("十五层通关与扣款无法核对，保留现场 %s", exc)
        return False


def _detached_total(path, frame, expected, *, weak_signed=False):
    """Check the equals bars and digits separately on a dim pass overlay."""
    items, size = frame
    in_range = 100 <= expected <= 9999 if weak_signed else 1100 <= expected <= 9999
    if size != (2560, 1440) or not in_range or path.is_symlink():
        return False
    row = [i for i in items if 1860 <= i["cx"] <= 2310 and 900 <= i["cy"] <= 1040]
    number = f"{expected:,}"
    if len(row) != 1 or abs(row[0]["cx"] - 2059) > 12 or abs(row[0]["cy"] - 971) > 8:
        return False
    confidence = row[0].get("score") or 0
    text = row[0]["text"]
    # Four digits on the dim overlay can be rotated into a nonnumeric
    # token ending in '='. A competing digit must still stop the handoff.
    rotated = weak_signed and expected >= 1000 and re.fullmatch("[a-zA-Z]{1,4}=", text)
    if rotated:
        if not .75 <= confidence < .85:
            return False
    elif (text != ("=" + number if weak_signed else number)
          or not (.80 <= confidence < .85 if weak_signed else .90 <= confidence <= 1)):
        return False
    # Require two separate, aligned bars with a dark gap and border. Never
    # infer a missing sign just because the arithmetic would work.
    with Image.open(path) as image:
        if image.size != size:
            return False
        sign = image.crop((1876, 936, 1966, 1008)).convert("L")
        for y in (17, 40):
            if sign.crop((14, y+1, 75, y+13)).getextrema()[0] < 45:
                return False
            sign.paste(0, (11, y-1, 79, y+16))
        if sign.getextrema()[1] > 30:
            return False
        if weak_signed and expected >= 1000:
            return all(_upright_region(image, box) == number
                       for box in ((2056, 900, 2284, 1040), (2068, 919, 2258, 1023)))
    return _offer_region(path, (2056, 900, 2284, 1040), strict=True) == [number]


def _delayed_delta(frame, start, path, *, debit=False):
    """This pass overlay can corroborate a receipt, never authorize a payment."""
    if any(token in item["text"] for item in frame[0] for token in ("取消", "放弃", "是否", "狂气", "购买")):
        return None
    fields = (
        ("探索完成", 474, 257), ("通行证等级提升", 1280, 503), ("通行证经验", 1171, 654),
        ("确认", 1311, 944), ("5层[HARD]", 471, 843), ("总进度", 474, 974), ("100%", 470, 1075),
        ("星芒奖励", 2175, 357), ("总拥有量", 2141, 886),
    )
    if any(_field(frame, x, y, 98, 32) != text for text, x, y in fields):
        return None
    amount = _field(frame, 2175, 659, 105, 70) or ""
    total = _field(frame, 2035, 970, 175, 56)
    if not re.fullmatch(r"[+]?[1-9][0-9]{0,2}", amount):
        return None
    expected = start + int(amount)
    if debit and total is None and _detached_total(path, frame, expected, weak_signed=True):
        return amount
    if (total not in (f"={expected}", f"={expected:,}")
            and (total != f"{expected:,}" or not _detached_total(path, frame, expected))):
        return None
    return amount


def _resumed_item_probe(run, summary, source, award, awarded, end):
    """A paid fifth-floor continuation with no map read can justify checking the *live* entrance."""
    start = summary["entry_starlight"]
    resume = summary.get("recovery") or {}
    previous = read_json(source / "cycle_summary.json")
    if (source.is_symlink() or summary.get("advisor_source") != source.name or resume.get("source") != source.name
            or resume.get("resumed_scene") != "battle" or summary.get("opening_cost") != 0
            or not resume.get("floor") == summary.get("start_floor") == previous.get("max_floor") == 5
            or previous.get("team") != summary["team"] or previous.get("entry_starlight") != start
            or previous.get("modules_before") != summary["modules_before"] or previous.get("modules_after") is not None
            or previous.get("starlight_after") is not None or previous.get("outcome") != "stuck_battle_timeout"
            or type(previous.get("last_map_starlight")) is not int or not start-30 <= previous["last_map_starlight"] < 1100
            or not 20 <= summary["modules_after"] == summary["modules_before"] - 5):
        return False
    receipt, offer, late, lobby = (run / name for name in (
        "reward_pending_total.png", "reward_offer.png", "reward_after_receipt.png", "lobby_after.png"))
    if (any(p.is_symlink() or not p.is_file() for p in (receipt,offer,late,lobby))
            or not awarded < late.stat().st_mtime <= awarded+5
            or not late.stat().st_mtime < lobby.stat().st_mtime <= end):
        return False
    stamps = [_digest(p) for p in (late, lobby)]
    page = _ocr(offer)
    amount = _field(page,994,940,90,28) or ""
    return bool(_field(award,471,843,90,32) == "5层[HARD]" and _field(award,470,1075,90,34) == "100%"
                and _field(page,994,872,90,30) == "星芒" and re.fullmatch(r"[1-9][0-9]{0,2}", amount)
                and 1100 <= start + int(amount) <= start + 250 and _claim_price(offer,page,5)
                and _item_only_receipt(page,award,receipt) and _field(_ocr(late),1280,502,130,40) == "通行证等级提升"
                and _lobby_modules(lobby,_ocr(lobby),summary["modules_after"])
                and stamps == [_digest(p) for p in (late,lobby)] and read_json(source/"cycle_summary.json")==previous)


def check_full_boost_candidate(run, summary, session_start):
    """Route a paid clear to the live opening checks, never certify a balance here."""
    try:
        start = summary.get("entry_starlight")
        last = summary.get("last_map_starlight")
        resumed_item = last is None and summary.get("start_floor") == 5 and bool(summary.get("recovery"))
        before, after = summary.get("modules_before"), summary.get("modules_after")
        if (summary.get("mode") != "farm_hard" or summary.get("starlight_preset") != "value"
                or summary.get("outcome") != "completed" or summary.get("max_floor") != 5
                or summary.get("starlight_after") is not None or summary.get("team") not in (1, 2)
                or type(before) is not int or type(after) is not int or after < 10 or before - after != 5
                or type(start) is not int or start + 250 < 1100
                or (not resumed_item and (type(last) is not int or not start - 30 <= last < 1100)) or not session_start):
            return False
        path = run / "cycle_summary.json"
        if read_json(path) != summary:
            return False
        end = path.stat().st_mtime
        earlier = sorted((p.parent for p in run.parent.glob("farm_*/cycle_summary.json")
                          if p.parent.name < run.name), reverse=True)
        opening = _opening_run(run, summary, iter(earlier), {"start": session_start, "end": end})
        if not opening:
            return False
        paths = (opening / "starlight_entry.png", run / "reward_offer.png", run / "reward_pending_total.png")
        opened, offered, awarded = (p.stat().st_mtime for p in paths)
        beat = read_json(run / "last_progress.json")
        origin = beat if run == opening else read_json(opening / "last_progress.json")
        if not (session_start <= origin["started_at"] <= opened <= origin["last_progress_at"]
                and origin["started_at"] <= beat["started_at"] <= beat["last_progress_at"]
                <= offered < awarded <= end):
            return False
        stamps = [_digest(p) for p in paths]
        award = _ocr(paths[2])
        if resumed_item:
            return (bool(earlier) and _receipt_dialog(*award,pending_total=True)
                    and _resumed_item_probe(run,summary,earlier[0],award,awarded,end)
                    and _archived_opening(paths[0],_ocr(paths[0]),start)
                    and stamps == [_digest(p) for p in paths] and read_json(path)==summary)
        delta = _field(award, 2175, 659, 105, 70) or ""
        if (not _receipt_dialog(*award, pending_total=True)
                or _field(award, 2175, 357, 105, 38) != "星芒奖励"):
            return False
        if delta in ("", "0"):
            # Do not replace a conflicting nonzero amount or a second reading.
            items, (w, h) = award
            region = [i["text"] for i in items if abs(i["cx"] * 2560 / w - 2175) < 105
                      and abs(i["cy"] * 1440 / h - 659) < 70]
            late = run / "reward_after_receipt.png"
            if (region not in ([], ["0"]) or late.is_symlink() or not late.is_file()
                    or not awarded < late.stat().st_mtime <= min(awarded + 5, end)):
                return False
            paths = (*paths, late)
            stamps.append(_digest(late))
            delta = _delayed_delta(_ocr(late), start, late) or ""
        if (not re.fullmatch(r"\+?[1-9][0-9]{0,2}", delta)
                or not 1100 <= start + int(delta) <= start + 250):
            return False
        offer = _ocr(paths[1])
        return (_field(offer, 994, 872, 90, 30) == "星芒"
                and _field(offer, 994, 940, 90, 28) in (str(int(delta)), f"{int(delta):+d}")
                and _claim_price(paths[1], offer, 5)
                and _archived_opening(paths[0], _ocr(paths[0]), start)
                and stamps == [_digest(p) for p in paths] and read_json(path) == summary)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        logging.warning("无法核对本轮星芒奖励，保留原开局策略 %s", exc)
        return False


def farm_credit(run, following, window, state, *, save=False, earlier=()):
    """For reporting only. Never use a map value or adjacent balance alone."""
    interval = verified_farm_interval(run, following, window, state, save=save, earlier=earlier)
    return interval["delta"] if interval else None


def verified_farm_interval(run, following, window, state, *, save=False, earlier=()):
    """Measure between the same two opening frames used to prove this payout."""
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
        # At 1100 the managed handoff starts a dedicated push regardless of the farming
        # team. Require its additional opening confirmation before crediting the farm.
        full = nxt.get("mode") == "endless_15f"
        if full:
            if (following.parent != run.parent / "mirror_loop"
                    or not re.fullmatch(r"farm_[0-9]{8}_[0-9]{6}", run.name)
                    or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", following.name)
                    or prior.get("starlight_preset") != "value" or nxt.get("starlight_preset") != "full_3"
                    or nxt.get("start_floor") != 0 or not push_matches(nxt)
                    or end < 1100 or type(nxt.get("modules_before")) is not int
                    or not 10 <= after <= nxt["modules_before"]):
                return None
        elif (nxt.get("mode") != "farm_hard" or following.parent != run.parent
              or nxt.get("team") != 3 - prior["team"]):
            return None
        private = state / run.name
        # Only historical accounting may cross a verified cancellation check.
        # Keep the live full-boost preflight on its original adjacency rules.
        previous = iter(earlier)
        cancelled = None
        resume = prior.get("recovery") or {}
        if resume.get("farm_quote_hashes") or resume.get("cancelled_quote_source"):
            from scripts.ops.mirror_farm_history import farm_history

            history = farm_history(run, prior)
            if len(history) != 1 or before - after != 5:
                return None
            source, timing = history[0]
            cancelled = timing.get("denied_run")
            if cancelled and next(previous, None) != run.parent / cancelled:
                return None
            if next(previous, None) != source:
                return None
            previous = iter((source,))
        opening = _opening_run(run, prior, previous, window)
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
        interval = dict(source=opening.name, run=run.name, following=following.name, team=prior["team"],
                        opened=opened, reopened=reopened, opening=start, closing=end, cost=cost, delta=delta,
                        first_hash=proof["hashes"][0], next_hash=proof["hashes"][3])
        if cancelled:
            interval["cancelled_quote_source"] = cancelled
        if read_json(cache) == proof:
            return interval
        entry, offer, award, *next_entries = map(_ocr, paths)
        if not (_report_opening(paths[0], entry, start)
                and all(_report_opening(p, frame, end) for p, frame in zip(paths[3:], next_entries, strict=True))
                and _receipt_dialog(*award, pending_total=True)
                and _field(offer, 994, 872, 90, 30) == "星芒"
                and _field(offer, 994, 940, 90, 28) in (str(delta), f"{delta:+d}")
                and _claim_price(paths[1], offer, cost)):
            return None
        if proof["hashes"] != [_digest(p) for p in paths]:
            return None
        if save:
            write_json(cache, proof)
        return interval
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        logging.warning("跳过无法核对的镜牢收支 %s %s", run.name, exc)
        return None
