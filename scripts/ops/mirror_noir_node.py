"""Open the occupied first encounter once, without routing to an adjacent tile."""

from __future__ import annotations

import time
from pathlib import Path

from scripts.ops import managed_display, mirror_repair
from scripts.ops.mirror_state import read_json

_BUS = Path(__file__).resolve().parents[2] / "assets/images/default/share/mirror/mybus_default_distance.png"
_ENTER = "mirror/road_in_mir/enter_assets.png"


def _bus(image, *, panel=False):
    import cv2

    if image is None or image.shape != (1440, 2560) or (not panel and image[39:119, 1940:2290].max() < 175):
        return None
    template = cv2.imread(str(_BUS), cv2.IMREAD_GRAYSCALE)
    matches = []
    for scale in (1.0, 1.8):
        sample = cv2.resize(template, None, fx=scale, fy=scale)
        h, w = sample.shape
        scores = cv2.matchTemplate(image[:1190], sample, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < 0.96:
            continue
        scores[max(0, y - h) : y + h, max(0, x - w) : x + w] = 0
        if scores.max() >= 0.9:
            return None
        x, y = x + w // 2, y + h // 2
        if 215 <= x <= 1850 and 345 <= y <= 855:
            matches.append((x, y, scale))
    return matches[0] if len(matches) == 1 else None


def _tile(frame, bus):
    import cv2

    x, y, k = bus
    return cv2.resize(
        frame[y - round(96 * k) : y + round(189 * k), x - round(105 * k) : x + round(105 * k)], (210, 285)
    )


def _agree(a, b):
    import cv2

    return min(a.std(), b.std()) > 8 and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.95


def _matching_bus(a, b, *, panel=False):
    one, two = _bus(a), _bus(b, panel=panel)
    if not one or not two:
        return None
    # The door darkens the right half. Still require the visible portraits,
    # the enlarged bus, both icons and the identical balance.
    if panel and (two[2] != 1.8 or not 440 <= two[0] <= 930):
        return None
    right = 1070 if panel else 2183
    # A map reload can change zoom. Require both the chassis and the two
    # resource icons below the occupied node, independently of the HUD.
    old, new = _tile(a, one), _tile(b, two)
    if not (
        _agree(old, new)
        and _agree(old[197:], new[197:])
        and _agree(a[1248:1411, 337:right], b[1248:1411, 337:right])
        and _agree(a[33:136, 1931:2315], b[33:136, 1931:2315])
    ):
        return None
    return two


def same_node(before, after):
    import cv2

    return bool(_matching_bus(*(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (before, after))))


def _unsafe(items):
    words = "".join(str(i["text"]).replace(" ", "").upper() for i in items)
    return any(
        t in words
        for t in (
            "确认",
            "确定",
            "是否",
            "退出游戏",
            "继续",
            "游戏设置",
            "取消",
            "放弃",
            "购买",
            "终止",
            "警告",
            "隐藏",
            "脱离",
            "次元反转",
            "认知错误",
            "商店",
            "休息点",
            "高危",
            "集中战斗",
            "HIDDEN",
            "WARNING",
            "ESCAPE",
            "CONFIRM",
            "CANCEL",
        )
    )


def _ordinary(items):
    return any(
        any(
            t in i["text"].replace(" ", "").upper()
            for t in (
                "普通战斗",
                "一般战斗",
                "常规战斗",
                "普通遭遇",
                "常规遭遇",
                "一般遭遇",
                "进入战斗",
                "NORMALBATTLE",
                "REGULARENCOUNTER",
            )
        )
        and i["score"] >= 0.85
        for i in items
    )


def _same_occupied(reference, frame):
    import numpy as np

    return bool(_matching_bus(reference, np.asarray(frame.convert("L")), panel=True))


def titled_panel(frame, proof, reference, items):
    """Some normal encounters show only the pack title, reward and a door."""
    from scripts.ops.inspect_screen import _run_ocr_on_image
    from scripts.ops.mirror_credit import _field

    if frame.size != (2560, 1440) or not proof.get("title") or _unsafe(items):
        return False
    labels = (
        (f"正在探索第{proof.get('occupied_floor', 1)}层", 273, 209),
        (proof["title"], 172, 269),
        (proof["funds"], 2238, 94),
        (proof["title"], 1866, 609),
        ("通关奖励", 1499, 1015),
        ("进入", 2310, 1084),
    )
    words = [str(i["text"]).replace(" ", "") for i in items]
    if (
        words.count("进入") != 1
        or words.count("通关奖励") != 1
        or words.count(proof["title"]) != 2
        or not all(_field((items, frame.size), x, y, 50, 26) == label for label, x, y in labels)
    ):
        return False
    # The star symbol often joins the digits in the full view. Do not lower
    # the OCR threshold. Read the isolated number and reject any contradiction.
    star = str(proof["star"])
    totals = [
        str(i["text"]).replace(" ", "").lstrip("★") for i in items if 2025 <= i["cx"] <= 2125 and 65 <= i["cy"] <= 120
    ]
    if totals != [star] or not _same_occupied(reference, frame):
        return False
    digits = frame.crop((2022, 41, 2121, 136))
    rows = _run_ocr_on_image(digits, quiet=False)
    return len(rows) == 1 and rows[0]["score"] >= 0.85 and rows[0]["text"] == star


def _door(auto, frame, proof, reference, *, require_title=False):
    from scripts.ops.inspect_screen import _run_ocr_on_image

    button = auto.find_element(_ENTER, model="clam", threshold=0.90)
    if not button or abs(button[0] - 2200) > 30 or abs(button[1] - 1084) > 30:
        return None
    items = _run_ocr_on_image(frame, quiet=False)
    if _unsafe(items):
        return None
    if (not require_title and _ordinary(items)) or titled_panel(frame, proof, reference, items):
        return tuple(map(int, button))
    return None


def enter(mirror, auto, source, out, info, display):
    """Only called after restore_advisor, under the runner's display and input lock."""
    import cv2
    import numpy as np

    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_recovery as recovery

    require = gate.require
    game = recovery.current_game_start()
    advisor = mirror.expert_advisor
    ledger = advisor.decision_ledger
    require(
        mirror.floor == info["floor"] == 1
        and getattr(mirror, "noir_lineup", None)
        and mirror.noir_lineup.evidence == {"state": "pending"}
        and advisor.confirmed_pack == (1, info["confirmed_pack"])
        and ledger is not None
        and not ledger.floors.get(1, {}).get("routes")
        and read_json(out / "recovery.json") == info
        and game
        and game <= info["noir_opening"].get("original_start", info["started_at"])
        and info["resumed_scene"] == "mirror_map"
    )
    reference = cv2.imread(str(source / "unverified_after.png"), cv2.IMREAD_GRAYSCALE)
    opened = bool(info.get("repair"))

    def owner():
        auto.check_stop()
        if opened:
            from scripts.ops import mirror_noir_permit

            mirror_noir_permit.owner(source, out, info, display)
            return
        require(
            recovery.current_game_start() == game
            and managed_display.active() == display
            and mirror_repair._files(source, True)[-1:] == [out]
            and 0 <= time.time() - info["interrupted_at"] <= 1800
            and gate._matches_files(source, info["noir_opening"])
        )

    def capture(tag):
        owner()
        frame = auto.take_screenshot()
        path = out / f"noir_{tag}.png"
        require(frame is not None and frame.size == (2560, 1440) and not path.exists() and not path.is_symlink())
        frame.save(path)
        require(
            not any(
                auto.find_element("mirror/" + s + ".png", model="clam", threshold=0.85)
                for s in ("road_in_mir/towindow&forfeit_confirm_assets", "claim_reward/claim_rewards_confirm_assets")
            )
        )
        return frame

    def pair(tag, locate):
        first = capture(tag + "1")
        point = locate(first)
        require(point)
        auto.sleep(0.18)
        second = capture(tag + "2")
        require(second is not first and locate(second) == point)
        owner()
        require(auto.mouse_click_settled(*point, isolated=display) is True)

    def current(frame):
        if auto.find_element(_ENTER) or not auto.find_element(
            "mirror/road_in_mir/legend_assets.png", model="clam", threshold=0.85
        ):
            return None
        bus = _matching_bus(reference, np.asarray(frame))
        return bus[:2] if bus else None

    if not opened:
        pair("bus", current)
        auto.sleep(1.2)
    pair("door", lambda frame: _door(auto, frame, info["noir_opening"], reference, require_title=opened))
    ledger.record(1, "route", direction="current", path=["normal_battle"], map_alive=12)
    ledger.record(1, "route_click", clicked=True)
