"""A recognized material tooltip can obscure the same unspent farm turn across a timeout."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import managed_display, mirror_input_guard, mirror_repair
from scripts.ops.mirror_state import read_json

_MARKER = [1, 1, 2]
KEY = "material_popup"


def require(condition: object) -> None:
    mirror_repair._require(condition, "无法核实原局活体材料说明和同回合，保留现场")


def archive(source: Path, s: dict, h: dict, marker: object) -> dict | None:
    if (
        s.get("outcome") != "stuck_battle_timeout"
        or s.get("mode") != "farm_hard"
        or s.get("max_floor") != 1
        or marker != _MARKER
        or s.get("team") != 2
    ):
        return None
    from scripts.ops import mirror_recovery as rc
    from tasks.battle import mirror_sheet

    try:
        if not re.fullmatch(r"farm_\d{8}_\d{6}", source.name) or source.is_symlink():
            return None
        packet = read_json(source / "handoff_packet.json")
        (path,) = source.glob("stuck_oscillation_f1_*.jpg")
        event = s["battle_events"][-1]
        row = s["floor_decisions"][-1]
        game = rc.current_game_start()
        left = event["hard_limit_remaining_sec"]
        if (
            s["formation_number"] != 2
            or s["gift_systems"] != ["bleed", "charge"]
            or s["farm_policy"] != "dual-v4"
            or s["starlight_preset"] != "value"
            or s["opening_cost"] != 30
            or s["start_floor"] != 0
            or s.get("recovery")
            or s["entry_starlight"] < 30
            or s["modules_before"] < 20
            or h["modules_before"] != s["modules_before"]
            or any(s.get(k) is not None for k in ("modules_after", "starlight_after", "modules_consumed"))
            or s["telemetry"]["defeats"] != 0
            or s["telemetry"]["hopeless_aborts"] != 0
            or h["scene"] != "battle"
            or h["floor"] != 1
            or row["floor"] != 1
            or row["last_route"]["path"] != ["boss"]
            or row["last_route"]["enter_clicked"] is not True
            or row["last_route"]["map_alive"] != 12
            or row["pack_exit"].get("left_screen") is not True
            or row["pack_exit"]["title"] != "宅邸"
            or not valid_battle_budget(event)
            or event["floor"] != 1
            or event["battle_restarts"] != 0
            or event["verified_advances"] != 1
            or event["recent_wave_turns"] != [[1, 1, 1], marker]
            or event["last_wave_turn"] != marker
            or event["deadline_kind"] != "stage_timeout"
            or event.get("exit_scene")
            or event.get("interrupted_by")
            or not 0 < left <= 1800
            or not 0 < event["elapsed_sec"] <= 1800.1 - left
            or h["battle"]["last_wave_turn"] != marker
            or packet["last_battle"]["last_wave_turn"] != marker
            or packet["outcome"] != s["outcome"]
            or path.is_symlink()
            or str(path) != packet["forensic_image_path"]
            or any(
                packet["last_progress"][k] != h[k]
                for k in ("started_at", "last_progress_at", "floor", "scene", "modules_before")
            )
            or not game
            or not game
            <= h["started_at"]
            <= h["last_progress_at"]
            <= path.stat().st_mtime
            <= s["interrupted_at"]
            <= time.time()
        ):
            return None
        frame = cv2.imread(str(path))
        if not mirror_sheet.target(frame) or mirror_sheet.marker(frame) != ("1/1", "2"):
            return None
        return dict(game=game, name=path.name, digest=hashlib.sha256(path.read_bytes()).hexdigest(), remaining=left)
    except (*mirror_repair.ERRORS, cv2.error):
        return None


def _same(ref: np.ndarray, frame: np.ndarray, *, open_sheet: bool) -> bool:
    if any(f is None or f.shape != (1440, 2560, 3) for f in (ref, frame)) or np.shares_memory(ref, frame):
        return False
    boxes = [(10, 25, 205, 155), (666, 1239, 1141, 176), (2430, 255, 108, 526)]
    if open_sheet:
        boxes.append((820, 418, 865, 441))
    for x, y, w, h in boxes:
        a, b = (cv2.cvtColor(f[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY) for f in (ref, frame))
        if min(a.std(), b.std()) < 10 or cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < (
            0.96 if open_sheet else 0.86
        ):
            return False
    return True


def _owner(source: Path, out: Path, info: dict, display: str, child: bool) -> None:
    from scripts.ops import daily_schedule, mirror_loop
    from scripts.ops import mirror_recovery as rc

    proof = info[KEY]
    state = mirror_loop.load_state()
    roots = mirror_repair._files(source, False)
    require(
        info["source"] == source.name
        and info["floor"] == 1
        and info["team"] == 2
        and info["mode"] == "farm_hard"
        and info["attempt"] == 1
        and info["last_wave_turn"] == _MARKER
        and info["modules_before"] >= 20
        and info["preset"] == "value"
        and not info.get("repair")
        and rc.current_game_start() == proof["game"]
        and 0 <= time.time() - info["interrupted_at"] <= 1800
        and managed_display.active() == display
        and mirror_input_guard.idle(display)
        and daily_schedule.DailyPlan().status() == "complete"
        and state.get("phase") == "PAUSED"
        and state.get("paused_phase") == "WAIT_RESOURCES"
        and not any(
            state.get(k) for k in ("stop", "user_stop", "pause_requested", "stop_reason", "dispatch_id", "request_id")
        )
        and (roots[-2:] == [source, out] if child else roots[-1:] == [source])
    )


def _sheet(s: dict, info: dict, display: str) -> None:
    from scripts.ops import mirror_recovery as rc

    words = rc._words(s)
    require(
        s.get("display") == display
        and s.get("source") == "live_display"
        and s.get("display_alive")
        and not s.get("danger_flags")
        and not s.get("capture_error")
        and not s["processes"]["ops_runners"]
        and rc.current_game_start(candidates=s["processes"]["limbus"]) == info[KEY]["game"]
        and s["scene"] == "battle"
        and s["floor_hint"] in (1, None)
        and s["wave_hint"] in (None, "WAVE 1/1")
        and {"状态效果", "活体材料", "特殊充能", "确认"} <= set(words)
        and words.count("确认") == 1
        and not any(k in "".join(words) for k in ("是否", "取消", "购买", "确定", "放弃", "重试", "退出", "狂气"))
    )


def _pair(
    source: Path, out: Path, info: dict, initial: dict, display: str, *, child: bool
) -> tuple[tuple[int, int], np.ndarray]:
    from scripts.ops import mirror_recovery as rc
    from tasks.battle import mirror_sheet

    _owner(source, out, info, display, child)
    _sheet(initial, info, display)
    require(rc.checkpoint(source, "farm_hard", 2, "value") == info)
    proof = info[KEY]
    ref = source / proof["name"]
    require(not ref.is_symlink() and hashlib.sha256(ref.read_bytes()).hexdigest() == proof["digest"])
    old = cv2.imread(str(ref))
    previous = None
    target = None
    for i in (1, 2):
        path = out / f"material_{i}.png"
        require(not path.exists() and not path.is_symlink())
        sc, code = rc.inspect_screen(display=display, save_path=path)
        require(code == 0)
        _sheet(sc, info, display)
        frame = cv2.imread(str(path))
        pos = mirror_sheet.target(frame)
        require(
            pos
            and (not target or pos == target)
            and not np.array_equal(previous, frame)
            and _same(old, frame, open_sheet=True)
            and mirror_sheet.marker(frame) == ("1/1", "2")
        )
        previous = frame
        target = pos
    _owner(source, out, info, display, child)
    return target, previous


def ready(info: dict, screen: dict, display: str) -> bool:
    try:
        with TemporaryDirectory(prefix="aalc-sheet-") as tmp:
            _pair(mirror_repair.OPS / info["source"], Path(tmp), info, screen, display, child=False)
            return True
    except (*mirror_repair.ERRORS, RuntimeError, cv2.error):
        return False


def land(
    source: Path, out: Path, info: dict, initial: dict, display: str, auto: Any, read_resources: Any, minimum: int
) -> tuple[bool, int]:
    """Only the exclusive child acts. Never press Enter or click twice if the panel persists."""
    from module.expert import screen_state
    from scripts.ops import mirror_recovery as rc
    from tasks.battle import mirror_sheet

    require(info["modules_before"] >= max(minimum, 20))
    point, ref = _pair(source, out, info, initial, display, child=True)
    auto.check_stop()
    require(auto.mouse_click_settled(*point, isolated=display) is True)
    auto.sleep(1.2)
    for i in (1, 2):
        path = out / f"material_after_{i}.png"
        require(not path.exists() and not path.is_symlink())
        sc, code = rc.inspect_screen(display=display, save_path=path)
        rc.check_screen(sc)
        frame = cv2.imread(str(path))
        require(
            not code
            and sc["scene"] == "battle"
            and sc["display"] == display
            and sc.get("floor_hint") in (None, 1)
            and not screen_state.trial_status_layout(frame)
            and "状态效果" not in rc._words(sc)
            and mirror_sheet.marker(frame) == ("1/1", "2")
            and _same(ref, frame, open_sheet=False)
        )
    _owner(source, out, info, display, True)
    info["verified_hud"] = ["WAVE 1/1", 2]
    rc.record_resume(info, out, "battle")
    return True, info["modules_before"]
