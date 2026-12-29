"""Finish verifying a three-wave Dawn retry that straddled the farm battle cutoff.

No retry, confirmation, or game input is sent here. The chronological record
is retained. TURN 2 belongs to the new attempt only after the two live checks.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from module.expert.battle_evidence import BATTLE_HARD_LIMIT_SEC, valid_battle_budget, valid_marker
from scripts.ops.mirror_state import read_json

PACK = "DAWN Walpurgis Night WED"
HUD = ("WAVE 1/3", 2)


def _origin(source: Path, saved: dict, game: float, age: float, started: float) -> str | None:
    from scripts.ops import mirror_repair as rr

    if not saved.get("recovery"):
        if age <= 1800 and saved["start_floor"] == 0 and saved["opening_cost"] == 30:
            return source.name
        return None
    # A longer unattended gap needs a prior exclusive landing tied to this
    # exact game process, archive and original run, not just a running client.
    prior = saved["recovery"]
    old = prior["repair"]
    if (
        old["kind"] != "encounter_reward"
        or game != old["game"]
        or not re.fullmatch(r"farm_\d{8}_\d{6}", old["origin"])
        or old["floor"] != 3
        or prior["floor"] != 3
        or saved["start_floor"] != 3
        or prior["team"] != old["team"]
        or old["team"] != 2
        or saved["opening_cost"] != 0
        or prior["modules_before"] != saved["modules_before"]
        or prior["entry_starlight"] != saved["entry_starlight"]
        or prior["resumed_scene"] != "mirror_map"
        or saved["advisor_source"] != prior["source"]
        or (source / "recovery.json").is_symlink()
        or prior != read_json(source / "recovery.json")
    ):
        return None
    path = rr._path(old)
    token = read_json(path) if not path.is_symlink() else {}
    if (
        token.get("target") == source.name
        and token["checkpoint"]["repair"] == old
        and game <= token["at"] <= prior["confirmed_at"] <= started <= token["at"] + 180
    ):
        return old["origin"]
    return None


def _cutoff(event: dict, beat: dict, marker: list) -> bool:
    # ProgressHeartbeat and the final report must independently retain
    # the pending first turn, never just an inferred retry from a lower HUD.
    fields = (
        "last_wave_turn",
        "last_restart_from",
        "battle_restarts",
        "attempt_advances",
        "verified_advances",
        "unconfirmed_wave_turn",
        "wave_rosters",
    )
    if (
        not valid_battle_budget(event)
        or event["floor"] != 5
        or event.get("exit_scene")
        or event.get("interrupted_by")
        or event.get("wave_resyncs") != 0
        or event["deadline_kind"] != "hard_limit"
        or event["elapsed_sec"] < BATTLE_HARD_LIMIT_SEC
        or event["battle_restarts"] != 1
        or event["attempt_advances"] < 2
        or event["last_restart_from"][:2] != [3, 3]
        or event["last_wave_turn"] != marker
        or not valid_marker(marker)
        or marker[:2] != [3, 3]
        or marker[2] < 3
        or event["unconfirmed_wave_turn"] != [1, 3, 1]
        or event["recent_wave_turns"][-2:] != [marker, [1, 3, 1]]
        or any(event[k] != beat.get(k) for k in fields)
    ):
        return False
    rows = event["wave_rosters"]
    return (
        [(r["attempt"], r["wave"]) for r in rows] == [(a, w) for a in (1, 2) for w in (1, 2, 3)]
        and rows[3]["first_turn"] == 1
        and rows[3]["first_visible"] == 7
        and rows[-1]["last_turn"] == marker[2]
        and rows[-1]["last_visible"] == 1
    )


def evidence(source: Path, s: dict, h: dict, info: dict) -> dict | None:
    from scripts.ops import mirror_repair as rr

    try:
        if (
            info.get("mode") != "farm_hard"
            or info["floor"] != 5
            or info["attempt"] != 1
            or info["team"] != 2
            or info["preset"] != "value"
            or info.get("skip_skill_floor")
            or info["last_scene"] != "battle"
            or info["source"] != source.name
            or s["outcome"] != "stuck_battle_timeout"
            or s["mode"] != "farm_hard"
            or s["farm_policy"] != "dual-v3"
            or s["gift_systems"] != ["bleed", "charge"]
            or s["team"] != 2
            or s["formation_number"] != 2
            or s["starlight_preset"] != "value"
            or s.get("modules_after") is not None
            or s.get("starlight_after") is not None
            or not s["owned_gifts"]
            or not s["trial_ledger"]
            or not 20 <= s["modules_before"] == info["modules_before"] == h["modules_before"]
            or not 30 <= s["entry_starlight"] == info["entry_starlight"] < 1100
            or s["max_floor"] != 5
            or h["floor"] != 5
            or h["scene"] != "battle"
            or not re.fullmatch(r"floor 5 turn_submit #\d+", h["detail"])
            or source.is_symlink()
            or source not in rr._files(source, False)
            or any((source / f).is_symlink() for f in ("cycle_summary.json", "last_progress.json"))
        ):
            return None
        row = s["floor_decisions"][-1]
        if (
            row["floor"] != 5
            or row["pack_exit"] != {"title": PACK, "left_screen": True}
            or row["last_pack"]["candidate"] != PACK
            or row["last_pack"]["refresh"] is not False
            or row["last_route"]["path"] != ["boss"]
            or row["last_route"]["enter_clicked"] is not True
            or not _cutoff(s["battle_events"][-1], h["battle"], info["last_wave_turn"])
        ):
            return None
        game = rr.game_start()
        age = rr.now() - s["interrupted_at"]
        if (
            not game
            or not 0 <= age <= 12 * 3600
            or not game <= h["started_at"] == info["started_at"] <= h["last_progress_at"]
            or not h["last_progress_at"] == info["last_progress_at"] <= info["interrupted_at"] == s["interrupted_at"]
            or s["interrupted_at"] - h["last_progress_at"] > 180
        ):
            return None
        origin = _origin(source, s, game, age, h["started_at"])
        if origin:
            return dict(
                kind="dawn_retry",
                game=game,
                origin=origin,
                ledger=source.name,
                floor=5,
                team=2,
                pack=PACK,
                previous=info["last_wave_turn"],
                observed=[1, 3, 2],
            )
    except rr.ERRORS:
        return None
    return None


def _panel(screen: dict, display: str) -> bool:
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(screen)
    if (
        screen["display"] != display
        or screen["scene"] != "battle"
        or screen.get("floor_hint") not in (None, 5)
        or screen.get("wave_hint") not in (None, HUD[0])
        or not rc._matches_split_header(screen, HUD)
    ):
        return False
    # Full frame, 1440p. Philip's label varied from .84 to .99 during idle animation.
    for name, x, y, confidence in (
        ("菲利普", 848, 717, 0.80),
        ("萨尔瓦多", 1038, 806, 0.90),
        ("胜率", 2016, 1091, 0.95),
        ("伤害", 2016, 1169, 0.95),
    ):
        matches = [i for i in screen["ocr_items"] if i["text"] == name]
        if (
            len(matches) != 1
            or matches[0]["score"] < confidence
            or abs(matches[0]["cx"] - x) > 35
            or abs(matches[0]["cy"] - y) > 24
        ):
            return False
    return True


def _board(path: Path) -> tuple | None:
    import cv2

    from module.expert import extreme_battle as battle
    from module.expert.screen_state import _match_template_presence

    frame = cv2.imread(str(path))
    if (
        frame is None
        or frame.shape != (1440, 2560, 3)
        or battle.count_fielded_portraits(frame) != 7
        or battle._detect_screen_phase(frame, 1.0) != "select"
        or not battle._selection_buttons(frame, 1.0)
        or battle._read_wave_turn(frame) != ("1/3", "2")
        or battle._read_turn_digits(cv2.cvtColor(frame[15:195, 15:235], cv2.COLOR_BGR2GRAY)) != "2"
    ):
        return None
    # Independent digit crop resolves TURN 2 (corner OCR .768), only alongside
    # a high-confidence fully labelled header and an idle, unassigned gear.
    ok, _, gear = _match_template_presence(
        frame, "assets/images/default/share/battle/gear_right.png", threshold=0.96, roi=(1660, 1000, 2060, 1220)
    )
    rim = frame[1028:1206, 1745:1923]
    if (
        not ok
        or not gear
        or abs(gear[0] - 1830) > 3
        or abs(gear[1] - 1096) > 3
        or (cv2.inRange(rim, (0, 85, 180), (80, 175, 255)) > 0).mean() >= 0.10
    ):
        return None
    vitals = battle.read_columns_vitals_batch_bgr(frame, battle.detect_battle_columns_bgr(frame))
    if set(vitals) != set(range(7)) or any(not hp or sp is None for hp, sp in vitals.values()):
        return None
    return frame, vitals


def _stable(a: tuple, b: tuple) -> bool:
    import cv2

    first, second = a[0], b[0]
    if a[1] != b[1] or first is second:
        return False
    for x in range(727, 1700, 162):
        # Ignore the animated dice backdrop. Compare all seven cards and portraits.
        for y, limit in ((1315, 6), (1118, 10)):
            p, q = (f[y - 25 : y + 25, x - 29 : x + 29] for f in (first, second))
            if p.std() < 20 or cv2.absdiff(p, q).mean() > limit:
                return False
    return True


def verify(info: dict, display: str, out: Path, initial: dict | None = None) -> bool:
    from scripts.ops import mirror_repair as rr

    if not rr._owned(info, display) or (initial is not None and not _panel(initial, display)):
        return False
    frames = []
    for tag in ("dawn_1", "dawn_2"):
        if not _panel(rr._sample(out, tag, display), display):
            return False
        board = _board(out / f"recover_{tag}.png")
        if not board:
            return False
        frames.append(board)
    return _stable(*frames) and rr._owned(info, display)


def preflight(info: dict) -> bool:
    from scripts.ops import managed_display

    display = managed_display.active()
    if not display:
        return False
    with tempfile.TemporaryDirectory(prefix="aalc-dawn-") as folder:
        return verify(info, display, Path(folder))
