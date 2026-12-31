"""Use a counting-up farm award only to request an independent, empty entrance check."""

from __future__ import annotations

import re
from pathlib import Path

from scripts.ops.mirror_state import read_json

FILES = (
    "lobby_before.png",
    "starlight_entry.png",
    "last_progress.json",
    "reward_offer.png",
    "reward_pending_total.png",
    "reward_after_receipt.png",
    "lobby_after.png",
    "cycle_summary.json",
)


def eligible(s: dict) -> bool:
    before, after = s.get("modules_before"), s.get("modules_after")
    start, last = s.get("entry_starlight"), s.get("last_map_starlight")
    return bool(
        s.get("mode") == "farm_hard"
        and s.get("outcome") == "completed"
        and s.get("max_floor") == 5
        and s.get("farm_policy") == "dual-v4"
        and s.get("start_floor") == 0
        and not s.get("recovery")
        and s.get("opening_cost") == 30
        and s.get("starlight_preset") == "value"
        and not s.get("error_detail")
        and type(s.get("team")) is int
        and (s.get("team"), s.get("formation_number"), s.get("gift_systems"))
        in ((1, 3, ["charge", "tremor"]), (2, 2, ["bleed", "charge"]))
        and s.get("starlight_after") is None
        and type(start) is int
        and 850 <= start < 1100
        and type(last) is int
        and start - 30 <= last < 1100
        and type(before) is int
        and type(after) is int
        and before - after == 5
        and after >= 20
        and not s.get("manual_settlement")
        and not s.get("early_settlement")
    )


def allowed(s: dict, expected: int) -> bool:
    """Validate the request shape only. The controller separately compares two live reads."""
    return bool(eligible(s) and type(expected) is int and 1100 <= expected <= s["entry_starlight"] + 250)


def estimate(run: Path, s: dict, game: float) -> int | None:
    """Never store or spend this estimate. A mismatched live balance must veto the handoff."""
    from scripts.ops import mirror_credit as c

    if type(game) not in (int, float) or game <= 0 or not eligible(s) or not isinstance(run, Path):
        return None
    try:
        if not re.fullmatch(r"farm_\d{8}_\d{6}", run.name) or run.is_symlink():
            return None
        paths = tuple(run / name for name in FILES)
        if any(not p.is_file() or p.is_symlink() for p in paths) or any(
            (run / name).exists() or (run / name).is_symlink()
            for name in ("verified_reward.png", "unverified_receipt.png", "recovery.json", "push_ready.json")
        ):
            return None
        before, opening, progress, offer, receipt, update, lobby, report = paths
        beat = read_json(progress)
        t = [p.stat().st_mtime for p in paths]
        if (
            read_json(report) != s
            or beat["floor"] != 5
            or beat["modules_before"] != s["modules_before"]
            or s["telemetry"]["defeats"] != 0
            or s["telemetry"]["hopeless_aborts"] != 0
            or not game <= t[0] <= beat["started_at"] <= t[1] <= beat["last_progress_at"] < t[3]
            or not beat["last_progress_at"] - 0.01 <= t[2] <= t[3] < t[4] < t[5] < t[6] <= t[7]
            or t[5] - t[4] > 1
            or t[6] - t[5] > 60
        ):
            return None
        sig = tuple(c._digest(p) for p in paths)
        award = c._ocr(receipt)
        page = c._ocr(offer)
        late = c._ocr(update)
        if any(screen[1] != (2560, 1440) for screen in (page, award, late)):
            return None
        token = c._field(page, 1936, 728, 60, 32)
        if (
            not c._receipt_dialog(*award, pending_total=True)
            or not c._zero_star_counter(receipt, award)
            or c._field(award, 471, 843, 90, 32) != "5层[HARD]"
            or not re.fullmatch(r"[1-9]\d{1,2}", token or "")
            or c._field(award, 1310, 749, 72, 38) != token
            or c._field(page, 995, 874, 90, 30) != "星芒"
            or not c._claim_price(offer, page, 5)
            or c._offer_region(offer, (1870, 683, 2010, 775), strict=True) != [token]
            or c._offer_region(receipt, (1210, 705, 1410, 800), strict=True) != [token]
        ):
            return None
        fields = (
            ("探索完成", 474, 257),
            ("通行证等级提升", 1280, 503),
            ("通行证经验", 1171, 654),
            ("确认", 1311, 944),
            ("5层[HARD]", 471, 843),
            ("总进度", 474, 974),
            ("100%", 470, 1075),
            ("星芒奖励", 2175, 357),
            ("总拥有量", 2141, 886),
        )
        if any(c._field(late, x, y, 98, 32) != label for label, x, y in fields) or any(
            k in row["text"] for row in late[0] for k in ("取消", "购买", "是否", "退出", "放弃", "狂气", "重试")
        ):
            return None
        delta = c._field(late, 2175, 659, 105, 70)
        transient = c._field(late, 2035, 970, 175, 56)
        start = s["entry_starlight"]
        # The first overlay showed zero. Just 0.47s later the pass overlay showed
        # 771, below even the entrance balance less the opening. Never use it
        # as an amount. A signed, conflicting or plausible final read is excluded.
        if (
            not re.fullmatch(r"[1-9]\d{1,2}", delta or "")
            or c._field(page, 994, 940, 90, 28) != delta
            or not re.fullmatch(r"[1-9]\d{1,2}", transient or "")
            or int(transient) >= start - 30
            or c._offer_region(update, (2080, 577, 2280, 750), strict=True) != [delta]
        ):
            return None
        expected = start + int(delta)
        if (
            allowed(s, expected)
            and c._archived_opening(opening, c._ocr(opening), start)
            and c._lobby_modules(before, c._ocr(before), s["modules_before"])
            and c._lobby_modules(lobby, c._ocr(lobby), s["modules_after"])
            and sig == tuple(c._digest(p) for p in paths)
            and t == [p.stat().st_mtime for p in paths]
        ):
            return expected
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, RuntimeError, OSError):
        return None
    return None
