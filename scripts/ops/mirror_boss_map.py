"""Verify an already open F15 route after a cycle cutoff. No menu input or saved-action replay."""
from __future__ import annotations

import time

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_decisions import compact_decisions
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def _require(ok):
    if not ok:
        raise recovery.RecoveryDenied("未核实原局十五层首领路线、余额或队伍")


def _adjacent(source, out_dir):
    prior = recovery._previous_run(out_dir)
    if prior == source:
        return True
    # One earlier build could reject this map as an entrance, before any game input.
    if (not prior or prior.is_symlink() or recovery._previous_run(prior) != source
            or any(p.is_symlink() or p.name not in {"cycle_summary.json", "cycle_review.json", "review-case.json"}
                   for p in prior.iterdir())):
        return False
    stop = read_json(prior / "cycle_summary.json")
    return (set(stop) == {"mode", "team", "timestamp", "outcome", "error_detail"}
            and stop["team"] == 3 and stop["mode"] == "endless_15f" and stop["outcome"] == "recovery_denied"
            and stop["error_detail"] == "无法核实同一困难镜牢存档")


def _fields(screen, stars, coins):
    _require(screen.get("scene") == "mirror_map" and screen.get("floor_hint") == 15
             and list(screen["image_size"]) == [2560, 1440] and not screen.get("wave_hint")
             and not screen.get("danger_flags") and not screen.get("capture_error"))
    words = "".join(recovery._words(screen)).upper()
    _require(not any(t in words for t in ("探索状态", "西西弗之镜", "CONNECTING", "服务器", "重试",
                                          "取消", "继续", "商店", "放弃", "确认", "购买", "迷宫进度", "选择")))
    # Full-page OCR is sensitive to the centered dots. Require the complete title and
    # compare its pixels against the original timeout map separately.
    for label, x, y, confidence in (("正在探索第15层", 293, 211, .95), ("去·海·边·激·蟹", 172, 269, .85),
                                    (str(stars), 2066, 94, .85), (str(coins), 2248, 94, .95)):
        hits = [i for i in screen["ocr_items"] if abs(i["cx"]-x) <= 30 and abs(i["cy"]-y) <= 18]
        _require(len(hits) == 1 and hits[0]["text"] == label and confidence <= hits[0]["score"] <= 1)


def _counters(path, stars, coins):
    """The star counter can drop to .88 on full frames. Verify both amounts on every saved frame."""
    from PIL import Image, ImageOps

    from scripts.ops.inspect_screen import _run_ocr_on_image

    with Image.open(path) as shot:
        _require(shot.size == (2560, 1440))
        for box, expected in (((2005, 49, 2117, 125), stars), ((2193, 50, 2303, 127), coins)):
            field = ImageOps.autocontrast(shot.crop(box).convert("RGB"))
            items = _run_ocr_on_image(field.resize((field.width * 3, field.height * 3)), quiet=True)
            _require(len(items) == 1 and items[0]["text"] == str(expected) and .98 <= items[0]["score"] <= 1)


def _match(reference, current):
    import cv2

    _require(current is not None and current.shape == reference.shape == (1440, 2560))
    # Exclude animated flames and backgrounds. Match the team slot by slot, not by count.
    regions = [(85, 38, 600, 122), (850, 45, 1690, 109), (80, 240, 278, 292),
               (2017, 65, 2304, 131), (914, 464, 966, 541), (790, 625, 1082, 716)]
    regions.extend((x-43, 1270, x+43, 1360) for x in range(430, 2200, 155))
    for x, y, right, bottom in regions:
        a, b = (im[y:bottom, x:right] for im in (reference, current))
        _require(a.std() >= 10 and cv2.absdiff(a, b).mean() < 8
                 and cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0] >= .98)


def verify(source, out_dir, info, initial, display):
    """Require the original heartbeat, paid opening, closed shop and the unchanged live board."""
    import cv2
    import numpy as np

    game = recovery.current_game_start()
    saved = read_json(source / "cycle_summary.json")
    beat = read_json(source / "last_progress.json")
    reference = source / "unverified_after.png"

    def owner():
        _require(recovery.managed_display.matches(display) and recovery.current_game_start() == game
                 and _adjacent(source, out_dir) and saved == read_json(source / "cycle_summary.json")
                 and beat == read_json(source / "last_progress.json") == read_json(source.parent.parent / "latest_progress.json")
                 and info == recovery.checkpoint(source, "endless_15f", 3, "full_3")
                 and 0 <= time.time() - info["interrupted_at"] <= 7200)

    try:
        _require(game and recovery._late_playback(info) and info["floor"] == 15 and info["team"] == 3
                 and info["source"] == source.name and info["confirmed_pack"] == "去海边激蟹"
                 and info["last_wave_turn"][:2] == [1, 1] and info["modules_before"] >= 20
                 and source.parent == out_dir.parent and not source.is_symlink() and not out_dir.is_symlink()
                 and not any((source / name).is_symlink() for name in
                             ("last_progress.json", "cycle_summary.json", "floor_decisions.json", "unverified_after.png"))
                 and not any((source / name).exists() for name in
                             ("reward_offer.png", "verified_reward.png", "reward_pending_total.png", "lobby_after.png"))
                 and saved["outcome"] == "timeout" and saved["start_floor"] == 0 and not saved.get("recovery")
                 and saved["opening_cost"] == 930 and push_matches(saved, exact=True)
                 and saved.get("noir_faust") == "10212" and saved.get("noir_dyehouse") is True
                 and all(saved.get(k) is None for k in ("modules_after", "starlight_after", "modules_consumed"))
                 and reference.is_file() and 0 <= reference.stat().st_mtime - info["interrupted_at"] <= 90)
        owner()
        rows = compact_decisions(source)
        _require(rows and rows == saved["floor_decisions"] and rows[-1]["floor"] == 15)
        route = rows[-1]["last_route"]
        shop, = rows[-1]["shops"]
        stars, coins = saved["last_map_starlight"], shop["exit"]
        _require(route["path"] == ["boss"] and route["enter_clicked"] is True and route["map_alive"] == 12
                 and shop["returned"] is True and not shop.get("unattributed_delta")
                 and all(type(n) is int and n >= 0 for n in (stars, coins)))
        original, rc = recovery.inspect_screen(image_path=reference, no_save=True, quiet=False)
        _require(not rc and original.get("source") == "offline_image")
        _fields(original, stars, coins)
        _counters(reference, stars, coins)
        old = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)
        _require(old is not None)

        def live(screen):
            recovery.check_screen(screen)
            _require(screen.get("display") == display and recovery.current_game_start(
                candidates=screen["processes"]["limbus"]) == game)
            _fields(screen, stars, coins)

        live(initial)
        previous = None
        for n in (1, 2):
            path = out_dir / f"recover_boss_map_{n}.png"
            _require(not path.exists() and not path.is_symlink())
            screen, rc = recovery.inspect_screen(display=display, save_path=path, quiet=False)
            _require(not rc and screen.get("saved_path") == str(path) and path.is_file() and not path.is_symlink())
            live(screen)
            _counters(path, stars, coins)
            current = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            _match(old, current)
            _require(previous is None or not np.array_equal(previous, current))
            previous = current
        owner()
    except (OSError, TypeError, AttributeError, IndexError, KeyError, ValueError, cv2.error) as exc:
        raise recovery.RecoveryDenied("原首领路线凭据不完整") from exc
    info.update(boss_map=True, landing_modules=info["modules_before"], map_starlight=stars, map_coins=coins)
    recovery.record_resume(info, out_dir, "mirror_map")
