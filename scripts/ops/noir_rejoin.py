"""A stopped, unsubmitted tiger turn can be lost on logout.

A door on a new game requires an independently captured chain of lobby, save,
continue and map images. No historic battle input is valid at that door.
"""

from __future__ import annotations

import hashlib
import time
from functools import lru_cache

import cv2
import numpy as np

from scripts.ops import game_runtime, managed_display, mirror_input_guard, mirror_repair, noir_tiger
from scripts.ops import mirror_noir_node as node
from scripts.ops.mirror_state import read_json

FILES = ("first", "again", "menu1", "menu2", "check1", "check2", "map1", "map2")
KIND = "tiger_reload"


def require(ok):
    mirror_repair._require(ok, "重登后未确认原首领、余额或队伍，保留现场")


def _fields(items, rows):
    for text, x, y in rows:
        found = [i for i in items if abs(i["cx"] - x) < 36 and abs(i["cy"] - y) < 16]
        if len(found) != 1 or found[0]["text"] != text or not 0.90 <= found[0]["score"] <= 1:
            return False
    return True


def saved_page(items, entry, dialog):
    labels = [i["text"] for i in items]
    if not _fields(
        items,
        [("西西弗之镜第14层", 2215, 316), ("插翅虎", 2104, 402), (str(entry), 2312, 230), ("探索状态", 1874, 314)],
    ):
        return False
    if not dialog:
        return not node._unsafe(items) and _fields(items, [("进入", 2217, 990)])
    return (
        labels.count("继续") == 1
        and labels.count("[HARD]") >= 5
        and _fields(items, [("迷宫进度", 1280, 472), ("继续", 1281, 796), ("终止探索", 1281, 890), ("取消", 1281, 982)])
    )


def _map(items, proof):
    return (
        not node._unsafe(items)
        and not any(w in "".join(i["text"] for i in items).upper() for w in ("重试", "服务器", "CONNECTING"))
        and _fields(
            items,
            [
                ("正在探索第14层", 294, 210),
                ("插翅虎", 129, 269),
                (str(proof["stars"]), 2084, 94),
                (str(proof["coins"]), 2254, 94),
            ],
        )
    )


def panel(items, proof):
    return (
        _map(items, proof)
        and sum(i["text"] == "进入" for i in items) == 1
        and _fields(items, [("插翅虎", 1746, 609), ("通关奖励", 1499, 1015), ("进入", 2310, 1084)])
    )


def _root(source):
    return game_runtime.STATE / source.name / "rejoin"


def _signature(folder, game):
    require(folder.is_dir() and not folder.is_symlink() and not folder.parent.is_symlink())
    prev = game
    result = []
    for name in FILES:
        path = folder / (name + ".png")
        require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size < 24 * 1024**2)
        stamp = path.stat().st_mtime
        require(prev < stamp <= time.time())
        prev = stamp
        result.append(hashlib.sha256(path.read_bytes()).hexdigest())
    require(len(set(result)) == len(result))
    return tuple(result)


@lru_cache(maxsize=4)
def _read(folder, signature, entry, stars, coins):
    from scripts.ops import mirror_credit

    paths = [folder / (s + ".png") for s in FILES]
    totals = []
    for n, path in enumerate(paths):
        screen = mirror_credit._ocr(path)
        items, size = screen
        require(tuple(size) == (2560, 1440))
        if n < 2:
            require({"玻璃窗", "驾驶席"} <= {i["text"] for i in items} and not node._unsafe(items))
            total = mirror_credit._field(screen, 922, 1282, 80, 36)
            require(total and total.isdigit())
            totals.append(int(total))
        elif n < 6:
            require(saved_page(items, entry, n >= 4))
        else:
            require(_map(items, dict(stars=stars, coins=coins)) and "进入" not in (i["text"] for i in items))
    require(totals[0] == totals[1] and node.same_node(*paths[-2:]))
    return totals[0]


def stopped(source, s, h, packet, shot, frame, game):
    old, kind, marker = noir_tiger.stopped(source, s, h, packet, shot, frame)
    if game <= h["started_at"]:
        return old, kind, marker
    try:
        sessions = read_json(game_runtime.STATE / "sessions.json")["sessions"]
        start = packet["timestamp"]
        require(
            start < game <= time.time() <= game + 1800
            and 0 < game - start < 3600
            and 0 <= game - sessions[-1]["started_at"] < 10
            and not sessions[-1].get("ended_at")
            and any(
                row["started_at"] <= h["started_at"] <= start < row.get("ended_at", 0) < game for row in sessions[-3:-1]
            )
        )
        visit = s["floor_decisions"][-1]
        shop = visit["shops"][-1]
        stars, coins = s["last_map_starlight"], shop["exit"]
        require(
            visit["last_route"]["map_alive"] == 12
            and visit["last_route"]["available"] == {"M": "boss"}
            and shop["returned"]
            and shop["unconfirmed"] == 0
            and shop["unattributed_delta"] == 0
            and type(stars) is int
            and type(coins) is int
            and min(stars, coins) > 0
        )
        folder = _root(source)
        sig = _signature(folder, game)
        modules = _read(folder, sig, s["entry_starlight"], stars, coins)
        require(modules >= s["modules_before"] and sig == _signature(folder, game))
        proof = dict(game=game, modules=modules, stars=stars, coins=coins, signature=list(sig))
        return dict(old, tiger_reload=proof), KIND, marker
    except (*mirror_repair.ERRORS, cv2.error) as exc:
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied("重登后缺少同一存档的核验记录") from exc


def clock(info, saved):
    proof = info[KIND]
    require(
        not info.get("tiger_pair")
        and "verified_hud" not in info
        and info.get("resumed_scene") == "mirror_map"
        and info.get("floor") == 14
        and info.get("attempt") == 1
        and info.get("confirmed_pack") == noir_tiger.PACK
        and info.get("last_wave_turn") == noir_tiger.MARKER
        and info.get("preset") == "full_3"
        and proof["game"] > info["interrupted_at"]
        and proof["modules"] >= info["modules_before"] >= 20
        and all(info.get(k) == saved.get(k) for k in ("team", "mode", "modules_before", "entry_starlight"))
    )
    return noir_tiger.remaining(saved)


def _owner(source, out, info, display, *, probe=False):
    from scripts.ops import daily_schedule
    from scripts.ops import mirror_recovery as rc

    proof = info[KIND]
    paths = mirror_repair._files(source, True)
    require(
        info["source"] == source.name
        and info["attempt"] == 1
        and info["floor"] == 14
        and info["confirmed_pack"] == noir_tiger.PACK
        and not info.get("tiger_pair")
        and (paths[-1:] == [source] if probe else paths[-2:] == [source, out])
        and managed_display.active() == display
        and mirror_input_guard.idle(display)
        and rc.current_game_start() == proof["game"]
        and 0 <= time.time() - proof["game"] <= 1800
        and daily_schedule.DailyPlan().status() == "complete"
        and list(_signature(_root(source), proof["game"])) == proof["signature"]
    )


def _match(source, path):
    ref = _root(source) / "map2.png"
    require(node._matching_bus(cv2.imread(str(ref), 0), cv2.imread(str(path), 0), panel=True))


def _live(screen, display, proof):
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(screen)
    require(
        screen.get("display") == display
        and screen["scene"] == "mirror_map"
        and screen.get("floor_hint") == 14
        and list(screen["image_size"]) == [2560, 1440]
        and panel(screen["ocr_items"], proof)
    )


def probe(source, out, info, display):
    from scripts.ops import mirror_recovery as rc

    _owner(source, out, info, display, probe=True)
    frames = []
    for i in (1, 2):
        path = out / f"door{i}.png"
        screen, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
        require(not code)
        _live(screen, display, info[KIND])
        _match(source, path)
        frames.append(path.read_bytes())
    _owner(source, out, info, display, probe=True)
    return frames[0] != frames[1]


def verify(source, info, initial, out, display, *, auto):
    _owner(source, out, info, display)
    _live(initial, display, info[KIND])


def recheck(source, out, info, display):
    from scripts.ops import mirror_credit
    from scripts.ops import mirror_recovery as rc

    path = out / "resume_before.png"
    require(panel(mirror_credit._ocr(path)[0], info[KIND]))
    _match(source, path)
    _owner(source, out, info, display)
    rc.record_resume(info, out, "mirror_map")


def enter(mirror, auto, source, out, info, display):
    from scripts.ops.farm_occupied import press_pair
    from scripts.ops.inspect_screen import _run_ocr_on_image

    advisor = mirror.expert_advisor
    require(
        mirror.floor == 14
        and mirror.noir_lineup
        and advisor.confirmed_pack == (14, noir_tiger.PACK)
        and advisor.decision_ledger is not None
        and info["resumed_scene"] == "mirror_map"
        and read_json(out / "recovery.json") == info
    )
    ref = cv2.imread(str(_root(source) / "map2.png"), 0)

    def check():
        auto.check_stop()
        _owner(source, out, info, display)

    def capture(n):
        frame = auto.take_screenshot()
        path = out / f"rejoin_door_{n}.png"
        require(frame is not None and frame.size == (2560, 1440) and not path.exists() and not path.is_symlink())
        frame.save(path)
        return frame

    def locate(frame):
        button = auto.find_element(node._ENTER, model="clam", threshold=0.90)
        require(
            button
            and abs(button[0] - 2200) < 30
            and abs(button[1] - 1084) < 30
            and panel(_run_ocr_on_image(frame, quiet=False), info[KIND])
            and node._matching_bus(ref, np.asarray(frame), panel=True)
        )
        return tuple(map(int, button))

    press_pair(auto, display, check, capture, locate)
    advisor.decision_ledger.record(
        14, "route", direction="current", path=["boss"], map_alive=12, rejoined_pack=noir_tiger.PACK
    )
    advisor.decision_ledger.record(14, "route_click", clicked=True)
