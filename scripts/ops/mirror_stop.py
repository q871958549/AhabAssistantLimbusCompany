"""Verified early Mirror settlement. No generic confirmation or repeat purchase."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict

from module.expert.last_stand import DeploymentWipe, deaths, evidence
from scripts.ops import mirror_recovery as rc
from scripts.ops.inspect_screen import _managed_probe_display, _run_ocr_on_image, classify_screen, collect_processes
from scripts.ops.mirror_report import _receipt_dialog, receipt_balance
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import push_matches


def control(step, items, floor):
    """Return one exact target in the expected panel, or no action."""
    words = [str(t["text"]).replace(" ", "").replace("−", "-") for t in items]
    if any(k in "".join(words) for k in ("购买", "狂气", "补充脑啡肽", "支付", "退出游戏", "抽取", "断开连接", "重新连接")):
        return None

    def find(name, x, y, dx=65, dy=35, minimum=.9):
        hits = [i for i, word in enumerate(words) if re.fullmatch(name, word)]
        if len(hits) != 1:
            return None
        item = items[hits[0]]
        if (minimum <= item.get("score", 0) <= 1 and abs(item["cx"]-x) <= dx and abs(item["cy"]-y) <= dy):
            return item["cx"], item["cy"]
        return None

    explore = find(f"正在探索第{floor}层", 282, 210, 105)
    confirm = find("确认", 1560, 983)
    cancel = find("[×Xx]?取消", 1038, 985, minimum=.8)
    result = find("探索完成", 472, 257)
    offer = find("探索结束奖励", 1280, 244)
    if step == "end":
        if (explore and cancel and find("暂停探索", 1280, 245)
                and find("要终止迷宫探索吗[?？]", 1280, 712) and not offer and not result):
            return confirm
        return None
    if step == "pay":
        if (offer and cancel and find("是否领取奖励[?？]", 1270, 694)
                and not explore and not any("终止" in word for word in words)):
            return confirm
        return None
    if any(k in "".join(words) for k in ("取消", "是否", "确定", "终止", "要领取", "？", "?")):
        return None
    if step == "mvp":
        if (find("优秀员工", 196, 256) and find("累计造成伤害", 188, 329) and find("战斗胜利", 2126, 267)
                and not result and not offer and "放弃" not in "".join(words)):
            return find("确认", 2295, 1141)
        return None
    if step in ("received", "levelup"):
        if not result or offer or "放弃" in "".join(words):
            return None
        if step == "received" and find("获得奖励", 1280, 502):
            return find("确认", 1310, 944)
        if (step == "levelup" and find("通行证等级提升", 1280, 503)
                and find("通行证经验", 1170, 654) and "获得奖励" not in words):
            return find("确认", 1310, 944)
        return None
    if "确认" in "".join(words):
        return None
    if step == "pause":
        if (find("设置", 1280, 523) and find("继续游戏", 1317, 633)
                and find(".?重试关卡", 1290, 746, minimum=.85)):
            return find("放弃关卡", 1317, 856)
    if step == "map" and explore and not any(k in "".join(words) for k in ("放弃", "迷宫进度", "暂停", "领取")):
        return "escape"
    if step == "menu" and explore and find("迷宫进度", 1280, 458) and find("继续", 1280, 928) and find("游戏设置", 1673, 926):
        return find("放弃", 1084, 928)
    if step == "summary" and result and not offer and find("最终探索区域", 473, 669) and find("总进度", 474, 974):
        if find(rf"{floor}层\[(?:EXTREME|INFINITY)\]", 472, 843) and find(r"(?:[1-9]\d?|100)%", 480, 1075):
            return find("领取奖励", 2299, 1198)
    if (step == "offer" and result and offer and find("星芒", 995, 875) and find("返回玻璃窗", 1280, 1090)
            and find("-5", 1938, 1090, 60, 32) and not any(w == "放弃" for w in words)):
        return find("领取", 1723, 1090)
    if step == "lobby" and not result and not explore and classify_screen(items)["scene"] == "lobby":
        if not any(k in "".join(words) for k in ("放弃", "领取", "公告", "关闭")):
            return "done"
    return None


def read_board(floor, shot):
    import cv2
    import numpy as np

    from module.expert.extreme_battle import _fielded_bar

    if shot is None or shot.size != (2560, 1440):
        return None
    frame = cv2.cvtColor(np.asarray(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
    if not deaths(frame):
        return None
    items = _run_ocr_on_image(shot, quiet=False)
    proof = evidence(floor, frame, items, _fielded_bar(frame))
    if proof is None:
        return None
    hp = next(t for t in items if t["text"] == str(proof.hp))
    x, y = hp["cx"], hp["cy"]
    close = _run_ocr_on_image(shot.crop((x-75, y-45, x+195, y+54)), quiet=False)
    if (len(close) == 2 and close[0]["score"] < .75 and not close[0]["text"].isdigit()
            and close[1]["text"] == proof.enemy):
        close = _run_ocr_on_image(shot.crop((x-74, y-45, x+196, y+53)), quiet=False)
    if (len(close) != 2 or [t["text"] for t in close] != [str(proof.hp), proof.enemy]
            or min(t["score"] for t in close) < .95):
        return None
    return proof


def follows(marker, proof):
    return (proof is not None and isinstance(marker, list) and len(marker) == 3
            and all(type(n) is int and n > 0 for n in marker)
            and tuple(marker[:2]) == proof.marker[:2] and 0 <= proof.marker[2]-marker[2] <= 1)


def after_playback(info, initial, display, source):
    """The next controller can arrive mid-animation. Wait only while the pause icon proves playback."""
    if info.get("mode") == "farm_hard" and info.get("floor") == 5 and info.get("team") == 2:
        from scripts.ops.mirror_dusk import landing

        return landing(source, info, initial, display)
    import cv2
    import numpy as np

    from module.expert.extreme_battle import _playback_without_bar
    from scripts.ops.inspect_screen import _capture_live_image

    if (initial.get("scene") not in ("battle", "unknown") or initial.get("wave_hint")
            or info.get("last_scene") != "extreme_battle" or info.get("mode") != "endless_15f"
            or read_json(source / "cycle_summary.json").get("outcome") != "stuck_battle_timeout"):
        return initial
    game = rc.current_game_start()
    if not game or game > (info.get("started_at") or 0) or display != _managed_probe_display():
        return initial
    until = time.monotonic() + 90
    while time.monotonic() < until:
        shot, err = _capture_live_image(display, quiet=False)
        if err or shot is None or rc.current_game_start() != game or display != _managed_probe_display():
            raise rc.RecoveryDenied("等待动画期间原窗口或游戏发生变化")
        frame = cv2.cvtColor(np.asarray(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
        if not _playback_without_bar(frame, shot.height / 1440):
            fresh, status = rc.inspect_screen(display=display, no_save=True, quiet=False)
            if status or fresh.get("scene") != "battle" or rc.current_game_start() != game:
                raise rc.RecoveryDenied("动画结束后未确认原战斗，保留现场")
            rc.check_screen(fresh)
            return fresh
        time.sleep(1)
    raise rc.RecoveryDenied("战斗动画超过观察窗口，未发送输入")


def capped(source, summary, game, now):
    """Allow settlement inspection only. No new battle budget or live retry."""
    from scripts.ops.mirror_review import _valid_battle_budget, replay_case

    try:
        beat = read_json(source / "last_progress.json")
        case = read_json(source / "review-case.json")
        floor = beat["floor"]
        last = summary["battle_events"][-1]
        prior = summary["recovery"]
        stop = summary["interrupted_at"]
        marker = beat["battle"]["last_wave_turn"]
        if (source.is_symlink() or not re.fullmatch(r"run_\d{8}_\d{6}", source.name)
                or not game or not push_matches(summary, exact=True) or summary["starlight_preset"] != "full_3"
                or summary["outcome"] != "stuck_battle_timeout" or summary["max_floor"] != floor
                or not 11 <= floor <= 15 or last["floor"] != floor or summary["modules_before"] < 10
                or summary["modules_before"] != beat["modules_before"] or summary["entry_starlight"] < 1100
                or any(summary.get(k) is not None for k in ("modules_after", "modules_consumed", "starlight_after"))
                or prior != read_json(source / "recovery.json") or prior["floor"] != floor
                or prior["attempt"] != rc.MAX_SAME_FLOOR or prior["resumed_scene"] != "battle"
                or prior["team"] != summary["team"] or prior["source"] != summary["advisor_source"]
                or prior["entry_starlight"] != summary["entry_starlight"]
                or beat["scene"] != "extreme_battle" or last["last_wave_turn"] != marker or marker[0] != marker[1]
                or not _valid_battle_budget(last) or last["deadline_kind"] != "hard_limit" or last.get("exit_scene")
                or last["attempt_advances"] < 2 or last.get("interrupted_by")
                or not 0 < game <= beat["started_at"] <= beat["last_progress_at"] <= stop <= now <= stop + 7200
                or stop - beat["last_progress_at"] > 180 or case["expected"] != "STALLED" or case["run"] != source.name
                or case["resume_checked"] is not False or case["battles"] != summary["battle_events"]
                or not replay_case(case)):
            return None
        return dict(source=source.name, mode="endless_15f", team=summary["team"], preset="full_3", floor=floor,
                    settlement_only=True, attempt=prior["attempt"], last_wave_turn=marker, last_scene=beat["scene"],
                    entry_starlight=summary["entry_starlight"], modules_before=summary["modules_before"],
                    started_at=beat["started_at"], last_progress_at=beat["last_progress_at"], interrupted_at=stop,
                    skip_skill_floor=None)
    except (OSError, TypeError, ValueError, IndexError, KeyError, AttributeError):
        return None


def ready(source, summary, display, now):
    """Read-only coordinator probe. The exclusive child must independently recheck the board."""
    from scripts.ops.inspect_screen import _capture_live_image

    game = rc.current_game_start()
    info = capped(source, summary, game, now)
    if not info or not display or collect_processes()["ops_runners"]:
        return False
    shot, err = _capture_live_image(display, quiet=False)
    from scripts.ops import mirror_wipe

    return (not err and (follows(info["last_wave_turn"], read_board(info["floor"], shot))
            or (mirror_wipe.exhausted(info, summary, game, now) and mirror_wipe.deployed()
                and mirror_wipe.idle(display) and mirror_wipe.unselected(shot)))
            and rc.current_game_start() == game and _managed_probe_display() == display)


_EXIT = ("battle", "pause", "map", "menu", "end")


def _actions(folder):
    path = folder / "stop_actions.json"
    if path.is_symlink():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    return data.get("actions") if isinstance(data, dict) else data


def pending_award(origin, prior, info):
    """Rejoin the next verified receipt stage. Never replay an earlier purchase or exit."""
    from PIL import Image

    from scripts.ops.mirror_credit import _ocr

    try:
        stopped = read_json(prior / "cycle_summary.json")
        receipt = read_json(prior / "recovery.json")
        actions = _actions(prior)
        if (not info or prior.is_symlink() or rc._previous_run(prior) != origin
                or stopped.get("outcome") != "recovery_denied" or stopped.get("team") != info["team"]
                or not str(stopped.get("error_detail")).startswith("自动止损已停止，禁止重复领取：止损未核实下一画面")
                or any(receipt.get(k) != v for k, v in info.items()) or actions != list(_EXIT)
                or any((prior / f).exists() for f in ("reward_offer.png", "stop_pay.png", "verified_reward.png",
                                                      "reward_pending_total.png", "stop_summary.png"))):
            return None
        floor = info["floor"]
        names = ["collapse_first", "collapse_verified", "stop_pause", "stop_map", "stop_menu", "stop_end", "stop_unverified"]
        files = [prior / (name + ".png") for name in names]
        if any(not f.is_file() or f.is_symlink() for f in files):
            return None
        times = [f.stat().st_mtime_ns for f in files]
        if (any(a >= b for a, b in zip(times, times[1:])) or receipt["confirmed_at"] * 1e9 > times[0]
                or times[-1] > (prior / "cycle_summary.json").stat().st_mtime_ns):
            return None
        for key, file in zip(_EXIT[1:], files[2:6], strict=True):
            items, size = _ocr(file)
            if size != (2560, 1440) or not control(key, items, floor):
                return None
        with Image.open(files[0]) as a, Image.open(files[1]) as b:
            proof = read_board(floor, a)
            if not follows(info["last_wave_turn"], proof) or proof != read_board(floor, b):
                return None
        items, size = _ocr(files[-1])
        if size == (2560, 1440) and any(control(k, items, floor) for k in ("mvp", "summary")):
            return proof
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RuntimeError):
        pass
    return None


def owner(folder, display, game):
    from scripts.ops import mirror_loop as loop

    state = loop.load_state()
    runners, games = loop.wd.scan_procs()  # excludes this process
    if (runners or len(games) != 1 or not loop.game_in_loop_scope(games) or not game
            or state.get("phase") != "RUNNING" or state.get("run_dir") != str(folder)
            or not loop._owns_push(state, [os.getpid()]) or _managed_probe_display() != display
            or rc.current_game_start() != game or collect_processes()["ops_runners"]):
        raise rc.RecoveryDenied("止损时控制权、独立窗口或原游戏已变化")


class Settlement:
    """A forward-only sequence. A missing transition may be reread, never clicked twice."""

    def __init__(self, auto, folder, display, game, heartbeat):
        self.auto, self.folder, self.display, self.game = auto, folder, display, game
        self.heartbeat = heartbeat
        self.history = []
        self.floor = None
        self.total = None
        self.prior = None

    def check(self):
        self.auto.check_stop()
        owner(self.folder, self.display, self.game)

    def frame(self):
        self.check()
        return self.auto.take_screenshot(gray=False)

    def record(self, name, shot):
        path = self.folder / (name + ".png")
        with path.open("xb") as f:
            shot.save(f, format="PNG", compress_level=1)

    def verify(self, floor, marker=None):
        if marker:
            # systemd may start the child before the coordinator publishes its PID's directory.
            from scripts.ops import mirror_loop as loop
            for _ in range(12):
                if loop.load_state().get("run_dir") == str(self.folder):
                    break
                self.auto.sleep(.25)
        if self.prior:
            prior, proof = self.prior
            shot = self.frame()
            if not shot or shot.size != (2560, 1440) or not follows(marker, proof):
                return None
            items = _run_ocr_on_image(shot, quiet=False)
            if not any(control(k, items, floor) for k in ("mvp", "summary")):
                return None
            self.history = list(_EXIT)
            return proof
        last = None
        for attempt in range(10 if marker else 5):
            shot = self.frame()
            proof = read_board(floor, shot)
            if not proof and marker and attempt == 0:
                from scripts.ops import mirror_wipe

                if wipe := mirror_wipe.verify(self, floor, marker, shot):
                    return wipe
            if not proof:
                last = None
                continue
            if marker and not follows(marker, proof):
                return None
            if last:
                if last[0] != proof or last[1].tobytes() == shot.tobytes():
                    return None
                self.record("collapse_first", last[1])
                self.record("collapse_verified", shot)
                return proof
            last = proof, shot
        return None

    def send(self, step, target):
        self.check()
        if not target or step in self.history:
            raise rc.RecoveryDenied(f"禁止重复提交止损操作 {step}")
        self.history.append(step)
        write_json(self.folder / "stop_actions.json", {"actions": self.history})
        self.heartbeat.mark_progress("hopeless_settle", floor=self.floor, detail=step)
        self.check()
        if target == "escape":
            self.auto.input_handler.key_press("escape")
        elif self.auto.mouse_click_settled(*target) is not True:
            raise rc.RecoveryDenied(f"未确认止损输入条件 {step}")
        self.auto.sleep(.55)

    def advance(self, *steps):
        last = None
        deadline = time.monotonic() + 28
        while time.monotonic() < deadline:
            shot = self.frame()
            if shot is None or shot.size != (2560, 1440):
                raise rc.RecoveryDenied("止损画面丢失或尺寸变化")
            items = _run_ocr_on_image(shot, quiet=False)
            found = [(k, pos) for k in steps if (pos := control(k, items, self.floor))]
            if len(found) == 1:
                key, pos = found[0]
                if last and last[0] == key and (pos == last[1] or (
                        isinstance(pos, tuple) and max(abs(a-b) for a, b in zip(pos, last[1])) <= 6)):
                    if key == "lobby":
                        return key
                    if key == "received":
                        if not _receipt_dialog(items, shot.size):
                            raise rc.RecoveryDenied("奖励回执不明确，不重复领取")
                        self.total = receipt_balance(items, shot.size, self.entry)
                    name = {"offer": "reward_offer", "received": "verified_reward" if self.total is not None
                            else "reward_pending_total"}.get(key, "stop_" + key)
                    self.record(name, shot)
                    self.send(key, pos)
                    return key
                last = key, pos
            else:
                last = None
            self.auto.sleep(.25)
        self.record("stop_unverified", shot)
        raise rc.RecoveryDenied(f"止损未核实下一画面 {steps}，保留现场，不重复操作")

    def finish(self, request, entry):
        self.floor, self.entry = request.floor, entry
        if type(entry) is not int or entry < 1100:
            raise rc.RecoveryDenied("止损缺少开局记录")
        if isinstance(request.evidence, DeploymentWipe):
            from scripts.ops import mirror_wipe

            if self.prior or self.floor != 15:
                raise rc.RecoveryDenied("战败页与结算记录不符")
            mirror_wipe.leave(self)
            for key in _EXIT[2:]:
                self.advance(key)
        elif not self.prior:
            self.send("battle", "escape")
            for key in _EXIT[1:]:
                self.advance(key)
        if self.advance("mvp", "summary") == "mvp":
            self.advance("summary")
        for key in ("offer", "pay", "received"):
            self.advance(key)
        if self.advance("lobby", "levelup") == "levelup":
            self.advance("lobby")
        self.check()
        return dict(selection=asdict(request.evidence), actions=self.history, floor=self.floor,
                    **({"exit_run": self.prior[0].name} if self.prior else {}),
                    game_start=self.game, receipt=True, cost=5)


def confirmed_stop(run, summary, game):
    """Bind the actual claim and lobby debit to this game before an empty-entrance probe."""
    from scripts.ops.mirror_credit import _field, _ocr

    try:
        info = summary["early_settlement"]
        floor = summary["max_floor"]
        receipt = "verified_reward.png" if summary["starlight_after"] is not None else "reward_pending_total.png"
        files = [run / name for name in ("collapse_verified.png", "stop_end.png", "stop_summary.png",
                                          "reward_offer.png", "stop_pay.png", receipt, "lobby_after.png",
                                          "cycle_summary.json")]
        if info.get("exit_run"):
            prior = rc._previous_run(run)
            if (not prior or prior.is_symlink() or prior.name != info["exit_run"]
                    or _actions(prior) != list(_EXIT)):
                return False
            files[:2] = [prior / f.name for f in files[:2]]
        if (not game or info["game_start"] != game or not push_matches(summary, exact=True)
                or summary["starlight_preset"] != "full_3" or summary["outcome"] != "hopeless_settled"
                or summary.get("error_detail") or info["receipt"] is not True or info["cost"] != 5
                or not 11 <= floor == info["floor"] <= 15 or summary["modules_after"] < 10
                or summary["modules_before"] - summary["modules_after"] != 5 or summary["entry_starlight"] < 1100
                or run.is_symlink() or any(f.is_symlink() or not f.is_file() for f in files)
                or read_json(files[-1]) != summary or info["actions"] != _actions(run)):
            return False
        stamps = [f.stat().st_mtime_ns for f in files]
        if game * 1e9 > stamps[0] or any(a >= b for a, b in zip(stamps, stamps[1:])):
            return False
        offer, size = _ocr(files[3])
        award, view = _ocr(files[5])
        lobby = _ocr(files[6])
        return (size == view == lobby[1] == (2560, 1440) and control("offer", offer, floor) is not None
                and _receipt_dialog(award, view) and control("lobby", lobby[0], floor) == "done"
                and _field(lobby, 922, 1282, 80, 36) == str(summary["modules_after"])
                and receipt_balance(award, view, summary["entry_starlight"]) == summary["starlight_after"]
                and [f.stat().st_mtime_ns for f in files] == stamps)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError):
        return False
