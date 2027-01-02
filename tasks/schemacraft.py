"""Run only explicit Schemacraft actions, with write-ahead intent and new-frame receipts."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from module.navigation.schemacraft import Action, Observation, decide, received, section

_CLOSING = {"settle", "settle_loss", "dismiss_pass", "result_back"}
_TARGETS = {
    "analysis_select": "analysis_ready",
    "bench_swap": "swap_ready",
    "elite_target": "elite_trained",
    "target_pack": "sinner_ready",
    "tempt_pick": "tempt_ready",
}


class Run:
    def __init__(
        self,
        folder: Path,
        capture: Callable[[], Image.Image],
        read: Callable[[Image.Image], Observation],
        click: Callable[[Action], None],
        *,
        ready: Callable[[Action], bool] = lambda _: True,
        care: Callable[[], bool] = lambda: False,
        maintain: Callable[[], None] | None = None,
        care_only: bool = False,
        playback: Callable[[str, float], None] | None = None,
    ) -> None:
        self.started_ns = time.time_ns()
        self.playback = playback
        self.fight_shot: str | None = None
        self.folder, self.capture, self.read, self.click = folder, capture, read, click
        self.ready = ready
        self.path = folder / "state.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.care, self.maintain, self.care_only = care, maintain, care_only
        self.last = Observation("unknown", ())
        self.trace = folder / "trace.jsonl"

    def record(self, **fields: object) -> None:
        self.state.update(fields, time=time.time(), invocation=self.started_ns)
        tmp = self.path.with_suffix(".tmp")
        data = json.dumps(self.state, ensure_ascii=False)
        tmp.write_text(data)
        tmp.replace(self.path)
        with self.trace.open("a") as stream:
            stream.write(data + "\n")

    def probe(self) -> Observation:
        frame = self.capture()
        obs = self.last = self.read(frame)
        frame.save(self.folder / "capture.png", compress_level=1)
        (self.folder / "capture.png").replace(self.folder / "latest.png")
        (self.folder / "page.tmp").write_text(json.dumps(asdict(obs), ensure_ascii=False))
        (self.folder / "page.tmp").replace(self.folder / "page.json")
        return obs

    def _archive(self, shot: str) -> None:
        shutil.copyfile(self.folder / "latest.png", self.folder / (shot + ".png"))
        shutil.copyfile(self.folder / "page.json", self.folder / (shot + ".json"))

    def _receipt(self, *, rejected: bool = False) -> str | None:
        # Persist the second verifying frame before releasing the input latch.
        shot = self.state.get("evidence")
        if shot and Path(shot).name == shot:
            self._archive(shot + "-after")
        intent = self.state["pending"]
        terminal = {}
        outcome = None
        if (
            intent["kind"] in _CLOSING
            and self.state.get("result")
            and self.state.get("final_report")
            and self.last.page in {"drive", "lobby"}
        ):
            lost = self.state["result"].startswith("lost:")
            outcome = "defeated" if lost else "cleared"
            terminal = dict(active=False, section=None, retry_left=3)
            terminal["last_loss" if lost else "last_clear"] = dict(
                result=self.state["result"],
                report=self.state["final_report"],
                returned=shot,
                single_process=self.state.get("entered") == self.started_ns,
            )
        choice = intent if intent["kind"] in _TARGETS else None
        if (intent["kind"], self.last.page) in {
            ("tempt_confirm", "tempt_warning"),
            ("tempt_confirm", "tempt_outis"),
            ("reconsider", "tempt_ready"),
        }:
            choice = self.state.get("selection")
        self.record(
            **terminal,
            keep_team=self.last.page == "cards"
            and (intent["kind"] == "keep_team" or self.state.get("keep_team", False)),
            pending=None,
            selection=choice,
            after=self.last.page,
            rejected=self.state["pending"] if rejected else None,
        )
        return outcome

    def _offer_check(self) -> str:
        selection = self.state.get("selection")
        shot = self.state.get("evidence")
        if not (
            self.state.get("active")
            and self.state.get("before") == "tempt_ready"
            and self.state.get("after") == self.last.page
            and selection == dict(kind="tempt_pick", x=1547 if self.last.page == "tempt_outis" else 2042, y=600)
            and shot
            and Path(shot).name == shot
            and shot.endswith("-tempt_confirm")
        ):
            return ""
        with Image.open(self.folder / (shot + ".png")) as frame:
            offer = self.read(frame)
        if not self._swap_matches(offer, selection):
            return ""
        if self.last.page == "tempt_outis":
            names = {w.text for w in offer.words if abs(w.x - 1547) < 46 and w.score >= 0.94}
            if offer.eligible and {"G公司部长奥提斯", "蜘蛛巢中指父辈奥提斯"} <= names:
                return "upgrade"
            return ""
        return "review" if offer.eligible else "keep"

    def step(self) -> str:
        obs = self.probe()
        if (
            self.care_only
            and obs.page not in {"drive", "lobby"}
            and (not self.state.get("active") or (section(obs) and section(obs) != self.state.get("section")))
        ):
            return "defer"
        # A stopped run may have an unacknowledged action. A double-checked
        # lobby still permits care, without acknowledging that action.
        if self.care_only and self.care() and obs.page in {"drive", "lobby"}:
            return self._maintain(obs)
        pending = self.state.get("pending")
        if pending:
            # A pinned edge marker can resemble a boss before the first roll.
            # This rejection applies only to a preview, never to a roll.
            if (
                pending["kind"] == "preview"
                and self.state.get("before") == "routes"
                and abs(pending["x"] - 1280) == 990
                and obs.page == "map"
                and obs.detail == "ready"
                and section(obs)
                and section(obs) == self.state.get("section")
            ):
                time.sleep(0.25)
                other = self.probe()
                if other.page == "map" and other.detail == "ready" and section(other) == section(obs):
                    self._receipt(rejected=True)
                    return "replan"
            # A rejected selection costs nothing. Never retry the disabled card.
            if pending["kind"] in {"upgrade", "train", "sliver_target"} and self._disabled(obs, pending):
                time.sleep(0.25)
                other = self.probe()
                if obs.page == other.page and self._disabled(other, pending):
                    self._receipt(rejected=True)
                    return "reselect"
            if pending["kind"] in _TARGETS and not self._swap_matches(obs, pending):
                return "unconfirmed"
            if pending["kind"] == "resume" and section(obs) and section(obs) != self.state.get("section"):
                return "save_conflict"
            if not received(pending["kind"], obs):
                return "unconfirmed"
            first_page = obs.page
            time.sleep(0.18)
            obs = self.probe()
            if pending["kind"] in _CLOSING and first_page != obs.page:
                return "unstable"
            if not received(pending["kind"], obs):
                return "unstable"
            if pending["kind"] in _TARGETS and not self._swap_matches(obs, pending):
                return "unstable"
            if pending["kind"] == "resume" and section(obs) != self.state.get("section"):
                return "save_conflict"
            if outcome := self._receipt():
                return outcome
        returning = bool(
            obs.page == "new"
            and self.state.get("active")
            and self.state.get("result")
            and self.state.get("final_report")
            and self.state.get("before") in {"clear", "lost", "pass_up"}
            and self.state.get("after") == "new"
        )
        if (
            obs.page in {"new", "draft", "empty_draft", "empty_ego", "roster"}
            and self.state.get("active")
            and not returning
        ):
            return "save_conflict"
        if (
            obs.page == "saved"
            and self.state.get("active")
            and self.state.get("section")
            and section(obs) != self.state["section"]
        ):
            return "save_conflict"
        pause = self.care()
        if pause and obs.page in {"lobby", "drive"}:
            return self._maintain(obs)
        if self.care_only and (not pause or obs.page not in {"map", "routes", "settings", "leave_dialog", "saved"}):
            return "defer"
        retry_left = self.state.get("retry_left", 0) if self.state.get("section") == 5 else 0
        keep_team = self.state.get("keep_team", False)
        offer_check = self._offer_check() if obs.page in {"tempt_warning", "tempt_outis"} else ""
        action = decide(
            obs, pause=pause, retry_left=retry_left, returning=returning, keep_team=keep_team, offer_check=offer_check
        )
        if action is None:
            return obs.page
        if action.kind == "ack_defeat" and not (
            self.state.get("active") and self.state.get("retry_left") == 1 and self.state.get("after") == "battle"
        ):
            return "save_conflict"
        if action.kind == "keep_outis_ego" and not (
            self.state.get("active")
            and self.state.get("before") == "tempt_outis"
            and self.state.get("after") == "tempt_ego"
        ):
            return "save_conflict"
        if action.kind == "alley_confirm" and not (
            self.state.get("before") == "alley" and self.state.get("after") == "alley_ready"
        ):
            return "save_conflict"
        if action.kind == "dismiss_pass" and not (
            self.state.get("active")
            and self.state.get("result")
            and self.state.get("before") in {"clear", "lost"}
            and self.state.get("after") == "pass_up"
        ):
            return "save_conflict"
        if action.kind == "settle_loss" and not (
            self.state.get("active")
            and self.state.get("retry_left") == 1
            and self.state.get("before") == "report"
            and self.state.get("after") == "lost"
            and obs.detail.startswith(f"lost:{self.state.get('section')}/5+")
        ):
            return "save_conflict"
        if action.kind == "settle" and not (
            self.state.get("active")
            and self.state.get("section") == 5
            and self.state.get("before") == "report"
            and self.state.get("after") == "clear"
        ):
            return "save_conflict"
        if action.kind in {"retry_1", "retry_2"} and (
            not self.state.get("active") or int(obs.detail) >= self.state.get("retry_left", 3)
        ):
            return "save_conflict"
        time.sleep(0.22)
        current = self.probe()
        if obs.page in _TARGETS.values():
            # Labels drift a few pixels. Check both against the actual choice,
            # including across a restart between the receipt and confirmation.
            chosen = self.state.get("selection")
            if not chosen or not self._swap_matches(obs, chosen) or not self._swap_matches(current, chosen):
                return "unstable"
        if (
            obs.page != current.page
            or (obs.page in {"clear", "lost", "empty_draft"} and obs.detail != current.detail)
            or not action.matches(
                decide(
                    current,
                    pause=pause,
                    retry_left=retry_left,
                    returning=returning,
                    keep_team=keep_team,
                    offer_check=offer_check,
                )
            )
            or section(obs) != section(current)
        ):
            return "unstable"
        if not self.ready(action):
            return "defer"
        shot = f"{time.time_ns()}-{action.kind}"
        self._archive(shot)
        active = (
            self.state.get("active", False)
            or action.kind in {"start", "resume"}
            or obs.page
            in {
                "map",
                "routes",
                "node",
                "prep",
                "report",
                "pack",
                "cards",
                "rest",
                "event",
                "special",
                "boss_ready",
                "boss_reward",
            }
        )
        budget = {}
        if action.kind == "enter":
            budget.update(entered=self.started_ns, result=None, final_report=None)
        if action.kind in {"settle", "settle_loss"}:
            budget.update(result=obs.detail, final_report=self.state["evidence"])
        if action.kind == "move":
            budget["retry_left"] = 3
        elif action.kind in {"retry_1", "retry_2"}:
            budget["retry_left"] = int(obs.detail)
        self.record(
            **budget,
            active=active,
            section=section(current) or self.state.get("section"),
            evidence=shot,
            pending=asdict(action),
            before=obs.page,
            after=None,
        )
        self.click(action)
        self.fight_shot = shot if action.kind == "fight" and current.page == "strategy_on" else None
        time.sleep(2.3)
        after = self.probe()
        if action.kind in _TARGETS:
            return "checking_swap"
        if not received(action.kind, after) or not received(action.kind, self.probe()):
            return "unconfirmed"
        if action.kind == "resume" and (
            section(after) != self.state.get("section") or section(self.last) != section(after)
        ):
            return "save_conflict"
        if action.kind in _CLOSING and after.page != self.last.page:
            return "unstable"
        return self._receipt() or self.last.page

    def _maintain(self, obs: Observation) -> str:
        time.sleep(0.3)
        if self.probe().page != obs.page or self.maintain is None:
            return "unstable"
        self.maintain()
        return "maintained"

    @staticmethod
    def _disabled(obs: Observation, pending: dict) -> bool:
        return any(abs(x - pending["x"]) < 90 and abs(y - pending["y"]) < 25 for x, y in obs.ineligible)

    @staticmethod
    def _swap_matches(obs: Observation, pending: dict) -> bool:
        page = _TARGETS.get(pending["kind"])
        if obs.page != page:
            return False
        x, y = map(int, obs.detail.split(","))
        return abs(x - pending["x"]) < 10 and abs(y - pending["y"]) < 10

    def play(self, seconds: float) -> str:
        end = time.monotonic() + seconds
        last = None
        changed = time.monotonic()
        last_pending = None
        pending_since = changed
        while time.monotonic() < end:
            result = self.step()
            now = time.monotonic()
            obs = self.last
            key = (obs.page, obs.detail, result, self.state.get("evidence"), str(self.state.get("pending")))
            if key != last:
                sys.stdout.write(f"{time.strftime('%T')} {key}\n")
                sys.stdout.flush()
                changed, last = now, key
            if self.care_only and result in {"maintained", "defer"}:
                return result
            if result in {"save_conflict", "defer", "cleared", "defeated"}:
                return result
            if obs.page in {"failed", "unsupported"}:
                return obs.page
            pending = self.state.get("pending") or {}
            combat = (
                obs.page == "battle"
                or pending.get("kind") == "fight"
                or (self.state.get("after") == "battle" and obs.page == "unknown")
            )
            token = self.state.get("evidence") if pending else None
            if token != last_pending:
                last_pending, pending_since = token, now
            if token and not combat and now - pending_since > 25:
                return "no_progress"
            if now - changed > (300 if combat else 14):
                return "no_progress"
            if (
                combat
                and self.playback
                and not self.care_only
                and self.fight_shot
                and self.fight_shot == self.state.get("evidence")
                and self.state.get("active")
                and obs.page in {"battle", "unknown"}
            ):
                self.playback(self.fight_shot, end)
            else:
                time.sleep(4 if combat else 0.45)
        return "timeout"
