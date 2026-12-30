"""Battle-only Noir lineup. Never write or import a team code on the deployment page."""
from __future__ import annotations

import logging
from typing import Any

from module.expert.noir_route import SIX_RANKS

log = logging.getLogger(__name__)
_SIX = {i for i, rank in enumerate(SIX_RANKS) if rank}
Selection = tuple[set[int], int | None]


class NoirLineup:
    def __init__(self, mirror: Any, evidence: dict) -> None:
        self.mirror = mirror
        self.evidence = evidence
        self._last_frame = None
        self._recorded = set()
        self.resuming_selection = False

    def __bool__(self) -> bool:
        return self.evidence["state"] != "reserves"

    def read(self) -> Selection | None:
        """Allow one settling frame. A full reserve roster needs two matching reads."""
        from module.automation import auto

        reading = self._read_frame()
        if reading is None:
            auto.sleep(.2)
            reading = self._read_frame()
        if reading is not None and len(reading[0]) == 7 and reading[1] == 12:
            if self._read_frame() != reading:
                return None
            log.info("备战两次核实七个首发标记、十二人含后备")
        return reading

    def _read_frame(self) -> Selection | None:
        from module.automation import auto
        from tasks.teams.team_formation import (
            _find_selected_badges,
            _map_selected_matches_to_slots,
            read_battle_sinner_counts,
        )

        auto.check_stop()
        frame = auto.take_screenshot()
        if frame is None or frame is self._last_frame or getattr(frame, "size", ()) != (2560, 1440):
            return None
        self._last_frame = frame
        anchor = auto.find_element("teams/identify_assets.png")
        if not anchor:
            return None
        matches = _find_selected_badges(1.)
        slots = _map_selected_matches_to_slots(matches, anchor, 1.)
        count, limit = read_battle_sinner_counts(1.)
        if (count, limit) in ((0, 12), (None, None)) and slots == _SIX and len(matches) == 6:
            # A missing numerator is interpreted as zero by the generic reset
            # helper. Accept only a real six glyph and an independent full page.
            from module.perception.noir_selection import verified

            if verified(frame):
                count, limit = 6, 12
        record = getattr(self.mirror.expert_advisor, "record_stage", None)
        key = (tuple(sorted(slots)), len(matches), count, limit)
        if record and self.evidence["state"] == "pending" and key not in self._recorded and len(self._recorded) < 3:
            self._recorded.add(key)
            record("noir_deployment", dict(slots=sorted(slots), matches=len(matches), count=count, limit=limit),
                   screenshot=frame)
        # Selected ribbons can cover the seven starters while the footer
        # includes the five reserves. Never count this as the desired six.
        front = {i for i, rank in enumerate(self.mirror.sinner_team) if 1 <= rank <= 7}
        reserves = len(slots) == 7 and slots == front and count == limit == 12
        if len(slots) != len(matches) or (count is not None and count != len(slots) and not reserves):
            log.warning("黑派备战读数不符：标记=%d 位置=%s 总人数=%s 上限=%s", len(matches), sorted(slots), count, limit)
            return None
        return slots, count

    @staticmethod
    def select(ranks: list[int]) -> None:
        from tasks.teams.team_formation import team_formation

        team_formation(ranks)

    def prepare(self, floor: int, route: dict | None) -> None:
        """Re-read the selected identities after one ordered input. Never loop on unreadable evidence."""
        current = self.read()
        if current is None:
            raise RuntimeError("无法核对黑派备战界面，未提交战斗")
        if self.resuming_selection:
            if current != (_SIX, 6) or self.read() != current:
                raise RuntimeError("黑派原备战选择已变化，未重排或提交")
            self.mirror.shop.sinner_team = list(SIX_RANKS)
            self.resuming_selection = False
            log.info("已核实两帧六人原备战，保留原顺序")
            return
        route = route or {}
        depleted = any(type(route.get(k)) is int and 0 < route[k] < 12
                       for k in ("confirmed_alive", "map_alive", "post_alive"))
        retained = self.evidence["state"] == "verified" and not self.mirror.first_battle
        if not depleted:
            if not retained:
                self.select(list(SIX_RANKS))
                current = self.read()
            check = self.read()
            if current is None or check is None or current[0] != check[0]:
                raise RuntimeError("黑派备战两帧不一致，保留现场")
            if current[0] == _SIX:
                self.mirror.shop.sinner_team = list(SIX_RANKS)
                self.evidence.update(state="verified", floor=floor, selected=sorted(i+1 for i in _SIX))
                if not retained:
                    log.info("黑派六人备战已核实，黑唐、黑鱼优先，原编队未写入")
                return

        # Do not repeatedly issue six-person orders to a wounded or incomplete lineup.
        self.select(self.mirror.sinner_team)
        result = self.read()
        if not result or not result[0] or (not depleted and not result[0].difference(_SIX)):
            raise RuntimeError("未核实后备参战，保留现场")
        self.mirror.shop.sinner_team = self.mirror.sinner_team
        self.evidence.update(state="reserves", floor=floor, selected=sorted(i+1 for i in result[0]))
        log.info("黑派首发不全或已有减员，本局恢复原后备顺序")
