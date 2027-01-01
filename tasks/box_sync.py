"""Read-only card inspection on an exclusively owned idle client. No loadout edits."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from module.box_sync import Json, Reading, needs_detail, same_pair
from module.perception.box_reader import Reader, face, resize, same_face


class UI(Protocol):
    def capture(self) -> np.ndarray: ...
    def hold_card(self, x: int, y: int, opened: Callable[[], bool]) -> bool: ...
    def click(self, x: int, y: int, button: int) -> None: ...


class ScanStopped(RuntimeError):
    pass


class Scanner:
    def __init__(
        self, io: UI, reader: Reader, notes: Json, full: bool, cache: dict[str, np.ndarray], budget: float = 720
    ):
        self.io = io
        self.reader = reader
        self.notes = notes
        self.full = full
        self.cache = cache
        self.deadline = time.monotonic() + budget
        self.rows: list[Reading] = []
        self.missed: list[str] = []
        self.seen: set[str] = set()
        self.faces: dict[str, np.ndarray] = {}
        self.hold_verified = False
        self.list_confirmed = 0
        self.detail_count = 0
        self.baseline: np.ndarray | None = None
        self.last = None
        self.failed_frame = None
        self.phase = "准备"
        self.entered = False

    def snap(self) -> tuple[str, np.ndarray]:
        img = self.io.capture()
        self.last = img
        return self.reader.page(img), img

    def check(self, page: str) -> np.ndarray:
        actual, img = self.snap()
        if actual != page:
            raise ScanStopped(f"{self.phase} 预期 {page}，实际 {actual}")
        return img

    def wait(self, page: str, role: int = 0) -> np.ndarray:
        # Account for slide-in animations. A timeout never retries input.
        stop = time.monotonic() + 4
        while time.monotonic() < stop:
            time.sleep(0.16)
            actual, img = self.snap()
            if actual == page and (not role or self.reader.slots(img, role, page == "ego_list")):
                return img
        raise ScanStopped(f"{self.phase} 等待 {page} 超时")

    def jump(self, source: str, target: str, x: int, y: int, role: int = 0) -> np.ndarray:
        self.check(source)
        self.io.click(x, y, 1)
        return self.wait(target, role)

    def select(self, page: str, role: int) -> tuple[np.ndarray, np.ndarray, int]:
        self.phase = f"{page} 罪人 {role}"
        if time.monotonic() > self.deadline:
            raise ScanStopped("超过本次扫描时间预算")
        if not 1 <= role <= 12:
            raise ScanStopped("无效罪人")
        ego = page == "ego_list"
        first = self.check(page)
        if not self.reader.slots(first, role, ego):
            # Fixed left sidebar, outside both card grids. 1280×720.
            first = self.jump(page, page, 68 + 68 * ((role - 1) % 2), 192 + 61 * ((role - 1) // 2), role)
        time.sleep(0.12)
        second = self.check(page)
        n = self.reader.slots(first, role, ego)
        if not n or self.reader.slots(second, role, ego) != n:
            raise ScanStopped(self.phase + " 卡位不稳定")
        return first, second, n

    def open_detail(self, role: int, index: int, n: int) -> Reading | None:
        self.phase = f"人格 {role} 第{index + 1}张"
        img = self.check("identity_list")
        if not 0 <= index < n <= 18 or self.reader.slots(img, role) != n:
            raise ScanStopped("人格列表已变化")
        if time.monotonic() > self.deadline:
            raise ScanStopped("超过本次扫描时间预算")
        if not self.hold_verified and (role != 5 or index != 0 or not self.reader.selected_first(img)):
            raise ScanStopped("需先核实已选中的默尔索，未长按")
        if self.baseline is not None and not self.reader.team_matches(self.baseline, img):
            raise ScanStopped("编队栏与初始记录不符，已停止")

        def opened() -> bool:
            page, _ = self.snap()
            if page not in ("identity_list", "identity_detail", "unknown"):
                raise ScanStopped("长按时页面变化")
            return page == "identity_detail"

        self.detail_count += 1
        if not self.io.hold_card(250 + 137 * (index % 6), 155 + 192 * (index // 6), opened):
            raise ScanStopped(f"{self.phase} 长按未打开详情，已移开松键")
        # The page controls can settle before the title and level. Retry captures
        # only, never the hold. A conflicting positive read invalidates this card.
        first = previous = verified = None
        for attempt in range(4):
            time.sleep(0.14 if attempt == 0 else 0.09)
            detail_frame = self.check("identity_detail")
            row = self.reader.detail(detail_frame)
            if row is not None:
                if not row.item_id.startswith(f"1{role:02d}") or (first and first != row):
                    break
                first = row
                if same_pair(previous, row):
                    verified = row
                    break
            previous = row
        after = self.jump("identity_detail", "identity_list", 83, 47, role)
        if not self.reader.team_matches(img, after) or not self.reader.selected_first(after):
            raise ScanStopped("详情返回后编队未通过核对")
        if verified:
            self.hold_verified = True
            return verified
        if not self.hold_verified:
            self.failed_frame = detail_frame
            raise ScanStopped("已选默尔索详情未通过双帧核对")
        return None

    def list_pair(
        self, role: int, index: int, first: np.ndarray, second: np.ndarray, art: np.ndarray
    ) -> Reading | None:
        # The first selected Meursault is always a live check of the hold and team.
        if not self.hold_verified or not self.cache:
            return None
        prefix = f"1{role:02d}"
        left_art = face(first, index)
        candidates = {k: v for k, v in self.cache.items() if k.startswith(prefix)}
        left = [k for k, v in candidates.items() if same_face(v, left_art)]
        right = [k for k, v in candidates.items() if same_face(v, art)]
        if left != right or len(left) > 1:
            return None
        cached = left[0] if left and not self.full else None
        a = self.reader.list_card(first, index, role, cached)
        if not a or a.item_id not in candidates or a.item_id in self.seen or (left and left[0] != a.item_id):
            return None
        if needs_detail(
            self.notes.get(a.item_id, {}), a.level, self.full, time.time(), border=a.uptie, fresh_title=cached is None
        ):
            return None
        b = self.reader.list_card(second, index, role, cached)
        return a if same_pair(a, b) else None

    def identities(self, role: int) -> None:
        first, page, n = self.select("identity_list", role)
        if not self.reader.team_matches(first, page):
            raise ScanStopped("人格列表双帧编队变化")
        if self.baseline is None:
            self.baseline = page
        elif not self.reader.team_matches(self.baseline, page):
            raise ScanStopped("切换罪人后编队未通过核对")
        previous, large = (resize(img, (2560, 1440)) for img in (first, page))
        for idx in range(n):
            art = face(large, idx)
            entry = self.list_pair(role, idx, previous, large, art)
            if entry:
                self.list_confirmed += 1
                # Keep the last detail-confirmed reference, avoiding gradual drift.
                art = self.cache[entry.item_id]
            else:
                entry = self.open_detail(role, idx, n)
            if not entry or entry.item_id in self.seen:
                self.missed.append(f"人格 {role}-{idx + 1}")
                continue
            self.rows.append(entry)
            self.seen.add(entry.item_id)
            self.faces[entry.item_id] = art
        if f"1{role:02d}01" not in self.seen:
            self.missed.append(f"基础人格 {role}")

    def egos(self, role: int) -> None:
        _, first, n = self.select("ego_list", role)
        if self.baseline is not None and not self.reader.team_matches(self.baseline, first):
            raise ScanStopped("切换 E.G.O 后编队未通过核对")
        a = self.reader.egos(first, role, n)
        second = self.check("ego_list")
        if self.reader.slots(second, role, True) != n:
            raise ScanStopped("E.G.O 列表已变化")
        b = self.reader.egos(second, role, n)
        for idx, (left, right) in enumerate(zip(a, b, strict=True)):
            if not same_pair(left, right) or not left or left.item_id in self.seen:
                self.missed.append(f"E.G.O {role}-{idx + 1}")
                continue
            self.rows.append(left)
            self.seen.add(left.item_id)
        if f"2{role:02d}01" not in self.seen:
            self.missed.append(f"基础 E.G.O {role}")

    def restore(self) -> None:
        # Explicit page-specific controls only. Never dismiss an unrecognized dialog.
        for _ in range(4):
            page, _ = self.snap()
            if page == "lobby":
                self.check("lobby")
                self.entered = False
                return
            if page == "identity_detail":
                self.jump(page, "identity_list", 83, 47)
            elif page in ("identity_list", "ego_list"):
                self.jump(page, "sinners", 66, 59)
            elif page == "sinners":
                self.jump(page, "lobby", 823, 643)
            else:
                break
        raise ScanStopped(f"{self.phase} 未确认回厅，已停止输入")

    def run(self) -> None:
        self.check("lobby")
        self.entered = True
        try:
            self.jump("lobby", "sinners", 901, 643)
            self.jump("sinners", "identity_list", 1198, 183)
            self.identities(5)
            # Do not use a hard-coded progression value to infer the answer.
            if "10512" in self.notes and not self.notes["10512"].get("visual_at"):
                if not any(r.item_id == "10512" and r.uptie == 4 for r in self.rows):
                    raise ScanStopped("首轮默尔索四阶未核实，保留原名册")
            self.jump("identity_list", "ego_list", 539, 59)
            for role in range(1, 13):
                self.egos(role)
            self.jump("ego_list", "identity_list", 440, 59)
            for role in range(1, 13):
                if role != 5:
                    self.identities(role)
        except Exception:
            if self.failed_frame is None:
                self.failed_frame = self.last
            raise
        finally:
            self.restore()
