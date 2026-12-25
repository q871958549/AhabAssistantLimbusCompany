"""Declarative OCR page recognizer and safe return-step definitions.

Pure stdlib module with no game I/O so it can be imported by both `tasks/*`
and `scripts/ops/*` without violating architecture layering rules.

Note on `mirror_menu` anchors: repository code currently enters Mirror Dungeon
via image templates (`mirror/road_to_mir/enter_assets.png`) rather than a fixed
Chinese OCR label set, so the `mirror_menu` OCR anchors below are **暂定**.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

_ALLOWED_STEP_KINDS: tuple[str, ...] = ("click_text", "click_template")
_WS_RE = re.compile(r"\s+")

CORE_PAGES: tuple[str, ...] = (
    "lobby",
    "sinners",
    "identity_list",
    "identity_detail",
    "mirror_menu",
    "reflectrial_menu",
)

DANGER_KEYWORDS: tuple[str, ...] = (
    "退出游戏",
    "PC快捷键",
    "放弃",
    "ABANDON",
    "购买",
    "消耗狂气",
    "是否清除",
    "是否删除",
)

BATTLE_REQUIRED: tuple[str, ...] = ("胜率", "伤害")

_TOP_LEFT_REGION: tuple[float, float, float, float] = (0.0, 0.0, 0.25, 0.2)
_BOTTOM_RIGHT_REGION: tuple[float, float, float, float] = (0.5, 0.85, 1.0, 1.0)


def normalize(text: str) -> str:
    """Normalize OCR or anchor text for resilient comparison."""
    cleaned = _WS_RE.sub("", str(text)).upper()
    cleaned = cleaned.replace("E.G.0", "E.G.O")
    cleaned = cleaned.replace("LV.", "LV")
    return cleaned


@dataclass(frozen=True)
class NavStep:
    """A single safe UI click action. Keyboard/ESC steps are forbidden by design."""

    kind: Literal["click_text", "click_template"]
    target: str
    region: tuple[float, float, float, float]
    reason: str

    def __post_init__(self) -> None:
        if self.kind not in _ALLOWED_STEP_KINDS:
            raise ValueError(f"unsupported NavStep kind: {self.kind!r}")


@dataclass(frozen=True)
class PageSpec:
    """OCR classification rule and safe return step for one UI page."""

    name: str
    require_groups: tuple[tuple[str, ...], ...]
    forbid_any: tuple[str, ...] = ()
    back_step: NavStep | None = None
    expected_next: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageMatch:
    """Result of classifying a single frame's OCR strings."""

    name: str
    matched: tuple[str, ...]


_BACK_TEMPLATE_STEP = NavStep(
    kind="click_template",
    target="home/back_assets.png",
    region=_TOP_LEFT_REGION,
    reason="点击左上角返回按钮",
)

_BACK_LIST_TEMPLATE_STEP = NavStep(
    kind="click_template",
    target="home/back_list_assets.png",
    region=_TOP_LEFT_REGION,
    reason="全人格列表点击左上角返回",
)

_EVENT_CLOSE_X_STEP = NavStep(
    kind="click_template",
    target="home/event_close_x_assets.png",
    region=(0.8, 0.1, 0.98, 0.35),
    reason="关闭活动签到弹窗右上角X",
)

_SINNERS_TO_LOBBY_STEP = NavStep(
    kind="click_text",
    target="玻璃窗",
    region=_BOTTOM_RIGHT_REGION,
    reason="罪人编队页点击底栏玻璃窗返回大厅",
)

# Priority order: safety stops first, then most specific sub-pages before lobby.
PAGES: dict[str, PageSpec] = {
    "identity_detail": PageSpec(
        name="identity_detail",
        require_groups=(("理智值",), ("总览",), ("技能",)),
        forbid_any=("已拥有",),
        back_step=_BACK_TEMPLATE_STEP,
        expected_next=("identity_list", "sinners"),
    ),
    "identity_list": PageSpec(
        name="identity_list",
        require_groups=(("已拥有",), ("外观投影", "ALL")),
        forbid_any=("理智值",),
        back_step=_BACK_LIST_TEMPLATE_STEP,
        expected_next=("sinners",),
    ),
    "sinners": PageSpec(
        name="sinners",
        require_groups=(("SINICOST", "全人格", "全E.G.O"), ("预设#", "编队")),
        forbid_any=("已拥有", "理智值"),
        back_step=_SINNERS_TO_LOBBY_STEP,
        expected_next=("lobby",),
    ),
    "reflectrial_menu": PageSpec(
        name="reflectrial_menu",
        require_groups=(("REFLECTRIAL",), ("进入战斗", "推荐配置", "流程说明", "生效的效果")),
        back_step=_BACK_TEMPLATE_STEP,
        expected_next=(),
    ),
    # 暂定锚点：当前仓库镜牢入口主要靠模板图识别，待实机采样校准
    "mirror_menu": PageSpec(
        name="mirror_menu",
        require_groups=(("镜像迷宫", "镜牢"), ("进入", "继续", "开始探索")),
        back_step=_BACK_TEMPLATE_STEP,
        expected_next=(),
    ),
    "event_popup": PageSpec(
        name="event_popup",
        require_groups=(
            ("ATTENDANCECHECK", "ATTENDANCECATCH"),
            ("ATTENDANCECATCH", "COLLECTMOREATTENDANCE", "REWARDSFORMISSED", "COMPLETE"),
        ),
        back_step=_EVENT_CLOSE_X_STEP,
        expected_next=("lobby",),
    ),
    "lobby": PageSpec(
        name="lobby",
        require_groups=(("玻璃窗",), ("驾驶席",)),
        forbid_any=("全人格", "SINICOST", "已拥有", "理智值"),
        back_step=None,
        expected_next=(),
    ),
}

_MATCH_ORDER: tuple[str, ...] = (
    "identity_detail",
    "identity_list",
    "sinners",
    "reflectrial_menu",
    "mirror_menu",
    "lobby",
)


def _find_anchor(norm_items: Sequence[str], anchor: str) -> bool:
    norm_anchor = normalize(anchor)
    if not norm_anchor:
        return False
    return any(norm_anchor in item for item in norm_items)


def classify_page(texts: Sequence[str]) -> PageMatch:
    """Classify a frame from raw OCR strings into one core page or stop state."""
    norm_items = [normalize(t) for t in texts if normalize(t)]
    if not norm_items:
        return PageMatch(name="unknown", matched=())

    # 1. Danger overlays always take precedence (never auto-act on them).
    danger_hits = tuple(kw for kw in DANGER_KEYWORDS if _find_anchor(norm_items, kw))
    if danger_hits:
        return PageMatch(name="danger", matched=danger_hits)

    # 1b. Semi-transparent attendance/event popups cover the lobby (checked before battle/lobby).
    popup_spec = PAGES["event_popup"]
    popup_hits = []
    for group in popup_spec.require_groups:
        hit = next((anchor for anchor in group if _find_anchor(norm_items, anchor)), None)
        if hit is None:
            popup_hits = []
            break
        popup_hits.append(hit)
    if popup_hits:
        return PageMatch(name="event_popup", matched=tuple(popup_hits))

    # 2. Active battle dashboard (never auto-leave battle from generic nav).
    if all(_find_anchor(norm_items, kw) for kw in BATTLE_REQUIRED):
        return PageMatch(name="battle", matched=BATTLE_REQUIRED)

    # 3. Specific pages before generic lobby (sinners bottom bar also has 玻璃窗/驾驶席).
    for page_name in _MATCH_ORDER:
        spec = PAGES[page_name]
        if any(_find_anchor(norm_items, bad) for bad in spec.forbid_any):
            continue
        matched: list[str] = []
        ok = True
        for group in spec.require_groups:
            hit = next((anchor for anchor in group if _find_anchor(norm_items, anchor)), None)
            if hit is None:
                ok = False
                break
            matched.append(hit)
        if ok:
            return PageMatch(name=page_name, matched=tuple(matched))

    return PageMatch(name="unknown", matched=())


def next_return_step(page: str) -> NavStep | None:
    """Return the single safe click step toward lobby, or None to stop."""
    spec = PAGES.get(page)
    if spec is None:
        return None
    return spec.back_step
