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

_BACK2_TEMPLATE_STEP = NavStep(
    kind="click_template",
    target="home/back2_assets.png",
    region=_TOP_LEFT_REGION,
    reason="通行证页面点击左上角返回",
)

_EVENT_CLOSE_X_STEP = NavStep(
    kind="click_template",
    target="home/event_close_x_assets.png",
    region=(0.8, 0.1, 0.98, 0.35),
    reason="关闭活动签到弹窗右上角X",
)

_MIRROR_PAUSE_RETURN_STEP = NavStep(
    kind="click_text",
    target="返回玻璃",
    region=(0.2, 0.4, 0.8, 0.85),
    reason="镜牢暂停弹窗返回玻璃窗",
)

_SINNERS_TO_LOBBY_STEP = NavStep(
    kind="click_text",
    target="玻璃窗",
    region=_BOTTOM_RIGHT_REGION,
    reason="罪人编队页点击底栏玻璃窗返回大厅",
)

_DRIVE_TO_LOBBY_STEP = NavStep(
    kind="click_text",
    target="玻璃窗",
    region=_BOTTOM_RIGHT_REGION,
    reason="驾驶席页面点击底栏玻璃窗返回大厅",
)

_MAIL_CLOSE_STEP = NavStep(
    kind="click_text",
    target="关闭",
    region=(0.50, 0.68, 0.72, 0.85),
    reason="关闭邮箱弹窗返回大厅",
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
    "pass_menu": PageSpec(
        name="pass_menu",
        require_groups=(("战斗通行证", "通行证任务"), ("通行证等级", "通行证经验", "日常任务", "周常任务", "赛季任务")),
        forbid_any=("玻璃窗",),
        back_step=_BACK2_TEMPLATE_STEP,
        expected_next=("lobby",),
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
    "mirror_pause_dialog": PageSpec(
        name="mirror_pause_dialog",
        require_groups=(
            ("迷宫进度", "暂停探索", "要保存探索进度"),
            ("返回玻璃", "返回主", "确认", "WINDOW"),
        ),
        back_step=_MIRROR_PAUSE_RETURN_STEP,
        expected_next=("lobby",),
    ),
    "mirror_result": PageSpec(
        name="mirror_result",
        require_groups=(("探索结果", "探索完成", "探索报酬"),),
        forbid_any=("玻璃窗",),
        back_step=None,
        expected_next=(),
    ),
    "mirror_reward": PageSpec(
        name="mirror_reward",
        require_groups=(("领取奖励", "奖励选择", "获得奖励"),),
        forbid_any=("玻璃窗",),
        back_step=None,
        expected_next=(),
    ),
    "event_choice": PageSpec(
        name="event_choice",
        require_groups=(
            ("判定", "优势", "极高", "极低", "事件选项"),
            ("选择", "进行判定", "事件"),
        ),
        forbid_any=("理智值",),
        back_step=None,
        expected_next=(),
    ),
    "battle_detail_drawer": PageSpec(
        name="battle_detail_drawer",
        require_groups=(("攻击等级", "防御等级", "硬币威力", "技能信息"),),
        forbid_any=("理智值",),
        back_step=None,
        expected_next=(),
    ),
    "mirror_map": PageSpec(
        name="mirror_map",
        require_groups=(
            ("经费", "E.G.O饰品", "镜牢", "镜像迷宫"),
            ("层", "商店", "休息点", "遭遇战", "星芒"),
        ),
        forbid_any=("已拥有", "理智值", "玻璃窗"),
        back_step=None,
        expected_next=(),
    ),
    "loading": PageSpec(
        name="loading",
        require_groups=(("LOADING", "正在加载", "连接中", "CONNECTING"),),
        forbid_any=("玻璃窗",),
        back_step=None,
        expected_next=(),
    ),
    "title_screen": PageSpec(
        name="title_screen",
        require_groups=(("TOUCHTOSCREEN", "TAPTOSTART", "点击屏幕"),),
        forbid_any=("玻璃窗",),
        back_step=None,
        expected_next=(),
    ),
    "mail_modal": PageSpec(
        name="mail_modal",
        require_groups=(("邮箱",), ("保管中的邮件", "暂无邮件", "领取记录", "全部领取")),
        forbid_any=(),
        back_step=_MAIL_CLOSE_STEP,
        expected_next=("lobby",),
    ),
    "drive_menu": PageSpec(
        name="drive_menu",
        require_groups=(
            ("玻璃窗",),
            ("驾驶席",),
            ("折射轨道", "镜像迷宫", "镜像迷", "经验采光", "纺锤采光", "采光", "映射战斗", "REWARDEXCHANGE", "切磋琢春"),
        ),
        forbid_any=("全人格", "SINICOST", "已拥有", "理智值", "SEASON", "LIMBUSPASS"),
        back_step=_DRIVE_TO_LOBBY_STEP,
        expected_next=("lobby",),
    ),
    "lobby": PageSpec(
        name="lobby",
        require_groups=(("玻璃窗",), ("驾驶席",)),
        forbid_any=(
            "全人格",
            "SINICOST",
            "已拥有",
            "理智值",
            "折射轨道",
            "镜像迷宫",
            "镜像迷",
            "经验采光",
            "纺锤采光",
            "采光",
            "映射战斗",
            "REWARDEXCHANGE",
            "保管中的邮件",
            "暂无邮件",
            "领取记录",
        ),
        back_step=None,
        expected_next=(),
    ),
}

_MATCH_ORDER: tuple[str, ...] = (
    "mirror_pause_dialog",
    "mirror_result",
    "mirror_reward",
    "event_choice",
    "battle_detail_drawer",
    "identity_detail",
    "identity_list",
    "sinners",
    "reflectrial_menu",
    "pass_menu",
    "mirror_menu",
    "mirror_map",
    "loading",
    "title_screen",
    "mail_modal",
    "drive_menu",
    "lobby",
)

_BACK_TEMPLATE_ALLOWED: frozenset[str] = frozenset(
    {"identity_detail", "identity_list", "reflectrial_menu", "pass_menu", "mirror_menu", "unknown"}
)
_WINDOW_BLOCKED: frozenset[str] = frozenset(
    {"danger", "battle", "event_popup", "event_choice", "mirror_map", "mirror_result", "mirror_reward", "mail_modal"}
)
_TO_WINDOW_BLOCKED: frozenset[str] = frozenset(
    {"lobby", "sinners", "drive_menu", "mail_modal", "identity_list", "identity_detail", "danger", "event_popup"}
)
_ESC_ALLOWED: frozenset[str] = frozenset({"battle_detail_drawer"})
_RETURN_ACTION_NAMES: frozenset[str] = frozenset(
    {"click_back_template", "click_window", "click_to_window", "click_event_close", "press_esc"}
)


@dataclass(frozen=True)
class ReturnPlan:
    """Action-safety decision produced after identifying the current page."""

    page: str
    matched: tuple[str, ...]
    step: NavStep | None
    allow_back_template: bool
    allow_window: bool
    allow_to_window: bool
    allow_esc: bool
    allow_event_close: bool
    is_settings: bool = False
    stop_reason: str | None = None


def is_settings_overlay(texts: Sequence[str]) -> bool:
    """Return True when OCR matches the game's settings overlay (safe to dismiss back)."""
    norm_items = [normalize(t) for t in texts if normalize(t)]
    if not norm_items:
        return False
    if _find_anchor(norm_items, "退出游戏") or _find_anchor(norm_items, "PC快捷键"):
        return True
    return all(_find_anchor(norm_items, kw) for kw in ("画面", "声音", "游戏"))


def is_return_action_allowed(page: str, action: str, *, is_settings: bool = False) -> bool:
    """Whitelist gate checking whether a return action is safe on the classified page."""
    if action not in _RETURN_ACTION_NAMES:
        return False
    if action == "click_back_template":
        return page in _BACK_TEMPLATE_ALLOWED
    if action == "click_window":
        return page not in _WINDOW_BLOCKED
    if action == "click_to_window":
        return page not in _TO_WINDOW_BLOCKED
    if action == "click_event_close":
        return page == "event_popup"
    if action == "press_esc":
        return page in _ESC_ALLOWED or (page == "danger" and is_settings)
    return False


def plan_return_action(texts: Sequence[str]) -> ReturnPlan:
    """Classify the frame and compute allowed return actions before touching the UI."""
    match = classify_page(texts)
    page = match.name
    settings_flag = is_settings_overlay(texts) if page == "danger" else False
    step = next_return_step(page)
    stop_reason: str | None = None
    if page == "danger" and not settings_flag:
        stop_reason = f"danger:{','.join(match.matched)}"
    elif page in ("battle", "mirror_result", "mirror_reward", "event_choice"):
        stop_reason = page
    return ReturnPlan(
        page=page,
        matched=match.matched,
        step=step,
        allow_back_template=is_return_action_allowed(page, "click_back_template", is_settings=settings_flag),
        allow_window=is_return_action_allowed(page, "click_window", is_settings=settings_flag),
        allow_to_window=is_return_action_allowed(page, "click_to_window", is_settings=settings_flag),
        allow_esc=is_return_action_allowed(page, "press_esc", is_settings=settings_flag),
        allow_event_close=is_return_action_allowed(page, "click_event_close", is_settings=settings_flag),
        is_settings=settings_flag,
        stop_reason=stop_reason,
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
    # Static Season Pass promo copy mentions "购买后立即提升", which is not a purchase modal.
    danger_items = [item for item in norm_items if "购买后立即提升" not in item]
    danger_hits = tuple(
        kw
        for kw in DANGER_KEYWORDS
        if _find_anchor(danger_items if kw == "购买" else norm_items, kw)
    )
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
