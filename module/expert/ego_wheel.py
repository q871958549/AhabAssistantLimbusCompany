"""Pure E.G.O wheel inspection, header/card disambiguation, and portrait wheel-memory helpers.

Extracted from `module/expert/extreme_battle.py` to keep wheel OCR, `E.G.OIGIF` header
hardening, corrosion checks, and portrait-tracked support wheel ordering self-contained
and offline-testable under `STRICT_NEW_MODULE_BUDGET`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from module.expert import battle_receipts as receipts
from module.ocr import ocr as default_ocr

TEAM_HEAL_EGO_KEYWORDS: tuple[str, ...] = ("液囊", "水袋", "执行", "荆棘花园", "我出剪刀")
SELF_HEAL_EGO_KEYWORDS: tuple[str, ...] = ("提灯",)
HEAL_EGO_KEYWORDS: tuple[str, ...] = TEAM_HEAL_EGO_KEYWORDS + SELF_HEAL_EGO_KEYWORDS
DIRECT_TEAM: tuple[str, ...] = tuple(k for k in TEAM_HEAL_EGO_KEYWORDS if k != "我出剪刀")
DIRECT_HEAL: tuple[str, ...] = DIRECT_TEAM + SELF_HEAL_EGO_KEYWORDS
SP_EGO_KEYWORDS: tuple[str, ...] = ("液囊", "水袋", "表象放射器", "太虚幻境", "空即是色", "盲目")

CLASH_BREAK_EGO_KEYWORDS: tuple[str, ...] = (
    "永劫",
    "蔑视与敬畏",
    "盲目",
    "血肉之茧",
    "血雾",
    "黑檀",
    "黑枝",
    "狐雨",
    "魔弹",
    "拘束",
    "赤瞳",
    "第四根火柴",
    "火柴之焰",
    "三千大世界",
    "障眼把戏",
    "冰结之爪",
    "森罗炎象",
    "执行",
    "覆水难收",
    "迫近之日",
    "渴血",
    "太虚幻境",
    "空即是色",
)

EGO_CLASH_TIER_BONUS: dict[str, float] = {
    "永劫": 40.0,
    "蔑视与敬畏": 40.0,
    "盲目": 40.0,
    "血肉之茧": 40.0,
    "血雾": 40.0,
    "狐雨": 40.0,
    "拘束": 40.0,
    "魔弹": 32.0,
    "黑檀": 30.0,
    "黑枝": 30.0,
    "赤瞳": 28.0,
    "第四根火柴": 26.0,
    "火柴之焰": 26.0,
    "三千大世界": 26.0,
    "障眼把戏": 24.0,
    "冰结之爪": 24.0,
    "执行": 22.0,
    "覆水难收": 22.0,
    "森罗炎象": 22.0,
    "渴血": 20.0,
    "迫近之日": 14.0,
    "太虚幻境": 14.0,
    "空即是色": 12.0,
}

AOE_BURST_EGO_KEYWORDS: tuple[str, ...] = (
    "水袋",
    "液囊",
    "障眼把戏",
    "冰结之爪",
    "黑檀枝干",
    "第四根火柴",
    "火柴之焰",
    "三千大世界",
    "表象放射器",
    "太虚幻境",
    "乌瞰刀",
    "盲目",
    "黑檀",
    "黑枝",
    "拘束",
    "提灯",
    "狐雨",
    "执行",
    "荆棘花园",
    "覆水难收",
)

_WHEEL_TIER_TOKENS: tuple[str, ...] = ("ZAYIN", "TETH", "WAW", "ALEPH")
_DRAWER_EXCLUSION_TOKENS: tuple[str, ...] = ("观察等级", "浏览图鉴", "被动技能", "抗性信息")


def has_zero_corrosion(text: str) -> bool:
    return bool(re.search(r"(?<!\d)0%", text or ""))


def _ocr_text(crop_bgr: np.ndarray, ocr_fn: Callable[[np.ndarray], Any] | None = None, *, ocr_runner: Any = None) -> str:
    runner = ocr_runner or default_ocr
    fn = ocr_fn or runner.run
    res = fn(crop_bgr)
    if res is None:
        return ""
    if isinstance(res, str):
        return res
    if hasattr(res, "txts"):
        txts = getattr(res, "txts", None)
        return " ".join(str(t) for t in txts) if txts is not None else ""
    if isinstance(res, dict):
        txts = res.get("txts")
        return " ".join(str(t) for t in txts) if txts is not None else ""
    return str(res)


def is_ego_wheel_header_text(header_txt: str) -> bool:
    """Classify whether top-band OCR text belongs to an open E.G.O wheel (vs detail drawer)."""
    if not header_txt:
        return False
    if any(tok in header_txt for tok in _DRAWER_EXCLUSION_TOKENS):
        return False
    if "侵蚀" in header_txt or "更多信息" in header_txt:
        return True
    up = header_txt.upper()
    has_ego_tag = "E.G.O" in up or "EGOIGIF" in up or "E.G.0" in up
    if not has_ego_tag:
        return False
    has_tier = any(tok in up for tok in _WHEEL_TIER_TOKENS) or bool(re.search(r"\bHE\b", up)) or "觉醒" in header_txt or "超频" in header_txt
    return has_tier


def is_ego_wheel_open(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
    *,
    ocr_runner: Any = None,
    default_ocr_text_fn: Callable[..., str] | None = None,
) -> tuple[bool, str]:
    """轻量单次检测 E.G.O 轮盘是否处于展开态（兼容 `E.G.OIGIF` 表头误读并排除详情抽屉）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return (False, "")
    h, w = frame_bgr.shape[:2]
    header_crop = frame_bgr[int(0.11 * h) : int(0.32 * h), int(0.15 * w) : int(0.85 * w)]
    if callable(default_ocr_text_fn):
        header_txt = default_ocr_text_fn(header_crop, ocr_fn=ocr_fn)
    else:
        header_txt = _ocr_text(header_crop, ocr_fn=ocr_fn, ocr_runner=ocr_runner)
    return (is_ego_wheel_header_text(header_txt), header_txt)


def inspect_ego_wheel_once(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
    preferred_keywords: tuple[str, ...] = (),
    require_preferred_match: bool = False,
    exclude_x_centers: tuple[int, ...] = (),
    diag_out: dict[str, Any] | None = None,
    preview_target: tuple[int, int] | None = None,
    *,
    is_wheel_open_fn: Callable[..., tuple[bool, str]] | None = None,
    ocr_runner: Any = None,
    default_ocr_text_fn: Callable[..., str] | None = None,
    receipts_mod: Any = None,
) -> tuple[tuple[int, int] | None, bool, str, list[str]]:
    """单次解析展开的 E.G.O 轮盘，返回 `(target, wheel_open, header_txt, wheel_txts)`，杜绝重复 OCR。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return (None, False, "", [])
    h, w = frame_bgr.shape[:2]
    runner = ocr_runner or default_ocr
    rcp = receipts_mod or receipts

    def _read_text(crop: np.ndarray, *, custom_fn: Callable[[np.ndarray], Any] | None = None) -> str:
        if callable(default_ocr_text_fn):
            return default_ocr_text_fn(crop, ocr_fn=custom_fn) if custom_fn is not None else default_ocr_text_fn(crop)
        return _ocr_text(crop, ocr_fn=custom_fn, ocr_runner=runner)

    check_open = is_wheel_open_fn or is_ego_wheel_open
    wheel_open, header_txt = check_open(frame_bgr, ocr_fn=ocr_fn)
    if not wheel_open:
        return (None, False, header_txt, [])

    card_y = int(round(0.292 * h))
    far_right_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.72 * w) : int(0.80 * w)]
    left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.25 * w) : int(0.38 * w)]
    mid_left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.32 * w) : int(0.44 * w)]

    far_right_mean = float(far_right_probe.mean()) if far_right_probe.size else 0.0
    left_mean = float(left_probe.mean()) if left_probe.size else 0.0
    mid_left_mean = float(mid_left_probe.mean()) if mid_left_probe.size else 0.0
    wheel_txts_cache: list[str] = []
    use_clash_tier_rank = preferred_keywords == CLASH_BREAK_EGO_KEYWORDS
    exclude_radius = max(70, int(round(0.06 * w)))

    def _is_excluded(cx_val: int) -> bool:
        return any(abs(cx_val - ex) <= exclude_radius for ex in exclude_x_centers)

    def _candidate_score(matched_kw: str, kw_idx: int, local_power: int = 0) -> tuple[bool, float]:
        kw_priority = float(max(0, len(preferred_keywords) - kw_idx)) * 2.0
        tier_bonus = EGO_CLASH_TIER_BONUS.get(matched_kw, 0.0) if use_clash_tier_rank else 0.0
        power_bonus = float(min(max(local_power, 0), 50)) * (0.6 if use_clash_tier_rank else 0.1)
        personal = preferred_keywords in (HEAL_EGO_KEYWORDS, DIRECT_HEAL) and matched_kw in SELF_HEAL_EGO_KEYWORDS
        return not personal, tier_bonus + kw_priority + power_bonus

    def _parse_local_power(texts_with_x: list[tuple[str, int]], target_cx: int) -> int:
        best_base = 0
        best_coin = 0
        x_tol = max(110, int(round(0.075 * w)))
        for t_val, tx in texts_with_x:
            if abs(tx - target_cx) > x_tol:
                continue
            for m_plus in re.finditer(r"\+\s*(\d{1,2})\b", t_val):
                v = int(m_plus.group(1))
                if 2 <= v <= 25:
                    best_coin = max(best_coin, v)
            for m_num in re.finditer(r"\b(\d{2})\b", t_val):
                v = int(m_num.group(1))
                if 16 <= v <= 42:
                    best_base = max(best_base, v)
        return best_base + best_coin

    def _pick_preferred(x_fracs: tuple[float, ...]) -> tuple[int, int] | None:
        if not preferred_keywords:
            return None
        best_choice: tuple[tuple[bool, float], tuple[int, int]] | None = None
        for frac in x_fracs:
            cx = int(round(frac * w))
            if _is_excluded(cx):
                continue
            x1 = max(0, int(round((frac - 0.09) * w)))
            x2 = min(w, int(round((frac + 0.09) * w)))
            banner = frame_bgr[int(0.14 * h) : int(0.26 * h), x1:x2]
            name_crop = frame_bgr[int(0.35 * h) : int(0.47 * h), x1:x2]
            banner_txt = _read_text(banner, custom_fn=ocr_fn)
            name_txt = _read_text(name_crop, custom_fn=ocr_fn)
            matched_pair = next(((idx, kw) for idx, kw in enumerate(preferred_keywords) if kw in name_txt), None)
            if matched_pair is not None:
                pct_m = re.search(r"(\d+)\s*%", banner_txt)
                if pct_m and int(pct_m.group(1)) >= 40:
                    continue
                kw_idx, kw = matched_pair
                local_pwr = _parse_local_power([(name_txt, cx), (banner_txt, cx)], cx)
                score = _candidate_score(kw, kw_idx, local_pwr)
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, (cx, card_y))
        return best_choice[1] if best_choice is not None else None

    def _scan_full_wheel_preferred() -> tuple[int, int] | None:
        nonlocal wheel_txts_cache
        if not preferred_keywords or ocr_fn is not None:
            return None
        sx, sy = w / 2560, h / 1440
        wheel_crop = frame_bgr[round(550 * sy) : round(850 * sy), round(240 * sx) : round(2320 * sx)]
        if wheel_crop.size == 0:
            return None
        if wheel_crop.shape[:2] != (300, 2080):
            wheel_crop = cv2.resize(wheel_crop, (2080, 300), interpolation=cv2.INTER_CUBIC)
            blur = cv2.GaussianBlur(wheel_crop, (5, 5), 1.4)
            wheel_crop = cv2.addWeighted(wheel_crop, 2, blur, -1, 0)
        try:
            res = runner.run(wheel_crop)
        except Exception:
            return None
        txts_raw = getattr(res, "txts", None)
        boxes_raw = getattr(res, "boxes", None)
        if txts_raw is None or boxes_raw is None:
            return None
        txts_list = [str(t).strip() for t in list(txts_raw)]
        boxes_list = list(boxes_raw)
        scores = getattr(res, "scores", None)
        texts_with_x: list[tuple[str, int]] = []
        titles: list[tuple[str, int, int]] = []
        for i, (text, box) in enumerate(zip(txts_list, boxes_list)):
            try:
                x = round((240 + sum(float(p[0]) for p in box) / len(box)) * sx)
                y = round((550 + sum(float(p[1]) for p in box) / len(box)) * sy)
                score = 1.0 if scores is None else float(scores[i])
            except (TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
                continue
            texts_with_x.append((text, x))
            if (
                0.80 <= score <= 1
                and 320 <= x * 2560 / w <= 2240
                and 580 <= y * 1440 / h <= 825
                and re.search(r"[一-鿿]", text)
                and "攻击容量" not in text
            ):
                titles.append((rcp.wheel_title(text), x, y))
        wheel_txts_cache = [name for name, _, _ in titles]
        names = set(wheel_txts_cache)
        support = preferred_keywords in (
            TEAM_HEAL_EGO_KEYWORDS,
            HEAL_EGO_KEYWORDS,
            SP_EGO_KEYWORDS,
            DIRECT_HEAL,
            DIRECT_TEAM,
        )
        choices = preferred_keywords
        if (diag_out or {}).get("personal_lantern") and not rcp.personal_lantern(wheel_txts_cache):
            choices = DIRECT_TEAM
        if preferred_keywords in (TEAM_HEAL_EGO_KEYWORDS, DIRECT_TEAM) and rcp.group_lantern(names):
            choices += SELF_HEAL_EGO_KEYWORDS

        best_choice: tuple[tuple[bool, float], tuple[int, int]] | None = None
        eligible: list[int] = []
        for title, abs_cx, cy in titles:
            if use_clash_tier_rank and title in (diag_out or {}).get("avoid_titles", ()):
                continue
            if _is_excluded(abs_cx) or (support and not rcp.support_card(title, names)):
                continue
            matched_pair = next(
                (
                    (idx, kw)
                    for idx, kw in enumerate(choices)
                    if kw in title and (kw not in {"执行", "提灯", "液囊", "水袋", "盲目"} or title == kw)
                ),
                None,
            )
            if matched_pair is None or not rcp.lit_title(frame_bgr, abs_cx, cy):
                continue
            bx1 = max(0, abs_cx - int(round(0.08 * w)))
            bx2 = min(w, abs_cx + int(round(0.08 * w)))
            banner = frame_bgr[cy - round(493 * h / 1440) : cy - round(278 * h / 1440), bx1:bx2]
            banner_txt = _read_text(banner)
            pcts = re.findall(r"(\d+)\s*[%％]", banner_txt)
            zero_field = None
            if (
                preview_target
                and diag_out is not None
                and preview_target[1] == card_y
                and abs(preview_target[0] - abs_cx) <= 4
                and banner_txt.count("侵蚀概率") == 1
                and re.fullmatch(r"[^%％]*侵蚀概率\s+D%", banner_txt.strip())
            ):
                zero_field = rcp.preview_zero_field(frame_bgr, abs_cx, cy, getattr(runner, "engine", None))
            if zero_field is None and (
                len(pcts) != 1
                or int(pcts[0]) >= 40
                or re.search(r"\d\s+\d+\s*[%％]", banner_txt)
                or banner_txt.count("%") + banner_txt.count("％") != 1
            ):
                continue
            kw_idx, kw = matched_pair
            eligible.append(abs_cx)
            local_pwr = _parse_local_power(texts_with_x, abs_cx)
            score = _candidate_score(kw, kw_idx, local_pwr)
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, (abs_cx, card_y))
                if diag_out is not None:
                    diag_out["selected_title"] = title
                    if preview_target:
                        diag_out["zero_field"] = zero_field
        if diag_out is not None and use_clash_tier_rank and best_choice:
            diag_out["clash_alternative"] = any(abs(x - best_choice[1][0]) > exclude_radius for x in eligible)
        return best_choice[1] if best_choice is not None else None

    if preferred_keywords:
        if ocr_fn is None:
            pref = _scan_full_wheel_preferred()
            if pref is not None:
                return (pref, True, header_txt, wheel_txts_cache)
            if require_preferred_match:
                return (None, True, header_txt, wheel_txts_cache)
        else:
            x_fracs = (
                (0.285, 0.500, 0.715)
                if far_right_mean > 38.0
                else ((0.385, 0.615) if (left_mean > 38.0 or mid_left_mean > 38.0) else (0.500,))
            )
            if pref := _pick_preferred(x_fracs):
                return (pref, True, header_txt, wheel_txts_cache)
            if require_preferred_match:
                return (None, True, header_txt, wheel_txts_cache)
    elif require_preferred_match:
        return (None, True, header_txt, wheel_txts_cache)

    if far_right_mean > 38.0:
        right_banner_crop = frame_bgr[int(0.14 * h) : int(0.26 * h), int(0.62 * w) : int(0.82 * w)]
        right_banner_txt = _read_text(right_banner_crop, custom_fn=ocr_fn)
        if has_zero_corrosion(right_banner_txt):
            return ((int(round(0.715 * w)), card_y), True, header_txt, wheel_txts_cache)
        mid_name_crop = frame_bgr[int(0.36 * h) : int(0.46 * h), int(0.40 * w) : int(0.60 * w)]
        mid_txt = _read_text(mid_name_crop, custom_fn=ocr_fn)
        if "第四根火柴" in mid_txt or "火柴之焰" in mid_txt:
            return ((int(round(0.500 * w)), card_y), True, header_txt, wheel_txts_cache)
        return ((int(round(0.285 * w)), card_y), True, header_txt, wheel_txts_cache)

    if left_mean > 38.0 or mid_left_mean > 38.0:
        return ((int(round(0.385 * w)), card_y), True, header_txt, wheel_txts_cache)

    return ((int(round(0.500 * w)), card_y), True, header_txt, wheel_txts_cache)


def portrait_samples(frame: np.ndarray, cols: list[dict[str, Any]]) -> dict[float, np.ndarray]:
    """Read only the face inside each portrait, above the changing HP/SP labels."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return {}
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > 0.02:
        return {}
    scale = h / 1440
    samples: dict[float, np.ndarray] = {}
    for col in cols:
        if not col.get("is_portrait"):
            continue
        x = float(col["cx"])
        left, right = round((x - 34) * scale), round((x + 34) * scale)
        if not 0 <= left < right <= w:
            continue
        face = frame[round(1285 * scale) : round(1354 * scale), left:right]
        gray = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (68, 69))
        if gray[3:-3, 3:-3].std() >= 15:
            samples[x] = gray
    return samples


def portrait_moves(previous: dict[float, np.ndarray], current: dict[float, np.ndarray]) -> dict[float, float]:
    """Require an unambiguous match in both directions, even for the same screen position."""
    if not previous or not current:
        return {}
    old, new = list(previous), list(current)
    scores = np.array(
        [[cv2.matchTemplate(previous[x], current[y][3:-3, 3:-3], cv2.TM_CCOEFF_NORMED).max() for y in new] for x in old]
    )
    plausible = scores >= 0.85
    return {
        old[i]: new[j]
        for i, j in zip(*np.where(scores >= 0.93))
        if plausible[i].sum() == 1 and plausible[:, j].sum() == 1
    }


def remember_liquid_sac(
    cache: dict[float, np.ndarray],
    faces: dict[float, np.ndarray],
    x: float,
    names: list[str],
) -> bool:
    """Keep one local portrait hint. Never retain a slot number without its image."""
    titles = {name.strip() for name in names}
    if x in faces and titles.intersection({"液囊", "水袋"}) and receipts.support_card("液囊", titles):
        cache.clear()
        cache[x] = faces[x].copy()
        return True
    return False


def remember_group_lantern(cache: dict, faces: dict, x: float, names: list[str]) -> None:
    """Sinclair and Gregor share a title but only one wheel can heal another ally."""
    if x in faces and "提灯" in names and receipts.group_lantern(set(names)):
        cache.clear()
        cache[x] = faces[x].copy()


def support_wheel_order(
    cache: dict[float, np.ndarray],
    faces: dict[float, np.ndarray],
    keywords: tuple[str, ...],
    candidates: list[float],
    deferred: dict[float, np.ndarray] | None = None,
    *,
    lantern: dict[float, np.ndarray] | None = None,
    loaded_turn: tuple[int, int, int] | None = None,
    current_turn: tuple[int, int, int] | None = None,
) -> list[float]:
    """Hints affect probe order only. Always verify the live wheel before targeting any card."""
    if keywords not in (SP_EGO_KEYWORDS, TEAM_HEAL_EGO_KEYWORDS, HEAL_EGO_KEYWORDS):
        return candidates
    owner = next(iter(portrait_moves(cache, faces).values()), None)
    failed = next(iter(portrait_moves(deferred, faces).values()), None) if deferred else None
    backup = next(iter(portrait_moves(lantern, faces).values()), None) if lantern and keywords != SP_EGO_KEYWORDS else None
    if (
        keywords != SP_EGO_KEYWORDS
        and owner is not None
        and owner == failed
        and owner in candidates
        and loaded_turn
        and current_turn
        and len(loaded_turn) == len(current_turn) == 3
        and all(type(n) is int and n > 0 for n in (*loaded_turn, *current_turn))
        and loaded_turn[0] <= loaded_turn[1]
        and loaded_turn[:2] == current_turn[:2]
        and current_turn[2] == loaded_turn[2] + 1
    ):
        return sorted(candidates, key=lambda x: (x != backup, x != owner))
    return sorted(candidates, key=lambda x: (x == failed, x != owner, x != backup))


def deployment_portraits(shot: Any) -> dict[int, np.ndarray]:
    """Read the one-based sinner strip on the confirmed deployment screen, independent of turn order."""
    try:
        if shot is None or shot.height < 720 or abs(shot.width / shot.height - 16 / 9) > 0.02:
            return {}
        gray = shot if shot.mode == "L" else shot.convert("L")
        strip = np.asarray(gray if gray.size == (2560, 1440) else gray.resize((2560, 1440)))
        references: dict[int, np.ndarray] = {}
        for slot in range(1, 13):
            x = round(211.5 + (slot - 1) * 154.54)
            patch = cv2.resize(strip[1289:1355, x - 33 : x + 33], (68, 69))
            if patch[3:-3, 3:-3].std() >= 15:
                references[slot] = patch
        return references
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError, cv2.error):
        return {}


__all__ = [
    "AOE_BURST_EGO_KEYWORDS",
    "CLASH_BREAK_EGO_KEYWORDS",
    "DIRECT_HEAL",
    "DIRECT_TEAM",
    "EGO_CLASH_TIER_BONUS",
    "HEAL_EGO_KEYWORDS",
    "SELF_HEAL_EGO_KEYWORDS",
    "SP_EGO_KEYWORDS",
    "TEAM_HEAL_EGO_KEYWORDS",
    "deployment_portraits",
    "has_zero_corrosion",
    "inspect_ego_wheel_once",
    "is_ego_wheel_header_text",
    "is_ego_wheel_open",
    "portrait_moves",
    "portrait_samples",
    "remember_group_lantern",
    "remember_liquid_sac",
    "support_wheel_order",
]
