
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from functools import cache, cached_property, partial
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps

from module.automation import auto
from module.config import TeamSetting, cfg
from module.logger import log
from module.my_error.my_error import InputAttributeError
from module.ocr import ocr
from module.perception.shop_shelf import keyword_card_center, reserve_price
from module.perception.shop_shelf import region_enabled_bright as _is_region_enabled_bright
from module.perception.shop_shelf import shelf_has_more_below as _shop_shelf_has_more_below
from module.perception.upgrade import exact_number, overlapping_quote, repeated_coin, single_debit, token_over_arrow
from tasks import all_sinners_name, all_sinners_name_zh, all_systems, system_cn_zh
from tasks.base.back_init_menu import back_init_menu
from tasks.base.retry import retry
from tasks.mirror import fusion_result, must_be_abandoned, must_purchase
from utils.image_utils import ImageUtils

try:
    from module.automation.screenshot import ScreenShot
except ImportError:
    ScreenShot = None  # type: ignore[assignment]


@cache
def _gift_names() -> frozenset[str]:
    from module.expert import DEFAULT_KB_PATH

    catalog = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
    return frozenset(g["name"] for g in catalog["gifts"] if g.get("name")) | {"中指规矩"}


def _observed_gift_name(name: str) -> bool:
    """Extra event names are evidence only. Never extend a purchase or confirmation allowlist."""
    try:
        if name in _gift_names():
            return True
        if not 2 <= len(name) <= 16 or name != name.strip() or "+" in name or not name.isprintable():
            return False
        from module.expert.game_kb import GameKB

        db = GameKB.load()
        if db is None:
            return False
        with db:
            row = db.get("ego_gift", name)
        # Exclude story-only and enhanced records. get() can also return
        # a normalized name or an ID lookup, neither proves the printed name.
        return bool(row and row["kind"] == "ego_gift" and row["name"] == name
                    and re.fullmatch(r"9[0-9]{3}", str(row["id"])))
    except (ImportError, KeyError, OSError, sqlite3.Error, ValueError, TypeError):
        return False


def _paired_purchase_name(offer: Image.Image, receipt: Image.Image | None,
                          button: tuple[int, int] | None) -> str:
    """Recover a missing item only after a debit, from two distinct 1440p panels."""
    if (not isinstance(offer, Image.Image) or not isinstance(receipt, Image.Image) or offer is receipt
            or offer.size != (2560, 1440) or receipt.size != offer.size or not button
            or not 1440 <= button[0] <= 1575 or not 920 <= button[1] <= 1010):
        return ""

    def exact(crop: Image.Image, minimum: float = .98) -> str:
        row = ocr.run(crop)
        if (len(row.txts or ()) == len(row.scores or ()) == 1 and minimum <= float(row.scores[0]) <= 1
                and isinstance(row.txts[0], str)):
            return row.txts[0].strip()
        return ""

    try:
        # Independent margins only after both normal reads missed. The
        # archived plate 0.962 -> 0.996 with 8 px more around each edge.
        # The fixed reward header (0.961) scores lower than both names.
        header_box = (982, 243, 1558, 416)
        if offer.crop(header_box) == receipt.crop(header_box):
            return ""
        title = exact(offer.crop((672, 715, 1019, 879)))
        if (title and _observed_gift_name(title)
                and exact(receipt.crop(header_box), .95) in ("获得E.G.O饰品", "获得E.G.O饰品！", "获得E.G.O饰品!")
                and exact(receipt.crop((628, 840, 1016, 964))) == title):
            return title
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return ""


def _purchase_title(shot, button, *, minimum_score: float = 0) -> str:
    """The nameplate is below the item at left, never in the effect column."""
    if shot is None or not button or not shot.height or abs(shot.width / shot.height - 16 / 9) > 0.02:
        return ""
    scale = shot.height / 1440
    if not (1440 <= button[0] / scale <= 1575 and 920 <= button[1] / scale <= 1010):
        return ""
    try:
        box = tuple(round(v * scale) for v in (680, 723, 1011, 871))
        result = ocr.run(shot.crop(box))
        if minimum_score:
            scores = getattr(result, "scores", None)
            if scores is None or len(scores) != 1 or not minimum_score <= float(scores[0]) <= 1:
                return ""
        texts = [str(t).strip() for t in (result.txts or ()) if str(t).strip()]
        if len(texts) == 1 and texts[0] in _gift_names():
            return texts[0]
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        log.debug(f"无法确认购买页饰品名称: {exc}")
    return ""


def _shelf_recipe_name(shot, badge, scale, wanted):
    """Only use a completely visible nameplate below a recognized shelf emblem."""
    if (not wanted or getattr(shot, "size", None) != (2560, 1440) or scale != 1
            or not 420 <= badge[1] <= 939 or not 1250 <= badge[0] <= 2250):
        return ""
    x, y = map(round, badge)
    try:
        read = ocr.run(np.asarray(shot.crop((x-183, y+74, x+97, y+147)).convert("L")))
        if (len(read.txts or ()) == len(read.scores or ()) == 1 and .97 <= read.scores[0] <= 1
                and read.txts[0] in wanted):
            return read.txts[0]
    except (AttributeError, ValueError, RuntimeError, TypeError):
        pass
    return ""


def _recipe_price(button, scale):
    if not button:
        return None
    x, y = button
    box = tuple(round(v) for v in (x-140*scale, y-45*scale, x+140*scale, y+75*scale))
    digits = re.findall(r"[0-9]+", " ".join(auto.get_text_from_screenshot(box) or []))
    return int(digits[0]) if len(digits) == 1 and 2 <= len(digits[0]) <= 3 and int(digits[0]) >= 50 else None


def _same_recipe_offer(shot, button, name):
    return bool(name and _purchase_title(shot, button, minimum_score=.97) == name)


def _blocked_purchase(for_system: str | None, *, button: tuple[int, int] | None) -> bool:
    """Use the confirmed purchase plate first, keeping the full multilingual fallback."""
    check_white = for_system == "bleed" and not cfg.not_skip_whitegossypium
    # An exact catalogue match and a high-confidence single line are both
    # required before skipping the broad description and background text.
    title = _purchase_title(auto.screenshot, button, minimum_score=.97)
    if title:
        return "赤红纠缠" in title or (check_white and "白棉花" in title)
    return bool(auto.find_language_text("赤红纠缠", ["crimson", "entangled"], all_text=True)
                or (check_white and auto.find_language_text("白棉花", ["white", "gossypium"], all_text=True)))


def _fusion_receipt_name(shot, *, verify_bonus=False) -> str | None:
    """Read the actual reward on the confirmation frame, never infer it from materials."""
    if shot is None:
        return None
    try:
        arr = np.asarray(shot)
        h, w = arr.shape[:2]

        def read(left, top, right, bottom):
            crop = arr[h * top // 1440 : h * bottom // 1440, w * left // 2560 : w * right // 2560]
            result = ocr.run(crop)
            return result, {str(t).strip() for t in (result.txts or ()) if str(t).strip()}

        header, headers = read(990, 251, 1550, 408)
        if not any(re.sub(r"[\s.!！。]", "", header) == "获得EGO饰品" for header in headers):
            return None
        # Stop before the description column, which can extend below the name.
        title, names = read(636, 848, 1008, 956)
        if len(names) == 1 and names <= _gift_names():
            name = names.pop()
            if verify_bonus and name == "宣判之刻" and not _judgment_reward(shot, header=header, title=title):
                return None
            return name
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError) as exc:
        log.debug(f"合成回执无法读取: {exc}")
    return None


def detect_revivable_sinner_slots(frame_bgr: np.ndarray) -> list[tuple[int, int, int]]:
    """Return selectable dead-sinner bottom-bar slots [(idx, cx, cy), ...] on '选择要复活的罪人。'."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        return []
    height, width = frame_bgr.shape[:2]
    if height < 120 or width < 200:
        return []
    scale = height / 1440.0
    min_red = max(30, int(round(150 * (scale**2))))
    y1, y2 = int(0.865 * height), int(0.955 * height)
    cy1, cy2 = int(0.885 * height), int(0.950 * height)
    half_bx = int(round(65 * scale))
    half_cx = int(round(35 * scale))
    matches: list[tuple[int, int, int]] = []
    for idx in range(12):
        cx = int(round((182.0 + idx * 155.5) * scale))
        cy = int(round(1315.0 * scale))
        x1, x2 = max(0, cx - half_bx), min(width, cx + half_bx)
        cx1, cx2 = max(0, cx - half_cx), min(width, cx + half_cx)
        if x2 <= x1 or cx2 <= cx1 or y2 <= y1 or cy2 <= cy1:
            continue
        roi = frame_bgr[y1:y2, x1:x2]
        blue = roi[:, :, 0].astype(np.int16)
        red = roi[:, :, 2].astype(np.int16)
        red_hex = int(((red > 95) & ((red - blue) > 30)).sum())
        cp = frame_bgr[cy1:cy2, cx1:cx2]
        chroma = float((cp.max(axis=2).astype(np.float32) - cp.min(axis=2).astype(np.float32)).mean())
        if red_hex >= min_red and chroma >= 14.5:
            matches.append((idx, cx, cy))
    return matches


def _list_changed(before, after, roi) -> bool:
    """A hover on one item alone does not establish that the list moved."""
    if before is None or after is None or before.size != after.size:
        return False
    a = np.asarray(before.crop(roi).convert("L"), dtype=np.float32)
    b = np.asarray(after.crop(roi).convert("L"), dtype=np.float32)
    if not a.size or a.shape[1] < 2:
        return False
    # The refresh overlay fades over a stationary shelf. Compare structure
    # at the lower of the two mean brightness levels.
    for old, new in zip(np.array_split(a, 2, axis=1), np.array_split(b, 2, axis=1)):
        ma, mb = old.mean(), new.mean()
        if min(ma, mb) <= 0:
            return False
        if ma > mb:
            old *= mb / ma
        else:
            new *= ma / mb
        if np.abs(old - new).mean() <= 2:
            return False
    return True


def _refresh_panel_visible() -> bool:
    """A purchase or keyword panel can cover both halves of unchanged stock."""
    return bool(auto.find_element("mirror/shop/purchase_assets.png", model="clam")
                or auto.find_element("mirror/shop/refresh_keyword_confirm_assets.png", model="clam"))


def _visible_roll_shelf(shot: Image.Image | None, scale: float) -> bool:
    """The refresh icon still matches behind an E.G.O info panel. The currency emblem dims."""
    if (shot is None or shot is not auto.screenshot or _refresh_panel_visible()
            or auto.find_element("base/connecting_assets.png", threshold=.74)):
        return False
    coin = auto.find_element("mirror/shop/shop_coins_assets.png", model="clam")
    if not coin or scale <= 0:
        return False
    # P95 in the 1440p 68 x 52 coin inset: 201 on the shelf, 100 behind the panel.
    w, h = 34*scale, 26*scale
    return (w <= coin[0] <= shot.width-w and h <= coin[1] <= shot.height-h
            and _is_region_enabled_bright(shot, coin, w, h, p95_threshold=145.))


def _normal_shelf_changed(before: Image.Image | None, after: Image.Image | None, *, dual: bool) -> bool:
    """Ignore a hover or fade on a managed shelf. Keep the legacy RGB test for other profiles."""
    if before is None or after is None or before.size != after.size:
        return False
    w, h = before.size
    roi = (round(.42*w), round(.30*h), round(.92*w), round(.72*h))
    if dual:
        return _list_changed(before, after, roi)
    a, b = (np.asarray(frame.crop(roi).convert("RGB"), dtype=np.int16) for frame in (before, after))
    return bool(a.size and np.abs(a-b).mean() > 2.0)


def _scroll_shop_shelf_down(scale: float) -> bool:
    """Scroll the shop shelf down one page and return True only if shelf pixels changed."""
    before_img = auto.screenshot or auto.take_screenshot(gray=False)
    if before_img is None or not auto.find_element("mirror/shop/shop_coins_assets.png", model="clam"):
        return False
    width, height = before_img.size
    shelf_roi = (
        int(round(0.42 * width)),
        int(round(0.30 * height)),
        int(round(0.92 * width)),
        int(round(0.72 * height)),
    )
    try:
        scrolled = bool(auto.mouse_scroll_at(round(1710 * scale), round(700 * scale), -6))
    except InputAttributeError:
        scrolled = False
    if not scrolled:
        auto.mouse_swipe_for_scroll(1710 * scale, 880 * scale, duration=0.35, dx=0, dy=-340 * scale)

    auto.sleep(0.45)
    after_img = auto.take_screenshot(gray=False)
    return _list_changed(before_img, after_img, shelf_roi) and bool(
        auto.find_element("mirror/shop/shop_coins_assets.png", model="clam")
    )


MIN_GIFT_PURCHASE_COST = 100
MIN_BUY_AFTER_REFRESH = 150
MIN_KEYWORD_REFRESH_BUDGET = 350
MIN_NORMAL_REFRESH_BUDGET = 250
MIN_ENHANCE_COST = 75
INFINITY_UPGRADE_RESERVE = 1500
# Planning estimates from the first three dual-team shops. The actual
# purchase still requires its own independent price and balance checks.
SEARCH_ALLOWANCE = 240
PARTY_HEAL_ALLOWANCE = 100


def _has_red_cost_text(screenshot, roi: tuple[int, int, int, int]) -> bool:
    """Return True when roi contains red text indicating insufficient Cost."""
    if screenshot is None or not roi:
        return False
    width, height = screenshot.size
    if not width or not height:
        return False
    src = screenshot
    if getattr(src, "mode", "") == "L":
        try:
            color_shot = ScreenShot.take_screenshot_x11(gray=False)
            if color_shot is not None and getattr(color_shot, "size", None) == (width, height):
                src = color_shot
        except Exception:
            pass
    x1 = max(0, min(width - 1, int(roi[0])))
    y1 = max(0, min(height - 1, int(roi[1])))
    x2 = max(x1 + 1, min(width, int(roi[2])))
    y2 = max(y1 + 1, min(height, int(roi[3])))
    arr = np.asarray(src.crop((x1, y1, x2, y2)).convert("RGB"))
    if arr.size == 0:
        return False
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    # Affordable prices are amber (roughly 235, 121, 2), also high in red.
    # Restrict the warning to true reds, including slightly tinted glyph edges.
    red_mask = (r > 165) & ((r - g) > 65) & ((r - b) > 65) & (3 * (g - b) <= r - b)
    return float(np.mean(red_mask)) >= 0.015


def _extract_first_int_from_roi(
    screenshot,
    roi: tuple[int, int, int, int],
    *,
    min_value: int = 10,
    max_value: int = 9999,
) -> int | None:
    """OCR roi and parse the first integer within [min_value, max_value]."""
    if screenshot is None or not roi:
        return None
    width, height = screenshot.size
    if not width or not height:
        return None
    x1 = max(0, min(width - 1, int(roi[0])))
    y1 = max(0, min(height - 1, int(roi[1])))
    x2 = max(x1 + 1, min(width, int(roi[2])))
    y2 = max(y1 + 1, min(height, int(roi[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    try:
        texts = auto.get_text_from_screenshot((x1, y1, x2, y2))
    except Exception:
        return None
    return _first_int_in_range(texts, min_value, max_value)


def _first_int_in_range(texts: list[str] | None, min_value: int, max_value: int) -> int | None:
    for text in texts or ():
        cleaned = str(text).replace(",", "").strip()
        for tok in re.findall(r"\d+", cleaned):
            val = int(tok)
            if min_value <= val <= max_value:
                return val
    return None


def _is_button_unaffordable(
    screenshot,
    btn_pos,
    scale: float,
    remaining_money: int | None = None,
    *,
    min_cost: int = 50,
    max_cost: int = 999,
    reserve_after: int = 0,
    quoted_cost: int | None = None,
    protect_reserve: bool = False,
) -> bool:
    """Return True if button region shows red text, insufficient text, or parsed price > remaining_money."""
    protect_upgrades = reserve_after >= INFINITY_UPGRADE_RESERVE or protect_reserve
    if screenshot is None or not btn_pos:
        return protect_upgrades and (remaining_money is None or remaining_money < reserve_after + max_cost)
    width, height = screenshot.size
    if not width or not height:
        return protect_upgrades
    bx, by = float(btn_pos[0]), float(btn_pos[1])
    roi = (
        max(0, int(round(bx - 140 * scale))),
        max(0, int(round(by - 45 * scale))),
        min(width, int(round(bx + 140 * scale))),
        min(height, int(round(by + 75 * scale))),
    )
    if _has_red_cost_text(screenshot, roi):
        return True
    # Status and price share the same pixels. Keep the second attempt only
    # for a failed ordinary price read, never reuse text across buttons.
    read_price = quoted_cost is None and not protect_upgrades and remaining_money is not None and remaining_money >= 0
    for _ in range(2 if read_price else 1):
        try:
            texts = auto.get_text_from_screenshot(roi)
        except Exception:
            texts = []
        if texts:
            break
    joined = " ".join(str(t) for t in (texts or [])).lower()
    if any(kw in joined for kw in ("无法", "不可", "上限", "不足", "disabled", "cannot", "insufficient")):
        return True
    if quoted_cost is not None:
        # The status crop can clip the leading digit. Use the dedicated price
        # crop for arithmetic, retaining the red and disabled status checks.
        return (remaining_money is None or not 0 <= quoted_cost <= max_cost
                or remaining_money < reserve_after + quoted_cost)
    if protect_upgrades:
        # The old unconditional maximum (999 for an item) rejected even a
        # clearly affordable offer. Use the ceiling only for an ambiguous quote.
        digits = re.findall(r"\d+", joined.replace(",", ""))
        quote = int(digits[0]) if len(digits) == 1 and len(digits[0]) <= 5 else None
        if quote is not None and quote > max_cost:
            return True
        price = quote if quote is not None and quote >= min_cost else max_cost
        return remaining_money is None or remaining_money < reserve_after + price
    if read_price:
        parsed_cost = _first_int_in_range(texts, min_cost, max_cost)
        if parsed_cost is not None and remaining_money < parsed_cost + reserve_after:
            return True
    return False


def _refresh_quote(screenshot, btn_pos, scale: float) -> int | None:
    """Read the digits below the refresh icon, including zero and prices below 50."""
    if screenshot is None or not btn_pos or scale <= 0:
        return None
    x, y = btn_pos
    if not (1850 <= x / scale <= 2260 and 205 <= y / scale <= 275):
        return None
    box = (round(x + 76 * scale), round(y + 40 * scale), round(x + 189 * scale), round(y + 100 * scale))
    if box[2] > screenshot.width or box[3] > screenshot.height:
        return None
    try:
        values = auto.get_text_from_screenshot(box)
    except Exception:
        return None
    if values and len(values) == 1 and re.fullmatch(r"0|[1-9][0-9]{0,3}", str(values[0]).strip()):
        return int(values[0])
    return None


def _is_refresh_button_disabled(
    screenshot,
    btn_pos,
    scale: float,
    remaining_money: int | None = None,
    *,
    reserve_after: int = MIN_BUY_AFTER_REFRESH,
    max_cost: int = 500,
    quote: int | None = None,
) -> bool:
    """Detect disabled/exhausted/unaffordable shop refresh buttons via dimmed RGB, red Cost, and OCR."""
    if not btn_pos:
        return True
    if not _is_region_enabled_bright(screenshot, btn_pos, 90 * scale, 28 * scale, p95_threshold=145.0):
        return True
    return _is_button_unaffordable(
        screenshot,
        btn_pos,
        scale,
        remaining_money=remaining_money,
        min_cost=50,
        max_cost=max_cost,
        reserve_after=reserve_after,
        quoted_cost=quote,
    )


def _is_shop_slot_purchased(screenshot, pos, scale: float) -> bool:
    """Return True if the slot header above pos reads 已购买 / sold."""
    if screenshot is None or not pos:
        return False
    width, height = screenshot.size
    if not width or not height:
        return False
    px, py = float(pos[0]), float(pos[1])
    roi = (
        max(0, int(round(px - 180 * scale))),
        max(0, int(round(py - 190 * scale))),
        min(width, int(round(px + 140 * scale))),
        max(0, int(round(py - 10 * scale))),
    )
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return False
    try:
        texts = auto.get_text_from_screenshot(roi)
    except Exception:
        return False
    if not texts:
        return False
    joined = " ".join(str(t) for t in texts).lower()
    return any(kw in joined for kw in ("已购买", "已购", "sold", "purchased"))


def _token_over_upgrade_arrow(shot, amounts, left, right):
    return token_over_arrow(ocr, shot, amounts, left, right)


def _upgrade_header(shot, *, initial: tuple[Image.Image, int] | None = None) -> tuple[int, int | None]:
    """Read the current balance and, if selected, the expected debit before confirmation."""
    scale = shot.height / 1440

    def read(left, right, pad=0):
        box = tuple(round(v * scale) for v in (left, 151 - pad, right, 257 + pad))
        return [str(t).strip().replace(",", "") for t in auto.get_text_from_screenshot(box) or []]

    # Selected gifts shift the balance left. The bright right-pointing arrow
    # separates the current amount from the result of a prospective upgrade.
    box = tuple(round(v * scale) for v in (1960, 181, 2190, 231))
    mask = np.asarray(shot.crop(box).convert("L").resize((230, 50))) > 145
    columns = mask[14:35].any(axis=0) & ~mask[:9].any(axis=0) & ~mask[40:].any(axis=0)
    edges = np.diff(np.r_[0, columns.astype(int), 0])
    arrows = []
    rim_widths = None
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if 13 <= right - left <= 23:
            heights = mask[:, left:right].sum(axis=0)
            # One edge column can be lost during display scaling.
            if np.median(heights[:4]) < 13 or np.median(heights[-4:]) > 7:
                # At 1080p a spoke of the currency icon can be 13 pixels
                # wide. Ignore it only to the left of the balance field
                # and only when both edges of the ring enclose the span.
                if 1960 + right <= 2016:
                    if rim_widths is None:
                        # Keep this separate so scaling the rim cannot mask an arrow.
                        icon = tuple(round(v * scale) for v in (1960, 166, 2016, 246))
                        band = np.asarray(shot.crop(icon).convert("L").resize((56, 80))) > 145
                        rim_widths = np.stack((band[:15], band[-15:])).sum(axis=1)
                    widths = rim_widths[:, left:right]
                    if np.all((widths >= 3) & (widths <= 8)):
                        continue
                return -1, None
            arrows.append((1960 + int(left), 1960 + int(right)))
    if not arrows:
        texts = read(2016, 2231)
        if len(texts) == 1 and re.fullmatch(r"[0-9]{1,5}", texts[0]):
            return int(texts[0]), None
        return -1, None
    if len(arrows) != 1:
        return -1, None
    left, right = arrows[0]
    amounts = read(1830, 2248)
    if (initial and len(amounts) == 2 and all(re.fullmatch(r"[1-9][0-9]", t) for t in amounts)
            and type(initial[1]) is int and 130 <= initial[1] <= 219):
        return overlapping_quote(ocr, initial[0], shot, initial[1], amounts, left, right, _positive_upgrade_fields)
    if (initial and type(initial[1]) is int and initial[1] >= 1000 and len(amounts) == 1
            and re.fullmatch(r"[1-9][0-9]{3}", amounts[0])):
        return _compact_first_quote(initial[0], shot, initial[1], amounts, left, right)
    if (initial and amounts[:1] == ["?"] and len(amounts) in (3, 4)
            and re.fullmatch(r"[1-9][0-9]", amounts[2])
            and (amounts[1].endswith("-") or amounts[3:] == ["1"])):
        return _compact_first_quote(initial[0], shot, initial[1], amounts, left, right)
    balance_start = left - 156
    # The triangle can appear last as 1 or ? even though it is between
    # the two amounts. Verify its position before masking and rereading.
    fields = amounts[1:] if amounts[:1] == ["?"] else amounts
    short_pair = None
    balance = None
    if (len(fields) == 3 and fields[-1] in ("1", "?")
            and all(re.fullmatch(r"[1-9][0-9]{2}", t) for t in fields[:2])):
        if not _token_over_upgrade_arrow(shot, amounts, left, right):
            return -1, None
        short_pair = fields[:2]
    elif len(amounts) == 3 and amounts[0] == "?" and all(re.fullmatch(r"[1-9][0-9]{2}", t) for t in fields):
        short_pair = fields
    elif (len(fields) == 2 and re.fullmatch(r"[1-9][0-9]{2}-", fields[0])
          and re.fullmatch(r"[1-9][0-9]{2}", fields[1])):
        # The separator after 344 can be attached to it as a dash.
        # Still require the coin gap, masked pair and both independent fields.
        short_pair = [fields[0][:-1], fields[1]]
    elif (len(amounts) == 2 and re.fullmatch(r"[1-9][0-9]{2}#", amounts[0])
          and re.fullmatch(r"[1-9][0-9]{2}", amounts[1])):
        short_pair = [amounts[0][:-1], amounts[1]]
    elif (len(fields) >= 2 and fields[2:] in ([], ["?"])
          and re.fullmatch(r"[1-9][0-9]{2}", fields[0]) and re.fullmatch(r"[1-9][0-9]", fields[1])):
        # At 182 -> 98 the coin moves into the left crop. A matching
        # number after its OCR artifact permits a geometric recheck only.
        balance = read(balance_start, left - 5)
        if balance in (["米", fields[0]], ["?", fields[0]]):
            short_pair = fields[:2]
            balance = None
        elif balance and balance != fields[:1]:
            return -1, None
    if short_pair or any(not t.isdecimal() for t in amounts):
        # Re-read the strip without the verified arrow.
        visible_numbers = short_pair or [t for t in amounts if t.isdecimal()]
        if len(visible_numbers) > 2:
            return -1, None
        start = min(1918, (left + right) // 2 - 164)
        # Only trim the currency icon at a verified gap before the first digit.
        if short_pair:
            # The balance gets wider when the narrow "1" disappears (331 → 256).
            # Locate the icon and all three glyphs before trimming anything.
            field = tuple(round(v * scale) for v in (left - 205, 160, left - 8, 250))
            ink = np.asarray(shot.crop(field).convert("L").resize((197, 90))) >= 60
            boundaries = np.diff(np.r_[0, ink.any(axis=0).astype(int), 0])
            starts, ends = np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)
            if (len(starts) != 4 or not 64 <= ends[0] - starts[0] <= 78
                    or not all(11 <= width <= 28 for width in (ends - starts)[1:])
                    or not 12 <= starts[1] - ends[0] <= 22):
                return -1, None
            start = balance_start = left - 205 + int(ends[0]) + 5
        strip = shot.crop(tuple(round(v * scale) for v in (start, 160, 2240, 250))).convert("L")
        edges = (round((left - start - 3) * scale), 0, round((right - start + 8) * scale), strip.height)
        strip.paste(int(np.median(np.asarray(strip)[:max(1, round(8 * scale))])), edges)
        masked = ocr.run(strip)
        # 237 -> 117: the coin and bright preview survived, the arrow
        # became "7" and the dim balance appeared only after masking.
        if (initial and len(amounts) == 3 and amounts[0] == "?" and amounts[2] == "7"
                and re.fullmatch(r"[1-9][0-9]{2}", amounts[1])):
            return _compact_first_quote(initial[0], shot, initial[1], amounts, left, right, masked=masked)
        amounts = (fields if initial and balance == fields[:1] and repeated_coin(
            ocr, initial, shot, amounts, masked, start, _positive_upgrade_fields)
            else [str(t).strip().replace(",", "") for t in (masked.txts or ())])
        if len(amounts) == 1 and amounts[0].isdecimal():
            # Only accept a recovered dim balance matching the original digits.
            brighter = ocr.run(ImageOps.autocontrast(strip, cutoff=8))
            pair = [str(t).strip().replace(",", "") for t in (brighter.txts or ())]
            if pair == visible_numbers and pair[1:] == amounts:
                amounts = pair
        if short_pair and amounts != short_pair:
            return -1, None
    if len(amounts) != 2 or not all(re.fullmatch(r"[0-9]{1,5}", t) for t in amounts):
        return -1, None
    # Retry only a missing field. A conflicting number still vetoes the spend.
    if balance is None:
        balance = read(balance_start, left - 5)
    if short_pair and scale < 1 and balance == ["hhE"]:
        # A small, dim balance can be classified upside down as letters.
        # Reread the same isolated pixels at native size, never replace a number.
        box = tuple(round(v * scale) for v in (balance_start, 151, left - 5, 257))
        normalized = shot.crop(box).convert("L").resize((left - 5 - balance_start, 106))
        result = ocr.run(normalized)
        if (list(result.txts or ()) == amounts[:1] and result.scores is not None
                and len(result.scores) == 1 and .98 <= result.scores[0] <= 1):
            balance = amounts[:1]
    balance = balance or read(left - 171, left - 7, pad=10)
    if balance != amounts[:1] or read(right + 6, 2240) != amounts[1:]:
        return -1, None
    current, preview = map(int, amounts)
    if not 0 < current - preview <= 600:
        return -1, None
    return current, current - preview


def _positive_upgrade_fields(shot: Image.Image, counts: tuple[int, int], *, receipt: bool = False) -> tuple[list, list] | None:
    """Find the dim current amount and bright preview on a 460x150 upgrade header."""
    import cv2

    image = np.asarray(shot)
    ink = (image >= 70).astype(np.uint8)
    parts = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(ink)[2][1:] if area > 40)
    coins = [p for p in parts if 68 <= p[2] <= 76 and 68 <= p[3] <= 76 and abs(p[1]-39) <= 2]
    if len(coins) != 1:
        return None
    edge = coins[0][0] + coins[0][2]
    parts = [p for p in parts if p[0] >= edge]
    if len(parts) != sum(counts) + 1 or not 12 <= parts[0][0] - edge <= 19:
        return None
    x, y, w, h = parts[counts[0]]
    arrow = ink[y:y+h, x:x+w]
    # The narrow preview shifts the arrow, while the group stays centred.
    if (receipt or counts in ((3, 1), (3, 2))) and abs(coins[0][0] + parts[-1][0] + parts[-1][2] - 478) > 4:
        return None
    single_receipt = receipt and counts == (2, 1) and 128 <= coins[0][0] <= 139 and 282 <= x <= 293
    single_preview = (counts == (3, 1) and 296 <= x <= 300 and 117 <= coins[0][0] <= 125
                      and abs((parts[0][0] - edge) - (parts[-1][0] - x - w)) <= 2)
    if (not 18 <= w <= 22 or not 18 <= h <= 22 or abs(y-65) > 2 or not (single_receipt if receipt else 260 <= x <= 290 or single_preview)
            or arrow[:, :4].mean() < .70 or arrow[:, -4:].mean() > .30):
        return None
    left, right = parts[:counts[0]], parts[1+counts[0]:]
    if not (12 <= x - (left[-1][0] + left[-1][2]) <= 19 and 12 <= right[0][0] - (x+w) <= 19):
        return None
    for digits, low, high in ((left, 95, 130), (right, 160, 210)):
        for x, y, w, h in digits:
            if (abs(y-49) > 2 or not 12 <= w <= 26 or not 49 <= h <= 55
                    or not low <= image[y:y+h, x:x+w].max() <= high):
                return None
    return left, right


def _compact_first_quote(first: Image.Image, last: Image.Image, balance: int, amounts: list[str],
                         left: int, right: int, *, masked=None) -> tuple[int, int | None]:
    """Two stable pre-input headers. This path is never used to read a debit or a second upgrade."""
    reject = (-1, None)
    if (type(balance) is not int or not MIN_ENHANCE_COST <= balance <= 9999 or first is last
            or any(getattr(f, "size", None) != (2560, 1440) for f in (first, last))):
        return reject
    if balance >= 1000:
        # F8 2335 -> 2293. The full strip detected only the bright preview.
        if (masked is not None or len(amounts) != 1 or not re.fullmatch(r"[1-9][0-9]{3}", amounts[0])
                or balance - int(amounts[0]) != 42):
            return reject
        preview = amounts[0]
        raw = ocr.run(last.crop((1830, 151, 2248, 257)))
        boxes = np.asarray(getattr(raw, "boxes", None))
        if (tuple(raw.txts or ()) != (preview,) or len(raw.scores or ()) != 1 or not .98 <= raw.scores[0] <= 1
                or boxes.shape != (1, 4, 2) or not np.issubdtype(boxes.dtype, np.number)
                or not np.isfinite(boxes).all() or np.max(np.abs(
                    np.r_[boxes[0].min(axis=0), boxes[0].max(axis=0)] - [261, 12, 410, 97])) > 8):
            return reject
    elif len(amounts) not in (3, 4) or amounts[0] != "?":
        return reject
    elif balance < 100:
        # Discounted tier II (90 -> 48). A fourth token is permitted only
        # when its location proves it is the arrow. No dash or missing field.
        preview = amounts[2]
        if (masked is not None or not re.fullmatch(r"[1-9][0-9]", preview)
                or amounts != ["?", str(balance), preview, "1"] or balance - int(preview) != 42
                or not _token_over_upgrade_arrow(last, amounts, left, right)):
            return reject
    elif masked is not None:
        preview = amounts[1]
        scores = getattr(masked, "scores", None)
        if (amounts != ["?", preview, "7"] or not re.fullmatch(r"[1-9][0-9]{2}", preview)
                or balance - int(preview) != 120 or tuple(masked.txts or ()) != ("?", str(balance), preview)
                or not isinstance(scores, (tuple, list)) or len(scores) != 3
                or not all(isinstance(v, (float, np.floating)) and .98 <= v <= 1 for v in scores[1:])
                or not _token_over_upgrade_arrow(last, amounts, left, right)):
            return reject
    else:
        # A dash may be attached to the balance or a trailing 1 may cover the arrow.
        preview = amounts[2]
        if not re.fullmatch(r"[1-9][0-9]", preview) or balance - int(preview) not in (50, 70, 84, 100):
            return reject
        if amounts != ["?", f"{balance}-", preview] and not (
                amounts == ["?", str(balance), preview, "1"] and _token_over_upgrade_arrow(last, amounts, left, right)):
            return reject
    cost = balance - int(preview)
    first, last = [f.crop((1800, 130, 2260, 280)).convert("L") for f in (first, last)]
    if first.tobytes() != last.tobytes():
        return reject
    parts = _positive_upgrade_fields(last, (len(str(balance)), len(preview)))
    if not parts:
        return reject
    current, result = parts
    start = current[0][0]
    end = current[-1][0] + current[-1][2]
    if not (12 <= left - 1800 - end <= 19 and 12 <= result[0][0] - right + 1800 <= 19):
        return reject
    # Read both sides independently on both frames.
    layout_right = ((5, 31, 13), (12, 26, 10))
    if balance >= 1000:
        # Require four full-width digits on each side, not a clipped fifth
        # digit or part of the ring. The observed spans were 113 and 115 px.
        if (not 111 <= end - start <= 117 or not 111 <= result[-1][0] + result[-1][2] - result[0][0] <= 117
                or abs(start - 143) > 3 or abs(result[0][0] - 309) > 3):
            return reject
        layout = layout_right = ((12, 26, 10), (8, 33, 0))
    elif balance < 100:
        span = result[-1][0] + result[-1][2] - result[0][0]
        # The two fields in the 1440p receipt span 53 and 55 px.
        if not (51 <= end - start <= 57 and 51 <= span <= 57
                and abs(start + result[-1][0] + result[-1][2] - 567) <= 4):
            return reject
        layout = ((5, 31, 13), (12, 26, 10))
    elif masked is not None:
        span = result[-1][0] + result[-1][2] - result[0][0]
        if not (80 <= end - start <= 84 and 63 <= span <= 68):
            return reject
        layout = ((5, 31, 13), (12, 26, 10))
    elif cost == 50:
        # F1 115 → 65. Keep the native backdrop around the dim, narrow pair of ones.
        span = result[-1][0] + result[-1][2] - result[0][0]
        if amounts != ["?", f"{balance}-", preview] or not (63 <= end - start <= 68 and 51 <= span <= 57):
            return reject
        layout = ((10, 30, 0), (12, 28, 0))
    elif 53 <= end - start <= 58:
        layout = ((12, 33, 15), (12, 26, 10))
    elif 63 <= end - start <= 68:
        layout = ((8, 30, 12), (5, 37, 14))
    else:
        return reject
    for image, current_crop, next_crop in zip((first, last), layout, layout_right, strict=True):
        readings = ((current, str(balance), current_crop), (result, preview, next_crop))
        for digits, text, (side, margin, pad) in readings:
            a = digits[0][0] - side
            b = digits[-1][0] + digits[-1][2] + side
            crop = ImageOps.expand(image.crop((a, margin, b, 150-margin)), border=pad, fill=0)
            row = ocr.run(crop)
            if (tuple(row.txts or ()) != (text,) or len(row.scores or ()) != 1
                    or not .98 <= float(row.scores[0]) <= 1):
                return reject
    return balance, cost


def _moved_upgrade_digits(quote: Image.Image, posted: Image.Image, before: int, balance: int,
                          preview: int) -> tuple[int, int] | None:
    """Verify that the quoted digits moved to the current side, never read the new price as a debit."""
    import cv2

    prior = _positive_upgrade_fields(quote, (len(str(before)), len(str(balance))))
    actual = _positive_upgrade_fields(posted, (len(str(balance)), len(str(preview))))
    if not prior or not actual:
        return None

    def glyph(image: Image.Image, box: tuple) -> np.ndarray:
        x, y, w, h = box
        return np.asarray(image)[y:y+h, x:x+w]

    # The three paired 1440p strips (72, 115, 1771) scored .948 or better.
    for old, new in zip(prior[1], actual[0], strict=True):
        a, b = glyph(quote, old), glyph(posted, new)
        if abs(old[2]-new[2]) > 2 or abs(old[3]-new[3]) > 2 or min(a.std(), b.std()) < 14:
            return None
        # A bright preview can add one edge column and sometimes a row.
        # Native alignment scored .989 on the 3 in 137 vs .923 after resize.
        if a.shape[1] == b.shape[1]+1 and a.shape[0]-b.shape[0] in (0, 1) and cv2.matchTemplate(
                a, b, cv2.TM_CCOEFF_NORMED).max() >= .98:
            continue
        if cv2.matchTemplate(cv2.resize(a, (24, 52)), cv2.resize(b, (24, 52)), cv2.TM_CCOEFF_NORMED)[0, 0] < .94:
            return None
    return actual[0][0][0], actual[0][-1][0] + actual[0][-1][2]


def _upgrade_currency_span(strip: np.ndarray) -> tuple[int, int] | None:
    """Locate the only currency ring on a 460×150 header, including its faint outline."""
    import cv2

    coins = [(int(x), int(x+w)) for x, y, w, h, _ in cv2.connectedComponentsWithStats(
        (strip >= 37).astype(np.uint8))[2][1:]
        if 72 <= w <= 77 and 72 <= h <= 77 and 35 <= y <= 40 and 88 <= x <= 124]
    return coins[0] if len(coins) == 1 else None


def _shortfall_fields(strip: np.ndarray, digits: int, magnitude_digits: int = 2, *,
                      ring: tuple[int, int] | None = None) -> tuple[int, int, int, int] | None:
    """Separate the faint negative preview from the posted balance."""
    import cv2

    # The arrow and the sign both move right when the new balance has three digits.
    wide = digits == 3
    if ((digits not in (2, 3) and (digits, magnitude_digits) != (1, 3)) or magnitude_digits not in (1, 2, 3)
            or (magnitude_digits == 3 and (wide or ring is None))):
        return None
    start = 181
    if ring is not None:
        start = ring[1]
    elif magnitude_digits == 1:
        # With 116 → -4 the currency ring reaches into the former digit
        # crop. Verify the full ring and the clear gap before isolating it.
        if not wide:
            return None
        coins = [x+w for x, y, w, h, area in cv2.connectedComponentsWithStats(
            (strip >= 70).astype(np.uint8))[2][1:] if 68 <= w <= 76 and 68 <= h <= 76 and abs(y-39) <= 2]
        if len(coins) != 1 or not 182 <= coins[0] <= 188 or np.any(strip[39:112, 190:197] >= 37):
            return None
        start = 190
    field = strip[39:112, start:402]
    ink = (field >= 37).astype(np.uint8)
    parts = sorted((int(x+start), int(y+39), int(w), int(h)) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(ink)[2][1:] if area > 7)
    if len(parts) != digits + 2 + magnitude_digits:
        return None
    current, (ax, ay, aw, ah), (mx, my, mw, mh) = parts[:digits], parts[digits], parts[digits+1]
    arrow = strip[ay:ay+ah, ax:ax+aw] >= 145
    # The faint outline can precede the bright triangle by two pixels.
    lit = np.flatnonzero(arrow.sum(axis=0) >= 2)
    if not len(lit):
        return None
    arrow = arrow[:, lit[0]:lit[-1]+1]
    if not 17 <= arrow.shape[1] <= 22:
        return None
    if ring is not None:
        # The text is centered as a group. A narrow 1 shifts the arrow and sign.
        # All 13 captured negative headers span a midpoint of 237.5–239 px.
        # Ignore only the dark rows above/below the bright triangle. The
        # outline adds 2–4 rows on the 108, 126 and 163 opening balances.
        rows = np.flatnonzero(arrow.any(axis=1))
        arrow = arrow[rows[0]:rows[-1]+1]
        if not 17 <= arrow.shape[0] <= 22:
            return None
        end = parts[-1][0] + parts[-1][2]
        narrow = digits == magnitude_digits == 2 and current[-1][2] <= 16 and ax == 254
        anchor = 250 <= ax <= 254 if magnitude_digits == 3 else narrow or 255 <= ax <= 283
        if digits == 1:
            anchor = 229 <= ax <= 242
        if (not 474 <= ring[0] + end <= 480 or not 12 <= current[0][0] - start <= 17
                or not anchor or not 15 <= mx - (ax + aw) <= 19):
            return None
    elif abs(ax-(281 if wide else 260)) > 2 or abs(mx-(320 if wide else 297)) > 2:
        return None
    if (abs(ay-65) > 2 or not 18 <= aw <= 23 or not 19 <= ah <= 23
            or not 165 <= arrow.sum() <= 260 or arrow[:, :4].mean() < .7 or arrow[:, -4:].mean() > .3):
        return None
    if (not 11 <= mw <= 16 or not 6 <= mh <= 13
            or abs(my+mh/2-80) > 3 or not 65 <= (strip[my:my+mh, mx:mx+mw] >= 37).sum() <= 115
            or strip[39:112, ax+aw:402].max() > 60):
        return None
    magnitude = parts[-magnitude_digits:]
    for x, y, w, h in [*current, *magnitude]:
        if (not 12 <= w <= 27 or abs(y-49) > 2 or not 49 <= h <= 55
                or x < ax and not 95 <= strip[y:y+h, x:x+w].max() <= 130):
            return None
    if (not 12 <= ax - current[-1][0] - current[-1][2] <= 19 or not 5 <= magnitude[0][0] - (mx+mw) <= 11
            or any(not 2 <= b[0]-a[0]-a[2] <= 10 for group in (current, magnitude) for a, b in zip(group, group[1:]))):
        return None
    return current[0][0], ax, magnitude[0][0], magnitude[-1][0] + magnitude[-1][2]


def _discounted_four_digit_step(balance: int, cost: int) -> bool:
    return cost == 52 and 1105 <= balance <= 9999-cost


def _delayed_upgrade_receipt(samples: list[tuple[str, Image.Image | None]], before: int,
                             cost: int | None) -> int | None:
    """Read a completed debit only. The next preview never authorizes a second input."""
    if ([state for state, _ in samples] != ["quote", "unreadable", "unreadable"]
            or type(before) is not int or type(cost) is not int or not 76 <= before <= 9999 or not 0 < cost <= 600
            or len({id(frame) for _, frame in samples}) != 3
            or any(getattr(frame, "size", None) != (2560, 1440) for _, frame in samples)):
        return None
    balance = before - cost
    # The next tier costs twice the first on the observed 42/60/75 upgrades.
    shortfall = 2*cost - balance
    if before < 100 or balance < 10:
        return single_debit(ocr, samples, before, cost, _positive_upgrade_fields, _shortfall_fields, _upgrade_currency_span)

    quote, first, second = [frame.crop((1800, 130, 2260, 280)).convert("L") for _, frame in samples]
    # No receipt if a transition or a different amount is visible in either frame.
    strip = np.asarray(first)
    if not np.array_equal(strip, np.asarray(second)):
        return None

    exact = partial(exact_number, ocr)

    if shortfall <= 0:
        moved = _moved_upgrade_digits(quote, first, before, balance, -shortfall)
        if not moved:
            return None
        left, right = moved
        if _discounted_four_digit_step(balance, cost):
            # F15: 3826 → 3774, then 3774 → 3669. The discounted second
            # step is 105, not 2 * 52. Check it only as a panel fingerprint.
            fields = _positive_upgrade_fields(first, (4, 4))
            if not fields:
                return None
            _, following = fields
            start, end = following[0][0], following[-1][0] + following[-1][2]
            if (abs(left-147) > 2 or abs(right-left-105) > 2
                    or abs(start-305) > 2 or abs(end-start-115) > 2):
                return None
            # Preselect margins by geometry. The old tall crop read
            # 3774 at .900, the two compact panels both scored above .998.
            for shot, side, y, pad in ((first, 12, 26, 10), (second, 8, 33, 0)):
                for x0, x1, value in ((left, right, balance), (start, end, balance-105)):
                    band = shot.crop((x0-side, y, x1+side, 150-y))
                    if not exact(ImageOps.expand(band, border=pad, fill=0), value):
                        return None
            return balance
        # Two or three narrow 1s occupy 66 or 55 px instead of ~76 px.
        # Choose both crops by geometry before OCR. Never retry a weak read.
        crops = ((7, 24, 18), (7, 18, 24))
        narrow = 100 <= balance <= 999 and 63 <= right-left <= 65 and 10 <= -shortfall <= 99
        if 100 <= balance <= 999 and 53 <= right - left <= 58:
            crops = ((12, 33, 15), (12, 26, 10))
        elif narrow:
            # The 65px 119 scored .955 with the shorter second crop. Both
            # margins scored above .998 on the 113, 119 and 121 receipts.
            crops = ((8, 30, 12), (6, 35, 16))
        elif 100 <= balance <= 999 and 63 <= right - left <= 68:
            crops = ((8, 30, 12), (5, 37, 14))
        elif 100 <= balance <= 999 and 73 <= right - left <= 78 and 10 <= -shortfall <= 99:
            crops = ((5, 31, 13), (12, 26, 10))
        for shot, (side, margin, pad) in zip((first, second), crops, strict=True):
            current = shot.crop((left-side, margin, right+side, 150-margin))
            if narrow:
                current = ImageOps.autocontrast(current)
            if not exact(ImageOps.expand(current, border=pad, fill=0), balance):
                return None
        return balance

    ring = _upgrade_currency_span(strip)
    extended = ring is not None and cost == 75 and 100 <= shortfall <= 125 and 10 <= balance <= 99
    if extended or (1 <= shortfall <= 99 and (cost == 60 or (ring is not None and cost in (35, 42, 50, 75)))):
        # A leading minus touching the OCR box was read as a digit. Require
        # the physical sign separately, then read only the magnitude twice.
        fields = _shortfall_fields(strip, len(str(balance)), len(str(shortfall)), ring=ring)
        prior = _positive_upgrade_fields(quote, (len(str(before)), len(str(balance))))
        if not fields or not prior:
            return None
        left, arrow, start, end = fields
        old_amount = quote.crop((182, 35, 270, 118))
        # 140 -> 90: only four pixels between the last digit and the
        # crop edge. Choose padding before OCR, keeping the .98 gate.
        last = prior[0][-1]
        if 0 <= 270 - (last[0]+last[2]) <= 4:
            old_amount = ImageOps.expand(old_amount, border=8, fill=0)
        if not exact(old_amount, before) or not exact(quote.crop((302, 30, 395, 120)), balance):
            return None
        # More padding can turn a tiled 1 into a weak read. Keep two
        # distinct crops with the same confidence requirement.
        second_crop = (16, 35) if shortfall < 10 else (18, 31)
        for shot, pad, y in ((first, 14, 34), (second, *second_crop)):
            current = shot.crop((left-9, y-10, arrow-1, 160-y))
            left_pad, right_pad = (7, 8) if shortfall < 10 else (5, 7)
            preview = shot.crop((start-left_pad, y, end+right_pad, 150-y))
            preview = preview.point(lambda v: 255 if v > 36 else 0)
            expected = shortfall
            if shortfall < 10:
                # Same technique as compact_skill_balance. The detector needs
                # horizontal context after the sign was verified separately.
                preview = Image.fromarray(np.tile(np.asarray(preview), 3))
                expected = shortfall * 111
            # Full-width 64 and 94 beside a two-digit shortfall lost confidence
            # with the wider crops. Use two distinct margins before running OCR.
            if ring and len(str(balance)) == len(str(shortfall)) == 2 and 68 <= arrow - left <= 72:
                if shot is first:
                    posted = ImageOps.expand(shot.crop((left-6, 28, arrow-6, 122)), border=9, fill=0)
                else:
                    posted = ImageOps.expand(shot.crop((left-5, 30, arrow-4, 120)), border=10, fill=0)
            else:
                posted = ImageOps.expand(current, border=pad, fill=0)
            if (not exact(posted, balance)
                    or not exact(ImageOps.expand(preview, border=pad, fill=0), expected,
                                 upright=arrow == 254 and 10 <= shortfall <= 99)):
                return None
        return balance

    if not (before <= 999 and balance <= 99 and 10 <= shortfall <= 99):
        return None
    # The left digits are lit, followed by a bright arrow and a dim minus.
    arrow = strip[65:86, 260:288] >= 145
    if not (150 <= arrow.sum() <= 255 and arrow[8:13].sum() > 70 and arrow[:, :11].sum() >= 70
            and arrow[:, 19:].sum() < 55):
        return None
    minus = strip[70:92, 296:320] >= 37
    if (not 65 <= minus.sum() <= 115 or (strip[40:110, 295:392] > 60).any()
            or minus[:3].any() or minus[-3:].any()):
        return None

    # Reject truncated or extra digits even if OCR drops a glyph.
    for field in (strip[40:110, 182:260] >= 80, strip[40:110, 319:392] >= 37):
        spans = np.flatnonzero(np.diff(np.r_[0, field.any(axis=0).astype(int), 0]))
        if len(spans) != 4:
            return None
        for left, right in spans.reshape(-1, 2):
            if not (12 <= right-left <= 26 and 49 <= field[:, left:right].any(axis=1).sum() <= 55):
                return None

    if (not exact(quote.crop((182, 35, 270, 118)), before)
            or not exact(quote.crop((302, 30, 395, 120)), balance)):
        return None
    for shot, box in ((first, (176, 20, 260, 130)), (second, (179, 27, 259, 123))):
        current = ImageOps.expand(shot.crop(box), border=18, fill=0)
        preview = shot.crop((290, 35, 382, 115)).point(lambda p: 255 if p > 36 else 0)
        if not exact(current, balance) or not exact(preview, shortfall):
            return None
    return balance


class _FarmCardCheck(NamedTuple):
    """One local check of a different system. No price or permission to pay is carried."""
    visit: dict
    debit: dict
    frame: Image.Image


def _single_upgrade_strip(first: Image.Image, button: Image.Image) -> bool:
    """1440p, confirmed 570 -> 520. Require one centered field, not a clipped price pair."""
    import cv2

    if first is button or first.size != (2560, 1440) or button.size != first.size:
        return False
    box = (1800, 130, 2260, 280)
    header = button.crop(box).convert("L")
    if first.crop(box).convert("L") != header:
        return False
    ink = (np.asarray(header) >= 135).astype(np.uint8)
    parts = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(ink)[2][1:] if area > 12)
    # Ring at x=154, outer edges centered on x=239. Ignore its internal star only.
    if not parts:
        return False
    x, y, w, h = parts[0]
    if not (151 <= x <= 172 and 38 <= y <= 42 and 67 <= w <= 72 and 67 <= h <= 72):
        return False
    digits = [p for p in parts[1:] if p[0]+p[2] > x+w]
    return (len(digits) == 3 and 15 <= digits[0][0]-x-w <= 22
            and abs(x+digits[-1][0]+digits[-1][2]-478) <= 4
            and all(abs(dy-50) <= 2 and 12 <= dw <= 25 and 49 <= dh <= 55 for _, dy, dw, dh in digits))


def _detail_emblem(system: str, other: str) -> bool:
    """The large icon belongs to the detail pane at (545, 582), never an inventory target."""
    pos = auto.find_element(f"mirror/shop/enhance_gifts/big_{system}.png", model="clam")
    return bool(pos and abs(pos[0]-545) <= 30 and abs(pos[1]-582) <= 30
                and not auto.find_element(f"mirror/shop/enhance_gifts/big_{other}.png", model="clam"))


def _upgrade_center(tag, scale):
    return tuple(round(p - 58 * scale) for p in tag)


def _upgrade_tier(screenshot, tag, scale: float) -> int | None:
    """Read I–III from the gold strokes at the top left. Core IV has its own template."""
    if screenshot is None or scale <= 0:
        return None
    x, y = _upgrade_center(tag, scale)
    box = (x - round(75 * scale), y - round(66 * scale), x - round(29 * scale), y - round(30 * scale))
    if box[0] < 0 or box[1] < 0 or box[2] > screenshot.width or box[3] > screenshot.height:
        return None
    label = np.asarray(screenshot.crop(box).convert("L").resize((46, 36)))
    strokes = (label >= 142).sum(axis=0) >= 27
    edges = np.diff(np.r_[0, strokes.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    widths = ends - starts
    centers = (starts + ends) / 2
    if not 1 <= len(centers) <= 3 or abs(centers.mean() - 23) > 4:
        return None
    if np.any((widths < 3) | (widths > 8)) or np.any(abs(np.diff(centers) - 12) > 3):
        return None
    return len(centers)


def _rank_upgrade_tags(screenshot, tags, scale: float):
    """Reorder readable tiers within one system. Keep unreadable cards in place."""
    tiers = [_upgrade_tier(screenshot, tag, scale) for tag in tags]
    known = [(tier, tag) for tier, tag in zip(tiers, tags) if tier is not None]
    ranked = iter(sorted(known, key=lambda item: -item[0]))
    return [next(ranked)[1] if tier is not None else tag for tier, tag in zip(tiers, tags)]


def _farm_upgrade_choices(screenshot, groups, scale: float):
    """Compare both frontline systems on one frame. Reject conflicting badge reads."""
    systems = {}
    for system, tags in groups:
        for tag in tags:
            key = tuple(tag)
            if systems.setdefault(key, system) != system:
                systems[key] = None
    eligible = [tag for tag, system in systems.items() if system is not None]
    return [(systems[tag], [tag]) for tag in _rank_upgrade_tags(screenshot, eligible, scale)]


def _upgrade_target(screenshot, tag, scale: float):
    """System templates mark the corner emblem, not a card's center or rank."""
    if screenshot is None or scale <= 0:
        return None
    x, y = _upgrade_center(tag, scale)
    side = round(76 * scale)
    if x - side < 0 or y - side < 0 or x + side > screenshot.width or y + side > screenshot.height:
        return None
    tile = screenshot.crop((x - side, y - side, x + side, y + side)).convert("L").resize((152, 152))
    pixels = np.asarray(tile)
    # The gold rim stays bright on dark artwork. The tier and the colored
    # emblem remain bright even on disabled cards, so exclude both.
    rim = np.concatenate((pixels[36:114, 4:16].ravel(), pixels[137:148, 28:117].ravel(),
                          pixels[36:114, 136:148].ravel()))
    if np.percentile(rim, 90) < 44 or _card_has_max_badge(screenshot, (x, y), scale):
        return None
    return x, y


def _is_enhance_card_dimmed(screenshot, pos, scale: float) -> bool:
    """Return True when an inventory gift card is clearly darkened (maxed/non-upgradable)."""
    if screenshot is None or not pos:
        return False
    width, height = screenshot.size
    if not width or not height:
        return False
    px, py = float(pos[0]), float(pos[1])
    x1 = max(0, int(round(px - 45 * scale)))
    y1 = max(0, int(round(py - 45 * scale)))
    x2 = min(width, int(round(px + 45 * scale)))
    y2 = min(height, int(round(py + 45 * scale)))
    if x2 <= x1 or y2 <= y1:
        return False
    arr = np.asarray(screenshot.crop((x1, y1, x2, y2)).convert("RGB"))
    if arr.size == 0:
        return False
    mean_rgb = float(np.mean(arr))
    p95_max = float(np.percentile(np.max(arr, axis=2), 95))
    return mean_rgb < 58.0 and p95_max < 125.0


def _card_has_max_badge(screenshot, pos, scale: float) -> bool:
    """Return True when top-right card badge OCR shows ++ or MAX."""
    if screenshot is None or not pos:
        return False
    width, height = screenshot.size
    if not width or not height:
        return False
    px, py = float(pos[0]), float(pos[1])
    badge_roi = (
        max(0, int(round(px + 10 * scale))),
        max(0, int(round(py - 68 * scale))),
        min(width, int(round(px + 68 * scale))),
        max(1, min(height, int(round(py - 12 * scale)))),
    )
    if badge_roi[2] <= badge_roi[0] or badge_roi[3] <= badge_roi[1]:
        return False
    try:
        texts = auto.get_text_from_screenshot(badge_roi)
    except Exception:
        return False
    if not texts:
        return False
    joined = " ".join(str(t) for t in texts).upper()
    return "++" in joined or "MAX" in joined


def _is_enhance_card_unupgradable(screenshot, pos, scale: float) -> bool:
    """Return True when an inventory gift card is dimmed or shows a ++ / MAX rank badge."""
    return _is_enhance_card_dimmed(screenshot, pos, scale) or _card_has_max_badge(screenshot, pos, scale)


def _is_selected_gift_maxed() -> bool:
    """Check whether the currently selected gift's left-pane status indicates max rank (++) or un-upgradable."""
    if auto.screenshot is None:
        return False
    width, height = auto.screenshot.size
    if not width or not height:
        return False
    roi = (
        int(round(0.06 * width)),
        int(round(0.22 * height)),
        int(round(0.49 * width)),
        int(round(0.90 * height)),
    )
    try:
        texts = auto.get_text_from_screenshot(roi)
    except Exception:
        return False
    if not texts:
        return False
    joined = " ".join(str(t) for t in texts).lower()
    return any(
        kw in joined
        for kw in (
            "最大",
            "最高",
            "已强化",
            "强化完成",
            "无法强化",
            "不可强化",
            "不能强化",
            "无法进行",
            "不可升级",
            "已达上限",
            "无法升级",
            "max",
            "++",
        )
    )


class SkillQuoteRejected(RuntimeError):
    """The selection was made but no purchase was submitted."""


def _ordinary_skill_border(shot, coins, height):
    """Only distinguish three enabled cards with no selection or a single lit S1→S3 card."""
    if (height not in (720, 1080, 1440) or getattr(shot, "size", None) != (height * 16 // 9, height)
            or len(coins) != 3):
        return None
    scale = height / 1440
    borders = []
    for (x, y), expected, center in zip(coins, (830, 1483, 2133), (620, 1270, 1920)):
        if abs(x / scale - expected) > 10 or abs(y / scale - 429) > 10:
            return None
        box = tuple(round(v * scale) for v in (center - 190, 985, center + 190, 1012))
        strip = np.asarray(shot.crop(box).convert("L"), dtype=float)
        level, peak = strip.mean(), strip.mean(axis=1).max()
        if 33 <= level <= 47 and 47 <= peak <= 76:
            borders.append(False)
        elif 83 <= level <= 145 and 148 <= peak <= 212:
            borders.append(True)
        else:
            return None
    if not any(borders):
        return "empty"
    return "right" if borders == [False, False, True] else None


def _four_digit_skill_balance(shot: Image.Image, before: int, price: int, *, clipped_old=False) -> bool:
    """Verify an intact four-digit quote when the normal field crops hit an edge."""
    if (getattr(shot, "size", None) != (2560, 1440) or type(before) is not int or type(price) is not int
            or not 1000 <= before <= 9999 or not (100 if clipped_old else 1000) <= before-price < before):
        return False
    import cv2

    narrow_ends = False
    # Narrow ones in 1231 → 1111 shift the coin and arrow right. The usual
    # x=2057 boundary cuts through the fourth digit. Exclude the coin rim.
    if clipped_old and before-price < 1000:
        # A shorter result shifts the old amount right (1039 → 919). The
        # original field sees only 103. Both complete amounts must agree twice.
        left = 1957
        # 1021 → 901 ends with a narrow one on each side. The amounts
        # remain centered as a group and the separator moves five pixels.
        narrow_ends = bool(re.fullmatch(r"1[02-9]{2}1/[2-9][02-9]1", f"{before}/{before-price}"))
        centers = ((1978, 2004, 2034, 2059, 2093, 2131, 2162, 2186) if narrow_ends
                   else (1973, 1999, 2030, 2060, 2098, 2136, 2161, 2187))
        reads = (((1958, 225, 2075, 325), before), ((1962, 225, 2080, 325), before),
                 ((2114, 224, 2217, 330), before-price), ((2116, 233, 2207, 323), before-price))
    elif clipped_old:
        left = 1956
        centers = (1978, 2004, 2034, 2058, 2093, 2125, 2145, 2165, 2186)
        reads = (((1958, 225, 2075, 325), before), ((1964, 233, 2072, 324), before),
                 ((2108, 246, 2204, 312), before-price), ((2113, 237, 2199, 322), before-price))
    else:
        # In the 1287 → 1047 frame x=2227 includes a lit edge after the last digit.
        left = 1945
        centers = (1962, 1988, 2018, 2047, 2083, 2115, 2141, 2171, 2200)
        reads = (((1935, 225, 2057, 325), before), ((2095, 228, 2221, 322), before-price),
                 ((2100, 233, 2220, 325), before-price))
    gray = shot.convert("L")
    mask = (np.asarray(gray.crop((left, 230, 2225, 325))) > 90).astype(np.uint8)
    parts = sorted((x+w/2+left, y+h/2+230, w, h) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(mask)[2][1:] if area > 7)
    if len(parts) != len(centers):
        return False
    for i, (center, (x, y, width, height)) in enumerate(zip(centers, parts)):
        if abs(x-center) > 4 or abs(y-279) > 3:
            return False
        if i == 4:
            col = center - left
            if (not 17 <= width <= 23 or not 17 <= height <= 23
                    or mask[39:59, col-10:col-6].sum() < 56 or mask[39:59, col+5:col+10].sum() > 35):
                return False
        elif not (10 <= width <= 27 and 46 <= height <= 57):
            return False
        if narrow_ends and i != 4:
            low, high = (11, 17) if i in (0, 3, 7) else (19, 26)
            if not low <= width <= high:
                return False
        if clipped_old and i == 3 and not x-width/2 < 2057 < x+width/2:
            return False
    for box, expected in reads:
        res = ocr.run(gray.crop(box))
        if (tuple(res.txts or ()) != (str(expected),) or len(res.scores or ()) != 1
                or not .98 <= float(res.scores[0]) <= 1):
            return False
    return True


def _coin_skill_quote(shot, before, price) -> bool:
    """301 → 181. A weak V on the coin is outside both numbers, never part of a price."""
    if (getattr(shot, "size", None) != (2560, 1440) or type(before) is not int or type(price) is not int
            or not 100 <= before-price < before <= 999):
        return False
    import cv2

    try:
        token = ocr.run(shot.crop((1935, 225, 2057, 325)))
        boxes = np.asarray(token.boxes, dtype=float)
        if (tuple(token.txts or ()) != (str(before), "V") or len(token.scores or ()) != 2
                or not (.98 <= token.scores[0] <= 1 and 0 < token.scores[1] < .65)
                or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                or not (34 <= boxes[0, :, 0].min() <= 50 and boxes[0, :, 0].max() >= 115)
                or not (0 <= boxes[1, :, 0].min() and boxes[1, :, 0].max() <= 29
                        and 44 <= boxes[1, :, 1].mean() <= 68)):
            return False
        panel = np.asarray(shot.crop((1870, 230, 1969, 325)).convert("L"))
        parts = cv2.connectedComponentsWithStats((panel > 90).astype(np.uint8))[2][1:]
        rings = [p for p in parts if 75 <= p[2] <= 81 and 75 <= p[3] <= 81 and 1350 <= p[4] <= 2200]
        if len(rings) != 1 or abs(rings[0][0]-21) > 3 or abs(rings[0][1]-9) > 3:
            return False
        return _three_digit_skill_balance(shot, before, price, narrow=True)
    except (AttributeError, ValueError, TypeError, RuntimeError, cv2.error):
        return False


def _three_digit_skill_balance(shot: Image.Image, before: int, price: int, *, narrow=False) -> bool:
    """Only rescue a missing old amount on an intact 3→3 skill quote."""
    if (type(before) is not int or type(price) is not int or not 100 <= before-price < before <= 999
            or getattr(shot, "height", None) not in (720, 1080, 1440) or shot.width != shot.height * 16 // 9):
        return False
    import cv2

    def crop(box: tuple[int, int, int, int]) -> Image.Image:
        return shot.crop(tuple(round(v * shot.height / 1440) for v in box)).convert("L")

    # The old crop ends just one pixel past the 7 in 767. Verify the six
    # glyphs and a right-facing arrow before excluding the coin and widening it.
    strip = np.asarray(crop((1965, 230, 2205, 325)).resize((240, 95)))
    binary = (strip > 90).astype(np.uint8)
    centers = (23, 51, 80, 116, 154, 184, 213)
    if narrow:
        # The separately verified coin rim extends into the first four columns.
        binary[:, :4] = 0
        centers = (34, 64, 88, 123, 155, 182, 206)
    parts = sorted((x + w/2, y + h/2, w, h) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(binary)[2][1:] if area > 7)
    if len(parts) != 7:
        return False
    for i, (x, y, w, h) in enumerate(parts):
        if abs(x - centers[i]) > 4 or abs(y - 49) > 3:
            return False
        if i == 3:
            cx = centers[3]
            if (not 17 <= w <= 23 or not 17 <= h <= 23 or binary[40:59, cx-9:cx-5].sum() < 58
                    or binary[40:59, cx+5:cx+10].sum() > 32):
                return False
        elif not (10 <= w <= 27 and 46 <= h <= 57):
            return False
    for box, expected in (((1965, 224, 2069, 332), before), ((1960, 225, 2060, 330), before),
                          ((2094, 227, 2206, 330), before-price), ((2094, 228, 2216, 329), before-price)):
        read = ocr.run(crop(box))
        if (tuple(read.txts or ()) != (str(expected),) or len(read.scores or ()) != 1
                or not .98 <= float(read.scores[0]) <= 1):
            return False
    return True


def _shifted_skill_balance(shot, before: int, price: int) -> bool:
    """Recover only a clipped prefix on a complete 3 → 2 skill quote at 1440p."""
    if (getattr(shot, "size", None) != (2560, 1440) or type(before) is not int or type(price) is not int
            or not 100 <= before <= 999 or not 10 <= before - price <= 99):
        return False
    import cv2

    # F3: 321 → 81. The third digit starts exactly at the original crop's right edge.
    image = np.asarray(shot.convert("L"))
    ink = (image[225:325, 1982:2200] > 90).astype(np.uint8)
    parts = sorted((x + w/2, y + h/2, w, h) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(ink)[2][1:] if area > 7)
    if len(parts) != 6:
        return False
    for i, (x, y, width, height) in enumerate(parts):
        if abs(x - (27, 57, 82, 116, 154, 179)[i]) > 4 or abs(y - 54) > 3:
            return False
        if i == 3:
            if (not 17 <= width <= 23 or not 17 <= height <= 23
                    or ink[45:64, 107:111].sum() < 58 or ink[45:64, 121:126].sum() > 32):
                return False
        elif not (10 <= width <= 27 and 46 <= height <= 57):
            return False
    for crop, amount in ((image[225:325, 1980:2081], before), (image[220:329, 1984:2083], before),
                         (image[219:324, 2109:2190], before-price), (image[230:320, 2110:2192], before-price)):
        result = ocr.run(crop)
        if (tuple(result.txts or ()) != (str(amount),) or len(result.scores or ()) != 1
                or not .98 <= float(result.scores[0]) <= 1):
            return False
    return True


def compact_skill_balance(shot, before, price):
    """Verify the shifted 3→1 digit quote, including the separator and both amounts."""
    if (getattr(shot, "size", None) != (2560, 1440) or type(before) is not int or type(price) is not int
            or not 100 <= before <= 999 or not 0 <= before - price < 10 or price % 10):
        return False
    import cv2

    image = np.asarray(shot.convert("L"))
    # In this layout the old balance ends at x=2085, beyond the normal x=2057 crop.
    strip = image[233:322, 1990:2200]
    if int(strip.max()) - int(strip.min()) < 40:
        return False
    binary = (strip > strip.max() * .46).astype(np.uint8)
    parts = sorted((x + w/2, y + h/2, w, h) for x, y, w, h, area in
                   cv2.connectedComponentsWithStats(binary)[2][1:] if area > 7)
    if len(parts) != 5:
        return False
    for i, (x, y, w, h) in enumerate(parts):
        if abs(x - (24, 55, 85, 123, 162)[i]) > 3 or abs(y - 46) > 2:
            return False
        if i == 3:
            if not (18 <= w <= 22 and 18 <= h <= 22 and binary[38:54, 114:120].sum() > 65
                    and binary[38:54, 126:132].sum() < 48):
                return False
        elif not (10 <= w <= 25 and 48 <= h <= 55):
            return False
    # A round price leaves the last digit unchanged. Require the glyph match
    # as well as OCR. Tiling one glyph gives the detector enough width.
    corr = cv2.matchTemplate(image[243:314, 2131:2174], image[249:309, 2061:2090], cv2.TM_CCOEFF_NORMED)
    if not float(corr.max()) >= .975:
        return False
    digit = np.pad(np.tile(image[232:322, 2136:2167], 3), ((0, 0), (12, 12)), mode="edge")
    for crop, expected in ((image[224:328, 1982:2096], str(before)), (image[232:319, 1986:2098], str(before)),
                           (digit, str(before-price)*3)):
        result = ocr.run(crop)
        if (tuple(result.txts or ()) != (expected,) or len(result.scores or ()) != 1
                or not .98 <= result.scores[0] <= 1):
            return False
    return True


class FusionDialogBlocked(RuntimeError):
    """An unverified fusion or its receipt must not receive another input."""


def _fixed_recipe_match(matches: list[tuple[int, int]], labels: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Keep an inventory hit for diagnostics, never promote a weaker recipe over it."""
    if not matches or len(labels) != 2:
        return None
    top, bottom = labels[0][1], labels[1][1]
    # Multi-target matches are sorted by confidence in screen coordinates.
    best = matches[0]
    if best[1] > bottom:
        return best
    if top < best[1] < bottom and sum(top < y < bottom for _, y in matches) == 1:
        return best
    return None


def _fusion_field(bounds):
    x1, y1, x2, y2 = bounds
    result = ocr.run(np.asarray(auto.screenshot)[y1:y2, x1:x2])
    lines = result.txts or ()
    if bounds == (915, 149, 1614, 280) and len(lines) > 1:
        # The title may be returned as ".G.O饰品" then "合成E." on a clear page.
        boxes = getattr(result, "boxes", None)
        if boxes is None or np.shape(boxes) != (len(lines), 4, 2):
            return ""
        centers = np.asarray(boxes).mean(axis=1)
        if not np.isfinite(centers).all() or np.ptp(centers[:, 1]) > 20:
            return ""
        lines = [lines[i] for i in np.argsort(centers[:, 0])]
    return re.sub(r"[\s.,，。]", "", "".join(lines))


def _charge_fusion_text(crop, expected):
    """Read exact tokens without removing decimal points from the probability."""
    return _charge_tokens(ocr.run(crop), expected)


def _charge_tokens(result, expected):
    words = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    return (words is not None and scores is not None
            and len(words) == len(scores) == len(expected)
            and set(words) == expected and all(.94 <= score <= 1 for score in scores))


_BONUS_RECIPES = {"翻新的商品": "震颤耦合", "天使所私": "绝缘子", "返利礼券": "绝缘子"}


def _verified_bonus_card(shot: Image.Image, name: str) -> bool:
    """A status cost in this exact gift description isn't a purchase offer."""
    if getattr(shot, "mode", None) != "L" or shot.size != (2560, 1440) or name not in _BONUS_RECIPES:
        return False
    pixels = np.asarray(shot)
    effect = ocr.run(pixels[478:950, 1038:1915])
    if name == "返利礼券":
        lines = ("在商店进行强化时，以20%的概率返还消耗的经", "费。")
        matches = _charge_tokens(effect, set(lines)) and tuple(effect.txts) == lines
    elif name == "天使所私":
        # The cyan Poise icons read as % in the two independent F2 crops.
        lines = ("回合结束时，%呼吸法强度高于20级的友方单", "位消耗1级%呼吸法强度并获得1层呼吸法")
        matches = _charge_tokens(effect, set(lines)) and tuple(effect.txts) == lines
    else:
        matches = any(_charge_tokens(effect, {f"商店强化E.G.{letter}饰品所需经费减少30%"}) for letter in ("O", "0"))
    return (matches and _charge_fusion_text(pixels[251:408, 990:1550], {"获得E.G.O饰品！"})
            and _charge_fusion_text(pixels[848:956, 636:1008], {name})
            and _charge_fusion_text(pixels[1005:1135, 1060:1500], {"确认"}))


def _verified_mist_card(shot, stars):
    """A named free receipt is evidence only for the item on this page."""
    if (getattr(shot, "mode", None) != "L" or shot.size != (2560, 1440)
            or type(stars) is not int or stars < 0):
        return False
    pixels = np.asarray(shot)
    lines = ("友方单位通过技能效果使敌方单位增加的流血", "强度变为2倍。",
             "回合结束时，使带有流血或特殊流血的敌方单", "位在下回合速度值-2。")
    effect = ocr.run(pixels[480:770, 1040:1910])
    return (_charge_tokens(effect, set(lines)) and tuple(effect.txts) == lines
            and _charge_fusion_text(pixels[251:408, 990:1550], {"获得E.G.O饰品！"})
            and _charge_fusion_text(pixels[848:956, 636:1008], {"烟霾与铁丝网"})
            and _charge_fusion_text(pixels[843:940, 640:990], {"烟霾与铁丝网"})
            and _charge_fusion_text(pixels[1005:1135, 1060:1500], {"确认"})
            and _charge_fusion_text(pixels[152:265, 2024:2168], {str(stars)})
            and _charge_fusion_text(pixels[148:262, 2031:2171], {str(stars)}))


def _judgment_reward(shot, *, header=None, title=None):
    """A specific free follow-up with the third/fourth-position Slash effect."""
    if getattr(shot, "mode", None) != "L" or shot.size != (2560, 1440):
        return False
    image = np.asarray(shot)
    # Older, already running recovery workers call this on the saved frame directly.
    if header is None and title is None:
        header = ocr.run(image[251:408, 990:1550])
        title = ocr.run(image[848:956, 636:1008])
    return (_charge_tokens(title, {"宣判之刻"})
            and _charge_tokens(header, {"获得E.G.O饰品！"})
            and _charge_fusion_text(image[480:680, 1040:1910], {
                "[第3、第4顺位人格专属]", "单方面攻击时，斩击技能造成的伤害+10%"}))


class _ChargePreview:
    """Keep OCR local to one saved preview. Never reuse it for the live question."""
    def __init__(self, shot):
        self.shot = shot
        self.pixels = np.asarray(shot)

    @cached_property
    def guaranteed(self):
        return _charge_fusion_text(self.pixels[887:973, 589:994], {"IV", "确定", "100%"})

    @cached_property
    def fuse(self):
        return _charge_fusion_text(self.pixels[1123:1211, 1540:1680], {"合成"})


def _charge_confirmation(preview, shot, shape):
    """The first button opens a separate 3/5 confirmation. Never resubmit the first button."""
    from tasks.mirror.fusion_preview import matches_confirmation

    if (not matches_confirmation(preview.shot, shot, shape)
            or not preview.guaranteed or not preview.fuse):
        return None
    frame = np.asarray(shot)
    fields = (
        (frame[304:463, 655:1332], {"选择饰品", "3/5"}),
        (frame[302:466, 1796:2196], {"预期"}),
        (frame[861:1105, 520:2020], {"是否合成E.G.O饰品？"}),
        (frame[1123:1211, 941:1070], {"取消"}),
        (frame[1123:1211, 1540:1680], {"确认"}),
    )
    if not all(_charge_fusion_text(crop, words) for crop, words in fields):
        return None
    return _charge_confirm_anchor()


def _charge_confirm_anchor():
    pos = auto.find_element("mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                            model="normal", threshold=.90)
    if pos and abs(pos[0] - 1531) <= 10 and abs(pos[1] - 1164) <= 10:
        return int(pos[0]), int(pos[1])
    return None


def _same_charge_dialog(first, second):
    if (first is second or getattr(first, "mode", None) != "L" or getattr(second, "mode", None) != "L"
            or first.size != (2560, 1440) or first.size != second.size):
        return False
    a, b = np.asarray(first), np.asarray(second)
    return (np.array_equal(a[300:1100, 250:2290], b[300:1100, 250:2290])
            and np.array_equal(a[1136:1200, 930:1070], b[1136:1200, 930:1070]))


class Shop:
    def __init__(self, team_setting: TeamSetting):
        self.system = all_systems[team_setting.team_system]  # 队伍体系
        self.sinner_team = team_setting.sinner_order  # 选择的罪人序列
        shop_star_flag = getattr(team_setting, "shop_fuse_use_starlight", None)
        self.shop_fuse_use_starlight = (
            bool(getattr(team_setting, "use_starlight", False))
            if shop_star_flag is None
            else bool(shop_star_flag)
        )
        self.use_starlight = self.shop_fuse_use_starlight
        # 获取舍弃的饰品体系列表
        self.shop_sell_list = []
        for system in list(all_systems.values()):
            if system == self.system:
                continue
            if getattr(team_setting, f"system_{system}", False):
                self.shop_sell_list.append(system)
        self.fuse_switch = False if team_setting.shop_strategy == 0 else True  # 是否启动合成模式
        self.fuse_aggressive_switch = True if team_setting.shop_strategy == 2 else False  # 是否启动激进合成模式
        self.do_not_heal = team_setting.do_not_heal  # 是否不治疗
        self.do_not_buy = team_setting.do_not_buy  # 是否不购买
        self.do_not_fuse = team_setting.do_not_fuse  # 是否不合成
        self.do_not_sell = team_setting.do_not_sell  # 是否不出售
        self.do_not_enhance = team_setting.do_not_enhance  # 是否不升级
        self.aggressive_save_systems = team_setting.aggressive_save_systems  # 激进合成期间保护本体系饰品
        self.only_aggressive_fuse = team_setting.only_aggressive_fuse  # 是否只进行激进合成，不进行其他合成
        self.do_not_system_fuse = team_setting.do_not_system_fuse  # 是否不进行体系饰品合成
        self.only_system_fuse = team_setting.only_system_fuse  # 是否只进行体系饰品合成
        # 是否在合成四级后改变行动策略
        self.after_level_IV = team_setting.after_level_IV
        self.after_level_IV_select = team_setting.after_level_IV_select
        # 是否自定义商店购物策略
        self.shopping_strategy = team_setting.shopping_strategy
        self.shopping_strategy_select = team_setting.shopping_strategy_select
        # 是否启用第二体系
        self.second_system = team_setting.second_system
        self.second_system_select = all_systems[team_setting.second_system_select]
        self.second_system_setting = team_setting.second_system_setting
        self.second_system_action = team_setting.second_system_action
        if self.second_system and self.second_system_select in self.shop_sell_list:
            self.shop_sell_list.remove(self.second_system_select)
        # 技能替换
        self.skill_replacement = team_setting.skill_replacement
        self.skip_skill_floor = None
        self.paid_shop_floor = None
        self.exit_only_floor = None
        self._resumed_charge = None
        self.skill_replacement_select = team_setting.skill_replacement_select
        self.skill_replacement_mode = team_setting.skill_replacement_mode
        self.max_keyword_refresh = team_setting.max_keyword_refresh
        self.max_normal_refresh = team_setting.max_normal_refresh
        self.farm_hard = False
        self.hollow_farm = False
        self.ignore_shop = team_setting.ignore_shop  # 忽略的商店楼层

        self.aggressive_also_enhance = team_setting.aggressive_also_enhance  # 激进合成期间也升级饰品
        self.endless_rich_shop = False  # 15 牢运行时开关：高经费放宽刷新上限并采购低级狗粮用于合成

        self.fuse_IV = False
        self.fuse_second_IV = False
        self.fuse_system_gift_1 = False
        self.fuse_system_gift_2 = False
        self.the_first_line_position = None
        self.replacement = 0

        # 用于记录已升级的ego饰品
        self.enhance_gifts_list = []
        self.first_gift_enhance = False
        self._skill_search_checked = False
        self._decision_floor = None
        self._upgrade_context = None

    def _record_debit(self, kind, before, after, gift="", *, quote=None, shelf_changed=False, selection=None,
                      upgrade_samples=None, purchase_frames=None):
        ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
        if ledger is not None and self._decision_floor is not None:
            ledger.record(self._decision_floor, kind, before=before, after=after, gift=gift, quote=quote,
                          shelf_changed=shelf_changed, upgrade_samples=upgrade_samples, purchase_frames=purchase_frames,
                          selection=self._upgrade_context if kind == "enhance" else selection)

    def _record_fusion_prompt(self, shot, method, *, recipe=None):
        """Retain one observation per prompt, not one per dismissal attempt."""
        advisor = getattr(self, "expert_advisor", None)
        ledger = getattr(advisor, "decision_ledger", None)
        remember = getattr(advisor, "record_acquired_gift", None)
        if method != "system" and not callable(remember) and (ledger is None or self._decision_floor is None):
            return None
        name = _fusion_receipt_name(shot)
        return self._remember_fusion(name, method, recipe)

    def _remember_fusion(self, name, method, recipe):
        advisor = getattr(self, "expert_advisor", None)
        ledger = getattr(advisor, "decision_ledger", None)
        remember = getattr(advisor, "record_acquired_gift", None)
        if method == "normal" and name and "残片" not in name and "罪孽" not in name:
            self._new_fusion_material = True
        log.info(f"合成回执：{name or '产物未核实'}")
        if ledger is not None and self._decision_floor is not None:
            ledger.record(self._decision_floor, "fusion_prompt", method=method, recipe=recipe, gift=name)
        if name and callable(remember):
            # The acquisition header and exact catalogue name are checked
            # on the same frame. A recipe selection alone grants nothing.
            remember(name, source="fusion")
        return name

    def _fragment_receipt(self, method):
        name = self._record_fusion_prompt(getattr(auto, "screenshot", None), method)
        if name and ("残片" in name or "罪孽" in name):
            return True
        return auto.find_language_text(["残片", "罪孽"], ["fragment", "corrosion", "resources"])

    def _observed_shop_balance(self):
        try:
            return self._read_cost_quiet(report_health=False)
        except Exception as exc:
            log.debug(f"商店复盘余额不可读: {exc}")
            return None

    def _visible_shelf_balance(self):
        if self._decision_floor is None or not auto.find_element("mirror/shop/shop_coins_assets.png", model="clam"):
            return None
        return self._observed_shop_balance()

    @staticmethod
    def _shop_field(box, *, skill_stock=False, empty=""):
        """Read a single field on the existing shop frame, without another capture."""
        scale = cfg.set_win_size / 1440
        roi = tuple(round(v * scale) for v in box)
        if auto.screenshot is None or roi[2] > auto.screenshot.width or roi[3] > auto.screenshot.height:
            return ""
        texts = auto.get_text_from_screenshot(roi)
        if not texts:
            return empty
        # Only a stock read may discard this exact ornament, never a price.
        if skill_stock and texts and len(texts) == 2 and texts[0] == "口":
            texts = texts[1:]
        return str(texts[0]).replace(" ", "").strip() if texts and len(texts) == 1 else ""

    class RestartGame(Exception):
        pass

    @staticmethod
    def _upgrade_balance_after() -> tuple[int, str]:
        """Read only the current side of the header on a visible upgrade panel."""
        if auto.screenshot is None or not auto.find_element("mirror/shop/sort_button_assets.png"):
            return -1, "no_panel"
        if not auto.find_element("mirror/shop/power_up_assets.png"):
            return -1, "no_button"
        value = _upgrade_header(auto.screenshot)[0]
        return value, "unreadable" if value < 0 else "read"

    def _managed_farm(self) -> bool:
        return (self.farm_hard and not self.hollow_farm and not self.endless_rich_shop
                and getattr(getattr(self, "expert_advisor", None), "dual_farm", False) is True
                and type(self._decision_floor) is int and 1 <= self._decision_floor <= 5
                and self._charge_pair() and self.second_system_setting == 1)

    def _farm_plan(self):
        if not self._managed_farm():
            return None
        from module.expert.hard_farm import shop_plan

        return shop_plan(self._decision_floor, self.expert_advisor.owned_gifts, noir=self._noir())

    @staticmethod
    def _posted_shop_balance(visit: dict) -> int | None:
        amount = visit.get("entry")
        for debit in visit.get("debits", []):
            if type(amount) is not int or debit.get("before") != amount or type(debit.get("after")) is not int:
                return None
            if not 0 <= debit["after"] < amount or debit.get("cost") != amount - debit["after"]:
                return None
            amount = debit["after"]
        return amount if type(amount) is int and amount >= 0 else None

    def _late_paid_roll(self, original: Image.Image, first: Image.Image, button: tuple[int, int],
                        before: int, quote: int, deadline: float) -> dict:
        """No more input. Confirm the new shelf and its exact charge on two fresh frames."""
        check = {"state": "ledger", "balances": []}
        ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
        floor = self._decision_floor

        def current_visit() -> dict | None:
            visits = getattr(ledger, "floors", {}).get(floor, {}).get("shops", [])
            if self._decision_floor == floor and visits and visits[-1].get("returned") is False:
                return visits[-1]
            return None

        visit = current_visit()
        if (not visit or visit.get("unconfirmed") != 0 or self._posted_shop_balance(visit) != before
                or type(quote) is not int or not 0 < quote <= before):
            return check
        expected = before - quote
        samples = []
        previous = None
        for step, delay in enumerate((0., .4, .12)):
            check["state"] = "deadline"
            if time.monotonic() + delay >= deadline:
                return check
            if delay:
                auto.sleep(delay)
            shot = auto.take_screenshot() if delay else first
            if current_visit() is not visit:
                check["state"] = "retired"
                return check
            check["state"] = "frame"
            if (shot is None or shot is not auto.screenshot or shot.size != original.size
                    or any(shot is old for old in samples)):
                return check
            samples.append(shot)
            check["state"] = "panel"
            scale = cfg.set_win_size / 1440
            if (shot.size != (round(2560*scale), round(1440*scale))
                    or (step and not _visible_roll_shelf(shot, scale))
                    or not _is_region_enabled_bright(shot, button, 90*scale, 28*scale, p95_threshold=145.)
                    or auto.find_element("mirror/shop/refresh_assets.png") != button):
                return check
            check["state"] = "balance"
            # The initial shot passed _visible_roll_shelf at the call site.
            amount = self._observed_shop_balance()
            check["balances"].append(amount if type(amount) is int and amount >= 0 else None)
            if type(amount) is not int or (amount != expected and (step or amount != before)):
                return check
            if not step:
                continue
            check["state"] = "stock"
            if not _normal_shelf_changed(original, shot, dual=True):
                return check
            # Two different transitions from the old page are not the same new shelf.
            w, h = shot.size
            shelf = np.asarray(shot.crop((round(.42*w), round(.30*h), round(.92*w), round(.72*h)))
                               .convert("L"), dtype=np.int16)
            if previous is not None:
                check["state"] = "moving"
                if any(part.mean() > 2 for part in np.array_split(np.abs(shelf - previous), 2, axis=1)):
                    return check
            previous = shelf
        if current_visit() is not visit:
            check["state"] = "retired"
        elif self._posted_shop_balance(visit) != before or visit.get("unconfirmed") != 0:
            check["state"] = "ledger"
        else:
            check["state"] = "confirmed" if time.monotonic() < deadline else "deadline"
        return check

    def _initial_upgrade_balance(self) -> int | None:
        """Only use a fully reconciled open visit as corroboration, never as the price."""
        if not getattr(self, "_upgrade_context", None) or self._upgrade_context.get("special") is not None:
            return None
        ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
        visits = getattr(ledger, "floors", {}).get(self._decision_floor, {}).get("shops", [])
        if not visits or visits[-1].get("returned") is not False:
            return None
        amount = self._posted_shop_balance(visits[-1])
        if type(amount) is int and 1000 <= amount <= 9999:
            # A zero-cost keyword attempt on an unchanged shelf is not a
            # successful refresh. Only allow the exact same balance on both
            # sides of that attempt. Any uncertain debit still blocks this read.
            visit = visits[-1]
            free = dict(kind="keyword_refresh", before=amount, after=amount, quote=0, shelf_changed=False)
            open_actions = visit.get("unconfirmed_actions", [])
            if (self.endless_rich_shop and not self.farm_hard and self._noir() and not self.shopping_strategy
                    and getattr(self.expert_advisor, "noir_push", False) is True
                    and "翻新的商品" in self.expert_advisor.owned_gifts
                    and self._upgrade_context.get("tier") == 2 and self._upgrade_context.get("system") in (
                        "charge", "tremor", "poise")
                    and visit.get("debits") and not visit.get("upgrade_skip")
                    and type(visit.get("unconfirmed")) is int
                    and (visit["unconfirmed"] == 0 and not open_actions
                         or (visit["unconfirmed"] == 1 and open_actions == [free]
                             and type(open_actions[0]["quote"]) is int and open_actions[0]["shelf_changed"] is False
                             and all(type(open_actions[0][k]) is int for k in ("before", "after"))))):
                return amount
            return None
        if visits[-1].get("unconfirmed") != 0:
            return None
        if type(amount) is int and MIN_ENHANCE_COST <= amount < 100:
            # Limited to a newly selected tier-II inventory card after
            # confirmed spending. Never repeat a prior or pending action.
            if (self._upgrade_context.get("system") == "charge" and self._upgrade_context.get("tier") == 2
                    and self._charge_pair() and self.second_system_setting == 1 and visits[-1].get("debits")):
                return amount
        return amount if type(amount) is int and 100 <= amount <= 999 else None

    def _advance_after_discount(self, before: int, paid: int, cost: int) -> bool:
        """Finish this inventory card only. The caller marks its position and rescans the shelf."""
        selection = getattr(self, "_upgrade_context", None) or {}
        advisor = getattr(self, "expert_advisor", None)
        if (not _discounted_four_digit_step(paid, cost) or self._decision_floor != 15
                or not self.endless_rich_shop or self.farm_hard or self.shopping_strategy or not self._noir()
                or getattr(advisor, "noir_push", False) is not True or "翻新的商品" not in advisor.owned_gifts
                or selection.get("special") is not None or selection.get("tier") != 3
                or selection.get("system") not in ("charge", "tremor", "poise")):
            return False
        ledger = getattr(advisor, "decision_ledger", None)
        visits = getattr(ledger, "floors", {}).get(15, {}).get("shops", [])
        if not visits:
            return False
        visit = visits[-1]
        debits = visit.get("debits") or []
        if (visit.get("returned") is not False or visit.get("unconfirmed") != 0
                or visit.get("unconfirmed_actions") or visit.get("upgrade_skip") or len(debits) < 2):
            return False
        balance = visit.get("entry")
        for step in debits:
            after = step.get("after")
            if (type(balance) is not int or type(after) is not int or not 0 < after < balance
                    or step.get("before") != balance or step.get("cost") != balance-after):
                return False
            balance = after
        return (balance == paid and debits[-1].get("kind") == "enhance"
                and debits[-1]["before"] == before and debits[-1].get("selection") == selection)

    def _check_farm_debit(self, check: _FarmCardCheck) -> bool:
        if self._decision_floor != 5 or not self._managed_farm() or self.shopping_strategy:
            return False
        ledger = getattr(self.expert_advisor, "decision_ledger", None)
        visits = getattr(ledger, "floors", {}).get(5, {}).get("shops", [])
        visit, debit, _ = check
        return bool(visits and visits[-1] is visit and visit.get("returned") is False
                    and visit.get("unconfirmed") == 0 and not visit.get("unconfirmed_actions")
                    and not visit.get("upgrade_skip") and not visit.get("upgrade_blocked")
                    and visit.get("debits") and visit["debits"][-1] is debit
                    and debit.get("kind") == "enhance" and debit.get("cost") == 50
                    and debit.get("selection") == dict(system=self.system, tier=1, special=None)
                    and self._posted_shop_balance(visit) == debit.get("after")
                    and type(debit.get("after")) is int and 100 <= debit["after"] <= 999)

    def _other_farm_card(self, check: _FarmCardCheck, original: list, current: list,
                         before: Image.Image) -> tuple[int, int] | None:
        """Allow one already-visible alternative. Do not scroll past the verified inventory."""
        frame = check.frame
        if (frame is not auto.screenshot or before is frame or before.size != frame.size
                or not self._check_farm_debit(check)
                or not _detail_emblem(self.system, self.second_system_select)):
            return None
        for system, tags in current:
            if system != self.second_system_select or (system, tags) not in original:
                continue
            tag = tags[0]
            target = _upgrade_target(frame, tag, 1.)
            if not target or any(abs(target[0]-x) < 152 and abs(target[1]-y) < 152
                                 for x, y in self.enhance_gifts_list):
                continue
            x, y = target
            # Same 152px tile, same tier and artwork. Do not infer identity after a reorder.
            tile = (x-76, y-76, x+76, y+76)
            if before.crop(tile) != frame.crop(tile):
                return None
            if _upgrade_tier(frame, tag, 1.) == 1:
                return target
        return None

    def _new_farm_panel(self, check: _FarmCardCheck, frame: Image.Image) -> bool:
        return (frame is not check.frame and frame is auto.screenshot and frame.size == (2560, 1440)
                and self._check_farm_debit(check)
                and bool(auto.find_element("mirror/shop/sort_button_assets.png", model="clam"))
                and not auto.find_element("mirror/shop/power_up_confirm_assets.png", model="clam")
                and _detail_emblem(self.second_system_select, self.system))

    def ego_gift_to_power_up(self, *, check: _FarmCardCheck | None = None,
                             deadline: float = 0.) -> bool | _FarmCardCheck:
        """Upgrade the currently selected gift at most twice (0 -> + -> ++), stopping cleanly on ++/dimmed/low Cost."""
        auto.model = "clam"
        scale = cfg.set_win_size / 1440
        verified_balance = None
        paid_here = False
        # Fusion may have finished both cores since the purchases. Re-evaluate
        # before this card, and compare each step against its own current quote.
        reserve = 0
        selection = getattr(self, "_upgrade_context", None) or {}
        advisor = getattr(self, "expert_advisor", None)
        # After moving to another card, require the newly selected panel
        # to quote against the last posted four-digit balance. Never carry its price.
        if (self.endless_rich_shop and self._decision_floor == 15 and self._noir()
                and getattr(advisor, "noir_push", False) is True):
            book = getattr(advisor, "decision_ledger", None)
            visits = getattr(book, "floors", {}).get(15, {}).get("shops", [])
            if visits and visits[-1].get("returned") is False and visits[-1].get("debits"):
                prior = visits[-1]["debits"][-1]
                if (prior.get("kind") == "enhance" and type(prior.get("after")) is int
                        and _discounted_four_digit_step(prior["after"], prior.get("cost"))):
                    verified_balance = prior["after"]
        if (self.endless_rich_shop and not self.farm_hard and not self.shopping_strategy and self._noir()
                and not selection.get("special") and selection.get("tier") in (1, 2)
                and getattr(advisor, "noir_push", False) is True):
            reserve = advisor.upgrade_route_reserve(self._decision_floor)
        if check is not None:
            if time.monotonic() >= deadline or not self._check_farm_debit(check):
                return False
            verified_balance = check.debit["after"]
        paid_frame = None
        paid_visit = None
        for pass_index in range(1 if check else 2):
            first = auto.take_screenshot()
            if first is None:
                continue
            if _is_selected_gift_maxed():
                return True

            if check is not None:
                if not self._new_farm_panel(check, first):
                    return False
                fresh_balance, fresh_price = _upgrade_header(first)
                if fresh_balance != verified_balance or type(fresh_price) is not int or not 0 < fresh_price <= fresh_balance:
                    return False

            btn_pos = None
            for _attempt in range(2):
                btn_pos = auto.find_element("mirror/shop/power_up_assets.png", take_screenshot=True)
                if btn_pos:
                    break
                auto.sleep(0.25)
            if not btn_pos:
                return True
            if not _is_region_enabled_bright(auto.screenshot, btn_pos, 90 * scale, 28 * scale, p95_threshold=145.0):
                return True

            if check is not None and (auto.screenshot is first or not self._new_farm_panel(check, auto.screenshot)):
                return False
            upgrade_panel = auto.find_element("mirror/shop/sort_button_assets.png")
            if verified_balance is not None and (not upgrade_panel or auto.find_element(
                    "mirror/shop/power_up_confirm_assets.png", model="clam")):
                # The previous dialog can reappear on the existing button frame.
                # No new request is safe until a different selection starts.
                return False
            managed = self.endless_rich_shop or self._managed_farm()
            ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
            if upgrade_panel:
                initial = None
                if (managed and pass_index == 0 and self._decision_floor is not None
                        and getattr(first, "size", None) == (2560, 1440) and scale == 1. and first is not auto.screenshot):
                    if verified_balance is None and auto.find_element("mirror/shop/power_up_confirm_assets.png"):
                        return False
                    known = self._initial_upgrade_balance()
                    if known is not None:
                        initial = (first, known)
                cur_cost, expected = (_upgrade_header(auto.screenshot, initial=initial) if initial
                                      else _upgrade_header(auto.screenshot))
                observed_balance, observed_quote = cur_cost, expected
                if initial and initial[1] >= 1000 and (cur_cost != initial[1] or expected is None):
                    # A missing separator can leave a plausible-looking preview
                    # alone. Never promote it to an affordable current balance.
                    cur_cost, expected = -1, None
            else:
                cur_cost, expected = self._read_cost_quiet(report_health=False), None
            if check is not None and (cur_cost, expected) != (fresh_balance, fresh_price):
                return False
            if verified_balance is not None and (cur_cost != verified_balance or expected is None):
                # A skipped quote is not a debit attempt. Never authorize this upgrade
                # using the previous preview, and never count a reused frame twice.
                if managed and callable(getattr(ledger, "record", None)) and self._decision_floor is not None:
                    pair = [("initial", first)] if first is not auto.screenshot else []
                    pair.append(("button", auto.screenshot))
                    ledger.record(self._decision_floor, "upgrade_followup", verified=verified_balance,
                                  read=observed_balance, quote=observed_quote, same_gift=paid_here,
                                  selection=getattr(self, "_upgrade_context", None), samples=pair)
                log.warning(f"{'第二次' if paid_here else '下一件饰品的'}强化未提交，上次扣款后剩余 {verified_balance}，"
                            f"当前读数 {observed_balance if observed_balance >= 0 else '未知'}，"
                            f"本次报价 {observed_quote or '未知'}")
                if (paid_here and paid_visit and paid_visit.get("debits") and cur_cost == verified_balance
                        and expected is None and paid_frame is not None
                        and paid_frame is not first and paid_frame is not auto.screenshot
                        and selection == dict(system=self.system, tier=1, special=None)
                        and _single_upgrade_strip(first, auto.screenshot)):
                    option = _FarmCardCheck(paid_visit, paid_visit["debits"][-1], auto.screenshot)
                    if self._check_farm_debit(option):
                        return option
                return False
            if (managed and upgrade_panel and callable(getattr(ledger, "record", None)) and self._decision_floor is not None
                    and (cur_cost < 0 or (self._managed_farm() and expected is None))):
                ledger.record(self._decision_floor, "upgrade_skip", reason="balance" if cur_cost < 0 else "quote",
                              selection=getattr(self, "_upgrade_context", None),
                              samples=[("initial", first), ("button", auto.screenshot)])
            if cur_cost < 0 and (managed or upgrade_panel):
                log.warning("强化页余额不明，停止本轮强化")
                return False
            if reserve and (not upgrade_panel or type(expected) is not int or not 0 < expected <= cur_cost):
                log.info("复刻材料预留期间未核实强化报价，未提交强化")
                return False
            if reserve and cur_cost >= reserve > cur_cost - expected:
                ledger.record(self._decision_floor, "upgrade_reserve", before=cur_cost, quote=expected, reserve=reserve)
                log.info(f"为复刻材料预留 {reserve}，停止低阶强化，余额 {cur_cost}，本次报价 {expected}")
                return False
            if self._managed_farm() and (not upgrade_panel or type(expected) is not int or not 0 < expected <= cur_cost):
                log.warning("本次强化扣费未核实，未提交操作")
                return False
            if _is_button_unaffordable(
                auto.screenshot,
                btn_pos,
                scale,
                remaining_money=cur_cost if cur_cost >= 0 else None,
                min_cost=MIN_ENHANCE_COST,
                max_cost=600,
            ):
                if 0 <= cur_cost < MIN_ENHANCE_COST:
                    return False
                return True

            # References only. The ledger crops them only for an unreconciled charge.
            samples = [("quote", auto.screenshot)] if expected is not None else []

            def blocked(reason: str) -> bool:
                if self._decision_floor is not None and callable(getattr(ledger, "record", None)):
                    ledger.record(self._decision_floor, "upgrade_blocked", reason=reason,
                                  before=cur_cost, quote=expected)
                log.warning(f"强化确认未提交，停止本次强化：{reason}")
                return False

            if check is not None and (time.monotonic() >= deadline or not self._check_farm_debit(check)):
                return False
            if check is None and self._managed_farm() and self._decision_floor == 5:
                shops = getattr(ledger, "floors", {}).get(5, {}).get("shops", [])
                if shops and not shops[-1].get("upgrade_followup"):
                    paid_visit = shops[-1]
            pressed = auto.mouse_click(btn_pos[0], btn_pos[1])
            if managed and pressed is False:
                return blocked("button_refused")
            auto.mouse_to_blank()
            auto.sleep(0.35)

            confirm_pos = None
            for _poll in range(2):
                confirm_pos = auto.find_element("mirror/shop/power_up_confirm_assets.png", take_screenshot=True)
                if confirm_pos:
                    break
                auto.sleep(0.25)
            if not confirm_pos:
                # The first input might still open a delayed dialog over the next card.
                return blocked("confirm_missing") if managed else True

            pressed = auto.mouse_click(confirm_pos[0], confirm_pos[1])
            if managed and pressed is False:
                return blocked("confirm_refused")

            def unresolved(reason: str) -> None:
                if managed:
                    self._record_debit("enhance", cur_cost, None, quote=expected,
                                       upgrade_samples=[*samples, (reason, auto.screenshot)])
                    log.warning(f"强化确认后缺少扣款回执，余额 {cur_cost}，报价 {expected}，状态 {reason}")

            still_open = True
            for _wait in range(5):
                auto.sleep(0.3)
                if not auto.find_element("mirror/shop/power_up_confirm_assets.png", take_screenshot=True):
                    still_open = False
                    break
            if still_open:
                unresolved("still_open")
                auto.mouse_click_blank()
                if hasattr(auto, "key_press"):
                    try:
                        auto.key_press("escape")
                    except Exception:
                        pass
                auto.sleep(0.25)
                if retry() is False:
                    raise self.RestartGame()
                return False

            auto.sleep(0.4)
            if retry() is False:
                unresolved("interrupted")
                raise self.RestartGame()
            if expected is None:
                after_cost = self._read_cost_quiet(report_health=False)
            else:
                after_cost, reason = self._upgrade_balance_after()
                samples.append((reason, auto.screenshot))
                if (self.endless_rich_shop or self._managed_farm()) and after_cost < 0:
                    # A transition can hide the post-purchase balance. Read
                    # one more frame, never re-submit or replace a conflicting read.
                    previous = auto.screenshot
                    fresh = auto.take_screenshot()
                    if fresh is None or fresh is previous or fresh is not auto.screenshot:
                        samples.append(("no_fresh_frame", None))
                    elif auto.find_element("mirror/shop/power_up_confirm_assets.png"):
                        samples.append(("confirm", fresh))
                    else:
                        after_cost, reason = self._upgrade_balance_after()
                        samples.append((reason, fresh))
                        if after_cost == cur_cost - expected:
                            log.info("强化扣款已在下一帧核实，未重复提交")
            if self.endless_rich_shop or self._managed_farm():
                if after_cost < 0 and (paid := _delayed_upgrade_receipt(samples, cur_cost, expected)) is not None:
                    self._record_debit("enhance", cur_cost, paid, quote=expected)
                    log.info(f"强化扣款双帧核实，剩余 {paid}，不据此再次强化")
                    return pass_index == 0 and self._advance_after_discount(cur_cost, paid, expected)
                self._record_debit("enhance", cur_cost, after_cost, quote=expected, upgrade_samples=samples)
                if after_cost < 0 or after_cost >= cur_cost or (expected is not None and cur_cost - after_cost != expected):
                    log.warning("强化后未确认扣款，停止重复操作")
                    return False
                if expected is not None:
                    verified_balance = after_cost
                    paid_here = True
                    paid_frame = auto.screenshot
                log.info(f"饰品强化已扣款 {cur_cost - after_cost}，剩余 {after_cost}")
            if 0 <= after_cost < MIN_ENHANCE_COST:
                return False
        return True

    def _discard_templates(self) -> list[str]:
        return [name for name in must_be_abandoned if not (self.hollow_farm and "grand_welcome" in name)]

    def _protected_templates(self) -> list[str]:
        if not self.hollow_farm:
            return []
        return [name for name in must_be_abandoned if "grand_welcome" in name]

    @staticmethod
    def _submit_keyword_refresh(keyword: str) -> bool:
        """A delayed dialog transition is not permission to submit a new refresh."""
        option = f"mirror/shop/keyword/keyword_{keyword}.png"
        confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
        if not auto.click_element(option, take_screenshot=True):
            auto.sleep(0.4)
            if not auto.click_element(option, take_screenshot=True):
                return False
        auto.sleep(0.4)
        if auto.click_element(confirm, take_screenshot=True):
            return True
        # No confirmation was sent. A second read can catch a fading-in checkmark.
        auto.sleep(0.4)
        return bool(auto.find_element(confirm, take_screenshot=True) and auto.click_element(confirm))

    def buy_gifts(self):
        scale = cfg.set_win_size / 1440
        farm = self._farm_plan()

        def sort_points(points, threshold=40):
            """Sort detected shelf coordinates row-major and deduplicate close matches."""
            ordered = sorted(points, key=lambda p: (int(p[1] // threshold), int(p[0])))
            deduped = []
            for p in ordered:
                if not any(abs(p[0] - q[0]) <= 40 * scale and abs(p[1] - q[1]) <= 40 * scale for q in deduped):
                    deduped.append([p[0], p[1]])
            return deduped

        advisor = getattr(self, "expert_advisor", None)
        tac = advisor.get_tactical_params() if (advisor is not None and hasattr(advisor, "get_tactical_params")) else {}
        min_buy_cost = int(tac.get("min_shop_buy_cost", MIN_GIFT_PURCHASE_COST) or MIN_GIFT_PURCHASE_COST)
        min_refresh_reserve = int(tac.get("min_shop_refresh_reserve", MIN_BUY_AFTER_REFRESH) or MIN_BUY_AFTER_REFRESH)

        final_shop = (self._decision_floor == 15 and self.endless_rich_shop and self._charge_pair()
                      and not self.shopping_strategy and not farm and advisor is not None)
        saved_for_route = 0
        rerun_parts = {}
        if self.endless_rich_shop and self._noir() and not self.shopping_strategy and advisor:
            from module.expert.noir_route import route_reserve, special_materials

            observed = getattr(advisor, "owned_gifts", None) or []
            pack = getattr(advisor, "confirmed_pack", None)
            saved_for_route = route_reserve(self._decision_floor, pack, observed)
            rerun_parts = special_materials(self._decision_floor, pack, observed)
            min_refresh_reserve = max(min_refresh_reserve, saved_for_route)

        visited_slots: list[tuple[float, float]] = []
        declined_tiers: set[str] = set()
        unresolved_parts: set[str] = set()
        budget = {"cost": -1, "broke": False}

        def _sync_budget(*, after_purchase=False) -> int:
            if budget["broke"]:
                return budget["cost"]
            # A modal or a shelf refresh can hide the balance. Never reuse a
            # pre-purchase amount, even if the last confirmed balance was high.
            cost_val = -1
            for attempt in range(2):
                if attempt:
                    auto.sleep(0.4)
                if (attempt or after_purchase) and auto.take_screenshot() is None:
                    continue
                if after_purchase and self._decision_floor is not None and not auto.find_element(
                    "mirror/shop/shop_coins_assets.png", model="clam"
                ):
                    continue
                cost_val = self._get_cost()
                if cost_val >= 0:
                    break
            budget["cost"] = cost_val
            budget["broke"] = cost_val < min_buy_cost
            if cost_val < 0:
                log.warning("未能确认当前经费，停止本轮购买与刷新")
            return cost_val

        def _can_afford_buying() -> bool:
            return not budget["broke"] and budget["cost"] >= min_buy_cost

        shelf_frame = None

        def _find_on_shelf(target, **kwargs):
            """Share a color frame across misses only. A hit may lead to input."""
            nonlocal shelf_frame
            if shelf_frame is None or auto.screenshot is not shelf_frame:
                shelf_frame = auto.take_screenshot(gray=False)
                if shelf_frame is None:
                    budget.update(cost=-1, broke=True)
                    return None
            match = auto.find_element(target, **kwargs)
            if match:
                shelf_frame = None
            return match

        def _slot_visited(pos) -> bool:
            return any(abs(pos[0] - vx) <= 90 * scale and abs(pos[1] - vy) <= 90 * scale for vx, vy in visited_slots)

        def _mark_visited(pos) -> None:
            visited_slots.append((float(pos[0]), float(pos[1])))

        def _card_too_expensive(pos, *, tier_badge=False) -> bool:
            if not (0 <= budget["cost"] and auto.screenshot is not None):
                return False
            px, py = float(pos[0]), float(pos[1])
            if tier_badge:
                # Tier tags sit above the icon. Otherwise the price check
                # includes the red artwork and bleed badge of the gift itself.
                px += 39 * scale
                py += 78 * scale
            price_roi = (
                int(round(px - 95 * scale)),
                int(round(py + 35 * scale)),
                int(round(px + 95 * scale)),
                int(round(py + 145 * scale)),
            )
            if _has_red_cost_text(auto.screenshot, price_roi):
                return True
            price = _extract_first_int_from_roi(auto.screenshot, price_roi, min_value=50, max_value=999)
            return price is not None and budget["cost"] < price

        selection_count = 0
        paid_shelf = None

        def _same_shelf_slots(points: list, template: str, threshold: float, reserve: int) -> Iterator:
            """Keep the initial candidate set. Recheck pending hits after leaving a purchase panel."""
            if not (self._decision_floor is not None and self.endless_rich_shop and self._charge_pair()):
                yield from points
                return
            checked = selection_count
            remaining = points
            for point in points:
                if not _can_afford_buying() or budget["cost"] < reserve or _slot_visited(point):
                    continue
                if checked != selection_count:
                    # A cancelled panel can still be auto.screenshot. Reuse only
                    # the returned shelf whose post-purchase balance was read.
                    previous = auto.screenshot
                    if previous is None or previous is not paid_shelf:
                        current = auto.take_screenshot(gray=False)
                        if (current is None or current is previous or current is not auto.screenshot
                                or not auto.find_element("mirror/shop/shop_coins_assets.png", model="clam")):
                            budget.update(cost=-1, broke=True)
                            return
                    if (auto.find_element("mirror/shop/purchase_assets.png", model="clam")
                            or auto.find_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png", model="clam")):
                        budget.update(cost=-1, broke=True)
                        return
                    hits = auto.find_element(template, find_type="image_with_multiple_targets", threshold=threshold)
                    if not hits:
                        return
                    remaining = [hits] if isinstance(hits, tuple) else hits
                    checked = selection_count
                # Match only the original badge, allowing minor template jitter,
                # not the next row or a card moved by a page transition.
                matches = [q for q in remaining if abs(q[0] - point[0]) <= 4 * scale
                           and abs(q[1] - point[1]) <= 4 * scale]
                if len(matches) == 1:
                    yield matches[0]

        def _attempt_purchase_selected(
            candidate, source: str, *, system: str | None = None, need_retry: bool = False, reserve: int = 0,
            exact_name: str = "",
        ) -> bool:
            nonlocal selection_count, paid_shelf
            selection_count += 1
            paid_shelf = None
            # One post-selection frame for the filter and quote. The purchase
            # and balance checks each still take their own fresh frame.
            shelf = auto.screenshot
            purchase_pos = auto.find_element("mirror/shop/purchase_assets.png", take_screenshot=True)
            if not purchase_pos and self._decision_floor is not None:
                first = auto.screenshot
                purchase_pos = auto.find_element("mirror/shop/purchase_assets.png", take_screenshot=True)
                if not purchase_pos:
                    ledger = getattr(advisor, "decision_ledger", None)
                    if ledger is not None:
                        ledger.record(self._decision_floor, "missing_panel", before=budget["cost"],
                                      source=source, candidate=candidate, shelf=shelf, first=first, second=auto.screenshot)
                    budget.update(cost=-1, broke=True)
                    log.warning(f"两帧未确认购买页，停止本轮购买和刷新：{source} {system} {candidate}，余额 {budget['cost']}")
                    return False

            def decline(reason: str, *, sync=False) -> bool:
                log.info(f"饰品未提交：{reason}，{exact_name or candidate}，来源 {source}，余额 {budget['cost']}，预留 {reserve}")
                auto.mouse_click_blank(times=1)
                auto.sleep(.25 if sync else .3)
                if sync:
                    _sync_budget()
                return False

            if system is None and (self.system == "bleed" or (self.second_system and self.second_system_select == "bleed")):
                system = "bleed"
            # Require the named ingredient or apply the optional purchase filter.
            optional = farm and not exact_name and (source == "tier" or (
                self._decision_floor >= 4 and source == "keyword"))
            if final_shop and not exact_name:
                from module.expert.noir_route import final_purchase

                exact_name = _purchase_title(auto.screenshot, purchase_pos, minimum_score=.97)
                if not final_purchase(exact_name, source, system, noir=self._noir()):
                    if exact_name and source == "tier":
                        declined_tiers.add(exact_name)
                    return decline("末层用途筛选" if exact_name else "末层名称未核实")
                if not self.do_not_enhance and source != "priority":
                    reserve = max(reserve, MIN_BUY_AFTER_REFRESH)
            if optional:
                from module.expert.hard_farm import optional_purchase

                exact_name = _purchase_title(auto.screenshot, purchase_pos, minimum_score=.97)
                if not optional_purchase(exact_name, source, system):
                    return decline("困五用途筛选" if exact_name else "困五名称未核实")
                if not self.do_not_enhance:
                    reserve = max(reserve, MIN_BUY_AFTER_REFRESH)
            quote = _recipe_price(purchase_pos, scale) if exact_name else None
            part = (source == "keyword" and exact_name in {"护腕", "宝石振子", "锈蚀的指针", "银色的表壳"}
                    and endless_rich and self._noir() and not farm and scale == 1
                    and getattr(advisor, "noir_push", False) is True)
            aid = (final_shop and source == "priority" and exact_name == "采血包" and quote is None
                   and self._noir() and getattr(advisor, "noir_push", False) is True and scale == 1)
            part_preview = part and quote is None
            if aid or part_preview:
                quote = reserve_price(ocr, shelf, auto.screenshot, candidate, source, purchase_pos,
                                      budget["cost"], reserve, exact_name)
            if exact_name and not optional and not _same_recipe_offer(auto.screenshot, purchase_pos, exact_name):
                if part:
                    unresolved_parts.add(exact_name)
                return decline("弹窗品名与目标不符或置信度不足")
            if exact_name and (quote is None or (optional and quote < MIN_GIFT_PURCHASE_COST)):
                if part:
                    unresolved_parts.add(exact_name)
                return decline("报价未核实或低于购买下限")
            if not exact_name and _blocked_purchase(system, button=purchase_pos):
                return decline("禁购饰品")
            if saved_for_route and not exact_name and source != "priority":
                reserve = max(reserve, saved_for_route)
            # In a rich shop the button can say only "购买". Reconcile the shelf
            # with the preview instead of treating every ambiguous item as 999.
            preview = (not exact_name and source in ("keyword", "tier") and not farm and not self.shopping_strategy
                       and self.endless_rich_shop and self._noir() and getattr(advisor, "noir_push", False) is True
                       and self._decision_floor in range(10, 15) and scale == 1 and reserve == INFINITY_UPGRADE_RESERVE
                       and reserve < budget["cost"] < reserve + 999 and _recipe_price(purchase_pos, scale) is None)
            if preview:
                exact_name = _purchase_title(auto.screenshot, purchase_pos, minimum_score=.97)
                quote = reserve_price(ocr, shelf, auto.screenshot, candidate, source, purchase_pos,
                                      budget["cost"], reserve, exact_name)
                if quote is None:
                    return decline("未核实货架单价、预算及结余", sync=True)
            if _is_button_unaffordable(
                auto.screenshot,
                purchase_pos,
                scale,
                remaining_money=budget["cost"] if budget["cost"] >= 0 else None,
                min_cost=50,
                max_cost=999,
                reserve_after=reserve,
                quoted_cost=quote,
                protect_reserve=bool(exact_name or ((farm or saved_for_route) and reserve)),
            ):
                return decline("预算或购买按钮未通过复核", sync=True)
            if exact_name:
                panel = auto.screenshot
                fresh = auto.find_element("mirror/shop/purchase_assets.png", take_screenshot=True)
                valid = (fresh == purchase_pos and _same_recipe_offer(auto.screenshot, fresh, exact_name))
                if valid and (preview or aid or part_preview):
                    valid = (auto.screenshot is not panel
                             and reserve_price(ocr, shelf, auto.screenshot, candidate, source, fresh,
                                               budget["cost"], reserve, exact_name) == quote
                             and not _is_button_unaffordable(auto.screenshot, fresh, scale, budget["cost"],
                                                             reserve_after=reserve, quoted_cost=quote))
                elif valid:
                    valid = _recipe_price(fresh, scale) == quote
                if not valid:
                    budget.update(cost=-1, broke=True)
                    log.warning("饰品报价或画面发生变化，未提交购买")
                    return False
                auto.mouse_action_with_pos(fresh, offset=False)
                submitted = True
            else:
                submitted = auto.click_element("mirror/shop/purchase_assets.png", take_screenshot=True)
            if submitted:
                submitted_frame = auto.screenshot
                selected_name = exact_name or (_purchase_title(auto.screenshot, purchase_pos) if advisor is not None else "")
                auto.sleep(0.55)
                if need_retry and retry() is False:
                    raise self.RestartGame()
                confirmed = auto.click_element(
                    "mirror/road_in_mir/ego_gift_get_confirm_assets.png",
                    take_screenshot=True,
                )
                receipt_frame = auto.screenshot if confirmed else None
                if confirmed and not selected_name and advisor is not None:
                    selected_name = _fusion_receipt_name(auto.screenshot) or ""
                auto.mouse_click_blank(times=1)
                before = budget["cost"]
                after = _sync_budget(after_purchase=True)
                if exact_name and before - after != quote:
                    self._record_debit("purchase", before, None, exact_name)
                    budget.update(cost=-1, broke=True)
                    log.warning("饰品扣费与报价不符，未登记获得，停止本次购买和刷新")
                    return False
                frames = None
                if (not selected_name and 0 <= after < before and self._decision_floor is not None
                        and self.endless_rich_shop and self._charge_pair() and advisor is not None):
                    selected_name = _paired_purchase_name(submitted_frame, receipt_frame, purchase_pos)
                    if not selected_name:
                        frames = (submitted_frame, receipt_frame)
                self._record_debit("purchase", before, after, selected_name, purchase_frames=frames)
                if 0 <= after < before:
                    unresolved_parts.discard(selected_name)
                    paid_shelf = auto.screenshot
                    log.info(f"饰品购买已扣款 {before - after}，剩余 {after}，饰品={selected_name or '未识别'}")
                    if selected_name and advisor is not None and hasattr(advisor, "record_acquired_gift"):
                        advisor.record_acquired_gift(selected_name, source="shop")
                    return True
                return False
            if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png", take_screenshot=True):
                auto.sleep(0.3)
            auto.mouse_click_blank(times=1)
            auto.sleep(0.3)
            _sync_budget()
            return False

        def _prioritize_charge_part(points: list, system_name: str) -> str:
            # No new search or refresh. Use only fully visible nameplates on
            # this shelf; do not preempt the watch or servomotor route.
            if (system_name != "charge" or len(points) < 2 or not endless_rich or self.farm_hard
                    or not self._noir() or scale != 1 or self.shopping_strategy or any(rerun_parts.values())
                    or getattr(advisor, "noir_push", False) is not True
                    or type(self._decision_floor) is not int or not 1 <= self._decision_floor <= 15):
                return ""
            from module.expert.gift_routes import noir_charge_finisher

            target = noir_charge_finisher(advisor.owned_gifts)
            if not target:
                return ""
            hits = [i for i, point in enumerate(points) if not _slot_visited(point)
                    and _shelf_recipe_name(auto.screenshot, point, scale, {target}) == target]
            if len(hits) != 1 or hits[0] == 0:
                return ""
            points.insert(0, points.pop(hits[0]))
            return target

        def _buy_system_gifts(system_name: str, *, min_reserve: int | None = None) -> None:
            if not _can_afford_buying():
                return
            if min_reserve is not None and 0 <= budget["cost"] < min_reserve:
                return
            template = f"mirror/shop/enhance_gifts/shop_{system_name}.png"
            system_gift = _find_on_shelf(
                template,
                find_type="image_with_multiple_targets",
                threshold=0.85,
            )
            if not system_gift:
                return
            points = sort_points(system_gift)
            priority = _prioritize_charge_part(points, system_name)
            for gift in _same_shelf_slots(points, template, .85, min_reserve or 0):
                if not _can_afford_buying():
                    return
                if min_reserve is not None and 0 <= budget["cost"] < min_reserve:
                    return
                if _slot_visited(gift) or _is_shop_slot_purchased(auto.screenshot, gift, scale) or _card_too_expensive(gift):
                    _mark_visited(gift)
                    continue
                _mark_visited(gift)
                exact = priority if gift == points[0] else ""
                reserve = min_reserve or 0
                if exact:
                    final_reserve = MIN_BUY_AFTER_REFRESH if final_shop and not self.do_not_enhance else 0
                    reserve = max(reserve, saved_for_route, final_reserve)
                center = (keyword_card_center(auto.screenshot, gift)
                          if self.endless_rich_shop and self._noir() and not exact and self._decision_floor else None)
                auto.mouse_action_with_pos(center or (gift[0], gift[1]), offset=not (center or exact))
                auto.sleep(0.55)
                _attempt_purchase_selected(gift, "keyword", system=system_name, reserve=reserve, exact_name=exact)

        def _buy_last_parts(*, special=False):
            if not (farm or (endless_rich and self._noir())) or scale != 1 or self.shopping_strategy:
                return
            from module.expert.gift_routes import material_targets

            observed = getattr(advisor, "owned_gifts", None) or []
            targets = rerun_parts if special else material_targets(
                observed, noir=self._noir(), farm=bool(farm), finishing_only=True)
            for keyword, names in targets.items():
                if not names or not _can_afford_buying():
                    continue
                hits = _find_on_shelf(f"mirror/shop/enhance_gifts/shop_{keyword}.png",
                                      find_type="image_with_multiple_targets", threshold=.85)
                if not hits:
                    continue
                for pos in sort_points([hits] if isinstance(hits, tuple) else hits):
                    if _slot_visited(pos):
                        continue
                    name = _shelf_recipe_name(auto.screenshot, pos, scale, names)
                    if not name or _is_shop_slot_purchased(auto.screenshot, pos, scale) or _card_too_expensive(pos):
                        continue
                    _mark_visited(pos)
                    auto.mouse_action_with_pos(tuple(pos), offset=False)
                    auto.sleep(.55)
                    if _attempt_purchase_selected(pos, "keyword", system=keyword, exact_name=name) and special:
                        names.discard(name)
                    break  # Never reuse the other coordinates from a changed panel.

        def _buy_team_gifts() -> None:
            if dual_order:
                for keyword in dual_order:
                    _buy_system_gifts(keyword)
                return
            if not self.shopping_strategy or self.shopping_strategy_select in (2, 4, 5):
                _buy_system_gifts(self.system)
            if self.second_system and self.second_system_action[1]:
                if self.second_system_setting == 1 or (self.second_system_setting == 0 and self.fuse_IV):
                    _buy_system_gifts(self.second_system_select)

        def _buy_visible_shelf(rich_floor: bool = False, super_rich: bool = False, ultra_rich: bool = False) -> None:
            nonlocal shelf_frame
            shelf_frame = None
            if not _can_afford_buying():
                return
            # Each purchase invalidates the shelf. Re-read at most once for the mate.
            if rerun_parts:
                for _ in range(2):
                    before = sum(map(len, rerun_parts.values()))
                    _buy_last_parts(special=True)
                    if not _can_afford_buying() or sum(map(len, rerun_parts.values())) >= before:
                        break
            if self.shopping_strategy is False or (
                self.shopping_strategy and self.shopping_strategy_select in (0, 1, 5)
            ):
                log.debug("开始购买必买项")
                for commodity in must_purchase:
                    if not _can_afford_buying():
                        return
                    pos = _find_on_shelf(commodity, threshold=0.85)
                    if not pos:
                        continue
                    if _slot_visited(pos) or _is_shop_slot_purchased(auto.screenshot, pos, scale) or _card_too_expensive(pos):
                        _mark_visited(pos)
                        continue
                    _mark_visited(pos)
                    auto.mouse_click(pos[0], pos[1])
                    auto.sleep(0.45)
                    _attempt_purchase_selected(pos, "priority")

            if not _can_afford_buying():
                return
            # Keep must-buys first. The no-refresh trial has only this shelf
            # to find poise and sinking before generic fusion fodder.
            if endless_rich or hollow or farm:
                _buy_last_parts()
                if saved_for_route and budget["cost"] < saved_for_route + min_buy_cost:
                    return
                _buy_team_gifts()
            # Off-keyword tier badges do not justify spending the last upgrade budget.
            reserve = max(saved_for_route, upgrade_reserve, MIN_BUY_AFTER_REFRESH if farm and not self.do_not_enhance else 0)
            if not (farm and self._decision_floor >= 4) and (self.fuse_aggressive_switch or rich_floor):
                log.debug("开始购买高阶/强化素材")
                if self.shopping_strategy is False or (
                    self.shopping_strategy and self.shopping_strategy_select in (1, 3, 4)
                ):
                    for tier_tmpl in ("mirror/shop/level_IV_to_buy.png", "mirror/shop/level_III_to_buy.png"):
                        if not _can_afford_buying():
                            return
                        tier_matches = _find_on_shelf(
                            tier_tmpl,
                            find_type="image_with_multiple_targets",
                            threshold=0.82,
                        )
                        if not tier_matches:
                            continue
                        if isinstance(tier_matches, tuple):
                            tier_matches = [tier_matches]
                        tier_limit = 6 if ultra_rich else 3
                        points = sort_points(list(tier_matches))[:tier_limit]
                        for t_pos in _same_shelf_slots(points, tier_tmpl, .82, reserve + min_buy_cost):
                            if not _can_afford_buying():
                                return
                            if budget["cost"] < reserve + min_buy_cost:
                                break
                            if (
                                _slot_visited(t_pos)
                                or _is_shop_slot_purchased(auto.screenshot, t_pos, scale)
                                or _card_too_expensive(t_pos, tier_badge=True)
                            ):
                                _mark_visited(t_pos)
                                continue
                            _mark_visited(t_pos)
                            badge = t_pos[0] + 84, t_pos[1] + 80
                            if declined_tiers and _shelf_recipe_name(auto.screenshot, badge, scale, declined_tiers):
                                continue
                            auto.mouse_click(t_pos[0], t_pos[1])
                            auto.sleep(0.55)
                            _attempt_purchase_selected(t_pos, "tier", need_retry=True, reserve=reserve)

            if not (endless_rich or hollow or farm):
                _buy_team_gifts()

            if farm or final_shop:
                return

            if (
                rich_floor
                and not super_rich
                and self.second_system
                and (
                    self.shopping_strategy is False
                    or (self.shopping_strategy and self.shopping_strategy_select in (2, 4, 5))
                )
            ):
                if (
                    "poise" not in self.shop_sell_list
                    and "poise" != self.system
                    and "poise" != self.second_system_select
                ):
                    _buy_system_gifts("poise", min_reserve=reserve)

            if super_rich and (
                self.shopping_strategy is False
                or (self.shopping_strategy and self.shopping_strategy_select in (2, 4, 5))
            ):
                for syn_sys in ("poise", "tremor", "slash"):
                    if (
                        syn_sys not in self.shop_sell_list
                        and syn_sys != self.system
                        and (not self.second_system or syn_sys != self.second_system_select)
                    ):
                        _buy_system_gifts(syn_sys, min_reserve=reserve)

            # 15 牢高经费（>=2500）且开启激进合成时：采购其余体系低级饰品作合成狗粮，并保留 1500 经费给后续强化/治疗
            if (
                ultra_rich
                and bool(getattr(self, "endless_rich_shop", False))
                and self.fuse_aggressive_switch
                and (
                    self.shopping_strategy is False
                    or (self.shopping_strategy and self.shopping_strategy_select in (2, 4, 5))
                )
            ):
                fodder_reserve = INFINITY_UPGRADE_RESERVE
                for fodder_sys in ("burn", "rupture", "sinking", "charge", "pierce", "blunt"):
                    if fodder_sys == self.system or (self.second_system and fodder_sys == self.second_system_select):
                        continue
                    _buy_system_gifts(fodder_sys, min_reserve=fodder_reserve)

        log.debug("开始执行饰品购买模块")
        keyword_refresh_count = 0
        normal_refresh_count = 0
        keyword_refresh_exhausted = False
        normal_refresh_exhausted = False
        eff_kw_max = self.max_keyword_refresh
        eff_norm_max = self.max_normal_refresh
        endless_rich = bool(getattr(self, "endless_rich_shop", False))
        hollow = (self.hollow_farm and self.farm_hard and self.system == "poise" and self.second_system
                  and self.second_system_select == "sinking" and self.second_system_setting == 1
                  and self.second_system_action[1] and not self.shopping_strategy)
        dual_order = None
        roll_order = None
        if ((endless_rich or farm or (self.farm_hard and self._noir())) and self._charge_pair()
                and self.second_system_setting == 1 and self.second_system_action[1] and not self.shopping_strategy):
            from module.expert.gift_routes import confirmed_keyword_roll, keyword_order, refresh_order

            # Freeze the order for this visit so alternation cannot refresh the same keyword twice.
            observed = getattr(advisor, "owned_gifts", None) or []
            dual_order = keyword_order(observed, noir=self._noir())
            ledger = getattr(advisor, "decision_ledger", None)
            roll_order = refresh_order(observed, self._decision_floor, getattr(ledger, "last_keyword_target", None),
                                       noir=self._noir())
            if endless_rich and self._noir():
                from module.expert.gift_routes import special_keyword

                selected = getattr(advisor, "confirmed_pack", None)
                if selected and selected[0] == self._decision_floor:
                    primary = special_keyword(selected[1], observed)
                    if primary and primary in dual_order:
                        dual_order = (primary, next(k for k in dual_order if k != primary))
                        roll_order = dual_order
        upgrade_reserve = 0
        max_outer_passes = 16 if endless_rich else 10
        outer_passes = 0
        shop_deadline = time.monotonic() + (150.0 if endless_rich else 90.0)
        while outer_passes < max_outer_passes and time.monotonic() < shop_deadline:
            outer_passes += 1
            advisor_hb = getattr(self, "expert_advisor", None)
            pb_handler = getattr(advisor_hb, "progress_heartbeat", None) if advisor_hb else None
            if pb_handler is not None:
                pb_handler.touch("shop", detail=f"buy_gifts pass {outer_passes}")
            if auto.take_screenshot() is None:
                continue

            visited_slots.clear()
            page_cost = _sync_budget()
            if not _can_afford_buying():
                if page_cost >= 0:
                    log.info(f"剩余经费不足 ({page_cost})，停止商店购买与刷新")
                break
            rich_floor = page_cost >= 1000
            super_rich = page_cost >= 1800
            ultra_rich = endless_rich and page_cost >= 2500
            if ultra_rich and not self.do_not_enhance:
                upgrade_reserve = INFINITY_UPGRADE_RESERVE
            _buy_visible_shelf(rich_floor=rich_floor, super_rich=super_rich, ultra_rich=ultra_rich)
            for _ in range(3):
                if not _can_afford_buying():
                    break
                # An unchanged color frame with no matches can rule out a
                # second page. Recheck before scrolling or after any selection.
                if ((hollow or dual_order) and not visited_slots and shelf_frame is not None
                        and auto.screenshot is shelf_frame and shelf_frame.mode in ("RGB", "RGBA")
                        and not _shop_shelf_has_more_below(shelf_frame)):
                    break
                # The beige arrow cannot be distinguished in a grayscale capture.
                page = auto.take_screenshot(gray=False)
                if page is None:
                    return
                if not _shop_shelf_has_more_below(page):
                    break
                if not _scroll_shop_shelf_down(scale):
                    break
                log.info("下翻后货架两侧均有变化，继续检查新一页")
                visited_slots.clear()
                _buy_visible_shelf(rich_floor=rich_floor, super_rich=super_rich, ultra_rich=ultra_rich)

            if retry() is False:
                raise self.RestartGame()

            if unresolved_parts:
                log.info(f"关键材料报价或名称未核实，保留货架停止刷新：{sorted(unresolved_parts)}")
                break
            # Purchases already verify their own debits. This final balance
            # is used only to price a refresh. Keep the connection check above.
            if hollow and self.max_keyword_refresh == self.max_normal_refresh == 0:
                break
            my_remaining_money = _sync_budget()
            if not _can_afford_buying():
                if my_remaining_money >= 0:
                    log.info(f"购买后剩余经费不足 ({my_remaining_money})，跳过后续刷新")
                break
            if self.farm_hard:
                # A rich opening balance must not unlock extra rolls for
                # the whole visit once another purchase drops us below budget.
                eff_kw_max = self.max_keyword_refresh
                eff_norm_max = self.max_normal_refresh
            if self.max_keyword_refresh > 0 and my_remaining_money >= 1800:
                eff_kw_max = max(eff_kw_max, 4)
            if self.max_normal_refresh > 0 and my_remaining_money >= 1500:
                eff_norm_max = max(eff_norm_max, 4)
            if endless_rich:
                if self.max_keyword_refresh > 0 and my_remaining_money >= 4500:
                    eff_kw_max = max(eff_kw_max, 8)
                elif self.max_keyword_refresh > 0 and my_remaining_money >= 2500:
                    eff_kw_max = max(eff_kw_max, 6)
                if self.max_normal_refresh > 0 and my_remaining_money >= 4500:
                    eff_norm_max = max(eff_norm_max, 8)
                elif self.max_normal_refresh > 0 and my_remaining_money >= 2500:
                    eff_norm_max = max(eff_norm_max, 6)

            refresh_max_cost = 800 if (endless_rich and my_remaining_money >= 2500) else 500
            refresh_reserve = max(min_refresh_reserve, upgrade_reserve)
            if upgrade_reserve and my_remaining_money < refresh_reserve + 50:
                log.info(f"预留强化经费，停止额外刷新，当前经费 {my_remaining_money}")
                break

            eff_norm_floor = max(MIN_NORMAL_REFRESH_BUDGET, min_refresh_reserve + 100)
            eff_kw_floor = max(MIN_KEYWORD_REFRESH_BUDGET, min_refresh_reserve + 150)
            can_kw_refresh = (not keyword_refresh_exhausted) and my_remaining_money >= eff_kw_floor and (
                keyword_refresh_count < self.max_keyword_refresh
                or (keyword_refresh_count < eff_kw_max and my_remaining_money >= 1200)
            )
            can_norm_refresh = (not normal_refresh_exhausted) and my_remaining_money >= eff_norm_floor and (
                normal_refresh_count < self.max_normal_refresh
                or (normal_refresh_count < eff_norm_max and my_remaining_money >= 1000)
            )

            if final_shop:
                # One pass through both team keywords unless a real ingredient is missing.
                from module.expert.gift_routes import material_targets

                missing = material_targets(advisor.owned_gifts, noir=self._noir(), farm=False, finishing_only=True)
                if not any(missing.values()):
                    can_kw_refresh = can_kw_refresh and keyword_refresh_count < 2
                    can_norm_refresh = False
            if farm:
                # Recompute after actual purchases. Extra funds never reopen a completed goal.
                farm = self._farm_plan()
                kw, normal = farm.rolls
                can_kw_refresh = can_kw_refresh and keyword_refresh_count < kw
                can_norm_refresh = can_norm_refresh and normal_refresh_count < normal

            if my_remaining_money < 0:
                log.warning("无法读取剩余金钱，跳过本次刷新")
            elif can_kw_refresh:
                secondary_ready = self.second_system and (
                    not endless_rich or (self.second_system_action[1] and (self.second_system_setting == 1 or self.fuse_IV))
                )
                refresh_kw = roll_order[keyword_refresh_count % 2] if roll_order else (
                    self.second_system_select
                    if (secondary_ready and keyword_refresh_count % 2 == 1)
                    else self.system
                )
                # Only this exact gap warrants a Pierce roll. All other Pierce gifts
                # remain outside the two systems and never gain purchase priority.
                if farm and self._noir() and farm.one_away == {"黏性淤浆"} and roll_order:
                    refresh_kw = "pierce"
                    refresh_reserve = max(refresh_reserve, 180)
                auto.mouse_click_blank(times=1)
                kw_btn = auto.find_element("mirror/shop/refresh_keyword_assets.png", take_screenshot=True)
                kw_price = _refresh_quote(auto.screenshot, kw_btn, scale)
                if not kw_btn or (refresh_kw == "pierce" and farm and kw_price is None) or _is_refresh_button_disabled(
                    auto.screenshot,
                    kw_btn,
                    scale,
                    quote=kw_price,
                    remaining_money=my_remaining_money,
                    reserve_after=refresh_reserve,
                    max_cost=refresh_max_cost,
                ):
                    keyword_refresh_exhausted = True
                else:
                    # A zero quote alone is not proof the shelf was rerolled.
                    free_shelf = auto.screenshot if kw_price == 0 and self._decision_floor is not None else None
                    auto.mouse_click(kw_btn[0], kw_btn[1])
                    auto.sleep(0.6)
                    auto.take_screenshot()
                    has_kw_modal = bool(
                        auto.find_element(f"mirror/shop/keyword/keyword_{refresh_kw}.png")
                        or auto.find_element("mirror/shop/refresh_keyword_confirm_assets.png")
                    )
                    if not has_kw_modal:
                        keyword_refresh_exhausted = True
                        if not auto.find_element("mirror/shop/shop_coins_assets.png", model="clam"):
                            break
                    else:
                        submitted = self._submit_keyword_refresh(refresh_kw)
                        if not submitted:
                            log.warning("关键词选择或确认未命中，停止本次刷新")
                            break
                        keyword_refresh_count += 1
                        confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
                        auto.sleep(1.5)
                        if retry() is False:
                            raise self.RestartGame()
                        # retry() has just captured the next frame. Read before
                        # a possible skill change can affect the same balance.
                        pending = auto.find_element(confirm)
                        if pending:
                            auto.sleep(0.4)
                            pending = auto.find_element(confirm, take_screenshot=True)
                        if self._decision_floor is not None:
                            after = None if pending else self._visible_shelf_balance()
                            changed = False
                            if free_shelf is not None and after == my_remaining_money:
                                w, h = free_shelf.size
                                roi = (round(.42 * w), round(.30 * h), round(.92 * w), round(.72 * h))
                                changed = _list_changed(free_shelf, auto.screenshot, roi)
                            self._record_debit("keyword_refresh", my_remaining_money, after,
                                               quote=kw_price, shelf_changed=changed,
                                               selection={"requested_system": refresh_kw} if roll_order else None)
                            if roll_order and not confirmed_keyword_roll(my_remaining_money, after, kw_price, changed):
                                # Do not spend another roll on an unchanged or unreadable shelf.
                                break
                        if pending:
                            break
                        if self.skill_replacement and self.replacement < 3:
                            self.replacement_skill()
                        continue

            if can_norm_refresh:
                auto.mouse_click_blank(times=1)
                norm_btn = auto.find_element("mirror/shop/refresh_assets.png", take_screenshot=True)
                norm_price = _refresh_quote(auto.screenshot, norm_btn, scale)
                if not norm_btn or _is_refresh_button_disabled(
                    auto.screenshot,
                    norm_btn,
                    scale,
                    quote=norm_price,
                    remaining_money=my_remaining_money,
                    reserve_after=refresh_reserve,
                    max_cost=refresh_max_cost,
                ):
                    normal_refresh_exhausted = True
                    break
                # The F11 shop showed two successive quotes (42, 52) with the same
                # 1,342 balance. Never buy, replace a skill or reroll again on that evidence.
                verify = roll_order is not None and self._decision_floor is not None
                before = auto.screenshot
                # Leave room for the existing 1.2 s animation and at least one more buying pass.
                if verify and (before is None or norm_price is None or outer_passes >= max_outer_passes
                               or time.monotonic() + 1.2 >= shop_deadline or not _visible_roll_shelf(before, scale)):
                    break
                snapshot = before.copy() if before is not None else None
                pressed = auto.mouse_click(norm_btn[0], norm_btn[1])
                if verify and pressed is False:
                    self._record_debit("normal_refresh", my_remaining_money, None, quote=norm_price)
                    break
                auto.sleep(1.2)
                after_img = auto.take_screenshot()
                if verify and not _visible_roll_shelf(after_img, scale):
                    check = {"state": "frame" if after_img is None else "panel", "balances": []}
                    self._record_debit("normal_refresh", my_remaining_money, None, quote=norm_price,
                                       selection=check if norm_price else None)
                    break
                changed = _normal_shelf_changed(snapshot, after_img, dual=verify)
                # A free roll may still show the original stock. Use one read-only
                # recheck on a visible shop, never a second click or another charge.
                if (verify and norm_price == 0 and not changed and after_img is not None
                        and after_img.size == snapshot.size and time.monotonic() + .4 < shop_deadline):
                    auto.sleep(.4)
                    after_img = auto.take_screenshot()
                    changed = _visible_roll_shelf(after_img, scale) and _normal_shelf_changed(snapshot, after_img, dual=True)
                if (verify and not changed and norm_price and pressed is True
                        and after_img is not before and after_img.size == snapshot.size):
                    # F3: 309 before the roll, 264 at the next upgrade. A later
                    # amount alone cannot identify the missing 45 or permit another roll.
                    receipt = self._late_paid_roll(snapshot, after_img, norm_btn, my_remaining_money,
                                                   norm_price, shop_deadline)
                    if receipt["state"] == "retired":
                        break
                    verified = receipt["state"] == "confirmed"
                    self._record_debit("normal_refresh", my_remaining_money,
                                       receipt["balances"][-1] if verified else None, quote=norm_price,
                                       shelf_changed=verified, selection=receipt)
                    if not verified:
                        break
                    normal_refresh_count += 1
                    if self.skill_replacement and self.replacement < 3:
                        self.replacement_skill()
                    continue
                if not changed:
                    self._record_debit("normal_refresh", my_remaining_money, None, quote=norm_price)
                    break
                normal_refresh_count += 1
                if retry() is False:
                    raise self.RestartGame()
                if self._decision_floor is not None:
                    # Check the shelf on the same frame as the balance, before any other spend.
                    visible = auto.screenshot is not None and (not verify or _visible_roll_shelf(auto.screenshot, scale))
                    if verify:
                        changed = visible and _normal_shelf_changed(snapshot, auto.screenshot, dual=True)
                    after = self._visible_shelf_balance() if visible else None
                    self._record_debit("normal_refresh", my_remaining_money, after,
                                       quote=norm_price, shelf_changed=changed)
                    if verify and (not changed or not confirmed_keyword_roll(
                            my_remaining_money, after, norm_price, changed)):
                        break
                if self.skill_replacement and self.replacement < 3:
                    self.replacement_skill()
                continue

            break

    def _noir(self):
        return (self.system == "charge" and self.second_system and self.second_system_select == "tremor"
                and self.second_system_setting == 1)

    def _charge_pair(self):
        return self._noir() or (self.system == "bleed" and self.second_system and self.second_system_select == "charge")

    def _holding_slurry(self):
        if not (self._noir() and (self.endless_rich_shop or self._managed_farm())):
            return False
        history = getattr(getattr(self, "expert_advisor", None), "owned_gifts", None) or []
        seen = {name.strip().rstrip("+") for name in history if isinstance(name, str)}
        return "黏性淤浆" in seen and "暴雨" not in seen

    def _disposable_systems(self):
        if self._holding_slurry():
            return [s for s in self.shop_sell_list if s != "pierce"]
        return self.shop_sell_list

    def _protected_keywords(self):
        """Do not consume secondary recipe materials while collecting both systems."""
        if not self.aggressive_save_systems:
            return ()
        if (self.second_system and self.second_system_action[0] and self.second_system_select != self.system
                and (self.second_system_setting == 1 or self.fuse_IV)):
            if self._holding_slurry():
                return self.system, self.second_system_select, "pierce"
            return self.system, self.second_system_select
        return (self.system,)

    def _fusion_list_bounds(self):
        # The 1440p inventory is to the right of the sockets and ends
        # before the scrollbar. Keep the original search on other layouts.
        if ((self.farm_hard or self.endless_rich_shop) and cfg.set_win_size == 1440
                and getattr(getattr(auto, "screenshot", None), "size", None) == (2560, 1440)):
            return (1210, 380, 2220, 995)
        return None

    def _fusion_labels(self, threshold, *, fresh=False):
        # The scroll thumb alone scores .88 against fuse_label. Both real
        # section headers have their left edge at the same x coordinate.
        bounds = self._fusion_list_bounds()
        strip = (1230, bounds[1], 1310, bounds[3]) if bounds else None
        return auto.find_element("mirror/shop/fuse_label.png", find_type="image_with_multiple_targets",
                                 threshold=threshold, take_screenshot=fresh, my_crop=strip) or []

    def fuse_useless_gifts_aggressive(self):
        """合成无用饰品_激进版"""

        scale = cfg.set_win_size / 1440

        def processing_coordinates(my_gift_list, coordinates, threshold=50):
            """将需要保护的坐标移除出列表"""
            for position in my_gift_list:
                if (
                    abs(position[0] - coordinates[0]) <= threshold * scale
                    and abs(position[1] - coordinates[1]) <= threshold * scale
                ):
                    my_gift_list.pop(my_gift_list.index(position))

            return my_gift_list

        if auto.find_element(
            f"mirror/shop/level_IV_gifts/{self.system}_level_IV.png",
            take_screenshot=True,
            threshold=0.88,
        ):
            self.after_fuse_IV()
            if self.fuse_aggressive_switch is False:
                log.info("已有本体系四级饰品，切换到非激进模式")
                return

        if (
            bool(self.second_system)
            and bool(self.second_system_action[0])
            and auto.find_element(
                f"mirror/shop/level_IV_gifts/{self.second_system_select}_level_IV.png",
                take_screenshot=True,
                threshold=0.85,
            )
        ):
            if self.fuse_IV is True:
                self.fuse_second_IV = True
                self.fuse_aggressive_switch = False
                if self.after_level_IV and self.after_level_IV_select == 0:
                    self.fuse_switch = False
                    log.info("已有本体系、第二体系的四级饰品，切换到出售模式")
                else:
                    log.info("已有本体系、第二体系的四级饰品，停止激进合成并保留配方/普通合成")
                return

        log.debug("开始执行激进合成模块")
        while True:
            auto.mouse_to_blank()
            if auto.take_screenshot() is None:
                continue

            fuse = False
            gift_list = []

            bounds = self._fusion_list_bounds()
            points = self._fusion_labels(.9)
            points.sort(key=lambda c: (c[1], c[0]))
            if bounds:
                self.the_first_line_position = None
            if not points:
                return
            left, top = points[-1][:2]
            if bounds:
                # The short 可合成 banner uses the same template. Only the
                # longer 所持 E.G.O 饰品 banner has this bright extension.
                band = auto.screenshot.crop((left+175, top-16, left+263, top+16)).convert("L")
                if (np.asarray(band) > 85).mean() < .6:
                    return
            first_x, first_y = left + 95 * scale, top + 135 * scale
            if self.the_first_line_position is None:
                self.the_first_line_position = first_y + 100 * scale
            for i in range(10):
                x = first_x + 190 * (i % 5) * scale
                y = first_y + 190 * (i // 5) * scale
                if bounds:
                    # A recipe row pushes the second material row below
                    # the list. Never probe it or a flat, empty cell.
                    if not (bounds[0] + 65 <= x <= bounds[2] - 65 and bounds[1] + 65 <= y <= bounds[3] - 65):
                        continue
                    cell = auto.screenshot.crop((x-65, y-65, x+65, y+65)).convert("L")
                    low, high = cell.getextrema()
                    if high < 48 and high - low < 16:
                        continue
                gift_list.append([x, y])
            if not gift_list:
                return

            protect_list = [
                *self._protected_templates(),
                "mirror/shop/level_IV_gifts/lunar_memory.png",
                f"mirror/shop/level_IV_gifts/{self.system}_level_IV.png",
                "mirror/shop/must_be_abandoned/leave2_vestige2.png",
                "mirror/shop/must_be_abandoned/leave3_vestige.png",
            ]
            if self.second_system and self.second_system_action[0]:
                protect_list.append(f"mirror/shop/level_IV_gifts/{self.second_system_select}_level_IV.png")

            for protect_gift in protect_list:
                if protect_coordinates := auto.find_element(protect_gift, threshold=0.7):
                    gift_list = processing_coordinates(gift_list, protect_coordinates)

            if protected := self._protected_keywords():
                protect_coord = []
                for coord in gift_list:
                    system_bbox = [
                        coord[0],
                        coord[1],
                        coord[0] + 100 * scale,
                        coord[1] + 100 * scale,
                    ]
                    if any(auto.find_element(
                        f"mirror/shop/enhance_gifts/{system}.png",
                        my_crop=system_bbox,
                    ) for system in protected):
                        protect_coord.append(coord)
                for coord in protect_coord:
                    gift_list = processing_coordinates(gift_list, coord)

            # 直到合成概率90%
            for coord in gift_list:
                auto.mouse_click(coord[0], coord[1])
                if auto.find_element(
                    "mirror/shop/fuse_90%_assets.png",
                    threshold=0.97,
                    take_screenshot=True,
                ):
                    break

            # 如果无法合成四级，或可用饰品不足三个，则退出此次合成
            if not auto.find_element("mirror/shop/fuse_90%_assets.png", take_screenshot=True):
                return
            if not auto.find_element("mirror/shop/fusion_level_IV_gift_assets.png", threshold=0.9):
                return

            loop_times = 15
            fuse_use_starlight_chance = 5 if getattr(self, "shop_fuse_use_starlight", False) else 0
            while True:
                auto.mouse_to_blank()
                if auto.take_screenshot() is None:
                    continue

                if ego_gift_get_confirm := auto.find_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                    if self._fragment_receipt("aggressive"):
                        fuse = True
                    else:
                        if auto.find_language_text(system_cn_zh[self.system], self.system):
                            self.after_fuse_IV()
                            fuse = False
                    auto.mouse_click(ego_gift_get_confirm[0], ego_gift_get_confirm[1])
                    auto.sleep(0.5)
                    auto.click_element(
                        "mirror/road_in_mir/ego_gift_get_confirm_assets.png",
                        take_screenshot=True,
                    )
                    break

                if fuse_use_starlight_chance > 0 and auto.click_element("mirror/shop/fuse_use_starlight_assets.png"):
                    fuse_use_starlight_chance -= 1
                    auto.click_element(
                        "mirror/shop/fuse_use_starlight_confirm_assets.png",
                        model="normal",
                        take_screenshot=True,
                    )
                    continue

                if auto.click_element(
                    "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                    model="normal",
                ):
                    auto.sleep(2)
                    if loop_times <= 0:
                        break
                    loop_times -= 1
                    continue

                if retry() is False:
                    raise self.RestartGame()

            if fuse:
                auto.sleep(2)
                auto.click_element("mirror/shop/fuse_ego_gift_assets.png", take_screenshot=True)
                continue

            break

        if retry() is False:
            raise self.RestartGame()

    def fuse_useless_gifts(self):
        """合成无用饰品"""
        scale = cfg.set_win_size / 1440

        def protect_coordinates(my_gift_list, coordinates, threshold=50):
            """将需要保护的坐标移除出列表"""
            for position in my_gift_list:
                if (
                    abs(position[0] - 50 - coordinates[0]) <= threshold * scale
                    and abs(position[1] - 50 - coordinates[1]) <= threshold * scale
                ):
                    my_gift_list.pop(my_gift_list.index(position))

            return my_gift_list

        def processing_coordinates(my_gift_list):
            """将列表从左上到右下排序，然后去重"""

            # 排序
            sorted_list = sorted(my_gift_list, key=lambda x: (x[1], x[0]))

            # 去除重复坐标
            unique_list = []
            for coord in sorted_list:
                if not any(
                    abs(coord[0] - x[0]) <= 40 * scale and abs(coord[1] - x[1]) <= 40 * scale for x in unique_list
                ):
                    unique_list.append(coord)

            # 如果激活激进模式，则过滤第一行的饰品
            if self.fuse_aggressive_switch:
                unique_list = [items for items in unique_list if items[1] >= self.the_first_line_position]

            return unique_list

        log.debug("开始执行普通合成模块")
        if ((self.farm_hard or self.endless_rich_shop) and self.fuse_aggressive_switch
                and self.the_first_line_position is None):
            return
        block = True
        while True:
            auto.mouse_to_blank()
            if auto.take_screenshot() is None:
                continue

            fuse = False
            select_gifts = False
            gift_list = []

            # 获取无用饰品列表
            bounds = self._fusion_list_bounds()
            for commodity in self._discard_templates():
                item = auto.find_element(commodity, find_type="image_with_multiple_targets", my_crop=bounds)
                if "white_gossypium" in commodity and "bleed" in self.shop_sell_list:
                    continue
                if item:
                    if isinstance(item, list):
                        gift_list.extend(list(g) for g in item)
                    elif isinstance(item, tuple):
                        gift_list.append(item)
            for sell_system in self._disposable_systems():
                my_sell_system = f"mirror/shop/enhance_gifts/{sell_system}.png"
                gift = auto.find_element(my_sell_system, find_type="image_with_multiple_targets", my_crop=bounds)
                if gift:
                    if isinstance(gift, list):
                        log.debug(f"识别到{len(gift)}个{sell_system}饰品")
                        gift_list.extend(list(g) for g in gift)
                    elif isinstance(gift, tuple):
                        log.debug(f"识别到1个{sell_system}饰品")
                        gift_list.append(gift)
            # 对饰品位置列表进行排序、去重处理
            my_list = processing_coordinates(gift_list)

            if self.second_system and self.second_system_action[0]:
                if protect_gift := auto.find_element(
                    f"mirror/shop/level_IV_gifts/{self.second_system_select}_level_IV.png"
                ):
                    my_list = protect_coordinates(my_list, protect_gift)

            # 选择3样无用饰品，不足则退出合成
            if len(my_list) <= 2:
                if block is False:
                    msg = "饰品舍弃列表数量不足，结束合成"
                    log.debug(msg)
                    return
            else:
                for sequence in range(3):
                    try:
                        gift_position = my_list[sequence]
                        auto.mouse_click(gift_position[0], gift_position[1])
                        auto.sleep(0.75)
                    except IndexError:
                        msg = f"饰品舍弃列表已经没有第{sequence + 1}项了"
                        log.debug(msg)
                select_gifts = True

            if select_gifts:
                loop_times = 15
                fuse_IV = False
                while True:
                    auto.mouse_to_blank()
                    if auto.take_screenshot() is None:
                        continue

                    if loop_times < 0:
                        break
                    loop_times -= 1

                    if auto.find_element(
                        "mirror/shop/fusion_level_IV_gift_assets.png", threshold=0.9
                    ) and auto.find_element("mirror/shop/fuse_90%_assets.png"):
                        fuse_IV = True

                    if receipt := auto.find_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                        if fuse_IV:
                            if (not self._fragment_receipt("normal")
                                    and auto.find_language_text(system_cn_zh[self.system], self.system)):
                                self.fuse_IV = True
                                self.fuse_aggressive_switch = False
                                log.info("合成四级，切换到非激进模式")
                        else:
                            self._record_fusion_prompt(getattr(auto, "screenshot", None), "normal")
                        if not auto.mouse_action_with_pos(receipt, find_type="image"):
                            continue
                        fuse = True
                        auto.sleep(1)
                        auto.click_element(
                            "mirror/road_in_mir/ego_gift_get_confirm_assets.png",
                            take_screenshot=True,
                        )
                        break

                    if auto.click_element(
                        "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                        model="normal",
                    ):
                        continue

                    if auto.click_element("mirror/shop/fuse_ego_gift_assets.png"):
                        continue

                    if retry() is False:
                        raise self.RestartGame()

            if fuse:
                auto.click_element("mirror/shop/fuse_ego_gift_assets.png", take_screenshot=True)
                continue

            while auto.take_screenshot() is None:
                continue
            list_block = auto.find_element("mirror/shop/gifts_list_block.png")
            if list_block is not None and block:
                block = False
                auto.mouse_drag(list_block[0], list_block[1], drag_time=1, dy=500)
                continue

            auto.mouse_click_blank(times=3)
            break

        if retry() is False:
            raise self.RestartGame()

    def _clear_fusion_bonus(self, previous: str | None, *, check_owner=None, pending_judgment=None,
                            pending_bonus=None) -> bool:
        """Handle the known free reward and an optional afterimage, never a second paid operation."""
        button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
        pos = auto.find_element(button, model="clam", threshold=.90)
        if not pos:
            return False
        tiers = {"黯淡的残影": 1, "微茫的残影": 2, "闪耀的残影": 3, "辉煌的残影": 4}

        text = _fusion_field

        prior = None
        sent = set()
        for attempt in range(9):
            if attempt:
                auto.sleep(.30)
                if auto.take_screenshot() is None:
                    break
                pos = auto.find_element(button, model="clam", threshold=.90)
            if getattr(auto.screenshot, "size", None) != (2560, 1440):
                break
            if not pos:
                # Discard both the old scroll bar and any labels read behind the modal.
                if (text((915, 149, 1614, 280)) == "合成EGO饰品"
                        and "获得" not in text((990, 251, 1550, 408))
                        and auto.find_element("mirror/shop/gifts_list_block.png", model="clam")):
                    return True
                continue
            if not (1180 <= pos[0] <= 1228 and 1040 <= pos[1] <= 1086):
                break
            if prior is not None:
                # The confirmation button pulses. The header, gift name,
                # artwork and description above it must be pixel-identical.
                name, anchor, old = prior
                if (anchor != pos or old is auto.screenshot or not np.array_equal(
                        np.asarray(old)[309:947, 600:1966], np.asarray(auto.screenshot)[309:947, 600:1966])
                        or text((1060, 1005, 1500, 1135)) != "确认"
                        or (name in _BONUS_RECIPES and not _verified_bonus_card(auto.screenshot, name))
                        or (pending_bonus is not None and not np.array_equal(
                            np.asarray(pending_bonus)[152:265, 2024:2168],
                            np.asarray(auto.screenshot)[152:265, 2024:2168]))):
                    break
                if check_owner:
                    check_owner()
                auto.mouse_click(int(pos[0]), int(pos[1]))
                sent.add(name)
                prior = None
                if name not in tiers:
                    remember = getattr(getattr(self, "expert_advisor", None), "record_acquired_gift", None)
                    if callable(remember):
                        remember(name, source="fusion_bonus")
                log.info(f"已核实合成后另赠的{name}，仅确认一次，不计为配方成品")
                continue
            allow_judgment = previous == "第五类永动机" and not sent
            name = _fusion_receipt_name(auto.screenshot, verify_bonus=allow_judgment)
            if attempt == 0 and pending_bonus is not None:
                if (not check_owner or pending_judgment is not None or not previous
                        or _BONUS_RECIPES.get(name) != previous or not np.array_equal(
                            np.asarray(pending_bonus)[152:265, 2024:2168],
                            np.asarray(auto.screenshot)[152:265, 2024:2168]) or not np.array_equal(
                            np.asarray(pending_bonus)[309:947, 600:1966],
                            np.asarray(auto.screenshot)[309:947, 600:1966])):
                    raise FusionDialogBlocked("额外赠品与原记录不符，未确认")
            if attempt == 0 and pending_judgment is not None:
                if (name != "宣判之刻" or not np.array_equal(
                        np.asarray(pending_judgment)[309:947, 600:1966], np.asarray(auto.screenshot)[309:947, 600:1966])):
                    raise FusionDialogBlocked("额外饰品或原合成回执不一致")
            if (previous and name == previous) or name in sent:
                # The first receipt may still be fading. Never acknowledge it twice.
                prior = None
                continue
            if (not previous or text((915, 149, 1614, 280)) != "合成EGO饰品"
                    or text((1060, 1005, 1500, 1135)) != "确认"):
                break
            if not name:
                break
            if name == "宣判之刻" and allow_judgment:
                pass
            elif name in _BONUS_RECIPES:
                if (sent or pending_judgment is not None or not _verified_bonus_card(auto.screenshot, name)
                        or (name != "翻新的商品" and previous != _BONUS_RECIPES[name])):
                    break
            elif name in tiers:
                if (sent & set(tiers) or text((1040, 480, 1910, 680)) !=
                        f"视作{tiers[name]}级EGO饰品可在商店中进行售卖或作为合成材料使用"):
                    break
            elif pending_judgment is not None or (sent - set(tiers)):
                break
            else:
                desc = text((1040, 480, 1910, 680))
                hdr = text((990, 251, 1550, 408))
                if (hdr not in ("获得EGO饰品！", "获得EGO饰品")
                        or not desc
                        or any(k in desc for k in (
                            "购买", "出售", "售卖", "消耗", "花费", "星芒", "费用",
                            "经费", "狂气", "是否", "放弃", "取消", "终止", "确定", "退出",
                        ))):
                    break
            prior = (name, pos, auto.screenshot)
        raise FusionDialogBlocked("未核实残影奖励或返回合成页，保留画面，停止后续合成")

    def _observe_held_charge(self, before, after, labels):
        """Reuse the pair already captured for the recipe search. No new input or receipt."""
        from tasks.mirror.fusion_preview import held_hourglass

        advisor = self.expert_advisor
        remember = getattr(advisor, "record_acquired_gift", None)
        if (not self.endless_rich_shop or not callable(remember) or not before or not after or before is after
                or len(labels) != 1 or abs(labels[0][0] - 1269) > 5 or abs(labels[0][1] - 462) > 5):
            return
        try:
            template = ImageUtils.load_image("mirror/shop/fusion_result/charge_hard_1.png", resize=False)
            if (not held_hourglass(before, after, template) or after is not auto.screenshot
                    or _fusion_field((915, 149, 1614, 280)) != "合成EGO饰品"
                    or not _charge_fusion_text(np.asarray(after)[411:516, 1241:1632], {"所持E.G.O饰品"})):
                return
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
            log.debug(f"库存观察不可用，保留原记录 {exc}")
            return
        remember("第一类永动机", source="inventory")
        ledger = getattr(advisor, "decision_ledger", None)
        if ledger is not None:
            ledger.record(self._decision_floor, "inventory_core", gift="第一类永动机")
        log.info("两帧所持饰品列表核实第一类永动机，仅更新持有记录，不补记合成")

    def _record_recipe_gap(self, list_view, labels, below):
        """Compare the existing views around the drag. Acquisition history is not inventory."""
        advisor = getattr(self, "expert_advisor", None)
        record = getattr(advisor, "record_stage", None)
        floor = self._decision_floor
        if not ((self.endless_rich_shop or self._managed_farm()) and type(floor) is int and 1 <= floor <= 15
                and advisor is not None and self._charge_pair() and self.second_system_setting == 1
                and not self.shop_fuse_use_starlight):
            return
        from module.expert.gift_routes import core_progress, special_pairs

        observed = getattr(advisor, "owned_gifts", None) or []
        history = core_progress(observed, include_alternative=True, noir=self._noir())
        targets = [name for name, state in history.items() if not state["seen"] and not state["unseen"]]
        if self._noir():
            # Two-piece III recipes cannot enter the three-piece IV confirmation path.
            targets.extend(special_pairs(observed))
        if not targets:
            return
        # A visible list block anchors the first frame. A fusion label must
        # anchor the second. Never capture a different screen to fill a gap.
        label_view = getattr(auto, "screenshot", None) if labels else None
        if label_view is list_view:
            list_view = None
        if "第一类永动机" in targets:
            self._observe_held_charge(list_view, label_view, labels)
        if not callable(record):
            return
        for view, shot in (("list", list_view), ("labels", label_view)):
            if not hasattr(shot, "save"):
                continue
            meta = dict(floor=floor, view=view, targets=targets, labels=len(labels), below=below)
            try:
                record(f"mirror_recipe_gap_f{floor}", meta, screenshot=shot)
            except (OSError, ValueError, RuntimeError) as exc:
                log.warning(f"配方画面未能保存，继续原商店流程 {exc}")
                return

    def _try_charge_preview(self, first, labels, attempted):
        """Never use a recipe icon as evidence of a purchase, submission or result."""
        if not ((self.endless_rich_shop or self._managed_farm()) and self._charge_pair()
                and self.second_system_setting == 1 and not self.shop_fuse_use_starlight and self._decision_floor is not None):
            return None
        from tasks.mirror.fusion_preview import available_icons, eligible_charge_shapes, matches_preview

        advisor = getattr(self, "expert_advisor", None)
        expected = eligible_charge_shapes(getattr(advisor, "owned_gifts", None) or [])
        if not expected:
            return None
        current = auto.screenshot
        icons = available_icons(first, current, labels)
        icon = next((item for shape in expected if shape not in attempted
                     for item in icons if item.shape == shape), None)
        if icon is None:
            return None
        receipt = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
        title = (915, 149, 1614, 280)
        if (auto.find_element(receipt, model="clam") or _fusion_field(title) != "合成EGO饰品"
                or _fusion_field((1241, 411, 1560, 516)) != "可合成"
                or _fusion_field((1240, 664, 1632, 789)) != "所持EGO饰品"):
            return None
        fresh = auto.take_screenshot()
        if (icon not in available_icons(current, fresh, labels)
                or auto.find_element(receipt, model="clam")):
            raise FusionDialogBlocked("合成列表在核对期间发生变化，未选择任何材料")
        attempted.add(icon.shape)
        auto.mouse_click(icon.x, icon.y)
        auto.mouse_to_blank(move_back=False)
        preview = None
        ready = False
        for _ in range(3):
            auto.sleep(.35)
            preview = auto.take_screenshot()
            if preview is None or auto.find_element(receipt, model="clam"):
                raise FusionDialogBlocked("点选充能配方后无法核实预览，未提交合成")
            ready = matches_preview(current, preview, icon)
            if ready:
                break
        record = getattr(advisor, "record_stage", None)
        if callable(record):
            try:
                record(f"mirror_charge_preview_f{self._decision_floor}",
                       dict(floor=self._decision_floor, shape=icon.shape, matched=ready), screenshot=preview)
            except (OSError, ValueError, RuntimeError) as exc:
                log.warning(f"充能合成预览无法保存 {exc}")
        if (_fusion_field(title) != "合成EGO饰品" or _fusion_field((923, 1135, 1083, 1210)) != "关闭"
                or "获得" in _fusion_field((990, 251, 1550, 408))):
            raise FusionDialogBlocked("无法确认充能合成界面，未提交合成")
        checked = auto.take_screenshot()
        if (checked is None or checked is preview or auto.find_element(receipt, model="clam")
                or checked.size != preview.size
                or not np.array_equal(np.asarray(checked)[1136:1200, 932:1084],
                                      np.asarray(preview)[1136:1200, 932:1084])):
            raise FusionDialogBlocked("合成窗口已发生变化，未提交合成")
        evidence = _ChargePreview(checked)
        frame, prior = evidence.pixels, np.asarray(preview)
        if not np.array_equal(frame[149:280, 915:1614], prior[149:280, 915:1614]):
            raise FusionDialogBlocked("复核时合成标题变化，未提交合成")
        matched = ready and matches_preview(current, checked, icon)
        odds = frame[887:973, 589:994]
        guaranteed = matched and np.array_equal(odds, prior[887:973, 589:994]) and evidence.guaranteed
        # The checkmark is 51 px to the right of the shared template's anchor.
        # Only widen the template search here, then verify the exact action and position.
        confirm = auto.find_element("mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                                    model="normal", threshold=.90) if guaranteed else None
        if (not confirm or abs(confirm[0] - 1531) > 12 or abs(confirm[1] - 1169) > 12
                or not evidence.fuse):
            log.warning(f"关闭充能合成页，初选={ready} 复核={matched} 四阶必成={guaranteed} "
                        f"按钮位置={confirm} 未确认合成操作")
            auto.mouse_click(1000, 1170)
            return False
        auto.mouse_click(int(confirm[0]), int(confirm[1]))
        return self._finish_charge_preview(evidence, icon.shape)

    def _finish_charge_preview(self, preview: _ChargePreview, shape, *, pending=None, check_owner=None):
        from tasks.mirror.fusion_preview import CHARGE_RESULTS, eligible_charge_shapes

        expected = CHARGE_RESULTS.get(shape)
        if not expected or (pending is not None and shape not in eligible_charge_shapes(
                getattr(self.expert_advisor, "owned_gifts", None) or [])):
            raise FusionDialogBlocked("原材料记录与该永动机不符或已有成品，未确认")
        receipt = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
        record = getattr(getattr(self, "expert_advisor", None), "record_stage", None)
        confirmed = False
        last_reward = None
        remaining = 6
        while remaining:
            remaining -= 1
            auto.sleep(.4)
            shot = auto.take_screenshot()
            if shot is None:
                continue
            last_reward = shot
            if not np.array_equal(preview.pixels, np.asarray(preview.shot)):
                break
            pos = auto.find_element(receipt, model="clam", threshold=.9)
            if pending is not None and not confirmed and (pos or not _same_charge_dialog(pending, shot)):
                break
            if not pos:
                if not confirmed and (button := _charge_confirmation(preview, shot, shape)):
                    fresh = auto.take_screenshot()
                    if (not _same_charge_dialog(shot, fresh) or _charge_confirm_anchor() != button
                            or auto.find_element(receipt, model="clam")
                            or not _charge_fusion_text(np.asarray(fresh)[1123:1211, 1540:1680], {"确认"})):
                        break
                    if check_owner:
                        check_owner()
                    auto.mouse_click(*button)
                    confirmed = True
                    remaining = 6
                    log.info("三件材料与必成预览一致，已确认一次，等待获得页")
                elif pending is not None and not confirmed:
                    break
                continue
            if not (1180 <= pos[0] <= 1228 and 1040 <= pos[1] <= 1086
                    and _fusion_field((1060, 1005, 1500, 1135)) == "确认"):
                break
            name = _fusion_receipt_name(shot)
            if name == expected:
                if callable(record):
                    try:
                        record(f"mirror_charge_reward_f{self._decision_floor}",
                               dict(floor=self._decision_floor, shape=shape, name=name), screenshot=shot)
                    except (OSError, ValueError, RuntimeError) as exc:
                        log.warning(f"未能保存永动机获得页 {exc}")
                if check_owner:
                    check_owner()
                auto.mouse_click(int(pos[0]), int(pos[1]))
                if pending is not None:
                    return name
                return self._remember_fusion(name, "system", f"charge_{shape}")
            if name:
                break
        if last_reward is not None and callable(record):
            try:
                record(f"mirror_charge_unverified_f{self._decision_floor}",
                       dict(floor=self._decision_floor, shape=shape, confirmed=confirmed), screenshot=last_reward)
            except (OSError, ValueError, RuntimeError) as exc:
                log.warning(f"未能保存充能回执画面 {exc}")
        if confirmed:
            raise FusionDialogBlocked("材料已确认，未核实永动机获得页，不重复确认")
        raise FusionDialogBlocked("已提交一次充能配方，未核实永动机回执，不重复提交")

    def finish_pending_charge(self, floor, preview, dialog, shape, *, check_owner, bonus_only=False):
        """Continue the outstanding question only. No selection, refresh, or repeat purchase."""
        if not (self.endless_rich_shop and self._charge_pair() and self.second_system_setting == 1
                and not self.shop_fuse_use_starlight and self.paid_shop_floor == self.exit_only_floor == floor
                and 6 <= floor <= 15 and self._resumed_charge is None):
            raise FusionDialogBlocked("原店、楼层或体系不符，未继续合成")
        self._decision_floor = floor
        try:
            if bonus_only:
                # The actual machine was acknowledged before the stop. Only
                # its independent free reward is still on screen.
                name = "第五类永动机"
                shot = auto.take_screenshot()
                if (shape != "orbit" or name not in self.expert_advisor.owned_gifts
                        or _fusion_receipt_name(preview) != name or dialog is None
                        or shot is None or shot is not auto.screenshot):
                    raise FusionDialogBlocked("额外饰品或原合成回执不一致")
                if not self._clear_fusion_bonus(name, check_owner=check_owner, pending_judgment=dialog):
                    raise FusionDialogBlocked("额外饰品的确认按钮未核实")
            else:
                name = self._finish_charge_preview(_ChargePreview(preview), shape, pending=dialog, check_owner=check_owner)
                self.expert_advisor.record_acquired_gift(name, source="fusion")
            self._resumed_charge = (name, f"charge_{shape}")
            log.info(f"原店已核实合成回执：{name}")
            self._close_reward_list(name, check_owner)
        finally:
            self._decision_floor = None

    def finish_pending_mist(self, floor, dialog, balance, stars, *, check_owner):
        """The earlier Charge receipt was lost. Do not replay it or infer a T-1."""
        name = "烟霾与铁丝网"
        if not (self.endless_rich_shop and self._noir() and not self.shop_fuse_use_starlight
                and self.paid_shop_floor == self.exit_only_floor == floor == 4
                and type(balance) is int and balance >= 0 and callable(check_owner)
                and name not in self.expert_advisor.owned_gifts and _verified_mist_card(dialog, stars)):
            raise FusionDialogBlocked("无法核实四层原店或饰品获得页")
        self._decision_floor = floor
        try:
            button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
            prior, anchor = dialog, None
            for _ in range(2):
                check_owner()
                shot = auto.take_screenshot()
                if (shot is None or shot is prior or shot is dialog or shot is not auto.screenshot
                        or not _verified_mist_card(shot, stars)
                        or _fusion_field((915, 149, 1614, 280)) != "合成EGO饰品"
                        or any(not np.array_equal(np.asarray(dialog)[y:b, x:r], np.asarray(shot)[y:b, x:r])
                               for x, y, r, b in ((600, 309, 1966, 947), (2024, 152, 2168, 265)))):
                    raise FusionDialogBlocked("四层饰品、效果或星芒未核实，未确认")
                pos = auto.find_element(button, model="clam", threshold=.90)
                if (not pos or not (1180 <= pos[0] <= 1228 and 1040 <= pos[1] <= 1086)
                        or (anchor and anchor != pos)):
                    raise FusionDialogBlocked("四层饰品确认按钮位置未核实")
                prior, anchor = shot, pos
            check_owner()
            auto.mouse_click(int(anchor[0]), int(anchor[1]))
            self._close_reward_list(name, check_owner)
            self.expert_advisor.record_acquired_gift(name, source="fusion_reward")
            self._verify_reward_balance(balance, check_owner)
            log.info(f"已确认{name}，原合成产物仍未知，核实离店前余额 {balance}，不再交易")
        finally:
            self._decision_floor = None

    def _verify_reward_balance(self, balance, check_owner):
        old = None
        for _ in range(2):
            check_owner()
            fresh = auto.take_screenshot()
            if fresh is None or fresh is old or self._visible_shelf_balance() != balance:
                raise FusionDialogBlocked("额外奖励后未核实原店余额，保留现场")
            old = fresh

    def finish_pending_reward(self, floor, dialog, balance, *, bonus, check_owner):
        """Acknowledge the identified free reward only. Never use this to start a fusion."""
        previous = _BONUS_RECIPES.get(bonus)
        expected = {2: "天使所私", 5: "返利礼券"}.get(floor, "翻新的商品")
        if not (self.endless_rich_shop and self._noir() and not self.shop_fuse_use_starlight
                and self.paid_shop_floor == self.exit_only_floor == floor and (floor == 2 or 5 <= floor <= 15)
                and type(balance) is int and balance >= 0 and check_owner and dialog is not None
                and previous and bonus == expected and previous in self.expert_advisor.owned_gifts
                and bonus not in self.expert_advisor.owned_gifts):
            raise FusionDialogBlocked("无法确认赠品的原店或合成记录")
        self._decision_floor = floor
        try:
            check_owner()
            shot = auto.take_screenshot()
            if (shot is None or shot is not auto.screenshot or not self._clear_fusion_bonus(
                    previous, check_owner=check_owner, pending_bonus=dialog)):
                raise FusionDialogBlocked("未核实额外赠品按钮")
            self._close_reward_list(previous, check_owner)
            self._verify_reward_balance(balance, check_owner)
            log.info(f"已核实赠品{bonus}及离店前余额 {balance}，不再交易")
        finally:
            self._decision_floor = None

    def _close_reward_list(self, name, check_owner):
        button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
        for _ in range(6):
            auto.sleep(.35)
            shot = auto.take_screenshot()
            if shot is None:
                continue
            if auto.find_element(button, model="clam", threshold=.9):
                if name in _BONUS_RECIPES.values() or name == "烟霾与铁丝网":
                    raise FusionDialogBlocked("已确认额外赠品，出现新的确认页，保留现场")
                check_owner()
                self._clear_fusion_bonus(name, check_owner=check_owner)
                continue
            if (_fusion_field((915, 149, 1614, 280)) != "合成EGO饰品"
                    or _fusion_field((923, 1135, 1083, 1210)) != "关闭"
                    or not auto.find_element("mirror/shop/gifts_list_block.png", model="clam")):
                continue
            fresh = auto.take_screenshot()
            if (fresh is None or fresh is shot or fresh.size != (2560, 1440)
                    or auto.find_element(button, model="clam")
                    or not auto.find_element("mirror/shop/gifts_list_block.png", model="clam")
                    or _fusion_field((915, 149, 1614, 280)) != "合成EGO饰品"
                    or _fusion_field((923, 1135, 1083, 1210)) != "关闭"
                    or "获得" in _fusion_field((990, 251, 1550, 408))):
                break
            check_owner()
            auto.mouse_click(1000, 1170)
            auto.sleep(.6)
            return
        raise FusionDialogBlocked("成品已核实，未确认返回配方列表，停止操作")

    def _direct_charge_receipt(self):
        """Read the visible T-1 before dismissing it. The next page can already be a different gift."""
        button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
        record = getattr(self.expert_advisor, "record_stage", None)
        prior = anchor = last = None
        for attempt in range(4):
            if attempt:
                auto.sleep(.2)
                if auto.take_screenshot() is None:
                    break
            shot = auto.screenshot
            if (shot is None or shot is last or getattr(shot, "mode", None) != "L" or shot.size != (2560, 1440)):
                break
            last = shot
            pos = auto.find_element(button, model="clam", threshold=.90)
            if not pos or not (1180 <= pos[0] <= 1228 and 1040 <= pos[1] <= 1086):
                break
            name = _fusion_receipt_name(shot)
            if not name:
                prior = None
                continue
            if (name != "第一类永动机" or _fusion_field((1060, 1005, 1500, 1135)) != "确认"
                    or _fusion_field((915, 149, 1614, 280)) != "合成EGO饰品"):
                break
            if (prior is not None and pos == anchor and np.array_equal(
                    np.asarray(prior)[309:947, 600:1966], np.asarray(shot)[309:947, 600:1966])):
                if callable(record):
                    try:
                        record(f"mirror_charge_reward_f{self._decision_floor}",
                               dict(floor=self._decision_floor, shape="hourglass", name=name), screenshot=shot)
                    except (OSError, ValueError, RuntimeError) as exc:
                        log.warning(f"未能保存永动机获得页 {exc}")
                auto.mouse_click(int(pos[0]), int(pos[1]))
                return self._remember_fusion(name, "system", "charge_hard_1.png")
            prior, anchor = shot, pos
        raise FusionDialogBlocked("未能连续核实第一类永动机获得页，不重复合成")

    def fuse_system_gifts(self):
        """合成主/副双体系公式饰品（如镇魂、盗来的火焰、血雾等）"""
        auto.model = "clam"
        log.debug("开始执行体系饰品合成模块")

        target_systems = [self.system]
        if self.second_system and self.second_system_select not in target_systems:
            target_systems.append(self.second_system_select)

        # 获取合成结果（覆盖主体系与第二体系）
        system_gifts = []
        for gift in fusion_result:
            gift_name = gift.split("/")[-1]
            g = gift_name.split("_")
            if g[0] in target_systems:
                system_gifts.append(gift)
        if self._noir():
            from module.expert.gift_routes import keyword_order

            observed = getattr(getattr(self, "expert_advisor", None), "owned_gifts", None) or []
            order = keyword_order(observed, noir=True)
            system_gifts.sort(key=lambda g: order.index(g.rsplit("/", 1)[-1].split("_")[0]))

        if self.enter_fuse() is False:
            # No verified fusion screen. Repeating the same navigation for
            # random fusion immediately would also risk spending recipe items.
            return False

        max_fuse_rounds = 20
        previous = None
        attempted = set()
        for _fuse_round in range(max_fuse_rounds):
            list_view = None
            list_block = auto.find_element("mirror/shop/gifts_list_block.png", take_screenshot=True)
            check_bonus = (_fuse_round > 0 and (self.endless_rich_shop or self._managed_farm())
                           and self._decision_floor is not None and self._charge_pair())
            if check_bonus and self._clear_fusion_bonus(previous):
                previous = None
                continue
            if list_block:
                list_view = getattr(auto, "screenshot", None)
                # F9/F11 at 1440p: the thumb remained here before and after
                # dragging to the top. Still read the labels on a new frame.
                if not self._fusion_list_bounds() or list_block != (2248, 484):
                    auto.mouse_drag(list_block[0], list_block[1], drag_time=1, dy=-500)
            points = self._fusion_labels(.85, fresh=True)
            if check_bonus and self._clear_fusion_bonus(previous):
                previous = None
                continue
            if len(points) < 2:
                self._record_recipe_gap(list_view, points, [])
                auto.mouse_click_blank(times=1)
                return

            points.sort(key=lambda c: (c[1], c[0]))

            dividing_line = points[-1][1]

            recipe = None
            below = []
            bounds = self._fusion_list_bounds()
            # 如果找到能合成的公式饰品，则合成
            for gift in system_gifts:
                if bounds:
                    matches = auto.find_element(gift, find_type="image_with_multiple_targets", my_crop=bounds)
                    pos = _fixed_recipe_match(matches, points)
                else:
                    pos = auto.find_element(gift)
                if pos:
                    if pos[1] > dividing_line:
                        below.append(gift.rsplit("/", 1)[-1])
                        continue
                    auto.mouse_click(pos[0], pos[1])
                    recipe = gift.rsplit("/", 1)[-1]
                    break

            fusion_pos = []
            if recipe is None:
                # A pair of system badges in the inventory is not a recipe. In the
                # unattended modes leave random synthesis to its own material filters.
                if self.farm_hard or self.endless_rich_shop:
                    result = self._try_charge_preview(list_view, points, attempted)
                    if result is False:
                        return False
                    if result:
                        previous = result
                        continue
                    self._record_recipe_gap(list_view, points, below)
                    return
                for target_sys in target_systems:
                    all_system_gift = auto.find_element(
                        f"mirror/shop/enhance_gifts/{target_sys}.png",
                        find_type="image_with_multiple_targets",
                        take_screenshot=True,
                    )
                    if all_system_gift and len(all_system_gift) > 0:
                        for g in all_system_gift:
                            if g[1] > dividing_line:
                                fusion_pos.append(g)
                if len(fusion_pos) < 2:
                    auto.mouse_click_blank(times=1)
                    return
                pos = fusion_pos.pop(0)
                auto.mouse_click(pos[0], pos[1])

            chance = 5
            while True:
                # retry() takes the next screenshot and checks connection state.
                if retry() is False:
                    raise self.RestartGame()
                auto.mouse_to_blank()
                shot = getattr(auto, "screenshot", None)
                if (recipe == "charge_hard_1.png" and self.endless_rich_shop and self._noir()
                        and self._decision_floor is not None and getattr(shot, "size", None) == (2560, 1440)):
                    if auto.find_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                        previous = self._direct_charge_receipt()
                        break
                elif auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                    previous = self._record_fusion_prompt(shot, "system", recipe=recipe)
                    break

                if chance < 0:
                    if len(fusion_pos) > 0:
                        pos = fusion_pos.pop(0)
                        auto.mouse_click(pos[0], pos[1])
                        chance = 5
                        continue
                    auto.mouse_click_blank(times=3)
                    return

                chance -= 1
                auto.click_element(
                    "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                    model="normal",
                )
        else:
            log.warning(f"体系饰品合成达到最大轮次上限({max_fuse_rounds})，主动退出防止死循环")
            auto.mouse_click_blank(times=1)

    def sell_gifts(self):
        scale = cfg.set_win_size / 1440

        def protect_coordinates(my_gift, coordinates, threshold=50):
            """将需要保护的坐标移除出列表"""
            if (
                abs(my_gift[0] - coordinates[0]) <= threshold * scale
                and abs(my_gift[1] - coordinates[1]) <= threshold * scale
            ):
                return True

            return False

        list_block = False
        system_sell = True
        sell_chance = 20
        second = None
        log.debug("开始执行饰品出售模块")
        while True:
            # 自动截图
            if auto.take_screenshot() is None:
                continue

            gift_sell = False

            if retry() is False:
                raise self.RestartGame()

            if self.second_system and self.second_system_action[0] and second is None:
                if protect_gift := auto.find_element(
                    f"mirror/shop/level_IV_gifts/{self.second_system_select}_level_IV.png"
                ):
                    second = protect_gift

            if auto.click_element("mirror/shop/sell_gift_assets.png"):
                continue

            if auto.click_element("mirror/shop/sell_gift_confirm_assets.png"):
                auto.sleep(1)
                continue

            if system_sell:
                for sell_system in self._disposable_systems():
                    my_sell_system = f"mirror/shop/enhance_gifts/{sell_system}.png"
                    if sell_gift := auto.find_element(my_sell_system):
                        if second is not None and protect_coordinates(sell_gift, second):
                            continue
                        else:
                            auto.mouse_click(sell_gift[0], sell_gift[1])
                            auto.sleep(cfg.mouse_action_interval)
                        auto.click_element(
                            "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                            model="normal",
                        )
                        auto.sleep(1)
                        if retry() is False:
                            raise self.RestartGame()
                        gift_sell = True
                        sell_chance -= 1
                        break

            if gift_sell:
                if sell_chance < 0:
                    return
                continue

            if list_block is False and auto.find_element("mirror/shop/gifts_list_block.png"):
                block_position = auto.find_element("mirror/shop/gifts_list_block.png")
                auto.mouse_drag(block_position[0], block_position[1], drag_time=1, dy=500)
                list_block = True
                second = None
                continue

            system_sell = False

            for commodity in self._discard_templates():
                if auto.click_element(commodity):
                    auto.click_element(
                        "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png",
                        model="normal",
                    )
                    auto.sleep(1)
                    gift_sell = True
                    break

            if gift_sell:
                continue

            auto.mouse_click_blank(times=3)
            auto.sleep(1)
            break

    def enter_fuse(self):
        loop_count = 15
        auto.model = "clam"
        auto.mouse_to_blank()
        log.debug("开始执行饰品合成前置模块")
        while True:
            if auto.take_screenshot() is None:
                continue

            if (
                self.fuse_IV is True
                and bool(self.second_system)
                and not self.fuse_second_IV
                and bool(self.second_system_action[0])
                and self.fuse_aggressive_switch is True
            ):
                if auto.click_element(f"mirror/shop/keyword/keyword_{self.second_system_select}.png"):
                    while auto.take_screenshot() is None:
                        continue
                    if auto.click_element("mirror/shop/fuse_gift_confirm_assets.png", model="normal"):
                        auto.sleep(0.5)
                        break
            else:
                if auto.click_element(f"mirror/shop/keyword/keyword_{self.system}.png"):
                    while auto.take_screenshot() is None:
                        continue
                    if auto.click_element("mirror/shop/fuse_gift_confirm_assets.png", model="normal"):
                        auto.sleep(0.5)
                        break
            if auto.click_element("mirror/shop/fuse_to_select_keyword_assets.png"):
                continue

            loop_count -= 1
            if loop_count < 10:
                auto.model = "normal"
            if loop_count < 5:
                auto.model = "aggressive"
            if loop_count < 0:
                log.error("无法合成ego饰品")
                return False

            # 进入合成页面
            if auto.click_element("mirror/shop/fuse_gift_assets.png"):
                continue

        return True

    def fuse_gift(self):
        # 优先合成固定公式体系饰品（如血雾、镇魂等），避免素材/经费被随机合成消耗
        if self.fuse_switch and not self.only_aggressive_fuse and not self.do_not_system_fuse:
            if self.fuse_system_gifts() is False:
                return False
            auto.mouse_click_blank(times=1)
        farm = self._farm_plan()
        if farm and farm.fixed_only:
            return
        # 激进合成
        if self.fuse_aggressive_switch and not self.only_system_fuse:
            log.debug("开始执行第一次激进合成")
            if self.enter_fuse() is False:
                return False
            self.fuse_useless_gifts_aggressive()
            auto.mouse_click_blank(times=1)
        if self.fuse_switch is False:
            if self.fuse_IV is True and self.after_level_IV is True and self.after_level_IV_select == 3:
                log.debug("合成四级后跳过商店，执行最后一次升级饰品")
                self.enhance_gifts()
            return
        # A second aggressive pass only gains new inputs after a real normal fusion.
        self._new_fusion_material = False
        # 普通合成
        if self.only_aggressive_fuse or self.only_system_fuse:
            pass
        else:
            log.debug("开始执行普通合成")
            if self.enter_fuse() is False:
                return False
            self.fuse_useless_gifts()
            auto.mouse_click_blank(times=1)

        # 再次激进合成
        if (self.fuse_aggressive_switch and self.fuse_IV is not True and not self.only_system_fuse
                and (not (self.farm_hard or self.endless_rich_shop) or self._new_fusion_material)):
            log.debug("开始执行第二次激进合成")
            if self.enter_fuse() is False:
                return False
            self.fuse_useless_gifts_aggressive()
            auto.mouse_click_blank(times=1)
        if self.fuse_switch is False:
            if self.fuse_IV is True and self.after_level_IV is True and self.after_level_IV_select == 3:
                log.debug("合成四级后跳过商店，执行最后一次升级饰品")
                self.enhance_gifts()
            return

    def _recovery_balance(self):
        try:
            balance = self._shop_field((2215, 180, 2420, 275))
            if re.fullmatch(r"[0-9]{1,5}", balance):
                return int(balance)
        except Exception as exc:
            log.debug(f"恢复菜单余额不可读: {exc}")
        return None

    def _recovery_offer(self, *, revive=False):
        # The third row revives one sinner. The second row heals the party.
        before = self._recovery_balance()
        try:
            quote = self._shop_field((2348, 800, 2435, 888) if revive else (2331, 539, 2437, 614))
            if re.fullmatch(r"[1-9][0-9]{0,3}", quote):
                return before, int(quote)
        except Exception as exc:
            log.debug(f"恢复菜单报价不可读: {exc}")
        return before, None

    def _party_heal_result(self):
        try:
            return (self._shop_field((69, 674, 1288, 880)).rstrip("。.") == "全体罪人的体力与理智值恢复了"
                    and self._shop_field((1620, 517, 2455, 652)).rstrip("。.") == "额外恢复")
        except Exception as exc:
            log.debug(f"全体恢复结果不可读: {exc}")
            return False

    def _send_party_heal(self) -> tuple[Image.Image, tuple] | None:
        """Use the input handler's own acknowledgement, not a template hit, on managed runs."""
        icon = "mirror/shop/heal_sinner/heal_all_sinner_assets.png"
        pos = auto.find_element(icon, model="clam")
        if not pos:
            return None
        frame = auto.screenshot
        offer = self._recovery_offer()
        scale = cfg.set_win_size / 1440
        # The second-row template covers x=2227..2375, y=637..746 at 1440p.
        # The normal click_element wrapper returns True even on a refused input.
        if (frame is not None and frame is auto.screenshot and frame.size == (round(2560*scale), round(1440*scale))
                and 2227*scale <= pos[0] <= 2375*scale and 637*scale <= pos[1] <= 746*scale
                and auto.mouse_click(round(pos[0]), round(pos[1])) is True):
            return frame, offer
        self._note_party_check("not_sent", frame, offer, False, None)
        return None

    @staticmethod
    def _recovery_shelf(offer: Image.Image | None, previous: Image.Image | None) -> bool:
        """A late shelf gets one passive check. No second leave or treatment input."""
        icon = "mirror/shop/shop_coins_assets.png"
        if offer is None:
            return bool(auto.find_element(icon, take_screenshot=True))
        first = None
        for i in range(2):
            if i:
                auto.sleep(.3)
            frame = auto.take_screenshot()
            if (frame is not None and frame is auto.screenshot and frame is not previous and frame is not offer
                    and frame is not first and frame.size == offer.size
                    and auto.find_element("mirror/shop/leave_assets.png", model="clam")
                    and _visible_roll_shelf(frame, cfg.set_win_size / 1440) and frame is auto.screenshot):
                return True
            first = frame
        return False

    def _note_party_check(self, state: str, frame: Image.Image | None, offer: tuple,
                          result: bool, shelf: int | None) -> None:
        book = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
        if self._decision_floor is not None and callable(getattr(book, "record", None)):
            book.record(self._decision_floor, "party_check", state=state, before=offer[0], quote=offer[1],
                        result=result, shelf=shelf, frame=frame)

    def _finish_party_heal(self, pending: tuple, frame: Image.Image | None, *, result: bool = False,
                           returned: bool = False) -> None:
        """Only a positive result followed by the quoted debit may count as party healing."""
        before, quote = pending
        after = None
        if frame is None:
            after = self._observed_shop_balance() if result and returned else None
        elif returned:
            shelf = auto.screenshot
            amount = self._observed_shop_balance()
            if shelf is auto.screenshot and type(amount) is int and amount >= 0:
                after = amount
        # Preserve the recovery ledger's unknown action shape. Even an unchanged
        # shelf does not establish that healing was free or took effect.
        reported = after if frame is None or (result and quote is not None) else None
        self._record_debit("party_heal", before, reported, quote=quote)
        if frame is None:
            return
        if quote is None:
            state = "no_quote"
        elif not result:
            state = "no_result"
        elif before is None or after is None:
            state = "unreadable"
        elif before - after != quote:
            state = "mismatch"
        else:
            return
        self._note_party_check(state, frame, pending, result, after)

    def heal_sinner(self, always_check_revive: bool = False):
        # 全体治疗与阵亡罪人复活
        advisor = getattr(self, "expert_advisor", None)
        needs_revive = bool(
            getattr(getattr(advisor, "watchdog", None), "memory", {}).get("needs_shop_revive", False)
        )
        checked_bar_revive = False
        max_revive_attempts = 12
        loop_count = 44 if needs_revive else 8
        auto.model = "clam"
        log.debug("开始执行罪人治疗模块")
        sinner_be_heal = False
        revived_any = False
        revive_attempts = 0
        healed_all = False
        pending_heal = None
        tracking = getattr(self, "_decision_floor", None) is not None
        checked = tracking and (self._managed_farm() or (
            self.endless_rich_shop and self._noir() and getattr(advisor, "noir_push", False) is True))
        party_checked = False
        offer_frame = None
        settled_menu = False
        revive_offer = pending_revive = None
        left_revive_result = False
        no_dead_left = False
        revive_blocked_by_cost = False
        last_known_cost: int | None = None
        cost_seeded = False

        def _confirm_cost_below_100() -> tuple[bool, int]:
            nonlocal last_known_cost
            m1 = self._get_cost(in_heal=True, report_health=False)
            if m1 >= 100:
                last_known_cost = m1
                return (False, m1)
            if m1 < 0:
                return (False, m1)
            auto.sleep(0.8)
            auto.take_screenshot()
            m2 = self._get_cost(in_heal=True, report_health=False)
            if m2 >= 100:
                last_known_cost = m2
                return (False, m2)
            opt3_red = False
            shot_chk = getattr(auto, "screenshot", None)
            if shot_chk is not None and getattr(shot_chk, "size", None):
                sw_c, sh_c = shot_chk.size
                if sw_c and sh_c:
                    opt3_roi = (
                        int(round(0.885 * sw_c)),
                        int(round(0.215 * sh_c)),
                        int(round(0.960 * sw_c)),
                        int(round(0.285 * sh_c)),
                    )
                    opt3_red = _has_red_cost_text(shot_chk, opt3_roi)
            if 0 <= m2 < 100 and (
                (last_known_cost is not None and last_known_cost <= 250)
                or opt3_red
                or (last_known_cost is None and m1 == m2 and m2 >= 10)
            ):
                return (True, m2)
            log.info(
                f"[ShopRevive] 忽略异常低经费误读 ({m1}/{m2}, last_known_cost={last_known_cost}, opt3_red={opt3_red})"
            )
            return (False, m2)

        def _clear_revive_flag() -> None:
            if advisor is not None and hasattr(advisor, "watchdog"):
                mem = getattr(advisor.watchdog, "memory", None)
                if isinstance(mem, dict) and mem.get("needs_shop_revive"):
                    from module.expert.self_audit import save_learned_memory

                    mem["needs_shop_revive"] = False
                    save_learned_memory(mem, advisor.memory_path)
                    log.info("[SelfAudit] 商店复活/治疗完成，已清除 needs_shop_revive")

        def _capture_color_or_fallback():
            try:
                shot_rgb = ScreenShot.take_screenshot(gray=False)
                if shot_rgb is not None:
                    return shot_rgb
            except Exception:
                pass
            return auto.take_screenshot()

        def _to_bgr(shot_img) -> np.ndarray | None:
            if shot_img is None:
                return None
            mode = getattr(shot_img, "mode", None)
            arr = np.array(shot_img)
            if arr.ndim == 3 and arr.shape[2] >= 3 and mode != "L":
                return arr[:, :, :3][:, :, ::-1]
            return None

        def _safe_ocr_txts_boxes(shot_img) -> tuple[list[str], list]:
            res = ocr.run(shot_img)
            txts_raw = getattr(res, "txts", None)
            boxes_raw = getattr(res, "boxes", None)
            txts = [str(t).strip() for t in txts_raw] if txts_raw is not None else []
            boxes = list(boxes_raw) if boxes_raw is not None else []
            return txts, boxes

        def _find_bottom_right_select_pos(
            txts_list: list[str],
            boxes_list: list,
            sw_val: int,
            sh_val: int,
        ) -> tuple[int, int] | None:
            if not sw_val or not sh_val:
                return None
            for txt_item, box_item in zip(txts_list, boxes_list):
                clean = str(txt_item).strip()
                if not clean or "要复活" in clean or "所选" in clean:
                    continue
                if any(tok in clean for tok in ("选择", "Select", "确认", "Confirm")):
                    try:
                        xs = [float(p[0]) for p in box_item]
                        ys = [float(p[1]) for p in box_item]
                        cx_b = sum(xs) / len(xs)
                        cy_b = sum(ys) / len(ys)
                        if cx_b >= 0.78 * sw_val and cy_b >= 0.80 * sh_val:
                            return (int(round(cx_b)), int(round(cy_b)))
                    except Exception:
                        continue
            return None

        def _open_single_revive() -> bool:
            nonlocal revive_offer
            if not (auto.click_element("复活一名罪人", find_type="text", model="clam")
                    or auto.click_element("复活所选罪人", find_type="text", model="clam")):
                return False
            if tracking:
                revive_offer = self._recovery_offer(revive=True)
            return True

        def _finish_revive_receipt(*, returned=False):
            nonlocal pending_revive, left_revive_result
            if pending_revive is not None:
                before, quote = pending_revive
                # Never use the animation, the estimated -100 or a later party heal.
                after = self._recovery_balance() if returned and left_revive_result else None
                self._record_debit("single_revive", before, after, quote=quote)
                pending_revive = None
                left_revive_result = False

        def _try_single_revive() -> bool:
            nonlocal revive_offer, pending_revive
            _finish_revive_receipt()
            offer, revive_offer = revive_offer, None
            if not _submit_single_revive():
                return False
            if tracking:
                pending_revive = offer or (None, None)
            return True

        def _submit_single_revive() -> bool:
            nonlocal sinner_be_heal
            auto.sleep(0.45)
            shot = _capture_color_or_fallback()
            if shot is None:
                return False
            txts, boxes = _safe_ocr_txts_boxes(shot)
            joined = " ".join(txts)
            sw, sh = getattr(shot, "size", (0, 0))
            existing_select_pos = _find_bottom_right_select_pos(txts, boxes, sw, sh)
            in_selector = ("选择要复活" in joined) or ("确认" in joined)
            bgr_before = _to_bgr(shot)
            before_slots = detect_revivable_sinner_slots(bgr_before) if bgr_before is not None else []
            if (
                not in_selector
                and existing_select_pos is None
                and not (any(k in joined for k in ("阵亡", "DEAD")) and before_slots)
            ):
                return False

            clicked_sinner = False
            clicked_slot_idx: int | None = None
            select_pos: tuple[int, int] | None = existing_select_pos
            if existing_select_pos is not None:
                clicked_slot_idx = before_slots[0][0] if before_slots else None
                clicked_sinner = True
                log.info(
                    f"[ShopRevive] 检测到已选中槽位且右下选择按钮就绪 pos={existing_select_pos} "
                    f"(待复活数={len(before_slots)})"
                )
            elif before_slots:
                clicked_slot_idx, cx_slot, cy_slot = before_slots[0]
                auto.mouse_click(cx_slot, cy_slot)
                clicked_sinner = True
                log.info(
                    f"[ShopRevive] 选中底栏阵亡罪人槽位 idx={clicked_slot_idx} pos=({cx_slot}, {cy_slot}) "
                    f"(待复活数={len(before_slots)})"
                )
            else:
                for txt, box in zip(txts, boxes):
                    if txt in {"0", "阵亡", "DEAD"} or txt.startswith("0/"):
                        try:
                            xs = [float(p[0]) for p in box]
                            ys = [float(p[1]) for p in box]
                            cx_b = sum(xs) / len(xs)
                            cy_b = sum(ys) / len(ys)
                            if 0.05 * sw <= cx_b <= 0.90 * sw and 0.18 * sh <= cy_b <= 0.96 * sh:
                                target_y = cy_b if cy_b >= 0.84 * sh else max(0.20 * sh, cy_b - 60 * (cfg.set_win_size / 1440))
                                auto.mouse_click(cx_b, target_y)
                                clicked_sinner = True
                                break
                        except Exception:
                            continue

            if not clicked_sinner:
                log.info("[ShopRevive] 选择要复活界面未发现可点击的阵亡罪人槽位")
                return False

            if existing_select_pos is None:
                auto.sleep(0.55)
                shot_sel = _capture_color_or_fallback()
                if shot_sel is not None:
                    txts_sel, boxes_sel = _safe_ocr_txts_boxes(shot_sel)
                    sw_sel, sh_sel = getattr(shot_sel, "size", (0, 0))
                    select_pos = _find_bottom_right_select_pos(txts_sel, boxes_sel, sw_sel, sh_sel)

            if select_pos is not None:
                auto.mouse_click(select_pos[0], select_pos[1])
                log.info(f"[ShopRevive] 点击右下确认选择按钮 pos={select_pos}")
                auto.sleep(0.65)
            else:
                auto.sleep(0.55)

            auto.take_screenshot()
            if auto.click_element("确认", find_type="text", model="clam") or auto.click_element(
                "mirror/shop/purchase_assets.png", model="clam"
            ):
                auto.sleep(0.65)
                sinner_be_heal = True
                log.info(f"[ShopRevive] 复活单名罪人已确认 (slot={clicked_slot_idx})")
                return True

            shot_after = _capture_color_or_fallback()
            if shot_after is not None:
                txts_after, boxes_after = _safe_ocr_txts_boxes(shot_after)
                joined_after = " ".join(txts_after)
                sw_after, sh_after = getattr(shot_after, "size", (0, 0))
                after_select_pos = _find_bottom_right_select_pos(txts_after, boxes_after, sw_after, sh_after)
                entered_result = any(k in joined_after for k in ("结果", "额外恢复", "选择恢复类型", "离开"))
                bgr_after = _to_bgr(shot_after)
                if ("选择要复活" in joined_after) and (not entered_result) and bgr_after is not None:
                    after_slots = detect_revivable_sinner_slots(bgr_after)
                else:
                    after_slots = []
                remaining_ids = {s[0] for s in after_slots}
                slot_gone = (
                    clicked_slot_idx is not None
                    and bgr_after is not None
                    and (not entered_result)
                    and (clicked_slot_idx not in remaining_ids or len(after_slots) < len(before_slots))
                )
                preselected_confirmed = (
                    existing_select_pos is not None
                    and after_select_pos is None
                    and len(after_slots) <= len(before_slots)
                )
                if entered_result or ("选择要复活" not in joined_after) or slot_gone or preselected_confirmed:
                    sinner_be_heal = True
                    log.info(
                        f"[ShopRevive] 复活单名罪人已直接生效 (slot={clicked_slot_idx}, "
                        f"result={entered_result}, 剩余待复活={len(after_slots)})"
                    )
                    return True

            auto.click_element("取消", find_type="text", model="clam")
            auto.sleep(0.3)
            return False

        while True:
            if auto.take_screenshot() is None:
                continue

            if (not cost_seeded) or (last_known_cost is None):
                on_main_shop = bool(auto.find_element("mirror/shop/shop_coins_assets.png"))
                init_cost = self._read_cost_quiet(in_heal=(not on_main_shop), report_health=False)
                if init_cost >= 100:
                    last_known_cost = init_cost
                    cost_seeded = True
                elif on_main_shop and init_cost >= 0:
                    last_known_cost = init_cost
                    cost_seeded = True

            loop_count -= 1
            if loop_count < 2:
                auto.model = "normal"
            if loop_count < 0:
                log.debug("无需治疗或跳过治疗模块")
                break

            in_heal_menu = bool(auto.find_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png"))
            if in_heal_menu and offer_frame is not None and pending_heal and not settled_menu:
                # A late result can still replace the menu. Use one of the existing
                # passes for a fresh read, never a second request.
                settled_menu = True
                auto.sleep(.25)
                continue
            party_result = (pending_heal is not None and not in_heal_menu
                            and (offer_frame is None or auto.screenshot is not offer_frame)
                            and self._party_heal_result())
            in_revive_select = not party_result and bool(auto.find_element("选择要复活", find_type="text", model="clam"))
            if in_heal_menu and not in_revive_select:
                _finish_revive_receipt(returned=True)
                revive_offer = None
            if (
                always_check_revive
                and (not needs_revive)
                and (not checked_bar_revive)
                and in_heal_menu
                and (not in_revive_select)
            ):
                checked_bar_revive = True
                if _open_single_revive():
                    auto.sleep(0.35)
                    if auto.find_element("选择要复活", find_type="text", model="clam", take_screenshot=True):
                        needs_revive = True
                        loop_count = max(loop_count, 36)
                        log.info("[ShopRevive] 硬牢高层探测第3项成功打开复活界面，自动开启复活流程")
                        continue
                    log.info("[ShopRevive] 硬牢高层第3项复活未激活（全员存活或经费不足），继续常规恢复")
            in_result_screen = party_result or (
                (not in_heal_menu)
                and (not in_revive_select)
                and bool(
                    auto.find_element("额外恢复", find_type="text", model="clam")
                    or auto.find_element("选择恢复类型", find_type="text", model="clam")
                )
            )
            revive_done = (
                (not needs_revive)
                or no_dead_left
                or revive_blocked_by_cost
                or (revive_attempts >= max_revive_attempts)
            )

            if in_result_screen:
                if not revive_done:
                    low_cost, money = _confirm_cost_below_100()
                    if low_cost:
                        revive_blocked_by_cost = True
                        revive_done = True
                        log.info(f"[ShopRevive] 结果界面检测经费不足 100 ({money})，停止继续单人复活")
                if (not revive_done) or (not healed_all):
                    if pending_heal is not None:
                        # A different recovery could be charged before we see the shelf.
                        self._finish_party_heal(pending_heal, offer_frame)
                        pending_heal = offer_frame = None
                    if auto.click_element("额外恢复", find_type="text", model="clam") or auto.click_element(
                        "选择恢复类型", find_type="text", model="clam"
                    ):
                        if pending_revive is not None and not party_result:
                            left_revive_result = True
                        auto.sleep(0.55)
                        log.info("[ShopRevive] 结果界面点击额外恢复返回治疗菜单")
                        continue
                revive_fully_cleared = (not needs_revive and sinner_be_heal) or (
                    revived_any and no_dead_left and not revive_blocked_by_cost
                )
                result_frame = auto.screenshot
                if auto.click_element("离开", find_type="text", model="clam") or auto.click_element(
                    "mirror/shop/heal_sinner/heal_sinner_return_assets.png"
                ):
                    auto.sleep(0.6)
                    if self._recovery_shelf(offer_frame, result_frame):
                        if pending_heal is not None:
                            self._finish_party_heal(pending_heal, offer_frame, result=party_result, returned=True)
                            pending_heal = None
                        if revive_fully_cleared:
                            _clear_revive_flag()
                        break
                    if offer_frame is not None:
                        self._finish_party_heal(pending_heal, offer_frame, result=party_result)
                        pending_heal = None
                        break
                    continue

            if (
                (in_heal_menu or in_revive_select)
                and needs_revive
                and not no_dead_left
                and not revive_blocked_by_cost
                and revive_attempts < max_revive_attempts
            ):
                if in_revive_select:
                    if _try_single_revive():
                        revived_any = True
                        if last_known_cost is not None:
                            last_known_cost = max(0, last_known_cost - 100)
                        revive_attempts += 1
                    else:
                        no_dead_left = True
                    continue

                if revive_attempts > 0:
                    low_cost, money = _confirm_cost_below_100()
                    if low_cost:
                        revive_blocked_by_cost = True
                        log.info(f"[ShopRevive] 经费不足 100 ({money})，停止继续单人复活")
                        continue

                revive_attempts += 1
                if auto.click_element("复活全体罪人", find_type="text", model="clam"):
                    auto.sleep(0.6)
                    if (
                        auto.click_element("确认", find_type="text", model="clam")
                        or auto.find_element("额外恢复", find_type="text", model="clam", take_screenshot=True)
                        or auto.find_element("离开", find_type="text", model="clam")
                    ):
                        auto.sleep(0.6)
                        revived_any = True
                        sinner_be_heal = True
                        no_dead_left = True
                        continue
                    auto.click_element("取消", find_type="text", model="clam")
                    continue
                elif _open_single_revive():
                    if _try_single_revive():
                        revived_any = True
                        if last_known_cost is not None:
                            last_known_cost = max(0, last_known_cost - 100)
                    else:
                        no_dead_left = True
                    continue
                else:
                    no_dead_left = True
                    continue

            if in_revive_select and (not needs_revive or no_dead_left or revive_blocked_by_cost or revive_attempts >= max_revive_attempts):
                if (
                    not auto.click_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png")
                    and not auto.click_element("取消", find_type="text", model="clam")
                    and not auto.click_element("复活一名罪人", find_type="text", model="clam")
                ):
                    scale = cfg.set_win_size / 1440
                    auto.mouse_click(int(round(1280 * scale)), int(round(200 * scale)))
                auto.sleep(0.4)
                continue

            if in_heal_menu and not in_result_screen and not in_revive_select and not healed_all and not party_checked:
                if checked:
                    party_checked = True
                    attempt = self._send_party_heal()
                    sent = attempt is not None
                    if attempt:
                        offer_frame, pending_heal = attempt
                else:
                    sent = auto.click_element("mirror/shop/heal_sinner/heal_all_sinner_assets.png")
                    if sent and tracking:
                        pending_heal = self._recovery_offer()
                if sent:
                    healed_all = True
                    sinner_be_heal = True
                    auto.sleep(0.55)
                    continue

            revive_done = (
                (not needs_revive)
                or no_dead_left
                or revive_blocked_by_cost
                or (revive_attempts >= max_revive_attempts)
            )
            revive_fully_cleared = (not needs_revive and sinner_be_heal) or (
                revived_any and no_dead_left and not revive_blocked_by_cost
            )

            menu_frame = auto.screenshot
            if sinner_be_heal is True and revive_done and auto.click_element(
                "mirror/shop/heal_sinner/heal_sinner_return_assets.png"
            ):
                if self._recovery_shelf(offer_frame, menu_frame):
                    if pending_heal is not None and offer_frame is not None:
                        self._finish_party_heal(pending_heal, offer_frame, returned=True)
                        pending_heal = None
                    if revive_fully_cleared:
                        _clear_revive_flag()
                    break
                if offer_frame is not None:
                    break
                if auto.find_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png"):
                    continue

            if in_heal_menu and revive_done:
                auto.click_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png")
                if revive_fully_cleared:
                    _clear_revive_flag()
                break

            if loop_count < (20 if needs_revive else 3):
                low_cost, _ = _confirm_cost_below_100()
                if low_cost:
                    log.debug("金币不足，无法治疗罪人")
                    break

            if auto.click_element("mirror/shop/heal_sinner/heal_sinner_assets.png"):
                continue

            if retry() is False:
                raise self.RestartGame()

        _finish_revive_receipt()
        if pending_heal is not None:
            self._finish_party_heal(pending_heal, offer_frame)

    def enhance_gifts(self):
        def enhance_selected(system, tier=None, *, special=None, check=None):
            if self._decision_floor is None:
                return self.ego_gift_to_power_up()
            self._upgrade_context = {"system": system, "tier": tier, "special": special}
            try:
                if check is not None:
                    return self.ego_gift_to_power_up(check=check, deadline=enhance_deadline)
                return self.ego_gift_to_power_up()
            finally:
                self._upgrade_context = None

        _ENHANCE_SCAN_REGION_REL = {
            "left": 0.5151,
            "top": 0.3380,
            "right": 0.8844,
            "bottom": 0.7130,
        }

        def _filter_enhance_gift_scan_points(points, screen_size):
            if not points or not screen_size:
                return points

            width, height = screen_size
            if not width or not height:
                return points

            left = int(round(_ENHANCE_SCAN_REGION_REL["left"] * width))
            top = int(round(_ENHANCE_SCAN_REGION_REL["top"] * height))
            right = int(round(_ENHANCE_SCAN_REGION_REL["right"] * width))
            bottom = int(round(_ENHANCE_SCAN_REGION_REL["bottom"] * height))

            return [
                point
                for point in points
                if left <= int(point[0]) <= right and top <= int(point[1]) <= bottom
            ]

        def check_enhanced(pos):
            for p in self.enhance_gifts_list:
                if abs(pos[0] - p[0]) <= 10 and abs(pos[1] - p[1]) <= 10:
                    return True
            return False

        log.debug("开始执行饰品升级模块")
        self.enhance_gifts_list = []
        initial_frame = auto.screenshot
        initial_cost = self._get_cost()
        # Reuse the shelf reading already taken for affordability. Diagnostics
        # may explain a gap later, never change the quoted price or a debit.
        if (self._decision_floor is not None and (self.endless_rich_shop or self._managed_farm())
                and initial_frame is not None and initial_frame is auto.screenshot
                and type(initial_cost) is int and initial_cost >= 0):
            book = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
            shops = getattr(book, "floors", {}).get(self._decision_floor, {}).get("shops", [])
            if (shops and shops[-1].get("returned") is False and not shops[-1].get("unconfirmed")
                    and auto.find_element("mirror/shop/leave_assets.png", model="clam")
                    and _visible_roll_shelf(initial_frame, cfg.set_win_size / 1440)):
                self._upgrade_entry = (shops[-1], initial_cost, initial_frame)
        if 0 <= initial_cost < MIN_ENHANCE_COST:
            log.info(f"剩余经费不足 ({initial_cost})，跳过饰品强化")
            return True

        my_scale = cfg.set_win_size / 1440
        loop_try_count = 10
        while True:
            if auto.take_screenshot() is None:
                continue
            if button := auto.find_element("mirror/shop/sort_button_assets.png"):
                auto.mouse_click(button[0], button[1])
                auto.mouse_click(button[0], button[1] + 200 * my_scale)
                break
            if auto.click_element("mirror/shop/enhance_gifts_assets.png"):
                auto.sleep(0.6)
                continue
            auto.mouse_click_blank()
            loop_try_count -= 1
            if loop_try_count < 0:  # issue 171
                if retry() is False:
                    raise self.RestartGame()
                return False

        loop_count = 16
        auto.model = "clam"
        system_level_IV = False
        second_system_level_IV = False
        piece_enhanced = False
        unpriced_detail = False
        stale_count = 0
        scrolled_down = False
        enhance_deadline = time.monotonic() + (120.0 if bool(getattr(self, "endless_rich_shop", False)) else 90.0)
        while time.monotonic() < enhance_deadline:
            advisor_hb = getattr(self, "expert_advisor", None)
            pb_handler = getattr(advisor_hb, "progress_heartbeat", None) if advisor_hb else None
            if pb_handler is not None:
                pb_handler.touch("shop", detail="enhance_gifts step")
            if auto.take_screenshot() is None:
                continue

            next_gift = True
            cost_exhausted = False

            # 升级本体系四级
            if not system_level_IV:
                if level_IV := auto.find_element(f"mirror/shop/level_IV_gifts/{self.system}_level_IV.png"):
                    if check_enhanced(level_IV) is False and not _card_has_max_badge(
                        auto.screenshot, level_IV, my_scale
                    ):
                        if auto.mouse_click(level_IV[0], level_IV[1]) is False:
                            break
                        if enhance_selected(self.system, 4) is False:
                            break
                        self.enhance_gifts_list.append(level_IV)
                    system_level_IV = True
                    continue

            # 升级第二体系四级
            if self.second_system and self.second_system_action[3] and second_system_level_IV is False:
                if self.second_system_setting == 1 or (self.second_system_setting == 0 and self.fuse_IV is True):
                    if level_IV_2 := auto.find_element(
                        f"mirror/shop/level_IV_gifts/{self.second_system_select}_level_IV.png"
                    ):
                        if check_enhanced(level_IV_2) is False and not _card_has_max_badge(
                            auto.screenshot, level_IV_2, my_scale
                        ):
                            if auto.mouse_click(level_IV_2[0], level_IV_2[1]) is False:
                                break
                            if enhance_selected(self.second_system_select, 4) is False:
                                break
                            self.enhance_gifts_list.append(level_IV_2)
                        second_system_level_IV = True
                        continue

            # 优先升级缘分残片（满级+10人格等级）
            if not piece_enhanced:
                if piece_pos := auto.find_element("mirror/shop/must_purchase/piece_of_relationship.png"):
                    if check_enhanced(piece_pos) is False and not _is_enhance_card_unupgradable(
                        auto.screenshot, piece_pos, my_scale
                    ):
                        if auto.mouse_click(piece_pos[0], piece_pos[1]) is False:
                            break
                        if enhance_selected(None, special="piece_of_relationship") is False:
                            break
                        self.enhance_gifts_list.append(piece_pos)
                    piece_enhanced = True
                    continue
                piece_enhanced = True

            if not self.first_gift_enhance and not system_level_IV and not unpriced_detail:
                if f_gift := auto.find_element(f"mirror/shop/enhance_gifts/big_{self.system}.png"):
                    # At 1440p the large emblem at (545, 582) belongs to the
                    # detail pane. It can show the last fusion, with no quote.
                    if (self._managed_farm() and abs(f_gift[0] - 545 * my_scale) <= 30 * my_scale
                            and abs(f_gift[1] - 582 * my_scale) <= 30 * my_scale):
                        if (not auto.find_element("mirror/shop/sort_button_assets.png")
                                or auto.find_element("mirror/shop/power_up_confirm_assets.png")):
                            break
                        balance, price = _upgrade_header(auto.screenshot)
                        if balance < MIN_ENHANCE_COST:
                            break
                        if price is None:
                            # Skip only this shortcut for this visit. Each actual
                            # card must still provide its own affordable quote.
                            unpriced_detail = True
                            log.info("详情栏无强化报价，改查库存卡片")
                    if not unpriced_detail:
                        if check_enhanced(f_gift) is False and not _card_has_max_badge(
                            auto.screenshot, f_gift, my_scale
                        ):
                            if auto.mouse_click(f_gift[0], f_gift[1]) is False:
                                break
                            if enhance_selected(self.system, special="opening") is False:
                                break
                            self.enhance_gifts_list.append(f_gift)
                        self.first_gift_enhance = True
                        continue

            enhance_targets = [self.system]
            if (
                self.second_system
                and self.second_system_action[3]
                and (self.second_system_setting == 1 or self.fuse_IV is True)
                and self.second_system_select not in enhance_targets
            ):
                enhance_targets.append(self.second_system_select)
            if self.second_system and not self._managed_farm():
                for syn_sys in ("poise", "tremor"):
                    if syn_sys not in self.shop_sell_list and syn_sys not in enhance_targets:
                        enhance_targets.append(syn_sys)

            screen_size = auto.screenshot.size if auto.screenshot is not None else None
            def visible_groups():
                for system in enhance_targets:
                    points = auto.find_element(f"mirror/shop/enhance_gifts/{system}.png",
                                               find_type="image_with_multiple_targets")
                    if points:
                        ordered = sorted(points, key=lambda x: (x[1], x[0]))
                        yield system, _filter_enhance_gift_scan_points(ordered, screen_size)

            groups = visible_groups()
            if self._managed_farm():
                groups = _farm_upgrade_choices(auto.screenshot, groups, my_scale)
            for target_sys, gifts in groups:
                if gifts:
                    if self.endless_rich_shop and len(gifts) > 1:
                        gifts = _rank_upgrade_tags(auto.screenshot, gifts, my_scale)
                    for tag in gifts:
                        if self.endless_rich_shop or self._managed_farm():
                            gift = _upgrade_target(auto.screenshot, tag, my_scale)
                        else:
                            gift = tag if not _is_enhance_card_unupgradable(auto.screenshot, tag, my_scale) else None
                        if gift is None or check_enhanced(gift):
                            continue
                        cur_cost = self._read_cost_quiet(report_health=False)
                        if 0 <= cur_cost < MIN_ENHANCE_COST:
                            cost_exhausted = True
                            next_gift = False
                            break
                        tier = _upgrade_tier(auto.screenshot, tag, my_scale) if self._decision_floor is not None else None
                        before = auto.screenshot
                        selected = auto.mouse_click(gift[0], gift[1])
                        result = False if selected is False else enhance_selected(target_sys, tier)
                        if isinstance(result, _FarmCardCheck):
                            self.enhance_gifts_list.append(gift)
                            if selected is True and not scrolled_down and time.monotonic() < enhance_deadline:
                                visible = _farm_upgrade_choices(auto.screenshot, visible_groups(), my_scale)
                                other = self._other_farm_card(result, groups, visible, before)
                                if (other and time.monotonic() < enhance_deadline
                                        and auto.mouse_click(*other) is True):
                                    enhance_selected(self.second_system_select, 1, check=result)
                            # The new panel gets at most one fresh quote. Never retry either position.
                            cost_exhausted = True
                            next_gift = False
                            break
                        if result is False:
                            cost_exhausted = True
                            next_gift = False
                            break
                        self.enhance_gifts_list.append(gift)
                        next_gift = False
                        if self.endless_rich_shop or self._managed_farm():
                            break  # Re-read the shelf after each attempted enhancement.
                if cost_exhausted or ((self.endless_rich_shop or self._managed_farm()) and not next_gift):
                    break

            if cost_exhausted:
                break

            if next_gift and not scrolled_down:
                did_scroll = False
                previous_page = auto.screenshot
                if block_pos := auto.find_element("mirror/shop/gifts_list_block.png"):
                    auto.mouse_drag(block_pos[0], block_pos[1], drag_time=0.6, dy=360 * my_scale)
                    did_scroll = True
                elif auto.screenshot is not None:
                    w, h = auto.screenshot.size
                    try:
                        did_scroll = bool(auto.mouse_scroll_at(round(0.70 * w), round(0.52 * h), -6))
                    except InputAttributeError:
                        did_scroll = False
                scrolled_down = True
                if did_scroll:
                    auto.sleep(0.45)
                    w, h = previous_page.size
                    roi = (round(.5151 * w), round(.338 * h), round(.8844 * w), round(.713 * h))
                    if not _list_changed(previous_page, auto.take_screenshot(), roi) or not auto.find_element(
                        "mirror/shop/sort_button_assets.png"
                    ):
                        break
                    self.enhance_gifts_list.clear()
                    continue

            if not next_gift:
                if not (self.endless_rich_shop or self._managed_farm()):
                    break
                stale_count = 0
                continue

            stale_count += 1
            if stale_count > 1:
                log.debug("未找到可升级饰品，退出升级模块")
                break

            loop_count -= 1
            if loop_count < 0:
                log.debug("升级循环达到上限，退出升级模块")
                break

        if retry() is False:
            raise self.RestartGame()

    def after_fuse_IV(self):
        self.fuse_IV = True
        if self.after_level_IV:
            if self.after_level_IV_select == 0:
                self.fuse_switch = False
                self.fuse_aggressive_switch = False
                log.info("合成四级，切换到出售模式")
            elif self.after_level_IV_select == 1:
                self.fuse_aggressive_switch = False
                log.info("合成四级，切换到非激进模式")
            elif (
                self.after_level_IV_select == 2
                and bool(self.second_system)
                and not self.fuse_second_IV
                and bool(self.second_system_action[0])
            ):
                self.fuse_aggressive_switch = True
                log.debug("合成四级，切换到第二体系四级合成")
            elif self.after_level_IV_select == 2 and bool(self.second_system) and self.fuse_second_IV:
                self.fuse_aggressive_switch = False
                log.info("双体系四级饰品均已合成，切换到非激进模式")
            elif self.after_level_IV_select == 3:
                log.info("合成四级，跳过之后商店")
                for i in range(5):
                    self.ignore_shop[i] = True
            else:
                self.fuse_switch = False
                self.fuse_aggressive_switch = False
                log.info("合成四级但设置出错，切换到出售模式")
            return
        self.fuse_aggressive_switch = False
        log.info("合成四级，切换到非激进模式")

    @staticmethod
    def _skill_card_sold(position):
        # The same sold label is drawn above each skill card in both shop layouts.
        if not position:
            return False
        x, y = position
        scale = cfg.set_win_size / 1440
        box = (round(x - 134 * scale), round(y - 227 * scale), round(x + 134 * scale), round(y - 124 * scale))
        if box[0] < 0 or box[1] < 0:
            return False
        return bool(auto.find_element("mirror/shop/ID_skill_replace_0_purchased_assets.png",
                                      model="aggressive", my_crop=box, threshold=0.88))

    def _skill_purchased(self, slot, *, ordinary=False, fresh=False):
        if ordinary:
            card = "mirror/shop/skill_replacement_assets.png"
        else:
            card = f"mirror/shop/super_shop_skill_replacement_{slot or 1}_assets.png"
        position = auto.find_element(card, model="clam", take_screenshot=fresh)
        if position and not ordinary and slot == 0:
            # The purchased search card loses its icon. Its neighboring price
            # stays visible. Use the column spacing only for reading, never for clicks.
            position = (position[0] - 307 * cfg.set_win_size / 1440, position[1])
        return self._skill_card_sold(position)

    def _selected_skill_offer(self, coin):
        # The first checkmark selects an option. Its screenshot still contains
        # the price of that option, not the price of either adjacent column.
        scale = cfg.set_win_size / 1440
        x, y = (int(v) / scale for v in coin)
        price = self._shop_field((x + 20, y - 34, x + 100, y + 34))
        # With the coin rim visible, a two-digit 8 can look like B. Require
        # two numeric crops on this choice frame, then verify the separate quote.
        if re.fullmatch(r"B[0-9]", price):
            inner = self._shop_field((x + 29, y - 35, x + 100, y + 35))
            if (inner != "8" + price[1] or
                    self._shop_field((x + 32, y - 34, x + 94, y + 34)) != inner):
                return None
            price = inner
        if not re.fullmatch(r"[1-9][0-9]{0,3}", price):
            return None
        title = self._shop_field((438, 206, 1090, 338))
        if not re.fullmatch(r"替换[一-鿿·]{1,12}的技能", title):
            return None
        return title, int(price)

    def _skill_quote_error(self, offer, before, *, requested_sinner=None):
        """Explain the first failed check without repeating OCR or submitting a purchase."""
        if not offer:
            return "技能选项或原价未读清"
        title, price = offer
        prompt = self._shop_field((932, 947, 1623, 1030))
        if prompt.rstrip("？?") != f"是否消耗{price}经费进行技能替换":
            return "购买提示或报价不符"
        if self._shop_field((1540, 1041, 1725, 1127)) != "购买":
            return "未识别到购买按钮"
        if self._shop_field((438, 206, 1090, 338)) != title:
            return "技能替换对象不符"
        if requested_sinner is not None or self._noir() or self._managed_farm() or self._reserve_for_frontline():
            matches = [i for i, name in enumerate(all_sinners_name_zh) if name in title[2:-3]]
            allowed = [requested_sinner] if requested_sinner is not None else self._skill_sinner_indices()
            if (self._noir() or self._managed_farm()) and (self.skill_replacement_mode != 0 or (
                    requested_sinner is not None and requested_sinner not in self._skill_sinner_indices())):
                return "充震换招对象或模式不符" if self._noir() else "困五换招对象或模式不符"
            if len(matches) != 1 or matches[0] not in allowed:
                return "技能替换对象不符"
        old = self._shop_field((1935, 225, 2057, 325), empty=None)
        if old == "" and self._managed_farm() and _coin_skill_quote(auto.screenshot, before, price):
            return None
        if old is None and _three_digit_skill_balance(auto.screenshot, before, price):
            return None
        if not old or not re.fullmatch(r"[0-9]{1,5}", old):
            return "当前余额未读清"
        if before is None and self._decision_floor is None:
            before = int(old)
        if type(before) is not int or before != int(old):
            if type(before) is int and old == str(before)[:-1]:
                if (_shifted_skill_balance(auto.screenshot, before, price)
                        or compact_skill_balance(auto.screenshot, before, price)):
                    return None
                if (type(price) is int and 100 <= before-price < before and 1000 <= before <= 9999
                        and self._shop_field((2104, 223, 2227, 333)) == str(before-price)
                        and _four_digit_skill_balance(auto.screenshot, before, price, clipped_old=True)):
                    return None
            return "当前余额与货架不符"
        # On a 4→3 digit change the separator arrow extends to x=2101.
        # Including it can produce a second OCR token beside the actual quote.
        new = self._shop_field((2104, 223, 2227, 333))
        # A bright edge after the fourth digit can be read as punctuation.
        # Never accept a stripped value without two clean reads and the debit equation.
        if re.fullmatch(r"[1-9][0-9]{3}\.", new) and new == f"{before - price}.":
            inner = self._shop_field((2104, 234, 2221, 320))
            if inner == str(before - price):
                wide = self._shop_field((2104, 225, 2234, 325))
                if wide == inner or (wide == new and _four_digit_skill_balance(auto.screenshot, before, price)):
                    new = inner
        if not re.fullmatch(r"[0-9]{1,5}", new) or before - price != int(new):
            return "预计余额与报价不符"
        return None

    def _skip_exhausted_skill(self, *, refresh_shelf=False):
        """An unavailable S1 cannot produce a 1→3 quote. Leave only a known, unchanged choice page."""
        # The left ornament can be read as a separate 口 beside SKILL1x0.
        stock = (1210, 250, 1378, 318)
        if self._shop_field(stock, skill_stock=True).upper() not in {"SKILL1X0", "SKILL1×0"}:
            return False
        title_box = (438, 206, 1090, 338)
        title = self._shop_field(title_box)
        if (not re.fullmatch(r"替换[一-鿿·]{1,12}的技能", title) or auto.take_screenshot() is None
                or self._shop_field(title_box) != title
                or self._shop_field(stock, skill_stock=True).upper() not in {"SKILL1X0", "SKILL1×0"}
                or self._shop_field((1540, 1041, 1725, 1127)) != "确认"
                or self._shop_field((947, 1040, 1187, 1127)) != "取消"):
            return True
        scale = cfg.set_win_size / 1440
        auto.mouse_click(round(1067 * scale), round(1084 * scale))
        auto.sleep(0.5)
        if refresh_shelf:
            # The next fixed slot is located on the current frame. Portrait
            # search and the outer shop loop already refresh their own frames.
            auto.take_screenshot()
        advisor = getattr(self, "expert_advisor", None)
        if self.endless_rich_shop and self._charge_pair() and hasattr(advisor, "exhausted_s1"):
            matches = [i for i, name in enumerate(all_sinners_name_zh) if name in title[2:-3]]
            if len(matches) == 1 and matches[0] in self._skill_sinner_indices():
                advisor.exhausted_s1.add(matches[0])
                ledger = getattr(advisor, "decision_ledger", None)
                if ledger:
                    ledger.record(self._decision_floor, "empty_s1", sinner=matches[0])
        log.info("当前人格一技能数量为零，取消本次替换选择")
        return True

    def _ordinary_choice(self, coin, before):
        offer = self._selected_skill_offer(coin)
        if (not offer or type(before) is not int or before < offer[1]
                or self._shop_field((2024, 224, 2186, 331)) != str(before)
                or self._shop_field((1540, 1041, 1725, 1127)) != "确认"
                or self._shop_field((947, 1040, 1187, 1127)) != "取消"):
            return None
        left = 1210 if cfg.set_win_size == 1440 else 1218
        stock = self._shop_field((left, 250, 1378, 318), skill_stock=True).upper()
        if re.fullmatch(r"SKILL1[X×][1-6]", stock):
            return offer, stock
        return None

    def _select_ordinary_skill(self, coins, before, choice):
        # A click on the price ribbon sometimes leaves all three cards dark.
        # Use the card itself, then require a fresh selection before the first checkmark.
        scale = cfg.set_win_size / 1440
        auto.mouse_click(round(1920 * scale), round(610 * scale))
        for delay in (0.5, 0.25):
            auto.sleep(delay)
            if auto.take_screenshot() is None or self._ordinary_choice(coins[2], before) != choice:
                raise SkillQuoteRejected("技能选择页已变化，未提交购买")
            border = _ordinary_skill_border(auto.screenshot, coins, cfg.set_win_size)
            if border == "right":
                return True
            if border != "empty":
                raise SkillQuoteRejected("技能卡高亮未确认，未提交购买")
        # Two matching empty selectors. Only leave via Cancel and require the same unpaid shelf.
        auto.mouse_click(round(1067 * scale), round(1084 * scale))
        auto.sleep(0.5)
        if (auto.take_screenshot() is None or not auto.find_element(
                "mirror/shop/skill_replacement_assets.png", model="clam") or self._visible_shelf_balance() != before):
            raise SkillQuoteRejected("取消技能选择后未核实原货架，未提交购买")
        log.info("技能卡未选中，已取消并核实原货架余额，跳过本次替换")
        return False

    def _replace_selected_skill(self, *, before=None, slot=0, ordinary=False, requested_sinner=None):
        """Return whether a confirmation was sent, independently of the debit evidence."""
        modes = {3: (1, 0), 4: (0, 1)}.get(self.skill_replacement_mode, (self.skill_replacement_mode,))
        for mode in modes:
            if mode not in (0, 1, 2):
                return False
            coins = auto.find_element(
                "mirror/shop/skill_replacement_coins.png",
                find_type="image_with_multiple_targets",
                take_screenshot=True,
            )
            # 购买成功关闭界面或识别不完整时停止，不猜测选项位置。
            if not coins or len(coins) != 3:
                return False
            if self.skill_replacement_mode == 0 and self._skip_exhausted_skill(refresh_shelf=slot in (1, 2)):
                return False
            coins = sorted(coins, key=lambda x: x[0])
            select_mode = 2 - mode
            choice = None
            if (ordinary and self.skill_replacement_mode == 0 and requested_sinner is None
                    and _ordinary_skill_border(auto.screenshot, coins, cfg.set_win_size) == "empty"):
                choice = self._ordinary_choice(coins[2], before)
            if choice:
                if not self._select_ordinary_skill(coins, before, choice):
                    return False
            else:
                auto.mouse_click(coins[select_mode][0], coins[select_mode][1])
                auto.sleep(0.5)
            confirm = "mirror/shop/skill_replacement_confirm_assets.png"
            if not auto.click_element(confirm, model="clam", take_screenshot=not choice):
                continue
            choice_frame = auto.screenshot
            offer = self._selected_skill_offer(coins[select_mode])
            if retry() is False:
                raise self.RestartGame()
            auto.sleep(0.5)
            # Both screens use the same checkmark at the same location. Never
            # infer a purchase prompt from its position, or repeat the first click.
            buy = auto.find_element(confirm, model="clam", take_screenshot=True)
            if buy:
                if reason := self._skill_quote_error(offer, before, requested_sinner=requested_sinner):
                    ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
                    if ledger is not None and self._decision_floor is not None:
                        ledger.record(self._decision_floor, "skill_refusal", reason=reason, slot=slot, before=before,
                                      offer=offer, choice_frame=choice_frame, quote_frame=auto.screenshot)
                    log.warning(f"技能替换未提交，{reason}，货架经费={before}，选项={offer}，栏位={slot}")
                    raise SkillQuoteRejected("技能替换报价或画面不符，未提交购买")
                auto.mouse_action_with_pos(buy, offset=False)
                if retry() is False:
                    raise self.RestartGame()
                auto.sleep(0.5)
                if auto.find_element(confirm, model="clam", take_screenshot=True):
                    self._record_debit("skill_replacement", before, None)
                    raise RuntimeError("技能购买窗口仍在，停止重复提交")
            if self._decision_floor is not None:
                purchased = self._skill_purchased(slot, ordinary=ordinary)
                after = self._visible_shelf_balance() if purchased else None
                expected = before - offer[1] if offer and type(before) is int else None
                # The debit animation can obscure the digits even when the
                # sold label is visible. Read one new frame without clicking.
                if buy and (not purchased or after != expected):
                    purchased = self._skill_purchased(slot, ordinary=ordinary, fresh=True)
                    after = self._visible_shelf_balance() if purchased else None
                if purchased:
                    self.replacement = 3 if ordinary else self.replacement + 1
                if offer and after != expected:
                    after = None
                selection = None
                if buy and offer and purchased and after is not None:
                    selection = {"sinner": offer[0][2:-3], "source": "search" if requested_sinner is not None else "shelf"}
                self._record_debit("skill_replacement", before, after, selection=selection)
            return True
        return False

    def _reserve_for_frontline(self) -> bool:
        """Keep early funds for both core gifts when all seven preferred starters are available."""
        floor = self._decision_floor
        if (not self.endless_rich_shop or self.shopping_strategy or not self._charge_pair()
                or self.second_system_setting != 1 or type(floor) is not int or not 1 <= floor <= 5):
            return False
        advisor = getattr(self, "expert_advisor", None)
        ledger = getattr(advisor, "decision_ledger", None)
        row = getattr(ledger, "floors", {}).get(floor, {})
        routes = row.get("routes", [])
        if not routes:
            return False
        route = routes[-1]
        direction = route.get("direction")
        if (route.get("enter_clicked") is not True or route.get("map_alive") != 12
                or route.get("confirmed_alive") not in (None, 12) or direction not in ("U", "M", "D")):
            return False
        edges = route.get("available") or {}
        if edges.get(direction) != "shop" or (route.get("path") or [])[:1] != ["shop"]:
            # The single-edge shortcut may mislabel an actual shop as combat.
            # Restrict spending only after a real shop header and readable entry.
            visits = row.get("shops") or []
            if (set(edges) != {direction} or not visits or visits[-1].get("returned") is not False
                    or type(visits[-1].get("entry")) is not int):
                return False
        from module.expert.gift_routes import core_progress

        observed = getattr(advisor, "owned_gifts", None)
        return isinstance(observed, list) and any(not item["seen"] for item in core_progress(observed, noir=self._noir()).values())

    def _skill_sinner_indices(self):
        # Formation stores rank by portrait index, not portrait index by rank.
        limit = {0: 1, 1: 3, 2: 7}.get(self.skill_replacement_select, 12)
        if limit > 7 and (self._managed_farm() or self._reserve_for_frontline()):
            limit = 7
        ranks = self.sinner_team[:12]
        eligible = [ranks.index(rank) for rank in range(1, limit + 1) if ranks.count(rank) == 1]
        if self.endless_rich_shop and self.skill_replacement_mode == 0 and self._charge_pair():
            empty = getattr(getattr(self, "expert_advisor", None), "exhausted_s1", set())
            eligible = [index for index in eligible if index not in empty]
        if self._noir():
            from module.expert.noir_route import SIX_RANKS

            dyehouse = (getattr(self, "noir_dyehouse", False) is True and len(ranks) == 12
                        and (ranks[7] == 6 or tuple(ranks) == SIX_RANKS))
            targets = (2, 0, 3, 5, 7) if dyehouse else (2, 0, 3, 5)
            return [idx for idx in eligible if idx in targets and ranks[idx] <= 7]
        return eligible

    def _hold_farm_skill(self, balance: int | None) -> bool:
        """Leave room for a purchase and upgrade before opening another skill panel."""
        plan = self._farm_plan()
        if plan is None:
            return False
        if type(balance) is not int or balance < 0:
            return True
        ledger = getattr(self.expert_advisor, "decision_ledger", None)
        visits = getattr(ledger, "floors", {}).get(self._decision_floor, {}).get("shops", [])
        paid = bool(visits and visits[-1].get("returned") is False and any(
            d.get("kind") == "skill_replacement" for d in visits[-1].get("debits", ())))
        return bool(plan.one_away or paid) and self._skip_extra_skill_search(balance)

    def id_skill_replacement(self, image_path, *, slot=0):
        """
        处理普通技能替换选项。识别指定模块位置的技能替换区域，
        根据当前语言和队伍配置构建优先罪人列表，若匹配则执行替换点击流程。

        参数:
            image_path (str): 代表该技能替换模块的图片路径。
        """
        if module_position := auto.find_element(image_path, model="clam"):
            if self._skill_card_sold(module_position):
                self.replacement = 3 if slot == 0 else self.replacement + 1
                return
            my_scale = cfg.set_win_size / 1440
            bbox = (
                module_position[0] - 150 * my_scale,
                module_position[1] + 20 * my_scale,
                module_position[0] + 150 * my_scale,
                module_position[1] + 100 * my_scale,
            )
            indices = self._skill_sinner_indices()
            sinner_en = [all_sinners_name[i] for i in indices]
            sinner_zh = [all_sinners_name_zh[i] for i in indices]
            if indices and auto.find_language_text(sinner_zh, sinner_en, my_crop=bbox):
                before = self._visible_shelf_balance()
                if self._hold_farm_skill(before):
                    log.info(f"保留本店补件与强化预算，跳过技能栏位 {slot}（余额={before}）")
                    return
                auto.mouse_click(module_position[0], module_position[1] - 100 * my_scale)
                auto.sleep(0.5)
                self._replace_selected_skill(before=before, slot=slot, ordinary=slot == 0)

    def _skip_extra_skill_search(self, balance: int | None) -> bool:
        """Leave room for healing, a gift and a keyword roll after a paid shelf skill."""
        if self._managed_farm():
            from module.expert.hard_farm import skip_extra_search
            return skip_extra_search(self, balance, SEARCH_ALLOWANCE + MIN_BUY_AFTER_REFRESH, MIN_GIFT_PURCHASE_COST)
        if self.do_not_buy or not self.max_keyword_refresh or not self._reserve_for_frontline():
            return False
        row = self.expert_advisor.decision_ledger.floors[self._decision_floor]
        visits = row.get("shops")
        if not visits or visits[-1].get("returned") is not False:
            return False
        if not any(d.get("kind") == "skill_replacement" and (d.get("selection") or {}).get("source") == "shelf"
                   for d in visits[-1].get("debits", ())):
            return False
        reserve = MIN_GIFT_PURCHASE_COST + MIN_KEYWORD_REFRESH_BUDGET
        if not self.do_not_heal:
            reserve += PARTY_HEAL_ALLOWANCE
        return type(balance) is not int or balance < SEARCH_ALLOWANCE + reserve

    def selected_id_skill_replacement(self, image_path):
        """
        处理超级商店中的 "ID 技能替换" 功能。
        点击"ID 技能搜索"按钮进入已选中角色选项界面，
        遍历优先罪人列表尝试替换操作。若当前罪人无技能可替换则跳过并尝试下一个。

        参数:
            image_path (str): 代表该技能替换模块的图片路径。
        """
        if self._skill_purchased(0):
            self.replacement += 1
            return
        if self._skill_search_checked:
            return
        self._skill_search_checked = True
        my_scale = cfg.set_win_size / 1440
        sinner_x = [
            x * my_scale
            for x in [
                198,
                353,
                510,
                663,
                818,
                968,
                1121,
                1277,
                1428,
                1581,
                1737,
                1889,
            ]
        ]  # 人格图像位置硬编码
        sinner_y = 1299 * my_scale
        sinner_indices = self._skill_sinner_indices()
        before = self._visible_shelf_balance()
        if self._skip_extra_skill_search(before):
            reason = "保留补件与强化预算" if self._managed_farm() else "本店已有技能替换扣款，保留饰品预算"
            log.info(f"{reason}，跳过额外技能搜索（余额={before}）")
            return
        if not sinner_indices or not auto.click_element(image_path, model="clam"):
            return
        auto.sleep(0.5)
        back = "mirror/shop/ID_skill_replace_search_return_assets.png"
        for i in sinner_indices:
            if not auto.find_element(back, model="normal", take_screenshot=True):
                return
            auto.mouse_click(sinner_x[i], sinner_y)
            auto.sleep(0.5)
            if self._replace_selected_skill(before=before, requested_sinner=i):
                return
        # 如果所有优先罪人都没有技能可替换，则点击返回按钮退出该界面
        auto.click_element(back, model="normal", take_screenshot=True)

    def replacement_skill(self):
        """
        技能替换主流程管理方法。
        会依据当前身处的商店类型（普通商店 or 超级商店）决定执行的替换逻辑：
        如果是超级商店，则依次对两个普通替换选项以及已选中角色技能搜索选项（如果存在）执行替换操作；
        如果是普通商店，则对唯一的技能替换选项执行操作。
        """
        msg = "执行商店技能替换任务"
        log.debug(msg)
        self.replacement = 0
        # 检查是否在超级商店
        is_super_shop = auto.find_element("mirror/shop/super_shop_assets.png", model="clam")
        if is_super_shop:
            log.debug("超级商店")

            for slot in (1, 2):
                self.id_skill_replacement(f"mirror/shop/super_shop_skill_replacement_{slot}_assets.png", slot=slot)
            self.selected_id_skill_replacement("mirror/shop/ID_skill_search_assets.png")

        # 普通商店流程
        else:
            log.debug("普通商店")
            self.id_skill_replacement("mirror/shop/skill_replacement_assets.png")

    # 在商店的处理
    def in_shop(self, layer):
        ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
        self._decision_floor = None
        exit_amount = None
        exit_frame = self._upgrade_entry = None
        heal = False
        sell = False
        buy = False
        fuse = False
        enhance = False
        skill = False
        self._skill_search_checked = False
        original_skill = self.skill_replacement
        if layer == self.paid_shop_floor:
            log.info(f"第 {layer} 层原店已核对扣款，跳过技能、治疗、售卖和购物")
            skill = heal = sell = buy = True
            if layer == self.exit_only_floor:
                fuse = enhance = True
            self.skill_replacement = False
        if layer == self.skip_skill_floor:
            log.info(f"第 {layer} 层续局跳过未核实的技能替换，刷新后也不重试")
            self.skill_replacement = False
        try:
            while True:
                # 忽略楼层商店的情况
                if 1 <= layer <= 5 and self.ignore_shop[layer - 1]:
                    msg = f"第{layer}楼层商店被忽略"
                    log.info(msg)
                    break

                # 自动截图
                if auto.take_screenshot() is None:
                    continue

                # 商店内周期性上报心跳，避免长耗时商店操作（选饰品/强化/合成/治疗）触发看门狗
                advisor_hb = getattr(self, "expert_advisor", None)
                pb_handler = getattr(advisor_hb, "progress_heartbeat", None) if advisor_hb else None
                if pb_handler is not None:
                    pb_handler.touch("shop", floor=layer, detail="in_shop step")

                if not auto.find_element("mirror/shop/shop_coins_assets.png"):
                    advisor_now = getattr(self, "expert_advisor", None)
                    hard_endless_shop_now = bool(getattr(advisor_now, "hard_mode", False)) and int(layer or 0) >= 6
                    if heal is False and (
                        auto.find_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png")
                        or auto.find_element("选择要复活", find_type="text", model="clam")
                        or auto.find_element("额外恢复", find_type="text", model="clam")
                    ):
                        self.heal_sinner(always_check_revive=hard_endless_shop_now)
                        heal = True
                        continue
                    auto.mouse_click_blank(times=1)
                    if auto.click_element("mirror/shop/return_assets.png"):
                        auto.sleep(0.35)
                elif ledger is not None and self._decision_floor is None:
                    self._decision_floor = layer
                    ledger.record(layer, "shop_open", amount=self._observed_shop_balance())
                    if layer == self.exit_only_floor and self._resumed_charge:
                        name, recipe = self._resumed_charge
                        ledger.record(layer, "fusion_prompt", method="system", recipe=recipe, gift=name)
                        self._resumed_charge = None

                if self.skill_replacement and not skill and (heal or not self._managed_farm()):
                    self.replacement_skill()
                    skill = True
                    continue

                if heal is False:
                    advisor = getattr(self, "expert_advisor", None)
                    needs_revive = bool(
                        getattr(getattr(advisor, "watchdog", None), "memory", {}).get("needs_shop_revive", False)
                    )
                    hard_endless_shop = bool(getattr(advisor, "hard_mode", False)) and int(layer or 0) >= 6
                    if self.do_not_heal and not needs_revive and not hard_endless_shop:
                        heal = True
                        if self._managed_farm() and self.skill_replacement and not skill:
                            continue
                    else:
                        self.heal_sinner(always_check_revive=hard_endless_shop)
                        heal = True
                        continue

                if sell is False:
                    if self.do_not_sell:
                        sell = True
                    else:
                        # 出售无用饰品
                        if self.fuse_switch is False:
                            self.sell_gifts()
                        sell = True
                        continue

                if buy is False:
                    if self.do_not_buy:
                        buy = True
                    else:
                        self.buy_gifts()
                        buy = True
                        continue

                if fuse is False:
                    if self.do_not_fuse:
                        fuse = True
                    else:
                        # 合成饰品
                        if self.fuse_switch:
                            self.fuse_gift()
                        fuse = True
                        continue

                if enhance is False:
                    if self.do_not_enhance:
                        enhance = True
                    elif self.fuse_aggressive_switch and self.aggressive_also_enhance is False:
                        enhance = True
                    else:
                        # 升级体系ego饰品
                        self.enhance_gifts()
                        enhance = True
                        continue

                break

            auto.mouse_click_blank(times=3)

            loop_count = 30
            auto.model = "clam"
            while True:
                # 自动截图
                if auto.take_screenshot() is None:
                    continue

                # 商店内周期性上报心跳，避免长耗时商店操作（选饰品/强化/合成/治疗）触发看门狗
                advisor_hb = getattr(self, "expert_advisor", None)
                pb_handler = getattr(advisor_hb, "progress_heartbeat", None) if advisor_hb else None
                if pb_handler is not None:
                    pb_handler.touch("shop", floor=layer, detail="in_shop step")

                if retry() is False:
                    raise self.RestartGame()
                if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                    if ledger is not None and self._decision_floor is not None:
                        ledger.record(layer, "shop_close", amount=exit_amount,
                                      upgrade_entry=self._upgrade_entry, exit_frame=exit_frame)
                    break
                if auto.click_element("mirror/shop/leave_shop_confirm_assets.png"):
                    continue
                if (ledger is not None and self._decision_floor is not None
                        and auto.find_element("mirror/shop/shop_coins_assets.png")
                        and auto.find_element("mirror/shop/leave_assets.png")):
                    shelf = auto.screenshot
                    exit_amount = self._observed_shop_balance()
                    exit_frame = None
                    if (self._upgrade_entry and shelf is auto.screenshot
                            and _visible_roll_shelf(shelf, cfg.set_win_size / 1440)):
                        exit_frame = shelf
                if auto.click_element("mirror/shop/leave_assets.png"):
                    auto.sleep(1)
                    continue
                if auto.click_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png"):
                    continue
                loop_count -= 1
                if loop_count < 20:
                    auto.model = "normal"
                if loop_count < 10:
                    auto.model = "aggressive"
                    auto.mouse_click_blank(times=3)
                if loop_count < 0:
                    log.error("无法退出商店,尝试回到初始界面")
                    back_init_menu()
                    break
        except self.RestartGame:
            log.error("执行商店操作期间出现错误，尝试重启游戏")
            return
        finally:
            self.skill_replacement = original_skill
            self._upgrade_entry = None
            self._decision_floor = None

    def _read_cost_quiet(self, *, in_heal: bool = False, report_health: bool = False) -> int:
        prev = bool(getattr(self, "_quiet_cost_errors", False))
        self._quiet_cost_errors = True
        try:
            return self._get_cost(in_heal=in_heal, report_health=report_health)
        finally:
            self._quiet_cost_errors = prev

    def _get_cost(self, in_heal=False, report_health: bool = True, quiet: bool = False) -> int:
        is_quiet = bool(quiet or getattr(self, "_quiet_cost_errors", False))
        _MONEY_OCR_TRANSLATION = str.maketrans(
            {
                "O": "0",
                "o": "0",
                "D": "0",
                "Q": "0",
                "I": "1",
                "l": "1",
                "Z": "2",
                "S": "5",
                "G": "6",
                "B": "8",
                "h": "4",
            }
        )

        def _extract_money_from_ocr_texts(texts):
            if not texts:
                return None

            cleaned_texts = [
                str(text).strip().strip("*.,:;!?()[]{}").replace(" ", "").replace(",", "")
                for text in texts
                if text
            ]
            for text in cleaned_texts:
                if text.isdigit():
                    return int(text)

            for text in cleaned_texts:
                if not text:
                    continue
                digit_count = sum(ch.isdigit() for ch in text)
                if digit_count == 0 or digit_count * 2 < len(text):
                    continue
                normalized = text.translate(_MONEY_OCR_TRANSLATION)
                if normalized.isdigit():
                    return int(normalized)

            for text in cleaned_texts:
                if not text:
                    continue
                digit_count = sum(ch.isdigit() for ch in text)
                if digit_count == 0 or digit_count * 2 < len(text):
                    continue
                normalized = text.translate(_MONEY_OCR_TRANSLATION)
                matches = re.findall(r"\d+", normalized)
                if matches:
                    return int(max(matches, key=len))

            return None

        def _retry_money_ocr_with_scaled_crop(money_bbox, scale=2):
            if auto.screenshot is None or money_bbox is None:
                return []

            try:
                crop = auto.screenshot.crop(money_bbox)
                width, height = crop.size
                try:
                    resampling = Image.Resampling.BICUBIC
                except AttributeError:
                    resampling = Image.BICUBIC
                enlarged = crop.resize((width * scale, height * scale), resample=resampling)
                result = ocr.run(enlarged)
                return list(result.txts or [])
            except Exception:
                log.debug("OCR 放大裁剪识别失败", exc_info=True)
                return []

        """获取当前剩余的经费"""
        if (not in_heal and getattr(auto, "screenshot", None) is not None
                and auto.find_element("mirror/shop/sort_button_assets.png")
                and auto.find_element("mirror/shop/power_up_assets.png")):
            # Never fall back to the obscured shelf or count a preview as a debit.
            return _upgrade_header(auto.screenshot)[0]
        my_remaining_money = -1
        money_bbox = None
        my_money = None
        try:
            if in_heal:
                money_bbox = ImageUtils.get_bbox(ImageUtils.load_image("mirror/shop/my_money_heal_bbox.png"))
            else:
                money_bbox = ImageUtils.get_bbox(ImageUtils.load_image("mirror/shop/my_money_bbox.png"))
            my_money = auto.get_text_from_screenshot(money_bbox)
            parsed_money = _extract_money_from_ocr_texts(my_money)
            if parsed_money is None:
                scaled_money = _retry_money_ocr_with_scaled_crop(money_bbox, scale=2)
                if scaled_money:
                    log.debug(f"OCR 放大重试结果: {scaled_money}")
                    parsed_money = _extract_money_from_ocr_texts(scaled_money)
                    if parsed_money is not None:
                        my_money = scaled_money
            if in_heal and (parsed_money is None or parsed_money < 100):
                base_shot = getattr(auto, "screenshot", None)
                if base_shot is not None and getattr(base_shot, "size", None):
                    sw, sh = base_shot.size
                    if sw and sh:
                        heal_wide_bbox = (
                            int(round(0.840 * sw)),
                            int(round(0.125 * sh)),
                            int(round(0.950 * sw)),
                            int(round(0.198 * sh)),
                        )
                        wide_texts = auto.get_text_from_screenshot(heal_wide_bbox)
                        parsed_wide = _extract_money_from_ocr_texts(wide_texts)
                        if parsed_wide is None or (parsed_wide < 100 and parsed_money is None):
                            scaled_wide = _retry_money_ocr_with_scaled_crop(heal_wide_bbox, scale=2)
                            parsed_scaled_wide = _extract_money_from_ocr_texts(scaled_wide)
                            if parsed_scaled_wide is not None:
                                parsed_wide = max(
                                    [v for v in (parsed_wide, parsed_scaled_wide) if v is not None]
                                )
                        candidates = [v for v in (parsed_money, parsed_wide) if v is not None]
                        if candidates:
                            parsed_money = max(candidates)
            if parsed_money is None and not in_heal:
                coin_pos = auto.find_element("mirror/shop/shop_coins_assets.png")
                if coin_pos:
                    scale = cfg.set_win_size / 1440
                    dyn_bbox = (
                        int(round(coin_pos[0] + 25 * scale)),
                        int(round(coin_pos[1] - 45 * scale)),
                        int(round(coin_pos[0] + 260 * scale)),
                        int(round(coin_pos[1] + 45 * scale)),
                    )
                    dyn_texts = auto.get_text_from_screenshot(dyn_bbox)
                    parsed_money = _extract_money_from_ocr_texts(dyn_texts)
                    if parsed_money is None:
                        scaled_dyn = _retry_money_ocr_with_scaled_crop(dyn_bbox, scale=2)
                        parsed_money = _extract_money_from_ocr_texts(scaled_dyn)
            if parsed_money is None and not in_heal:
                base_shot = getattr(auto, "screenshot", None)
                if base_shot is not None and getattr(base_shot, "size", None):
                    sw, sh = base_shot.size
                    for fx1, fy1, fx2, fy2 in (
                        (0.845, 0.030, 0.925, 0.105),
                        (0.860, 0.130, 0.945, 0.200),
                        (0.750, 0.025, 0.860, 0.110),
                        (0.800, 0.060, 0.940, 0.150),
                    ):
                        fb_bbox = (
                            int(round(fx1 * sw)),
                            int(round(fy1 * sh)),
                            int(round(fx2 * sw)),
                            int(round(fy2 * sh)),
                        )
                        fb_texts = auto.get_text_from_screenshot(fb_bbox)
                        parsed_money = _extract_money_from_ocr_texts(fb_texts)
                        if parsed_money is None:
                            scaled_fb = _retry_money_ocr_with_scaled_crop(fb_bbox, scale=2)
                            parsed_money = _extract_money_from_ocr_texts(scaled_fb)
                        if parsed_money is not None:
                            break
            if parsed_money is not None:
                my_remaining_money = parsed_money
            if parsed_money is None or my_remaining_money < 0:
                if is_quiet:
                    log.debug("子界面跳过剩余金钱识别")
                else:
                    log.error("获取剩余金钱失败")
            else:
                log.debug(f"剩余金钱：{my_remaining_money}")
        except Exception as e:
            if is_quiet:
                log.debug(f"子界面跳过剩余金钱识别：{e}")
            else:
                log.error(f"获取剩余金钱失败：{e}")
        advisor = getattr(self, "expert_advisor", None)
        if report_health and advisor is not None and hasattr(advisor, "health_gate"):
            shop_visible = True if in_heal else bool(auto.find_element("mirror/shop/shop_coins_assets.png"))
            if my_remaining_money >= 0 or shop_visible:
                advisor.health_gate.record_shop_cost_read(
                    my_remaining_money if my_remaining_money >= 0 else None
                )
        return my_remaining_money
