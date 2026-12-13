"""One price-checked daily refill sequence. Never use the number of clicks as a receipt."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.ops.mirror_state import read_json, write_json

PRICES = (26, 52, 78)
STATE = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "aalc" / "daily_refill.json"


def game_day(now=None):
    local = (now or datetime.now(ZoneInfo("Asia/Seoul"))).astimezone(ZoneInfo("Asia/Seoul"))
    return (local - timedelta(hours=6)).date().isoformat()


def due(day, target, path=STATE):
    receipt = read_json(path)
    return target > 0 and not (
        receipt.get("day") == day and receipt.get("verified") is True and receipt.get("total") in range(target, 11)
    )


def number(shot, box):
    import numpy as np

    from module.ocr import ocr
    from scripts.ops.inspect_screen import extract_ocr_items

    region = shot.crop(tuple(round(n * shot.height / 1440) for n in box)).convert("RGB")
    items = extract_ocr_items(ocr.run(np.asarray(region)))
    digits = [
        int(s)
        for i in items
        if (i.get("score") or 0) >= 0.90 and re.fullmatch(r"[0-9]{1,7}", s := i["text"].replace(",", ""))
    ]
    return digits[0] if len(digits) == 1 else None


def _lobby_balance(auto):
    for _ in range(8):
        shot = auto.take_screenshot(gray=False)
        if (
            shot is not None
            and auto.find_element("home/enkephalin_box_assets.png", threshold=0.75)
            and not auto.find_element("enkephalin/enkephalin_cancel_assets.png")
        ):
            balance = number(shot, (1010, 1250, 1220, 1385))
            if balance is not None:
                return balance
        auto.sleep(0.35)
    raise RuntimeError("无法核对大厅狂气余额")


def _click_tab(auto, name):
    for _ in range(8):
        if auto.take_screenshot() is not None and auto.click_element(name, threshold=0.8, offset=False):
            auto.mouse_to_blank()
            auto.sleep(0.45)
            return
        auto.sleep(0.25)
    raise RuntimeError(f"无法定位换体入口 {name}")


def quote(auto, previous=None):
    """Require one current, unambiguous price on the actual Lunacy confirmation page."""
    for _ in range(12):
        shot = auto.take_screenshot()
        if shot is not None and auto.find_element("enkephalin/lunacy_assets.png", model="normal"):
            value = number(shot, (1150, 535, 1315, 640))
            if value and value != previous:
                if value in PRICES and auto.find_element(
                    f"enkephalin/lunacy_spend_{value}_assets.png", model="normal", threshold=0.85
                ):
                    return value
                if value in range(104, 261, 26):
                    return value
        auto.sleep(0.35)
    raise RuntimeError("换体价格无法确认或未更新，停止点击")


def _stable_quote(auto, previous=None):
    price = quote(auto, previous)
    auto.sleep(0.35)
    if quote(auto) != price:
        raise RuntimeError("换体报价前后不一致，停止点击")
    return price


def purchase(auto, day, target, balance):
    price = _stable_quote(auto)
    if price not in range(26, 261, 26):
        raise RuntimeError("未知换体价格")
    done = price // 26 - 1
    prices = []
    while done < target:
        if day != game_day() or price != PRICES[done] or sum(prices) + price > balance:
            raise RuntimeError("日期、价格或余额不符，停止换体")
        if not auto.click_element("enkephalin/enkephalin_confirm_assets.png", offset=False, model="normal"):
            raise RuntimeError("未识别换体确认按钮")
        auto.mouse_to_blank()
        auto.sleep(0.6)
        prices.append(price)
        done += 1
        if done < target:
            price = _stable_quote(auto, price)
    return done, prices


def needs_post_battle_quote(receipt, day):
    # A lobby left open across reset may still show yesterday's fourth price.
    return (receipt.get("day") == day and receipt.get("verified") is True
            and receipt.get("total") == 3 and receipt.get("spent") == 0
            and receipt.get("post_battle") is not True)


def confirm_after_battles(auto, receipt, *, path=STATE):
    """Reopen only an unchanged, zero-debit receipt after a new game-day battle."""
    day = game_day()
    if (not needs_post_battle_quote(receipt, day) or receipt != read_json(path)
            or type(receipt.get("before")) is not int or receipt["before"] != receipt.get("after")):
        raise RuntimeError("换体回执已变化，禁止重复购买")
    return _settle(auto, day, 3, path, post_battle=True)


def refill(auto, target, *, path=STATE):
    if target not in range(4):
        raise ValueError("每日换体上限为 3 次")
    day = game_day()
    if not due(day, target, path):
        return read_json(path) if target else {"total": 0, "spent": 0, "disabled": True}
    return _settle(auto, day, target, path, post_battle=False)


def _settle(auto, day, target, path, *, post_battle):
    before = _lobby_balance(auto)
    _click_tab(auto, "home/enkephalin_box_assets.png")
    _click_tab(auto, "enkephalin/use_lunacy_assets.png")
    done, prices = purchase(auto, day, target, before)
    spent = sum(prices)
    # The final quote can disappear on reaching a limit. Reconcile against the lobby balance.
    for _ in range(12):
        if auto.take_screenshot() is not None:
            if auto.click_element("enkephalin/enkephalin_cancel_assets.png", offset=False):
                auto.sleep(0.5)
                break
            if auto.find_element("home/enkephalin_box_assets.png"):
                break
        auto.sleep(0.35)
    after = _lobby_balance(auto)
    if before - after != spent or day != game_day():
        raise RuntimeError(f"狂气扣款未核实，预计 {spent}，实测 {before - after}，不重复购买")
    receipt = dict(day=day, total=done, spent=spent, before=before, after=after, verified=True,
                   post_battle=post_battle, prices=prices)
    write_json(path, receipt)
    return receipt
