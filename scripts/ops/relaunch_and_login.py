"""Relaunch updated Limbus Company in isolated gamescope and reach clean Lobby."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXIT_LOBBY_READY = 0
EXIT_LAUNCH_DETECT_TIMEOUT = 1
EXIT_MAINTENANCE_OR_OLD_CLIENT = 2
EXIT_BROKEN_CUSTOM_LANG = 3
EXIT_LOGIN_TIMEOUT = 4

from module.navigation.page_graph import DANGER_KEYWORDS as _PAGE_DANGER_KEYWORDS  # noqa: E402

UNSAFE_DIALOG_WORDS = tuple(
    dict.fromkeys((*tuple(k for k in _PAGE_DANGER_KEYWORDS if k != "ABANDON"), "迷宫进度"))
)
MODAL_WORDS_CN = ("确认", "关闭", "今日不再显示", "领取", "下载", "更新", "资源", "签到", "获得奖励")
MODAL_WORDS_LOW = ("download", "confirm", "attendance check")
POPUP_TRIGGER_CN = ("公告", "今日不再显示", "签到奖励", "登录奖励", "维护补偿", "签到", "获得奖励")
POPUP_TRIGGER_LOW = ("attendance check",)
POPUP_BUTTON_TARGETS = ["关闭", "领取", "确认", "确定", "Close", "Confirm", "OK"]


EVENT_CLOSE_TEMPLATE = "home/event_close_x_assets.png"


def _attendance_target(img, pairs):
    """The paid make-up text belongs to the poster. Never accept any purchase dialog."""
    import cv2
    import numpy as np

    if img is None or img.size != (2560, 1440):
        return None

    def at(text, x, y):
        found = [(cx, cy) for t, cx, cy in pairs if t == text]
        return len(found) == 1 and abs(found[0][0] - x) <= 20 and abs(found[0][1] - y) <= 16

    if not (at("圣诞签到活动", 500, 277) and at("补签", 1465, 1165)
            and at("第7天", 2152, 480) and at("第14天", 2152, 802)
            and at("玻璃窗", 1648, 1323) and at("驾驶席", 1964, 1311)
            and at("活动期间，您可以根据累计出勤天数获得相应奖励。", 1192, 370)):
        return None
    notice = "以130付费狂气购买已解锁的奖励。"
    remaining = "".join(t for t, _, _ in pairs if t != notice).replace(" ", "").lower()
    forbidden = (*UNSAFE_DIALOG_WORDS, "abandon", "取消", "消耗", "狂气", "支付", "是否", "确定", "领取",
                 "重新连接", "服务器", "错误", "connecting", "confirm", "purchase", "lunacy")
    if any(k.lower() in remaining for k in forbidden):
        return None

    # A dimmed X behind a reward popup also matches normalized correlation.
    # Use the native crop and absolute luminance to discriminate the two layers.
    path = ROOT / "assets/images/default/share" / EVENT_CLOSE_TEMPLATE
    template = cv2.imread(str(path)) if path.is_file() else None
    if template is None or template.shape != (1440, 2560, 3):
        return None
    patch = np.asarray(img.convert("RGB").crop((2259, 288, 2370, 367)))[:, :, ::-1].copy()
    score = cv2.matchTemplate(patch, template[288:367, 2259:2370], cv2.TM_CCOEFF_NORMED)[0, 0]
    if not score >= .97:
        return None
    red = patch[:, :, 2].mean()
    if "获得奖励" in remaining or "确认" in remaining:
        if (not any(t == notice for t, _, _ in pairs) and at("获得奖励", 1280, 502)
                and at("确认", 1310, 944) and remaining.count("确认") == 1 and 38 <= red <= 61):
            return "award", 1310, 944
        return None
    if (at(notice, 1117, 423) and at("每天05:00（CST）可进行补签，", 1096, 398)
            and 90 <= red <= 115):
        return "close", 2314, 327
    return None


def dismiss_attendance(img, pairs, fresh, click, sent, same_game):
    """Each layer needs two matching frames and one input at most per login."""
    target = _attendance_target(img, pairs)
    if not target or target[0] in sent or not same_game():
        return None
    other, reading = fresh()
    current = _attendance_target(other, reading)
    if other is img or not current or current[0] in sent or not same_game():
        return None
    if target[0] == "close" and current[0] == "award":
        # The free item sometimes lands one frame after the poster. Discard
        # the X and require a second receipt frame before acknowledging it.
        newer, rows = fresh()
        if newer is other or newer is img or _attendance_target(newer, rows) != current or not same_game():
            return None
        target = current
    if current != target:
        return None
    kind, x, y = target
    sent.add(kind)
    click(x, y)
    return kind


def _poster_fading(img, pairs):
    """A partial banner can justify waiting, never an input or a relaxed target."""
    if img is None or img.size != (2560, 1440):
        return False
    schedule = "每天05:00（CST）可进行补签"
    notices = {"以130付费狂气购买已解锁的奖励", "以130付费狂气购买巴解锁的奖励"}
    found = []
    other = []
    footer = False
    for text, x, y in pairs:
        if text.rstrip("。") in notices and abs(x - 1117) <= 20 and abs(y - 423) <= 16:
            found.append("notice")
        elif text.rstrip("，") == schedule and abs(x - 1096) <= 20 and abs(y - 398) <= 16:
            found.append("schedule")
        elif text == "第14天" and abs(x - 2152) <= 20 and abs(y - 802) <= 16:
            found.append("day")
        elif text == "LUNACY" and abs(x - 1110) <= 20 and abs(y - 1269) <= 16 and not footer:
            # Lobby wallet visible through a fading poster. Never exclude it in _attendance_target.
            footer = True
        else:
            other.append(text)
    rest = "".join(other).replace(" ", "").lower()
    danger = (*UNSAFE_DIALOG_WORDS, "取消", "狂气", "补签", "支付", "是否", "确定", "领取", "确认",
              "消耗", "错误", "重新连接", "服务器", "abandon", "connecting", "confirm", "purchase", "lunacy")
    return (sorted(found) == ["day", "notice", "schedule"] and "活动期间" in rest
            and not any(word.lower() in rest for word in danger))


def login_attendance(img, pairs, fresh, click, sent, same_game):
    """Discard up to three opening frames across both reads. Keep the original two-frame rule."""
    remaining = 3
    last = img

    def stable(frame, rows):
        nonlocal remaining, last
        while frame is not None:
            last = frame
            if not _poster_fading(frame, rows):
                return frame, rows
            if not remaining or not same_game():
                break
            remaining -= 1
            frame, rows = fresh()
            if frame is last or not same_game():
                break
        return None, []

    first, reading = stable(img, pairs)
    if first is None:
        return None, last
    action = dismiss_attendance(first, reading, lambda: stable(*fresh()), click, sent, same_game)
    return action, last


def _dismiss_event_popup_x(auto_obj: Any, img: Any) -> bool:
    """Close an attendance/event overlay via the verified yellow-X template."""
    tpl_path = ROOT / "assets" / "images" / "default" / "share" / EVENT_CLOSE_TEMPLATE
    if not tpl_path.is_file():
        return False
    try:
        if img is not None:
            auto_obj.screenshot = img
        pos = auto_obj.find_element(EVENT_CLOSE_TEMPLATE, "image", 0.80, take_screenshot=False)
        if not pos or len(pos) < 2:
            return False
        auto_obj.mouse_click(int(pos[0]), int(pos[1]))
        return True
    except Exception:
        return False


def classify_login_modal(
    pairs: list[tuple[str, int, int]],
    w: int,
    h: int,
) -> tuple[str, tuple[str, int, int] | None] | None:
    """Classify a login/event modal overlay without risking unsafe dialogs."""
    joined = " | ".join(t for t, _, _ in pairs)
    low = joined.lower()
    if "abandon" in low or any(k in joined for k in UNSAFE_DIALOG_WORDS):
        return ("unsafe", None)
    has_lobby_cn = "玻璃窗" in joined and "驾驶席" in joined
    if any(k in joined for k in POPUP_TRIGGER_CN) or any(k in low for k in POPUP_TRIGGER_LOW):
        btn = find_btn(pairs, POPUP_BUTTON_TARGETS, w, h)
        if btn:
            return ("click", btn)
        # Only press ESC when an attendance/event overlay is actually covering the lobby;
        # pressing ESC in clean lobby opens Settings / Exit Game.
        if (not has_lobby_cn) and ("设置" not in joined):
            return ("esc", None)
    return None


def _press_escape(auto_obj: Any, display: str) -> None:
    """Dismiss a harmless event overlay with Escape (caller must reject unsafe dialogs first)."""
    if hasattr(auto_obj, "key_press"):
        auto_obj.key_press("esc")
        return
    subprocess.run(
        ["xdotool", "key", "Escape"],
        env={**os.environ, "DISPLAY": display},
        check=False,
    )


def _emit(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


class LoginTarget(NamedTuple):
    display: str
    player: tuple[int, int, str] | None = None

    def matches(self) -> bool:
        from scripts.ops import managed_display

        return self.player is None or managed_display.login_player(self.player[1]) == self.player


def launch_and_detect(out_dir: Path, display: str, *, is_hint: bool = False) -> LoginTarget | None:
    """Ensure isolated gamescope display is running and reachable."""
    if is_hint:
        from scripts.ops import managed_display, watchdog_mirror

        if not managed_display.enabled() or display not in managed_display.DISPLAYS or not managed_display.login_scope():
            _emit("STATUS=UNVERIFIED_LAUNCH_SCOPE")
            return None
    out_dir.mkdir(parents=True, exist_ok=True)
    relaunch_log = out_dir / "relaunch_updated.log"
    env = {**os.environ, "AALC_ISOLATED_DISPLAY": display}
    probe = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/launch_isolated_limbus.py"), "--detect"],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        if is_hint or not probe.stdout.strip().endswith(f"DISPLAY={display}"):
            _emit("STATUS=WRONG_DISPLAY")
            return None
        _emit(f"Reusing active isolated display: {probe.stdout.strip()}")
        return LoginTarget(display)
    if is_hint:
        if watchdog_mirror.scan_procs() != ([], []):
            _emit("STATUS=LAUNCH_OCCUPIED")
            return None
        earliest_tick = int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK"))
    with relaunch_log.open("w", encoding="utf-8") as log_f:
        subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/launch_isolated_limbus.py"), "--launch"],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    for i in range(30):
        r = subprocess.run(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/launch_isolated_limbus.py"), "--detect"],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0:
            if is_hint:
                # Gamescope chooses its own X server. The pre-launch free slot
                # is not a reservation. Require this new player's actual display.
                player = managed_display.login_player(earliest_tick)
                if not player or not r.stdout.strip().endswith(f"DISPLAY={player[2]}"):
                    _emit("STATUS=UNVERIFIED_LAUNCH")
                    return None
                _emit(f"Managed launch hint={display} player={player[0]} DISPLAY={player[2]}")
                return LoginTarget(player[2], player)
            if not r.stdout.strip().endswith(f"DISPLAY={display}"):
                _emit("STATUS=WRONG_DISPLAY")
                return None
            _emit(f"Detected isolated display after {(i + 1) * 3}s: {r.stdout.strip()}")
            return LoginTarget(display)
        time.sleep(3)
    _emit("STATUS=LAUNCH_DETECT_TIMEOUT")
    return None


def ocr_pairs(ocr_obj: Any, img: Any) -> list[tuple[str, int, int]]:
    """Extract (text, center_x, center_y) tuples safely from RapidOCR output."""
    res = ocr_obj.run(img)
    out: list[tuple[str, int, int]] = []
    if res is None:
        return out
    txts = getattr(res, "txts", None)
    boxes = getattr(res, "boxes", None)
    if txts is None or boxes is None or len(txts) == 0 or len(boxes) == 0:
        return out
    for txt, box in zip(txts, boxes):
        if box is None or len(box) < 3:
            continue
        cx = int((box[0][0] + box[2][0]) / 2)
        cy = int((box[0][1] + box[2][1]) / 2)
        out.append((str(txt).strip(), cx, cy))
    return out


def find_btn(
    pairs: list[tuple[str, int, int]],
    exact_labels: list[str],
    w: int,
    h: int,
    max_y_frac: float = 0.92,
) -> tuple[str, int, int] | None:
    """Locate safe action button while excluding destructive labels."""
    del w
    for label in exact_labels:
        for txt, cx, cy in pairs:
            if cy > int(h * max_y_frac):
                continue
            if "清除" in txt or "语言" in txt or "放弃" in txt or "abandon" in txt.lower():
                continue
            if txt.strip().lower() == label.lower():
                return (txt, cx, cy)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Relaunch Limbus Company in isolated display and reach clean Lobby.")
    target_arg = parser.add_mutually_exclusive_group()
    target_arg.add_argument("--display", default=":2", help="Required isolated X11 display (default: :2)")
    target_arg.add_argument("--launch-hint", help="Free slot hint for a new controller-owned game only")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "ops"),
        help="Directory for relaunch logs and diagnostics (default: logs/ops)",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Login timeout in seconds (default: 300)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_lobby = out_dir / "diag_updated_lobby.png"

    hinted = args.launch_hint is not None
    target = launch_and_detect(out_dir=out_dir, display=args.launch_hint if hinted else args.display, is_hint=hinted)
    if not target:
        return EXIT_LAUNCH_DETECT_TIMEOUT

    time.sleep(5)
    if not target.matches():
        _emit("STATUS=LAUNCH_OWNER_CHANGED")
        return EXIT_LAUNCH_DETECT_TIMEOUT
    args.display = target.display
    os.environ["AALC_ISOLATED_DISPLAY"] = args.display

    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    from module.automation import auto
    from module.logger import log
    from module.ocr import ocr

    log.setLevel(logging.WARNING)

    t0 = time.monotonic()
    last_action = ""
    last_click_ts = 0.0
    input_ready = False
    attendance_sent = set()

    while time.monotonic() - t0 < float(args.timeout):
        if not target.matches():
            _emit("STATUS=LAUNCH_OWNER_CHANGED")
            return EXIT_LAUNCH_DETECT_TIMEOUT
        elapsed = time.monotonic() - t0
        img = auto.take_screenshot(gray=False)
        if img is None:
            time.sleep(5)
            continue

        if not input_ready:
            try:
                auto.prepare_input()
                input_ready = True
                _emit(f"t={elapsed:.0f}s Input prepared, frame size={img.size}")
            except Exception as e:
                _emit(f"t={elapsed:.0f}s prepare_input retry: {e}")
                time.sleep(5)
                continue

        w, h = img.size
        pairs = ocr_pairs(ocr, img)
        txts = [t for t, _, _ in pairs]
        joined = " | ".join(txts)
        low = joined.lower()
        nospc = low.replace(" ", "")

        has_lobby_cn = "玻璃窗" in joined and "驾驶席" in joined
        has_abandon = "放弃" in joined or "abandon" in low
        if "圣诞签到活动" in joined or "补签" in joined:
            from scripts.ops import managed_display, watchdog_mirror

            def fresh():
                time.sleep(.5)
                other = auto.take_screenshot(gray=False)
                return other, ocr_pairs(ocr, other) if other is not None else []

            games = watchdog_mirror.scan_procs()[1]

            def same_game():
                return (len(games) == 1 and target.matches() and managed_display.enabled() and managed_display.matches(args.display)
                        and watchdog_mirror.scan_procs()[1] == games)

            # A receipt can appear during the first poster animation. Wait for
            # a stable layer before applying either of the two allowlisted actions.
            if time.monotonic() - last_click_ts < 3:
                time.sleep(1)
                continue
            action, last_frame = login_attendance(img, pairs, fresh, auto.mouse_click, attendance_sent, same_game)
            if not action:
                last_frame.save(diag_lobby)
                _emit("STATUS=UNVERIFIED_ATTENDANCE")
                return EXIT_LOGIN_TIMEOUT
            _emit(f"Verified attendance layer {action}")
            last_click_ts = time.monotonic()
            time.sleep(3)
            continue
        if has_abandon or any(k in joined for k in UNSAFE_DIALOG_WORDS):
            img.save(diag_lobby)
            _emit("STATUS=UNSAFE_DIALOG")
            return EXIT_LOGIN_TIMEOUT

        if (
            "当前游戏客户端不是最新版本" in joined
            or "请更新客户端" in joined
            or ((not has_lobby_cn) and ("维护" in joined or "maintenance" in low) and "今日不再显示" not in joined)
        ):
            img.save(diag_lobby)
            _emit(f"STATUS=MAINTENANCE_OR_OLD_CLIENT sample={joined[:240]}")
            return EXIT_MAINTENANCE_OR_OLD_CLIENT

        # Broken custom language detection (English/Korean lobby)
        if ("sinners" in low and ("drive" in low or "window" in low)) or ("수감자" in joined and "운전석" in joined):
            img.save(diag_lobby)
            _emit(f"STATUS=BROKEN_CUSTOM_LANG sample={joined[:240]}")
            return EXIT_BROKEN_CUSTOM_LANG

        # Clean Lobby check BEFORE download/notice checks unless a modal overlay exists
        has_modal_words = any(k in joined for k in MODAL_WORDS_CN) or any(k in low for k in MODAL_WORDS_LOW)
        has_loading = "nowloading" in nospc or "小贴士" in joined or "loading" in nospc or "connecting" in nospc

        if has_lobby_cn and (not has_loading) and (not has_modal_words):
            time.sleep(2.0)
            img2 = auto.take_screenshot(gray=False) or img
            img2.save(diag_lobby)
            pairs2 = ocr_pairs(ocr, img2)
            _emit(f"STATUS=LOBBY_READY elapsed={elapsed:.1f}s size={img2.size}")
            _emit("OCR_SAMPLE: " + " | ".join(t for t, _, _ in pairs2[:28])[:320])
            return EXIT_LOBBY_READY

        # Throttle clicks to avoid double-triggering animations/downloads
        can_click = (time.monotonic() - last_click_ts) >= 8.0

        # 1. In-game download / update confirmation modal
        if ("下载" in joined or "download" in low) and any(k in low for k in ("更新", "资源", "mb", "gb")):
            btn = find_btn(pairs, ["确认", "确定", "Confirm", "OK"], w, h)
            if btn and can_click:
                _emit(f"t={elapsed:.0f}s Clicking download modal btn={btn}")
                auto.mouse_click(btn[1], btn[2])
                last_click_ts = time.monotonic()
                last_action = f"dl_btn:{btn[0]}"
            elif last_action != "dl_wait":
                _emit(f"t={elapsed:.0f}s In-game download/progress: {joined[:180]}")
                last_action = "dl_wait"
            time.sleep(5)
            continue

        # 2. Notice / event / attendance popup (with Lobby possibly visible underneath)
        try:
            from module.navigation import classify_page

            is_event_popup = classify_page(txts).name == "event_popup"
        except Exception:
            is_event_popup = False
        if is_event_popup and can_click and _dismiss_event_popup_x(auto, img):
            _emit("t={:.0f}s Dismissing event_popup via {}".format(elapsed, EVENT_CLOSE_TEMPLATE))
            last_click_ts = time.monotonic()
            last_action = "popup:event_x"
            time.sleep(3)
            continue

        modal_action = classify_login_modal(pairs, w, h)
        if modal_action is not None:
            kind, btn = modal_action
            if kind == "unsafe":
                img.save(diag_lobby)
                _emit("STATUS=UNSAFE_DIALOG")
                return EXIT_LOGIN_TIMEOUT
            if kind == "click" and btn and can_click:
                _emit(f"t={elapsed:.0f}s Dismissing popup btn={btn}")
                auto.mouse_click(btn[1], btn[2])
                last_click_ts = time.monotonic()
                last_action = f"popup:{btn[0]}"
            elif kind == "esc" and can_click:
                _emit(f"t={elapsed:.0f}s Dismissing overlay via ESC")
                _press_escape(auto, args.display)
                last_click_ts = time.monotonic()
                last_action = "popup:esc"
            time.sleep(5)
            continue

        # 3. Title screen
        if (
            ("touchtostart" in nospc or "点击屏幕" in joined or "点击开始" in joined or ("steam" in low and "清除所有缓存" in joined and "选择自定义语言" in joined))
            and (not has_lobby_cn)
            and (not has_loading)
            and (not has_modal_words)
        ):
            if can_click:
                cx, cy = w // 2, h // 2
                _emit(f"t={elapsed:.0f}s Title screen -> click center ({cx},{cy})")
                auto.mouse_click(cx, cy)
                last_click_ts = time.monotonic()
                last_action = "title_click"
            time.sleep(5)
            continue

        # Loading / intermediate frame
        state_tag = f"wait:{joined[:80]}"
        if state_tag != last_action:
            _emit(f"t={elapsed:.0f}s Waiting screen: {joined[:160]}")
            last_action = state_tag
        time.sleep(5)

    img = auto.take_screenshot(gray=False)
    if img is not None:
        img.save(diag_lobby)
        pairs = ocr_pairs(ocr, img)
        _emit("LAST_OCR: " + " | ".join(t for t, _, _ in pairs[:28])[:300])
    _emit("STATUS=LOGIN_TIMEOUT")
    return EXIT_LOGIN_TIMEOUT


if __name__ == "__main__":
    raise SystemExit(main())
