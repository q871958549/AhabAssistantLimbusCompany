"""Passive read-only OCR, scene classifier, process & VRAM probe for local text-only agents."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import get_ident
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ops.watchdog_mirror import is_runner_argv  # noqa: E402

_RUNNER_NAMES = (
    "run_mirror_cycle.py",
    "run_daily_once.py",
    "relaunch_and_login.py",
    "run_15f_bleed.py",
    "run_15f_chunk.py",
)


def extract_ocr_items(ocr_res: Any) -> list[dict[str, Any]]:
    """Safely extract OCR text entries with coordinates sorted top-to-bottom, left-to-right."""
    if ocr_res is None:
        return []
    txts = getattr(ocr_res, "txts", None)
    boxes = getattr(ocr_res, "boxes", None)
    scores = getattr(ocr_res, "scores", None)
    if txts is None or boxes is None or len(txts) == 0 or len(boxes) == 0:
        return []

    items: list[dict[str, Any]] = []
    for idx, (txt, box) in enumerate(zip(txts, boxes)):
        text_str = str(txt or "").strip()
        if not text_str:
            continue
        if box is not None and len(box) > 0:
            cx = int(round(sum(float(p[0]) for p in box) / len(box)))
            cy = int(round(sum(float(p[1]) for p in box) / len(box)))
        else:
            cx, cy = 0, 0
        score_val: float | None = None
        if scores is not None and idx < len(scores) and scores[idx] is not None:
            try:
                score_val = round(float(scores[idx]), 4)
            except (TypeError, ValueError):
                score_val = None
        items.append({"text": text_str, "cx": cx, "cy": cy, "score": score_val})

    items.sort(key=lambda item: (item["cy"] // 20, item["cx"]))
    return items


def _extract_floor_hint(joined: str) -> int | None:
    for pattern in (r"第\s*(\d{1,2})\s*层", r"\b[fF](\d{1,2})\b"):
        for match in re.finditer(pattern, joined):
            val = int(match.group(1))
            if 1 <= val <= 15:
                return val
    return None


def _extract_wave_hint(joined: str) -> str | None:
    match = re.search(r"WAVE\s*(\d+)\s*/\s*(\d+)", joined, re.IGNORECASE)
    if match:
        return f"WAVE {match.group(1)}/{match.group(2)}"
    return None


def _exploration_result(items):
    """Final exploration pages retain pause, map and claim controls in the background."""
    tokens = {str(it.get("text") or "").replace(" ", "") for it in items}
    if "探索完成" not in tokens:
        return None, None
    # An earlier list of cleared floors is also visible. Ignore its plain
    # labels and only accept the final region with a difficulty suffix.
    floors = {int(m[1]) for token in tokens
              if (m := re.match(r"^(\d{1,2})层[\[【]", token)) and 1 <= int(m[1]) <= 15}
    floor = next(iter(floors)) if len(floors) == 1 else None
    if {"获得奖励", "确认"} <= tokens and "探索结束奖励" not in tokens:
        return "mirror_reward_received", floor
    if {"探索结束奖励", "领取"} <= tokens and "获得奖励" not in tokens:
        return "mirror_reward_offer", floor
    if "领取奖励" in tokens and ("总进度" in tokens or "最终探索区域" in tokens):
        return "mirror_result", floor
    return None, None


def _has_battle_detail_drawer_markers(texts: list[str]) -> bool:
    """复用 screen_state 的确定性抽屉标记规则（懒导入避免 ops 脚本顶层重依赖）。"""
    try:
        from module.expert.screen_state import has_battle_detail_drawer_markers
    except Exception:
        return False
    return has_battle_detail_drawer_markers(texts)


def classify_screen(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify current Limbus Company screen scene and extract hints & safety flags."""
    joined = " | ".join(str(item.get("text") or "").strip() for item in items if str(item.get("text") or "").strip())
    low = joined.lower()
    nospc = low.replace(" ", "")

    floor_hint = _extract_floor_hint(joined)
    wave_hint = _extract_wave_hint(joined)
    result_scene, result_floor = _exploration_result(items)

    is_broken_lang = ("sinners" in low and ("drive" in low or "window" in low)) or (
        "수감자" in joined and "운전석" in joined
    )
    is_old_client = "当前游戏客户端不是最新版本" in joined or "请更新客户端" in joined
    is_update_or_download = (
        is_old_client
        or "downloading update" in low
        or ("下载" in joined and ("更新" in joined or "资源" in joined or "mb" in low or "gb" in low))
    )
    is_settings_overlay = (
        "退出游戏" in joined
        or "pc快捷键" in low
        or ("画面" in joined and "声音" in joined and "游戏" in joined)
    )
    is_pause_dialog = "迷宫进度" in joined or "dungeon progress" in low
    is_loading = "nowloading" in nospc or "小贴士" in joined
    is_lobby_base = "玻璃窗" in joined and "驾驶席" in joined
    has_lobby_modal = any(k in joined for k in ("确认", "关闭", "今日不再显示", "领取", "公告", "圣诞签到活动", "补签"))
    is_challenge_constraints = "设置制约" in joined or "制约点数" in joined or ("制约" in joined and "挑战" in joined)
    is_shop = not is_challenge_constraints and (
        "商店" in joined or ("强化" in joined and ("合成" in joined or "出售" in joined or "刷新" in joined))
    )
    is_event_choice = (
        "进行判定" in joined
        or "查看判定" in joined
        or ("跳过" in joined and "选择" in joined)
        or (("选项" in joined or "choices" in low) and ("skip" in low or "选择后" in joined or "rec" in low))
    )
    is_ego_wheel = "侵蚀概率" in joined or ("更多信息" in joined and "抗性信息" in joined)
    is_battle = (
        is_ego_wheel
        or wave_hint is not None
        or "win rate" in low
        or any(k in joined for k in ("胜率", "优势", "劣势", "均势", "必胜", "惨败", "理智值", "混乱"))
        or ("回合" in joined and ("伤害" in joined or "e.g.o" in low))
    )
    is_mirror_map = floor_hint is not None or "星芒" in joined or "主题卡包" in joined or "经费" in joined
    is_title_screen = "touchtostart" in nospc or "点击屏幕" in joined or "点击开始" in joined
    # 敌方/角色详情检查抽屉遮挡（误点 Boss 本体弹出，全部战斗控件被挡；排除 E.G.O 轮盘页的底部抗性信息）
    is_battle_detail_drawer = (
        not is_pause_dialog
        and not is_lobby_base
        and not is_ego_wheel
        and _has_battle_detail_drawer_markers([str(item.get("text") or "") for item in items])
    )

    if is_broken_lang:
        scene = "broken_lang"
    elif is_update_or_download:
        scene = "update_or_download"
    elif is_settings_overlay:
        scene = "settings_overlay"
    elif result_scene and not wave_hint and not is_lobby_base:
        scene, floor_hint = result_scene, result_floor
    elif is_pause_dialog:
        scene = "pause_dialog"
    elif is_battle_detail_drawer:
        scene = "battle_detail_drawer"
    elif is_loading:
        scene = "loading"
    elif is_lobby_base:
        scene = "lobby_with_modal" if has_lobby_modal else "lobby"
    elif is_challenge_constraints:
        scene = "challenge_constraints"
    elif is_shop:
        scene = "shop"
    elif is_event_choice:
        scene = "event_choice"
    elif is_battle:
        scene = "battle"
    elif is_mirror_map:
        scene = "mirror_map"
    elif is_title_screen:
        scene = "title_screen"
    else:
        scene = "unknown"

    danger_flags: list[str] = []
    if "放弃" in joined or "abandon" in low:
        danger_flags.append("has_abandon_button")
    if is_old_client:
        danger_flags.append("has_old_client_warning")
    if is_settings_overlay:
        danger_flags.append("has_settings_overlay")
    if is_broken_lang:
        danger_flags.append("has_broken_lang")

    return {
        "scene": scene,
        "floor_hint": floor_hint,
        "wave_hint": wave_hint,
        "danger_flags": danger_flags,
    }


def _display_socket_path(display: str) -> Path:
    num = display.lstrip(":") or "2"
    return Path(f"/tmp/.X11-unix/X{num}")


def collect_processes() -> dict[str, list[dict[str, Any]]]:
    """Scan /proc for active gamescope, LimbusCompany.exe, and AALC ops runner PIDs."""
    found: dict[str, list[dict[str, Any]]] = {
        "gamescope": [],
        "limbus": [],
        "ops_runners": [],
    }
    my_pid = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found

    for pid_str in entries:
        if not pid_str.isdigit():
            continue
        pid = int(pid_str)
        if pid == my_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [os.fsdecode(a) for a in f.read().split(b"\x00") if a]
        except OSError:
            continue
        if not argv:
            continue
        cmd = " ".join(argv)
        short_cmd = cmd[:160]
        if "gamescope" in cmd:
            found["gamescope"].append({"pid": pid, "cmd": short_cmd})
        if "LimbusCompany.exe" in cmd:
            found["limbus"].append({"pid": pid, "cmd": short_cmd})
        if is_runner_argv(argv, _RUNNER_NAMES):
            found["ops_runners"].append({"pid": pid, "cmd": short_cmd})
    return found


def query_vram_mib() -> dict[str, int] | None:
    """Query GPU VRAM used/free/total in MiB via nvidia-smi with graceful None fallback."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None
    try:
        return {
            "used_mib": int(float(parts[0])),
            "free_mib": int(float(parts[1])),
            "total_mib": int(float(parts[2])),
        }
    except ValueError:
        return None


@contextmanager
def _probe_logging(quiet: bool):
    """An embedded HUD crop must never mute the rest of its battle or another thread."""
    from module.logger import log as aalc_log

    thread = get_ident()
    rapid = logging.getLogger("RapidOCR")
    minimum = logging.ERROR if quiet else logging.WARNING

    def visible(record):
        return record.thread != thread or record.levelno >= minimum

    rapid.addFilter(visible)
    if quiet:
        aalc_log.addFilter(visible)
    try:
        yield
    finally:
        if quiet:
            aalc_log.removeFilter(visible)
        rapid.removeFilter(visible)


def _run_ocr_on_image(img: Any, *, quiet: bool = True) -> list[dict[str, Any]]:
    import numpy as np

    with _probe_logging(quiet):
        from module.ocr import ocr

        return extract_ocr_items(ocr.run(np.asarray(img.convert("RGB"))))


def _capture_live_image(display: str, *, quiet: bool = True) -> tuple[Any | None, str | None]:
    os.environ["AALC_ISOLATED_DISPLAY"] = display
    with _probe_logging(quiet):
        from module.automation.screenshot import ScreenShot
        from module.game_and_screen import screen

        if not screen.init_handle():
            return None, "window_handle_not_found"
        img = ScreenShot.take_screenshot(gray=False)
        if img is None:
            return None, "screenshot_returned_none"
        return img, None


def _battle_wave(image: Any, items: list[dict]) -> str | None:
    """Recover a dropped fraction only from the same labelled HUD. Never infer it from the save."""
    if image.size != (2560, 1440):
        return None
    # Full-frame OCR on the F1 workshop fight retained TURN 2 and WAVE,
    # but dropped 1/1. Require unique full-frame labels and no competing text.
    header = [r for r in items if 0 <= r.get("cx", -1) < 215 and 38 <= r.get("cy", -1) < 186]
    if (len(header) != 3 or [x.get("text") for x in header[:2]] != ["WAVE", "TURN"]
            or not re.fullmatch(r"[1-9][0-9]{0,2}", header[-1].get("text", ""))
            or not all(.90 <= (x.get("score") or 0) <= 1 for x in header)
            or not (header[0]["cx"] < 92 and header[0]["cy"] < 103 and header[1]["cx"] < 92
                    and header[1]["cy"] > 110 and header[-1]["cx"] > 95 and header[-1]["cy"] > 110)):
        return None
    row = _run_ocr_on_image(image.crop((24, 40, 200, 104)), quiet=True)
    if (len(row) != 2 or row[0].get("text") != "WAVE" or not all(.90 <= (x.get("score") or 0) <= 1 for x in row)
            or not row[0]["cx"] < 70 < row[1]["cx"]):
        return None
    match = re.fullmatch(r"([1-9])/([1-9])", row[1].get("text", ""))
    return f"WAVE {match[0]}" if match and int(match[1]) <= int(match[2]) else None


def inspect_screen(
    *,
    display: str = ":2",
    image_path: Path | None = None,
    save_path: Path | None = None,
    no_save: bool = False,
    max_lines: int = 80,
    quiet: bool = True,
) -> tuple[dict[str, Any], int]:
    """Inspect either an offline image or live isolated display without sending input."""
    socket_path = _display_socket_path(display)
    display_alive = socket_path.exists()
    processes = collect_processes()
    vram_mib = query_vram_mib()

    img = None
    capture_error: str | None = None
    saved_to: str | None = None
    source = "offline_image" if image_path is not None else "live_display"

    if image_path is not None:
        from PIL import Image

        with Image.open(image_path) as opened:
            img = opened.copy()
    else:
        if not display_alive:
            capture_error = f"missing_socket:{socket_path}"
        else:
            try:
                img, capture_error = _capture_live_image(display, quiet=quiet)
            except Exception as exc:
                capture_error = f"{type(exc).__name__}:{exc}"

    if img is None:
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "display": display,
            "display_alive": display_alive,
            "image_size": None,
            "saved_path": None,
            "capture_error": capture_error or "no_image",
            "scene": "no_display",
            "floor_hint": None,
            "wave_hint": None,
            "danger_flags": [],
            "vram_mib": vram_mib,
            "processes": processes,
            "ocr_total": 0,
            "ocr_items": [],
        }
        return payload, 2

    if image_path is None and not no_save and save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)
        saved_to = str(save_path)

    items = _run_ocr_on_image(img, quiet=quiet)
    cls = classify_screen(items)
    if cls["scene"] == "battle" and not cls["danger_flags"] and cls["wave_hint"] is None:
        cls["wave_hint"] = _battle_wave(img, items)
    capped_items = items[: max(0, int(max_lines))]

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "display": display,
        "display_alive": display_alive,
        "image_size": list(img.size),
        "saved_path": saved_to,
        "capture_error": None,
        "scene": cls["scene"],
        "floor_hint": cls["floor_hint"],
        "wave_hint": cls["wave_hint"],
        "danger_flags": cls["danger_flags"],
        "vram_mib": vram_mib,
        "processes": processes,
        "ocr_total": len(items),
        "ocr_items": capped_items,
    }
    return payload, 0


def format_plain_report(payload: dict[str, Any]) -> str:
    """Render concise plain-text inspection summary tailored for local text-only LLMs."""
    procs = payload.get("processes", {})
    vram = payload.get("vram_mib")
    vram_str = (
        f"{vram['used_mib']} used / {vram['free_mib']} free / {vram['total_mib']} total MiB"
        if vram
        else "unavailable"
    )
    lines = [
        f"TIME: {payload.get('timestamp')} | SOURCE: {payload.get('source')} | DISPLAY: {payload.get('display')} (alive={payload.get('display_alive')})",
        f"SCENE: {payload.get('scene')} | FLOOR_HINT: {payload.get('floor_hint')} | WAVE_HINT: {payload.get('wave_hint')} | DANGER_FLAGS: {payload.get('danger_flags')}",
        f"FRAME: {payload.get('image_size')} | SAVED: {payload.get('saved_path')} | ERROR: {payload.get('capture_error')}",
        f"VRAM: {vram_str}",
        "PROCESSES: "
        f"gamescope={len(procs.get('gamescope', []))}, "
        f"limbus={len(procs.get('limbus', []))}, "
        f"ops_runners={len(procs.get('ops_runners', []))}",
    ]
    for kind in ("gamescope", "limbus", "ops_runners"):
        for entry in procs.get(kind, []):
            lines.append(f"  - [{kind}] pid={entry['pid']} cmd={entry['cmd']}")
    items = payload.get("ocr_items") or []
    lines.append(f"OCR_ITEMS ({len(items)}/{payload.get('ocr_total', 0)}):")
    for idx, item in enumerate(items, start=1):
        lines.append(f"  {idx:02d}. ({item['cx']:4d}, {item['cy']:4d}) {item['text']}")
    return "\n".join(lines)


def _managed_probe_display() -> str | None:
    # Installations without dynamic display selection retain their original
    # isolated X server. An opted-in installation must prove ownership.
    home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    marker = home / "aalc" / "managed-display"
    if not marker.is_symlink():
        return ":2"
    if not (ROOT / "scripts/ops/managed_display.py").is_file():
        return None
    from scripts.ops import managed_display

    return managed_display.active() if managed_display.enabled() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Passive OCR & health probe for Limbus Company.")
    parser.add_argument("--display", help="Isolated X11 display (default: managed game)")
    parser.add_argument("--image", default=None, help="Inspect an existing PNG offline instead of live capture")
    parser.add_argument(
        "--save",
        default=str(ROOT / "logs" / "ops" / "latest_inspect.png"),
        help="Path to save live frame (default: logs/ops/latest_inspect.png)",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save live captured screenshot")
    parser.add_argument("--max-lines", type=int, default=80, help="Maximum OCR lines to emit (default: 80)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    image_path = Path(args.image) if args.image else None
    if image_path is None:
        active = _managed_probe_display()
        if active is None or (args.display is not None and args.display != active):
            sys.stderr.write("Isolated game display unavailable or mismatched\n")
            return 75
        args.display = active
    save_path = None if args.no_save else Path(args.save)
    payload, rc = inspect_screen(
        display=args.display or ":2",
        image_path=image_path,
        save_path=save_path,
        no_save=bool(args.no_save),
        max_lines=int(args.max_lines),
        quiet=True,
    )
    if args.json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(format_plain_report(payload) + "\n")
    sys.stdout.flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
