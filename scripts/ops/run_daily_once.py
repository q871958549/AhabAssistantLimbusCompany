"""Run daily tasks (free natural stamina -> modules, 1x EXP, 3x Thread, missions+mail) with ZERO Lunacy spent."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger("RapidOCR").setLevel(logging.WARNING)


def _emit(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _save_lobby_shot(auto_obj: Any, out_png: Path) -> None:
    img = auto_obj.take_screenshot(gray=False)
    if img is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_png)
        _emit(f"SAVED_LOBBY: {img.size} -> {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zero-Lunacy daily tasks on isolated display.")
    parser.add_argument("--display", default=":2", help="Isolated X11 display (default: :2)")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "ops"),
        help="Directory for daily post-run screenshot (default: logs/ops)",
    )
    args = parser.parse_args()

    os.environ["AALC_ISOLATED_DISPLAY"] = args.display
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "diag_post_daily_lobby.png"

    from module.automation import auto
    from module.config import cfg
    from module.game_and_screen import screen
    from module.logger import log
    from tasks.base.back_init_menu import back_init_menu
    from tasks.base.make_enkephalin_module import make_enkephalin_module
    from tasks.base.script_task_scheme import Daily_task_wrapper, to_get_reward
    from tasks.battle import battle
    from utils.path_manager import path_manager

    # Never write config.yaml from automation runner
    cfg._save_config = lambda *a, **kw: None
    cfg.save_config = lambda *a, **kw: None
    cfg.save = lambda *a, **kw: None
    cfg.flush = lambda *a, **kw: None
    if hasattr(cfg, "_schedule_save"):
        cfg._schedule_save = lambda *a, **kw: None
    if hasattr(cfg, "_save_now"):
        cfg._save_now = lambda *a, **kw: None

    cfg.config.buy_enkephalin = False
    cfg.config.skip_enkephalin = True
    cfg.config.daily_task = True
    cfg.config.set_EXP_count = 1
    cfg.config.set_thread_count = 3
    cfg.config.get_reward = True
    cfg.config.claim_mission_rewards = True
    cfg.config.claim_battle_pass_rewards = False
    cfg.config.claim_mail_rewards = True

    auto.clear_stop()
    battle.running = True
    t0 = time.monotonic()

    try:
        if not screen.init_handle():
            _emit("STATUS=HANDLE_INIT_FAILED")
            return 2
        path_manager.initialize_paths()
        auto.prepare_input()
        _emit("Step 1/6: back_init_menu")
        if not back_init_menu(allow_restart=False):
            _emit("STATUS=BACK_INIT_FAILED")
            _save_lobby_shot(auto, out_png)
            return 3

        _emit("Step 2/6: make_enkephalin_module (free natural stamina)")
        mk_ok = make_enkephalin_module(skip=False)
        _emit(f"  make_enkephalin_module={mk_ok}")
        back_init_menu(allow_restart=False)

        _emit("Step 3/6: Daily_task_wrapper (1x EXP, 3x Thread + post-luxcavation module conversion)")
        Daily_task_wrapper()()
        _emit("  Daily_task_wrapper done")

        _emit("Step 4/6: to_get_reward (missions + mail, no battle pass rewards)")
        to_get_reward()
        _emit("  to_get_reward done")

        _emit("Step 5/6: post-daily make_enkephalin_module (zero-Lunacy level-up refill conversion)")
        back_init_menu(allow_restart=False)
        post_mk_ok = make_enkephalin_module(cancel=True, skip=False, task_name="日常后补压饼")
        _emit(f"  post_daily_make_enkephalin_module={post_mk_ok}")

        _emit("Step 6/6: final back_init_menu + capture")
        ok_end = back_init_menu(allow_restart=False)
        time.sleep(1.5)
        _save_lobby_shot(auto, out_png)
        log.info("日常任务全流程执行完成")
        _emit(f"STATUS=DAILY_DONE ok_end={ok_end} elapsed={time.monotonic() - t0:.1f}s")
        return 0 if ok_end else 4
    except Exception as exc:
        _emit(f"STATUS=DAILY_ERROR exc={type(exc).__name__}: {exc}")
        traceback.print_exc(limit=8)
        try:
            _save_lobby_shot(auto, out_png)
        except Exception:
            pass
        return 1
    finally:
        battle.running = False


if __name__ == "__main__":
    raise SystemExit(main())
