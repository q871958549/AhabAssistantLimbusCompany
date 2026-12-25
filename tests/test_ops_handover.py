"""Unit tests for standalone Orca/local-agent ops scripts and passive OCR probe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.ops import inspect_screen as probe

ROOT = Path(__file__).resolve().parents[1]
OPS_SCRIPTS = (
    ROOT / "scripts" / "ops" / "relaunch_and_login.py",
    ROOT / "scripts" / "ops" / "run_daily_once.py",
    ROOT / "scripts" / "ops" / "run_mirror_cycle.py",
    ROOT / "scripts" / "ops" / "inspect_screen.py",
)


def _items(*texts: str) -> list[dict[str, object]]:
    return [{"text": t, "cx": 100 + idx * 10, "cy": 100 + idx * 30, "score": 0.99} for idx, t in enumerate(texts)]


@pytest.mark.parametrize(
    ("texts", "expected_scene", "expected_floor", "expected_wave", "expected_flags"),
    [
        (["玻璃窗", "驾驶席", "罪人", "邮箱"], "lobby", None, None, []),
        (["玻璃窗", "驾驶席", "活动公告", "今日不再显示", "关闭"], "lobby_with_modal", None, None, []),
        (["画面", "声音", "游戏", "退出游戏", "PC快捷键"], "settings_overlay", None, None, ["has_settings_overlay"]),
        (["迷宫进度", "继续", "放弃"], "pause_dialog", None, None, ["has_abandon_button"]),
        (["当前游戏客户端不是最新版本", "确认"], "update_or_download", None, None, ["has_old_client_warning"]),
        (["下载资源更新 362.03 MB", "确认"], "update_or_download", None, None, []),
        (["Sinners", "Drive", "Window"], "broken_lang", None, None, ["has_broken_lang"]),
        (["수감자", "운전석"], "broken_lang", None, None, ["has_broken_lang"]),
        (["Now Loading...", "小贴士"], "loading", None, None, []),
        (["黑檀女王的苹果", "WAVE 1/2", "胜率", "放弃"], "battle", None, "WAVE 1/2", ["has_abandon_button"]),
        (["第10层", "星芒 1018", "主题卡包"], "mirror_map", 10, None, []),
        (["商店", "强化", "合成", "刷新"], "shop", None, None, []),
        (["异想体事件", "进行判定"], "event_choice", None, None, []),
        (["TOUCH TO START"], "title_screen", None, None, []),
        (["未识别的杂项文本"], "unknown", None, None, []),
    ],
)
def test_classify_screen_scenes_and_hints(texts, expected_scene, expected_floor, expected_wave, expected_flags) -> None:
    res = probe.classify_screen(_items(*texts))
    assert res["scene"] == expected_scene
    assert res["floor_hint"] == expected_floor
    assert res["wave_hint"] == expected_wave
    for flag in expected_flags:
        assert flag in res["danger_flags"]


def test_extract_ocr_items_handles_none_empty_and_sorting() -> None:
    assert probe.extract_ocr_items(None) == []

    empty_np = SimpleNamespace(
        txts=np.array([], dtype=object),
        boxes=np.empty((0, 4, 2), dtype=float),
        scores=np.array([], dtype=float),
    )
    assert probe.extract_ocr_items(empty_np) == []

    # Same horizontal band (cy within //20) sorts left-to-right; lower row sorts later.
    raw = SimpleNamespace(
        txts=np.array(["第二行", "右项", "  ", "左项"], dtype=object),
        boxes=np.array(
            [
                [[100, 200], [160, 200], [160, 220], [100, 220]],
                [[500, 108], [560, 108], [560, 118], [500, 118]],
                [[10, 10], [20, 10], [20, 20], [10, 20]],
                [[120, 102], [180, 102], [180, 112], [120, 112]],
            ],
            dtype=float,
        ),
        scores=np.array([0.95, 0.88, 0.5, 0.97], dtype=float),
    )
    items = probe.extract_ocr_items(raw)
    assert [it["text"] for it in items] == ["左项", "右项", "第二行"]
    assert items[0]["cx"] == 150
    assert items[0]["cy"] == 107
    assert items[0]["score"] == 0.97


def test_inspect_screen_cli_offline_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    img_path = tmp_path / "sample_frame.png"
    Image.new("RGB", (640, 360), color=(12, 16, 20)).save(img_path)

    fake_ocr_out = SimpleNamespace(
        txts=np.array(["F10", "WAVE 1/2", "优势"], dtype=object),
        boxes=np.array(
            [
                [[50, 20], [90, 20], [90, 40], [50, 40]],
                [[260, 20], [360, 20], [360, 40], [260, 40]],
                [[450, 280], [520, 280], [520, 310], [450, 310]],
            ],
            dtype=float,
        ),
        scores=np.array([0.98, 0.96, 0.94], dtype=float),
    )
    monkeypatch.setattr("module.ocr.ocr.run", lambda _arr: fake_ocr_out)
    monkeypatch.setattr(probe, "query_vram_mib", lambda: {"used_mib": 11200, "free_mib": 5100, "total_mib": 16303})
    monkeypatch.setattr(sys, "argv", ["inspect_screen.py", "--image", str(img_path), "--json"])

    rc = probe.main()
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["source"] == "offline_image"
    assert data["scene"] == "battle"
    assert data["floor_hint"] == 10
    assert data["wave_hint"] == "WAVE 1/2"
    assert data["image_size"] == [640, 360]
    assert data["saved_path"] is None
    assert data["ocr_total"] == 3
    assert data["vram_mib"]["total_mib"] == 16303


def test_ops_scripts_have_no_brain_hardcodes_and_help_succeeds() -> None:
    for script in OPS_SCRIPTS:
        assert script.is_file(), f"missing ops script: {script}"
        text = script.read_text(encoding="utf-8")
        assert ".gemini/antigravity/brain" not in text, f"hardcoded brain path found in {script}"
        assert "/home/timmy/Projects/AALC" not in text, f"hardcoded repo path found in {script}"

        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"{script.name} --help failed: {proc.stderr}"


def test_classify_screen_battle_detail_drawer_and_exclusions() -> None:
    """F10 误点 Boss 本体弹出的详情抽屉必须识别为 battle_detail_drawer，且不得劫持暂停/大厅场景。"""
    drawer_texts = [
        "观察等级V",
        "TETH",
        "绅士精灵",
        "-03",
        "浏览图鉴",
        "F-01-11-12",
        "95",
        "LV",
        "体力",
        "8000/13865",
        "总览",
        "技能",
        "被动技能",
    ]
    data = probe.classify_screen(_items(*drawer_texts))
    assert data["scene"] == "battle_detail_drawer"

    # 罪人详情抽屉（无 浏览图鉴，被动技能+总览 共现）同样识别
    sinner_data = probe.classify_screen(_items("总览", "技能", "被动技能", "体力"))
    assert sinner_data["scene"] == "battle_detail_drawer"

    # 暂停弹窗优先：迷宫进度出现时绝不判为抽屉
    pause_data = probe.classify_screen(_items("迷宫进度", "继续", "放弃", "浏览图鉴", "观察等级V"))
    assert pause_data["scene"] == "pause_dialog"

    # 大厅优先：玻璃窗+驾驶席出现时绝不判为抽屉
    lobby_data = probe.classify_screen(_items("玻璃窗", "驾驶席", "浏览图鉴"))
    assert lobby_data["scene"] == "lobby"

    # 普通战斗 HUD 不受影响
    battle_data = probe.classify_screen(_items("胜率", "优势", "WAVE 1/2"))
    assert battle_data["scene"] == "battle"


def test_watchdog_stuck_summary_preserves_modules_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Watchdog generating stuck_stale_heartbeat must preserve modules_before in cycle_summary."""
    from scripts.ops import mirror_loop

    run_dir = tmp_path / "run_20261212_070454"
    run_dir.mkdir(parents=True)
    state_file = tmp_path / "loop_state.json"
    loop_log = tmp_path / "loop.log"
    run_log = tmp_path / "run_20261212_070454.log"

    run_log.write_text("[PRE_CHECK] modules=72 stamina=12/133 min_modules=10\n", encoding="utf-8")

    provisional_summary = {
        "mode": "endless_15f",
        "team": 2,
        "start_floor": 7,
        "max_floor": 7,
        "outcome": "running",
        "modules_before": 72,
        "entry_starlight": 1233,
        "starlight_preset": "full_3",
        "owned_gifts": ["四叶草"],
        "battle_events": [{"floor": 7, "elapsed_sec": 200}],
        "trial_ledger": {"offense_level": 3},
    }
    (run_dir / "cycle_summary.json").write_text(json.dumps(provisional_summary), encoding="utf-8")

    hb_data = {
        "scene": "battle",
        "floor": 7,
        "progress_seq": 3,
        "started_at": 100,
        "last_progress_at": 1000.0,
        "last_touch_at": 1000.0,
        "modules_before": 72,
    }
    (run_dir / "last_progress.json").write_text(json.dumps(hb_data), encoding="utf-8")

    state = {
        "phase": "RUNNING",
        "run_dir": str(run_dir),
        "mode": "endless_15f",
        "target_floor": 15,
        "team": 2,
        "starlight_preset": "full_3",
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(mirror_loop, "STATE_PATH", state_file)
    monkeypatch.setattr(mirror_loop, "LOG_PATH", loop_log)
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([12345], [54321]))
    monkeypatch.setattr(mirror_loop, "_owns_push", lambda state, pids: pids == [12345])
    monkeypatch.setattr(mirror_loop.wd, "kill_runner", lambda _pids: None)
    monkeypatch.setattr(mirror_loop.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(mirror_loop, "package_handoff", lambda _s: None)
    monkeypatch.setattr(mirror_loop, "time", SimpleNamespace(
        time=lambda: 1600.0,
        sleep=lambda _s: None,
        strftime=lambda fmt: "2026-12-12 07:15:24",
    ))

    mirror_loop.tick()

    summary_after = json.loads((run_dir / "cycle_summary.json").read_text(encoding="utf-8"))
    assert summary_after["outcome"] == "stuck_stale_heartbeat"
    assert summary_after["modules_before"] == 72
    assert summary_after["max_floor"] == 7
    assert summary_after["elapsed_sec"] == 1500
    assert summary_after["stale_sec"] == 600 and summary_after["interrupted_at"] == 1600
    assert summary_after["stalled_scene"] == "battle"
    for k in ("entry_starlight", "starlight_preset", "owned_gifts", "battle_events", "trial_ledger"):
        assert summary_after[k] == provisional_summary[k]


def test_daily_task_wrapper_converts_post_levelup_stamina_with_skip_false(monkeypatch) -> None:
    """每日采光完成后必须补做一次零狂气自然体力压饼 (skip=False)，消化升级回满的体力；若当日未刷本则不重复压饼。"""
    from types import SimpleNamespace

    from tasks.base import script_task_scheme

    events: list[tuple[str, dict]] = []

    def fake_make(*args, **kwargs):
        events.append(("make_module", dict(kwargs)))
        return True

    monkeypatch.setattr(script_task_scheme, "back_init_menu", lambda: events.append(("back", {})))
    monkeypatch.setattr(script_task_scheme, "make_enkephalin_module", fake_make)
    monkeypatch.setattr(script_task_scheme, "query_thread_daily_bonus", lambda: (3, 3))
    monkeypatch.setattr(
        script_task_scheme,
        "onetime_EXP_process",
        lambda combat_count=1: events.append(("exp", {"n": combat_count})),
    )
    monkeypatch.setattr(
        script_task_scheme,
        "onetime_thread_process",
        lambda combat_count=1: events.append(("thread", {"n": combat_count})),
    )
    monkeypatch.setattr(script_task_scheme.cfg, "set_EXP_count", 1)
    monkeypatch.setattr(script_task_scheme.cfg, "set_thread_count", 3)
    monkeypatch.setattr(
        script_task_scheme.cfg,
        "config",
        SimpleNamespace(use_continuous_combat=True, use_continuous_combat_select=1),
    )

    script_task_scheme.Daily_task_wrapper()()
    names = [e[0] for e in events]
    assert names == ["back", "make_module", "exp", "thread", "back", "make_module"]
    # Post-daily call must force skip=False & cancel=True (works even when cfg.skip_enkephalin=True)
    assert events[-1][1].get("skip") is False
    assert events[-1][1].get("cancel") is True

    # When daily bonus is already 0/3 (no runs executed), should not trigger post-daily conversion
    events.clear()
    monkeypatch.setattr(script_task_scheme, "query_thread_daily_bonus", lambda: (0, 3))
    script_task_scheme.Daily_task_wrapper()()
    assert [e[0] for e in events] == ["back", "make_module", "back"]


def test_make_enkephalin_module_exits_cleanly_when_stamina_below_20(monkeypatch) -> None:
    """自然体力不足 20（换体面板可见但无全换按钮）时，make_enkephalin_module 必须快速收起退出，绝不点狂气也不空转 60s。"""
    from tasks.base import make_enkephalin_module as mem

    clicked: list[str] = []
    monkeypatch.setattr(mem.auto, "check_stop", lambda: None)
    monkeypatch.setattr(mem.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(mem.auto, "take_screenshot", lambda: object())
    monkeypatch.setattr(mem.auto, "mouse_to_blank", lambda: None)
    monkeypatch.setattr(mem.auto, "mouse_click_blank", lambda: None)
    monkeypatch.setattr(mem.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(
        mem.auto,
        "find_element",
        lambda target, **_kw: (100, 100) if target == "enkephalin/enkephalin_cancel_assets.png" else None,
    )
    monkeypatch.setattr(
        mem.auto,
        "click_element",
        lambda target, **_kw: (clicked.append(target) or True)
        if target == "enkephalin/enkephalin_cancel_assets.png"
        else False,
    )

    ok = mem.make_enkephalin_module(cancel=True, skip=False, task_name="日常后补压饼")
    assert ok is True
    assert clicked == ["enkephalin/enkephalin_cancel_assets.png", "enkephalin/enkephalin_cancel_assets.png"]
    assert "enkephalin/use_lunacy_assets.png" not in clicked


def test_run_daily_once_performs_post_daily_zero_lunacy_module_conversion() -> None:
    """run_daily_once.py 必须在领奖后强制执行一次零狂气补压饼，防止升级回满的体力溢出。"""
    src = (ROOT / "scripts" / "ops" / "run_daily_once.py").read_text(encoding="utf-8")
    assert "cfg.config.buy_enkephalin = False" in src
    idx_reward = src.index("to_get_reward()")
    idx_post_mk = src.index('make_enkephalin_module(cancel=True, skip=False, task_name="日常后补压饼")')
    assert idx_post_mk > idx_reward


def test_make_enkephalin_module_returns_false_after_max_box_clicks(monkeypatch) -> None:
    """体力盒持续被遮挡（连点 15 次仍无换体面板）时必须返回 False，不得占锁空转。"""
    import time

    from tasks.base import make_enkephalin_module as mem

    clicks: list[str] = []
    clock = {"t": 1000.0}

    def fake_time() -> float:
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(time, "time", fake_time)
    monkeypatch.setattr(mem.auto, "check_stop", lambda: None)
    monkeypatch.setattr(mem.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(mem.auto, "take_screenshot", lambda: object())
    monkeypatch.setattr(mem.auto, "mouse_to_blank", lambda: None)
    monkeypatch.setattr(mem.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(mem.auto, "find_element", lambda _target, **_kw: None)
    monkeypatch.setattr(mem.auto, "click_element", lambda target, **_kw: clicks.append(target) or True)

    assert mem.make_enkephalin_module(cancel=True, skip=False, task_name="体力换饼") is False
    assert clicks.count("home/enkephalin_box_assets.png") == 15


def test_make_enkephalin_module_returns_false_after_hard_timeout(monkeypatch) -> None:
    """超过 180 秒仍未完成时必须返回 False（不再仅发 60s 告警继续死循环）。"""
    import time

    from tasks.base import make_enkephalin_module as mem

    clock = {"t": 2000.0}
    calls = {"n": 0}

    def fake_time() -> float:
        clock["t"] += 5.0
        return clock["t"]

    def fake_shot():
        calls["n"] += 1
        assert calls["n"] < 100, "infinite loop guard tripped"
        return None

    monkeypatch.setattr(time, "time", fake_time)
    monkeypatch.setattr(mem.auto, "check_stop", lambda: None)
    monkeypatch.setattr(mem.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(mem.auto, "take_screenshot", fake_shot)

    assert mem.make_enkephalin_module(cancel=True, skip=False, task_name="体力换饼") is False
    assert calls["n"] < 50


