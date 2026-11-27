import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from app import farming_interface
from app.widget.after_completion_selector import (
    AfterCompletionActionEditor,
    AfterCompletionSelector,
)
from module.after_completion_types import (
    ACTION_EXIT_AALC,
    ACTION_EXIT_GAME,
    POWER_ACTION_NONE,
    POWER_ACTION_SLEEP,
)
from module.my_error.my_error import ScriptStopInterrupt
from tasks.base import back_init_menu as back_init_mod
from tasks.base import retry as retry_mod


def test_after_completion_selector_summary_and_external_override(monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 兼容检查：app.farming_interface 与独立模块导出同一组件类
    assert farming_interface.AfterCompletionSelector is AfterCompletionSelector
    assert farming_interface.AfterCompletionActionEditor is AfterCompletionActionEditor

    stored = {
        "keep_after_completion": False,
        "after_completion_actions": [],
        "after_completion_power_action": POWER_ACTION_NONE,
    }
    monkeypatch.setattr(
        "app.widget.after_completion_selector.cfg.get_value",
        lambda key, default=None: stored.get(key, default),
    )
    monkeypatch.setattr(
        "app.widget.after_completion_selector.cfg.unsaved_set_value",
        lambda key, value: stored.__setitem__(key, value),
    )

    persisted_calls = []
    monkeypatch.setattr(
        "app.widget.after_completion_selector.set_after_completion_config",
        lambda actions, power: (
            persisted_calls.append((list(actions), power)),
            stored.__setitem__("after_completion_actions", list(actions)),
            stored.__setitem__("after_completion_power_action", power),
        ),
    )
    monkeypatch.setattr(
        "app.widget.after_completion_selector.get_after_completion_config",
        lambda: (list(stored["after_completion_actions"]), stored["after_completion_power_action"]),
    )

    selector = AfterCompletionSelector()
    assert selector.summary.text() == "什么也不干"

    # 仅本次生效：更新内存展示，但不写持久配置
    selector.apply_selection([ACTION_EXIT_GAME, ACTION_EXIT_AALC], POWER_ACTION_SLEEP, permanent=False)
    assert persisted_calls == []
    assert "退出游戏与AALC" in selector.summary.text()
    assert "睡眠" in selector.summary.text()
    assert "本次" in selector.summary.toolTip()

    # 保存为默认：写入持久化回调并在工具提示中体现“默认”
    selector.apply_selection([ACTION_EXIT_GAME], POWER_ACTION_NONE, permanent=True)
    assert persisted_calls == [([ACTION_EXIT_GAME], POWER_ACTION_NONE)]
    assert selector.summary.text() == "退出游戏"
    assert "默认" in selector.summary.toolTip()

    # 排队任务抑制摘要，但不清空底层配置
    selector._on_completion_suppressed_changed(True)
    assert selector.summary.text() == "存在另一定时任务"
    selector._on_completion_suppressed_changed(False)
    assert selector.summary.text() == "退出游戏"

    # 外部命令行一次性注入覆盖为单次设置
    selector.set_from_external([], POWER_ACTION_SLEEP)
    assert stored["keep_after_completion"] is False
    assert "执行睡眠" in selector.summary.text()
    selector.close()


def test_back_init_menu_interrupts_maintenance_wait_and_respects_allow_restart(monkeypatch):
    # 1. 维护等待期间收到急停，必须在毫秒级抛出 ScriptStopInterrupt，而非死等两小时
    try:
        back_init_mod.auto.clear_stop()
        monkeypatch.setattr(back_init_mod, "ensure_simulator_game_started", lambda: False)
        monkeypatch.setattr(back_init_mod, "retry", lambda: True)
        monkeypatch.setattr(back_init_mod, "get_task_stall_timeout", lambda: 90)
        monkeypatch.setattr(retry_mod, "kill_game", lambda: back_init_mod.auto.request_stop())
        monkeypatch.setattr(
            back_init_mod.auto,
            "click_element",
            lambda *_a, **_kw: False,
        )
        monkeypatch.setattr(
            back_init_mod.auto,
            "find_element",
            lambda target, **_kw: (100, 100) if target == "base/notification_close_assets.png" else None,
        )
        from datetime import datetime as real_datetime

        monkeypatch.setattr("utils.utils.get_day_of_week", lambda: 4)
        fake_dt = SimpleNamespace(now=lambda tz=None: real_datetime(2026, 11, 26, 10, 30, tzinfo=tz))
        monkeypatch.setattr("datetime.datetime", fake_dt)

        with pytest.raises(ScriptStopInterrupt):
            back_init_mod.back_init_menu(allow_restart=True)
    finally:
        back_init_mod.auto.clear_stop()

    # 2. allow_restart=False 超时时应直接返回 False，不触发内部 kill_game / restart_game
    ticks = iter([0.0, 100.0])
    kill_calls = []
    monkeypatch.setattr(back_init_mod, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(back_init_mod, "get_task_stall_timeout", lambda: 60)
    monkeypatch.setattr(retry_mod, "kill_game", lambda: kill_calls.append(True))

    assert back_init_mod.back_init_menu(allow_restart=False) is False
    assert kill_calls == []


def test_retry_timeout_clamp_and_stop_interruptibility(monkeypatch):
    monkeypatch.setattr(retry_mod.cfg, "get_value", lambda _k, default=None: "not-a-number")
    assert retry_mod.get_task_stall_timeout() == retry_mod.DEFAULT_TASK_STALL_TIMEOUT

    monkeypatch.setattr(retry_mod.cfg, "get_value", lambda _k, default=None: 5)
    assert retry_mod.get_task_stall_timeout() == retry_mod.MIN_TASK_STALL_TIMEOUT

    try:
        retry_mod.auto.request_stop()
        with pytest.raises(ScriptStopInterrupt):
            retry_mod.retry()

        monkeypatch.setattr(retry_mod.cfg, "simulator", False)
        monkeypatch.setattr(retry_mod, "kill_pid", lambda _pid: None)
        monkeypatch.setattr(retry_mod.screen, "handle", SimpleNamespace(pid=999999), raising=False)
        with pytest.raises(ScriptStopInterrupt):
            retry_mod.kill_game()
    finally:
        retry_mod.auto.clear_stop()


def test_no_bare_except_in_refactored_core_modules():
    repo_root = Path(__file__).resolve().parent.parent
    bare_excepts: list[str] = []

    for scope in ("app", "module", "tasks", "utils"):
        for py_file in sorted((repo_root / scope).rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            if rel == "tasks/battle/battle.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    bare_excepts.append(f"{rel}:{node.lineno}")

    assert bare_excepts == []


def test_check_quality_gate_script_is_importable():
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "check_quality.py"
    assert script_path.is_file()
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "main" in fn_names
    assert sys.version_info >= (3, 12)
