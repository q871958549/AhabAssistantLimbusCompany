"""Regression tests for F14 premature settlement guard, Thursday maintenance auto-park, and E.G.O wheel extraction."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import battle_hooks, ego_wheel, extreme_battle
from module.perception.mirror_gate import (
    MirrorMaintenanceError,
    apply_maintenance_pause,
    detect_maintenance_modal_on_frame,
    match_maintenance_text,
    should_allow_reward_settlement,
)
from scripts.ops import mirror_review
from tasks.base import retry as retry_mod


def test_f14_premature_settlement_guard_blocks_partial_or_modal_screens_below_f15() -> None:
    # 1. Parallel Superposition modal visible -> NEVER settle on F10/F14 even if 100% + claim visible behind
    assert (
        should_allow_reward_settlement(
            endless_mode=True,
            current_floor=14,
            forfeit_requested=False,
            endless_modal_present=True,
            has_statistics=True,
            has_claim_rewards=True,
            has_complete_100=True,
            has_use_enkephalin=False,
        )
        is False
    )

    # 2. Partial post-battle statistics + single template on F14 -> block premature claim
    assert (
        should_allow_reward_settlement(
            endless_mode=True,
            current_floor=14,
            forfeit_requested=False,
            endless_modal_present=False,
            has_statistics=True,
            has_claim_rewards=True,
            has_complete_100=False,
            has_use_enkephalin=False,
        )
        is False
    )

    # 3. Genuine F15 completion -> allow settlement
    assert (
        should_allow_reward_settlement(
            endless_mode=True,
            current_floor=15,
            forfeit_requested=False,
            endless_modal_present=False,
            has_statistics=True,
            has_claim_rewards=True,
            has_complete_100=False,
            has_use_enkephalin=False,
        )
        is True
    )

    # 4. Non-endless 5F farm run -> allow normal settlement
    assert (
        should_allow_reward_settlement(
            endless_mode=False,
            current_floor=5,
            forfeit_requested=False,
            endless_modal_present=False,
            has_statistics=True,
            has_claim_rewards=True,
            has_complete_100=False,
            has_use_enkephalin=False,
        )
        is True
    )


def test_thursday_maintenance_modal_raises_and_parks_mirror_loop(monkeypatch) -> None:
    assert match_maintenance_text(["提示", "该功能正在维护。", "确认"]) == "该功能正在维护"
    assert match_maintenance_text(["进入镜牢", "确认"]) is None

    fake_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    fake_ocr = SimpleNamespace(run=lambda _crop: SimpleNamespace(txts=["通知", "该功能正在维护。"]))
    assert detect_maintenance_modal_on_frame(fake_frame, ocr_runner=fake_ocr) == "该功能正在维护"

    # retry() should click confirm once and immediately raise MirrorMaintenanceError instead of looping 90s
    clicked: list[str] = []
    monkeypatch.setattr(retry_mod.cfg.config, "simulator", False, raising=False)
    monkeypatch.setattr(retry_mod.screen, "handle", SimpleNamespace(hwnd=1), raising=False)
    monkeypatch.setattr(retry_mod, "check_times", lambda *_a, **_kw: False)
    monkeypatch.setattr(retry_mod, "_handle_retry_prompt", lambda: False)
    monkeypatch.setattr(retry_mod.auto, "check_stop", lambda: None)
    monkeypatch.setattr(retry_mod.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(retry_mod.auto, "take_screenshot", lambda: fake_frame)
    monkeypatch.setattr(
        retry_mod.auto,
        "find_element",
        lambda asset, **_kw: asset == "base/only_option_assets.png",
    )
    monkeypatch.setattr(
        retry_mod.auto,
        "click_element",
        lambda asset, **_kw: clicked.append(asset) or True,
    )
    monkeypatch.setattr(
        "module.perception.mirror_gate.default_ocr",
        fake_ocr,
    )

    with pytest.raises(MirrorMaintenanceError, match="该功能正在维护"):
        retry_mod.retry()
    assert clicked == ["base/only_option_assets.png"]

    # Coordinator action & pause transition
    summary = {"outcome": "maintenance", "error_detail": "镜牢入口维护中：该功能正在维护", "max_floor": 0}
    assert mirror_review.recovery_action(summary, None, 0) == "STALLED"

    alerts: list[str] = []
    monkeypatch.setattr("module.ops_notify.send_ops_alert", lambda key, *a, **kw: alerts.append(key) or {"sent": True})
    state: dict = {"phase": "RUNNING", "infra_strikes": 2}
    reason = apply_maintenance_pause(state, summary)
    assert state["phase"] == "PAUSED"
    assert state["paused_phase"] == "STARTING"
    assert "infra_strikes" not in state
    assert "该功能正在维护" in reason
    assert alerts == ["mirror_maintenance"]


def test_ego_wheel_header_accepts_egoigif_and_rejects_detail_drawer() -> None:
    assert ego_wheel.is_ego_wheel_header_text("侵蚀概率 0% 更多信息") is True
    assert ego_wheel.is_ego_wheel_header_text("E.G.OIGIF T HE 20 D 13") is True
    assert ego_wheel.is_ego_wheel_header_text("E.G.O ZAYIN 觉醒") is True
    assert ego_wheel.is_ego_wheel_header_text("中指手指 观察等级V 可靠的中指幼弟 浏览图鉴") is False
    assert ego_wheel.is_ego_wheel_header_text("手指 体力 2494/2497 理智值 0 躯干") is False


def test_equip_ego_on_slot_pre_clears_open_detail_drawer_before_long_press(monkeypatch) -> None:
    drawer_frame = np.zeros((144, 256, 3), dtype=np.uint8)
    clean_frame = np.ones((144, 256, 3), dtype=np.uint8)
    frames = iter([drawer_frame, clean_frame, clean_frame])
    dismissed: list[bool] = []
    long_pressed: list[tuple[int, int]] = []

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda **_kw: next(frames, clean_frame))
    monkeypatch.setattr(
        extreme_battle,
        "_dismiss_battle_detail_drawer_if_present",
        lambda f, _sc: (dismissed.append(True) or True) if f is drawer_frame else False,
    )
    monkeypatch.setattr(extreme_battle.receipts, "ego_badge", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle, "_long_press_portrait", lambda px, py, _sec: long_pressed.append((px, py)))
    monkeypatch.setattr(extreme_battle, "_inspect_ego_wheel_once", lambda *_a, **_kw: (None, False, "", []))

    res = extreme_battle._equip_ego_on_slot(
        882.2,
        1.0,
        extreme_battle.ExtremeBattleConfig(),
        preferred_keywords=extreme_battle._CLASH_BREAK_EGO_KEYWORDS,
        require_preferred_match=True,
    )
    assert res is False
    assert dismissed == [True]
    assert len(long_pressed) == 1


def test_battle_hooks_dependency_inversion(monkeypatch) -> None:
    monkeypatch.setattr(battle_hooks, "_on_defeat_hook", None)
    monkeypatch.setattr(battle_hooks, "_on_decision_event_hook", None)
    monkeypatch.setattr(battle_hooks, "_on_choice_event_hook", None)
    events: list[str] = []
    battle_hooks.register_battle_hooks(
        on_defeat=lambda: events.append("defeat"),
        on_decision_event=lambda: events.append("decision"),
        on_choice_event=lambda: (events.append("choice") or True),
    )
    assert battle_hooks.notify_battle_defeat() is True
    assert battle_hooks.run_decision_event() is True
    assert battle_hooks.run_choice_event() is True
    assert events == ["defeat", "decision", "choice"]
