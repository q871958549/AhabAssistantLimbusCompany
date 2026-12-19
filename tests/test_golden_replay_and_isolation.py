"""隔离 XWayland 零抢鼠标、在线健康门禁与实录黄金帧回放测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import module.platform_compat as platform_compat  # noqa: E402
from module.automation import gamescope_capture  # noqa: E402
from module.automation.input_handlers import isolated_x11, linux_input  # noqa: E402
from module.automation.isolated_display import (  # noqa: E402
    build_gamescope_launch_args,
    detect_limbus_isolated_display,
    format_steam_launch_options,
    parse_proc_environ,
    resolve_isolated_display,
)
from module.expert import ExpertEngine, extreme_battle  # noqa: E402
from module.expert.extreme_battle import (  # noqa: E402
    ExtremeBattleConfig,
    classify_column_ribbon_bgr,
    detect_battle_columns_bgr,
    run_extreme_battle,
)
from module.expert.health_gate import FloorHealthGate  # noqa: E402
from module.expert.mirror_advisor import MirrorExpertAdvisor  # noqa: E402
from module.expert.replay_harness import evaluate_full_regression  # noqa: E402
from module.expert.self_audit import (  # noqa: E402
    SelfAuditWatchdog,
    count_alive_sinners_from_bar,
    load_learned_memory,
)


def test_isolated_display_discovery_and_launch_options(tmp_path: Path, monkeypatch) -> None:
    raw = b"FOO=bar\x00DISPLAY=:2\x00WAYLAND_DISPLAY=wayland-1\x00EMPTY=\x00"
    parsed = parse_proc_environ(raw)
    assert parsed["DISPLAY"] == ":2"
    assert parsed["FOO"] == "bar"

    proc_dir = tmp_path / "proc"
    p_reaper = proc_dir / "111"
    p_reaper.mkdir(parents=True)
    (p_reaper / "cmdline").write_bytes(b"gamescopereaper\x00--\x00python3\x00LimbusCompany.exe\x00")
    (p_reaper / "environ").write_bytes(b"DISPLAY=:9\x00")

    p_bwrap = proc_dir / "112"
    p_bwrap.mkdir(parents=True)
    (p_bwrap / "cmdline").write_bytes(b"/usr/bin/srt-bwrap\x00--\x00LimbusCompany.exe\x00")
    (p_bwrap / "environ").write_bytes(b"DISPLAY=:9\x00")

    assert detect_limbus_isolated_display(host_display=":0", proc_root=proc_dir) is None

    p_limbus = proc_dir / "12345"
    p_limbus.mkdir(parents=True)
    (p_limbus / "cmdline").write_bytes(b"Z:\\games\\LimbusCompany.exe\x00--flag\x00")
    (p_limbus / "environ").write_bytes(b"PATH=/usr/bin\x00DISPLAY=:3\x00")

    p_other = proc_dir / "999"
    p_other.mkdir(parents=True)
    (p_other / "cmdline").write_bytes(b"/usr/bin/bash\x00")
    (p_other / "environ").write_bytes(b"DISPLAY=:0\x00")

    assert detect_limbus_isolated_display(host_display=":0", proc_root=proc_dir) == ":3"
    assert detect_limbus_isolated_display(host_display=":3", proc_root=proc_dir) is None

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":4")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert resolve_isolated_display() == ":4"
    assert platform_compat.is_wayland_session() is False

    args = build_gamescope_launch_args()
    assert "gamescope" in args and "2560" in args and "1440" in args
    opts = format_steam_launch_options()
    assert opts.endswith("-- %command%")
    assert "-W 960 -H 540 -w 2560 -h 1440" in opts


def test_isolated_x11_backend_and_linux_input_routing(monkeypatch) -> None:
    calls: list[tuple] = []

    class _FakeRoot:
        def query_pointer(self):
            return SimpleNamespace(root_x=320, root_y=240)

    class _FakeScreen:
        def __init__(self):
            self.root = _FakeRoot()

    class _FakeDisplay:
        def __init__(self, name):
            self.name = name
            calls.append(("Display", name))

        def screen(self):
            return _FakeScreen()

        def keysym_to_keycode(self, keysym):
            return int(keysym) & 0xFF or 33

        def sync(self):
            calls.append(("sync",))

        def close(self):
            calls.append(("close",))

    monkeypatch.setattr(isolated_x11.display, "Display", _FakeDisplay)
    monkeypatch.setattr(
        isolated_x11.xtest,
        "fake_input",
        lambda _dpy, ev_type, detail=0, **kw: calls.append(("fake_input", ev_type, detail, kw)),
    )

    backend = isolated_x11.IsolatedX11Backend(":9")
    assert backend.position() == (320, 240)
    backend.click(100, 200)
    backend.press("enter")
    backend.scroll(-2)
    backend.hotkey("ctrl", "p")
    backend.close()

    assert ("Display", ":9") in calls
    assert any(c[0] == "fake_input" and c[3] == {"x": 100, "y": 200} for c in calls)
    assert any(c[0] == "fake_input" and c[2] == 5 for c in calls)  # scroll down button 5
    assert ("close",) in calls

    # Verify LinuxInput selects IsolatedX11Backend and skips host IME & foreground focus
    ime_called = {"n": 0}
    fg_called = {"n": 0}
    subproc_called = {"n": 0}
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: ":9")
    monkeypatch.setattr(linux_input, "deactivate_linux_ime", lambda: ime_called.__setitem__("n", ime_called["n"] + 1))
    monkeypatch.setattr(isolated_x11, "_BACKEND_CACHE", {})
    monkeypatch.setattr(
        linux_input.screen,
        "handle",
        SimpleNamespace(
            _hwnd=123,
            isActive=False,
            input_monitors=lambda: None,
            setForeground=lambda: fg_called.__setitem__("n", fg_called["n"] + 1),
        ),
    )

    inp = object.__new__(linux_input.LinuxInput)
    assert isinstance(inp.backend, isolated_x11.IsolatedX11Backend)
    inp.prepare()
    inp._window_is_ready = lambda: True
    inp.key_press("p")
    assert ime_called["n"] == 0
    assert fg_called["n"] == 0
    assert any(c[0] == "fake_input" for c in calls)

    monkeypatch.undo()
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: ":9")
    monkeypatch.setattr(
        linux_input.subprocess,
        "run",
        lambda *_a, **_kw: subproc_called.__setitem__("n", subproc_called["n"] + 1),
    )
    assert linux_input.deactivate_linux_ime() is False
    assert subproc_called["n"] == 0


def test_floor_health_gate_and_apples_to_apples_bar_count(tmp_path: Path) -> None:
    gate = FloorHealthGate(use_starlight=False)
    gate.reset_floor(3, starlight=400)
    assert gate.record_shop_cost_read(520) is None
    assert gate.record_shop_cost_read(-1) is None
    assert gate.record_shop_cost_read(None) is not None  # 2 consecutive failures -> warning
    assert gate.evaluate_floor(3).status == "warning"

    # Starlight drop under use_starlight=False -> halt
    leak_msg = gate.record_starlight(350)
    assert leak_msg is not None and "星芒异常减少" in leak_msg
    assert gate.evaluate_floor(3).status == "halt"

    # Unmitigated bad clashes >= 2 -> halt
    gate2 = FloorHealthGate(use_starlight=False)
    gate2.reset_floor(7, starlight=390)
    gate2.record_battle_metrics(pre_alive=9, post_alive=9, casualties=0, ego_overrides=1, unmitigated_bad_clashes=2)
    assert gate2.evaluate_floor(7).status == "halt"

    # Clean floor -> healthy
    gate3 = FloorHealthGate(use_starlight=False)
    gate3.reset_floor(1, starlight=390)
    gate3.record_starlight(420)
    gate3.record_battle_metrics(pre_alive=9, post_alive=9, casualties=0, ego_overrides=0, unmitigated_bad_clashes=0, elapsed_sec=45.0)
    assert gate3.evaluate_floor(1).status == "healthy"

    # Map-bar right-sidebar occlusion check: slots 0..8 bright, slots 9..11 dark (occluded pre-battle)
    h, w = 360, 640
    img_pre = np.zeros((h, w, 3), dtype=np.uint8)
    y1, y2 = int(h * 0.855), int(h * 0.925)
    x_start, x_end = int(w * 0.145), int(w * 0.855)
    slot_w = (x_end - x_start) // 12
    for i in range(9):
        sx1 = x_start + i * slot_w
        img_pre[y1:y2, sx1 : sx1 + slot_w] = [180, 110, 50]
    assert count_alive_sinners_from_bar(img_pre, max_slots=9) == 9

    # Advisor ledger & health gate persistence
    adv = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "mem.json")
    adv.record_acquired_gift("沾血棉花", source="shop")
    adv.record_acquired_gift("沾血棉花", source="shop")
    assert adv.owned_gifts == ["沾血棉花"]
    adv.health_gate.record_starlight(400)
    adv.health_gate.record_starlight(350)
    rep = adv.evaluate_floor_health(5)
    assert rep["status"] == "halt"
    assert (tmp_path / "anomalies" / "health_gate_f5_halt.json").exists()


def test_golden_real_frames_and_pack_replay() -> None:
    pack_json = REPO_ROOT / "recordings" / "session_20261206_153351" / "00007_mirror_pack_f7.json"
    if not pack_json.exists():
        pytest.skip("real session recording not present on runner")

    req = json.loads(pack_json.read_text(encoding="utf-8"))["metadata"]["request"]
    dec = ExpertEngine().rank_theme_packs(req)
    assert dec["should_refresh"] is True
    by_name = {item["name"]: item for item in dec["ranked"]}
    assert by_name["开园"]["score"] < -50.0

    scratch_dir = (
        Path("/home/timmy/.gemini/antigravity/brain/c75ffecc-8934-414a-8357-475b786a19dd/scratch")
    )
    for fname, min_cols in (("resume_f7_check.png", 9), ("live_misdetect_check.png", 10)):
        img_path = scratch_dir / fname
        if not img_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        cols = detect_battle_columns_bgr(bgr, 1.0)
        assert len(cols) >= min_cols
        for col in cols:
            assert classify_column_ribbon_bgr(bgr, col["cx"], 1.0) == "favorable"


def test_gamescope_pipewire_capture_node_discovery_and_read(monkeypatch) -> None:
    fake_dump = json.dumps(
        [
            {"id": 12, "info": {"props": {"node.name": "kwin_wayland", "media.class": "Video/Source"}}},
            {"id": 84, "info": {"props": {"node.name": "gamescope", "media.class": "Video/Source"}}},
        ]
    )
    monkeypatch.setattr(gamescope_capture.shutil, "which", lambda _cmd: f"/usr/bin/{_cmd}")
    monkeypatch.setattr(
        gamescope_capture.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=fake_dump),
    )
    assert gamescope_capture.find_gamescope_pipewire_node_id() == 84

    # Mock KWin window lookup (ignoring aalc window) & BGRX CaptureWindow pipe bytes
    fake_windows = [
        json.dumps({"uuid": "{self}", "caption": "LimbusCompany", "resourceClass": "aalc", "w": 2560, "h": 1440}),
        json.dumps({"uuid": "{game}", "caption": "LimbusCompany", "resourceClass": "gamescope", "w": 4, "h": 2}),
    ]
    monkeypatch.setattr(gamescope_capture, "_run_kwin_script", lambda *_a, **_kw: fake_windows)
    assert gamescope_capture.find_kwin_window_info() == ("{game}", 4, 2)

    # BGRX -> RGB (B=230, G=20, R=10, X=255)
    bgrx_bytes = bytes([230, 20, 10, 255] * (4 * 2))
    monkeypatch.setattr(gamescope_capture, "_capture_kwin_window_bgrx", lambda _u, timeout=2.0: bgrx_bytes)

    cap = gamescope_capture.KWinWindowCapture()
    img = cap.capture(width=4, height=2, timeout=1.5)
    assert img.size == (4, 2)
    assert img.getpixel((0, 0)) == (10, 20, 230)

    resized = cap.capture(width=8, height=4, timeout=1.5)
    assert resized.size == (8, 4)


def test_kwin_window_capture_honors_rgba8888_format_18_and_argb32_format_6(monkeypatch) -> None:
    """KWin ScreenShot2 format=18 (RGBA8888_Premultiplied) 必须按 RGBX 解码，防止红蓝反转。"""
    fake_windows = [
        json.dumps({"uuid": "{game}", "caption": "LimbusCompany", "resourceClass": "gamescope", "w": 4, "h": 2}),
    ]
    monkeypatch.setattr(gamescope_capture, "_run_kwin_script", lambda *_a, **_kw: fake_windows)
    monkeypatch.setattr(gamescope_capture.shutil, "which", lambda _cmd: f"/usr/bin/{_cmd}")

    # 1) Format 18: RGBA8888_Premultiplied -> [R=215, G=178, B=30, A=255]
    rgba_bytes = bytes([215, 178, 30, 255] * (4 * 2))
    monkeypatch.setattr(
        gamescope_capture.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout="({'format': <uint32 18>, 'height': <uint32 2>, 'stride': <uint32 16>, 'width': <uint32 4>},)",
        ),
    )
    monkeypatch.setattr(gamescope_capture, "_capture_kwin_window_bgrx", lambda _u, timeout=2.0: rgba_bytes)

    cap18 = gamescope_capture.KWinWindowCapture()
    img18 = cap18.capture(width=4, height=2, timeout=1.5)
    assert img18.getpixel((0, 0)) == (215, 178, 30)

    # 2) Format 6: ARGB32_Premultiplied (little-endian BGRA) -> [B=30, G=178, R=215, A=255]
    bgra_bytes = bytes([30, 178, 215, 255] * (4 * 2))
    monkeypatch.setattr(
        gamescope_capture.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout="({'format': <uint32 6>, 'height': <uint32 2>, 'stride': <uint32 16>, 'width': <uint32 4>},)",
        ),
    )
    monkeypatch.setattr(gamescope_capture, "_capture_kwin_window_bgrx", lambda _u, timeout=2.0: bgra_bytes)

    cap6 = gamescope_capture.KWinWindowCapture()
    img6 = cap6.capture(width=4, height=2, timeout=1.5)
    assert img6.getpixel((0, 0)) == (215, 178, 30)


def test_floor5_pack_baseline_corpses_ban_and_refresh_active_check(tmp_path: Path) -> None:
    from PIL import Image

    from tasks.mirror.select_theme_pack import _is_refresh_button_active

    # 1) 默认未知权重 -5 应视作中立 0，不可把安全的「经验」压到刷新线以下
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "mem.json")
    choice = advisor.choose_theme_pack(
        floor=5,
        hard_mode=True,
        pack_names=["谋杀", "经验", "沉沦泛"],
        legacy_weights=[-5, -5, -5],
        refreshes_left=3,
        preferred_threshold=10,
    )
    assert choice == (1, False)

    # 2) 「尸山血海 / 血海」在 4 层以上必须被高危惩罚隔离
    dec = ExpertEngine().rank_theme_packs(
        {
            "floor": 5,
            "hard_mode": True,
            "archetype": "bleed",
            "owned_gifts": [],
            "refreshes_left": 0,
            "candidates": [
                {"index": 0, "name": "血海", "reward_gifts": []},
                {"index": 1, "name": "经验", "reward_gifts": []},
            ],
        }
    )
    scores = {item["name"]: item["score"] for item in dec["ranked"]}
    assert scores["血海"] < -80.0
    assert dec["recommended_index"] == 1

    # 3) 实录卡包刷新按钮亮/暗识别
    s5_dir = REPO_ROOT / "recordings" / "session_20261206_185737"
    if (s5_dir / "00002_mirror_pack_f5.png").exists() and (s5_dir / "00003_mirror_pack_f5.png").exists():
        img_active = Image.open(s5_dir / "00002_mirror_pack_f5.png")
        img_disabled = Image.open(s5_dir / "00003_mirror_pack_f5.png")
        assert _is_refresh_button_active(img_active, (2160, 92), 2560 / 1920) is True
        assert _is_refresh_button_active(img_disabled, (2160, 92), 2560 / 1920) is False


def test_mirror_road_to_mir_parallel_superposition_toggle(monkeypatch) -> None:
    import tasks.mirror.mirror as mirror_mod
    from module.config import cfg

    def _run_case(endless_mode: bool, off_visible: bool):
        m = object.__new__(mirror_mod.Mirror)
        m.endless_mode = endless_mode
        m.first_battle = False
        m.bequest_from_the_previous_game = False

        clicked_assets = []
        clicked_coords = []

        monkeypatch.setattr(mirror_mod, "retry", lambda: True)
        monkeypatch.setattr(mirror_mod, "make_enkephalin_module", lambda: None)
        monkeypatch.setattr(mirror_mod.ImageUtils, "load_image", staticmethod(lambda _p: object()))
        monkeypatch.setattr(mirror_mod.ImageUtils, "get_bbox", staticmethod(lambda _i: (1976, 666, 2237, 714)))
        monkeypatch.setattr(mirror_mod.auto, "take_screenshot", lambda: object())
        monkeypatch.setattr(mirror_mod.auto, "mouse_to_blank", lambda: None)
        monkeypatch.setattr(mirror_mod.auto, "sleep", lambda _s: None)
        monkeypatch.setattr(cfg, "set_win_size", 1440)
        monkeypatch.setattr(
            mirror_mod.auto,
            "find_text_element",
            lambda texts, _bbox=None: off_visible if "off" in texts else False,
        )
        monkeypatch.setattr(
            mirror_mod.auto,
            "find_element",
            lambda target, **_kw: (2100, 1000) if target == "mirror/road_to_mir/enter_assets.png" else None,
        )

        def _fake_click(target, **_kw):
            clicked_assets.append(target)
            if target == "mirror/road_to_mir/enter_assets.png":
                # stop loop after processing entrance once
                monkeypatch.setattr(
                    mirror_mod.auto,
                    "click_element",
                    lambda t, **_k: t == "mirror/road_to_mir/enter_mirror_assets.png",
                )
                return True
            return False

        monkeypatch.setattr(mirror_mod.auto, "click_element", _fake_click)
        monkeypatch.setattr(mirror_mod.auto, "mouse_click", lambda x, y: clicked_coords.append((x, y)))

        m.road_to_mir()
        return clicked_assets, clicked_coords

    # endless_mode=False + currently OFF -> do not toggle ON
    assets_off, coords_off = _run_case(endless_mode=False, off_visible=True)
    assert "mirror/road_to_mir/infinity_mirror_enter_assets.png" not in assets_off
    assert coords_off == []

    # endless_mode=True + currently OFF -> toggle ON via fallback button coordinate (2106, 754)
    assets_on, coords_on = _run_case(endless_mode=True, off_visible=True)
    assert "mirror/road_to_mir/infinity_mirror_enter_assets.png" in assets_on
    assert coords_on == [(2106, 754)]

    # endless_mode=True + already ON (off_visible=False) -> leave alone
    assets_already, coords_already = _run_case(endless_mode=True, off_visible=False)
    assert "mirror/road_to_mir/infinity_mirror_enter_assets.png" not in assets_already
    assert coords_already == []


def test_count_alive_sinners_calibrated_portraits_and_non_map_rejection() -> None:
    # Synthetic 1440p portrait band (y: 0.885..0.950): 9 colored alive slots + 3 gray dead slots
    img = np.full((1440, 2560, 3), 10, dtype=np.uint8)
    y1, y2 = int(1440 * 0.885), int(1440 * 0.950)
    x_start, x_end = int(2560 * 0.145), int(2560 * 0.855)
    slot_w = (x_end - x_start) // 12
    for idx in range(12):
        sx1 = x_start + idx * slot_w + slot_w // 5
        sx2 = x_start + (idx + 1) * slot_w - slot_w // 5
        if idx in (2, 5, 9):
            img[y1:y2, sx1:sx2] = (32, 34, 31)  # low chroma dead slot
        else:
            img[y1:y2, sx1:sx2] = (24, 58, 92)  # dark but colored alive portrait
    assert count_alive_sinners_from_bar(img) == 9

    # Non-map overlay screen where all 12 slots are gray/dim must return None, never 0 casualties
    gray_overlay = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    assert count_alive_sinners_from_bar(gray_overlay) is None

    golden_dir = REPO_ROOT / "recordings"
    golden_cases = [
        (golden_dir / "session_20261206_223311" / "00002_battle_casualty_f1.png", 12),
        (golden_dir / "session_20261206_223311" / "00007_battle_casualty_f3.png", 12),
        (golden_dir / "session_20261206_231010" / "00001_battle_casualty_f3.png", 12),
        (golden_dir / "session_20261206_231010" / "00006_battle_casualty_f4.png", 12),
        (golden_dir / "session_20261206_234510" / "00005_battle_casualty_f5.png", 11),
        (golden_dir / "session_20261206_223311" / "00001_mirror_pack_f1.png", None),
    ]
    for path, expected in golden_cases:
        if path.is_file():
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            assert count_alive_sinners_from_bar(rgb) == expected


def test_local_self_reflection_shields_safe_packs_and_triggers_health_halt(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AALC_ENABLE_GEMINI_COACH", raising=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("GeminiCoach should be disabled by default")),
    )

    mem_path = tmp_path / "learned_memory.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    assert advisor.get_combat_escalation_floor() == 11

    advisor.health_gate.reset_floor(3)
    advisor.current_pack_name = "电闪雷鸣"
    ev1 = advisor.on_battle_finished(
        floor=3,
        pre_alive=11,
        post_alive=9,
        elapsed_sec=35.0,
        used_extreme_battle=False,
        async_coach=False,
    )
    assert ev1 is not None and ev1["kind"] == "battle_casualty"
    mem1 = load_learned_memory(mem_path)
    assert "电闪雷鸣" not in mem1["pack_danger_overrides"]
    # 自动下探受 MIN_AUTO_ESCALATION_FLOOR=11 保护，绝不把 1–10 层拖入 ExtremeBattle
    assert mem1["combat_escalation_floor"] == 11
    assert mem1["needs_shop_revive"] is True
    assert mem1["tactical_params"]["proactive_heal_hp_threshold"] == 55
    assert mem1["reflections"][-1]["root_cause"] == "legacy_combat_not_escalated"
    assert "skip_safe_pack_penalty" in mem1["reflections"][-1]["actions_taken"]
    assert advisor.last_health_halt is not None
    assert advisor.last_health_halt["status"] == "halt"

    # Under extreme battle on dangerous/unrecognized pack with unmitigated bad clashes -> penalize & halt
    advisor.health_gate.reset_floor(4)
    advisor.last_health_halt = None
    advisor.current_pack_name = "未知高危试验包"
    advisor.on_extreme_battle_finished(
        floor=4,
        summary={
            "floor": 4,
            "turns": 1,
            "ego_overrides": 0,
            "turn_logs": [{"turn": 1, "unmitigated_bad_clashes": [1206.5, 1368.6]}],
            "outcome": "victory",
        },
    )
    advisor.on_battle_finished(
        floor=4,
        pre_alive=12,
        post_alive=12,
        elapsed_sec=28.0,
        used_extreme_battle=True,
        unmitigated_bad_clashes=2,
        async_coach=False,
    )
    mem2 = load_learned_memory(mem_path)
    assert mem2["pack_danger_overrides"]["未知高危试验包"] >= 6.0
    assert mem2["reflections"][-1]["root_cause"] == "unmitigated_clash_under_extreme"
    assert advisor.health_gate.battles_count == 1
    assert advisor.health_gate.unmitigated_bad_clashes == 2
    assert advisor.last_health_halt is not None
    assert advisor.last_health_halt["status"] == "halt"


@pytest.mark.usefixtures("golden_1440p")
def test_extreme_battle_defense_fallback_and_forensic_jpeg(tmp_path: Path, monkeypatch) -> None:
    mem_path = tmp_path / "learned_memory.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.health_gate.reset_floor(6)

    fake_frame = np.full((1440, 2560, 3), 42, dtype=np.uint8)
    clicks: list[tuple[int, int]] = []
    keys: list[str] = []

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda _f, _s: "select")
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda _f, _s: ("1/1", "1"))
    monkeypatch.setattr(
        extreme_battle,
        "detect_battle_columns_bgr",
        lambda _f, _s: [
            {
                "col_idx": 0,
                "cx": 1206.5,
                "owner_portrait_cx": 1206.5,
                "ribbon_x": 1262.5,
                "hp_cx": 1180.0,
                "sp_cx": 1248.5,
                "is_portrait": True,
                "has_s3_glow": False,
            }
        ],
    )
    monkeypatch.setattr(extreme_battle, "read_column_vitals_bgr", lambda *_a, **_kw: (180, 35))
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "绝对劣势")
    monkeypatch.setattr(extreme_battle, "_equip_ego_on_slot", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle.auto, "input_handler", SimpleNamespace(key_press=lambda k, **_kw: keys.append(k)))
    monkeypatch.setattr(extreme_battle.auto, "mouse_click", lambda x, y, **_kw: clicks.append((int(x), int(y))))
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)

    summary = run_extreme_battle(
        floor=6,
        advisor=advisor,
        config=ExtremeBattleConfig(max_turns=1, enable_post_p_tactics=False, morositas_min_floor=99),
    )
    assert summary.turns == 1
    assert any(abs(x - 1206) <= 2 and abs(y - extreme_battle._SLOT_PORTRAIT_Y_1440) <= 2 for x, y in clicks)
    assert summary.turn_logs[0]["defense_fallbacks"] == [1206.5]
    assert summary.turn_logs[0]["unmitigated_bad_clashes"] == [1206.5]
    assert list((tmp_path / "anomalies").glob("unmitigated_clash_f6_t1_*.jpg"))
    mem = load_learned_memory(mem_path)
    assert mem["reflections"][-1]["root_cause"] == "unmitigated_clash_under_extreme"


def test_stage1_exit_detection_health_gate_trial_title_and_stall_reflection(tmp_path: Path, monkeypatch) -> None:
    from tasks.mirror.mirror import Mirror

    # 1) _detect_screen_phase detects top-left map banner -> victory immediately
    map_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    map_frame[180:240, 90:470] = 220
    monkeypatch.setattr(
        extreme_battle,
        "_default_ocr_text",
        lambda crop, ocr_fn=None: "正在探索第6层" if crop.shape[1] > 600 and crop.shape[0] < 220 else "",
    )
    assert extreme_battle._detect_screen_phase(map_frame, 1.0) == "victory"

    # 2) FloorHealthGate halts on >=2 battle_timeouts or >=4 consecutive UI no-ops
    gate = FloorHealthGate(use_starlight=False)
    gate.reset_floor(6)
    gate.record_battle_metrics(pre_alive=12, post_alive=12, casualties=0, elapsed_sec=125.0, outcome="timeout")
    assert gate.evaluate_floor(6).status == "warning"
    gate.record_battle_metrics(pre_alive=12, post_alive=12, casualties=0, elapsed_sec=125.0, outcome="timeout")
    assert gate.evaluate_floor(6).status == "halt"

    gate_ui = FloorHealthGate(use_starlight=False)
    gate_ui.reset_floor(4)
    for _ in range(4):
        gate_ui.record_action_outcome("theme_pack", "纷繁", verified=False)
    assert gate_ui.evaluate_floor(4).status == "halt"
    assert gate_ui.evaluate_floor(4).metrics["ui_noop_streak"] == 4

    # 3) _extract_trial_card_fields rejects gift descriptions and selects real title
    gname, tsec, has_t = Mirror._extract_trial_card_fields(
        ["获得E.G.O饰品", "关卡开始时，获得5个傲慢属", "狐雨", "追加的苦难", "敌方等级增加", "+2"]
    )
    assert gname == "狐雨"
    assert has_t is True and "追加的苦难" in tsec

    # 4) reflect_on_anomaly reads top-level pack_name and logs battle_stall cleanly without safe-pack penalty
    mem_path = tmp_path / "mem.json"
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")
    refl = wd.reflect_on_anomaly(
        event={"kind": "battle_stall", "floor": 6, "pack_name": "电闪雷鸣", "details": {"casualties": 0, "outcome": "timeout"}},
        used_extreme_battle=True,
        pack_base_danger=8.0,
    )
    assert refl["root_cause"] == "battle_exit_or_turn_stall"
    assert refl["pack"] == "电闪雷鸣"
    assert "skip_safe_pack_penalty" in refl["actions_taken"]


def test_stage2_live_kb_recipes_and_pack_disambiguation(tmp_path: Path) -> None:
    engine = ExpertEngine()

    bleed_plan = engine.plan_shop(
        {
            "floor": 3,
            "cost": 450,
            "archetype": "bleed",
            "owned_gifts": ["锈蚀的笼头", "虔诚"],
            "shop_items": [{"slot": 0, "name": "烟霾与铁丝网", "price": 180, "tier": 2, "owned": False}],
            "refresh_cost": 80,
            "free_refreshes": 1,
        }
    )
    assert any(a["action"] == "buy" and a["name"] == "烟霾与铁丝网" for a in bleed_plan["actions"])
    assert any(a["action"] == "synthesize" and a["target_name"] == "血雾" for a in bleed_plan["actions"])

    lunar_plan = engine.plan_shop(
        {
            "floor": 6,
            "cost": 650,
            "archetype": "bleed",
            "owned_gifts": ["切开的记忆", "洞穿的记忆"],
            "shop_items": [{"slot": 0, "name": "粉碎的记忆", "price": 280, "tier": 3, "owned": False}],
            "refresh_cost": 80,
            "free_refreshes": 1,
        }
    )
    assert any(a["action"] == "buy" and a["name"] == "粉碎的记忆" for a in lunar_plan["actions"])
    assert any(a["action"] == "synthesize" and a["target_name"] == "月之记忆" for a in lunar_plan["actions"])

    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "mem.json")
    assert advisor._lookup_pack_base_danger("束缚的色欲") == 21.0
    assert advisor._lookup_pack_base_danger("WARP快车谋杀案") == 26.0


def test_stage3_blue_orb_hp_guard_guard_tier_and_proactive_cooldown(tmp_path: Path, monkeypatch) -> None:
    # 1) Blue SP orb bleed into hp_cx crop must yield hp=None rather than 45
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # Paint BGR blue orb inside col's hp_cx=1174 crop (half_w=34 -> 1140..1208)
    frame[1358:1408, 1150:1205] = (220, 120, 20)
    col = {"col_idx": 0, "cx": 1206.5, "hp_cx": 1174.0, "sp_cx": 1248.5, "is_portrait": True}
    monkeypatch.setattr(
        extreme_battle,
        "ocr",
        SimpleNamespace(run=lambda _img: SimpleNamespace(txts=["45"], boxes=[[0, 0]])),
    )
    hp, sp = extreme_battle.read_column_vitals_bgr(frame, col, scale=1.0)
    assert hp is None
    assert sp == 45

    # 2) Guard tier (Floor 4) skips vitals OCR on turn 2 when no bad clashes, and proactive scan caps at 2 & cools down
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "mem.json")
    advisor.health_gate.reset_floor(4)
    fake_frame = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    turn_idx = {"n": 0}
    vitals_calls: list[int] = []
    proactive_scans: list[tuple[int, float]] = []

    def fake_phase(_f, _s):
        turn_idx["n"] += 1
        return "select" if turn_idx["n"] <= 4 else "victory"

    cols_4 = [
        {
            "col_idx": i,
            "cx": 1000.0 + i * 160.0,
            "owner_portrait_cx": 1000.0 + i * 160.0,
            "ribbon_x": 1056.0 + i * 160.0,
            "hp_cx": 968.0 + i * 160.0,
            "sp_cx": 1042.0 + i * 160.0,
            "is_portrait": True,
            "has_s3_glow": False,
        }
        for i in range(4)
    ]

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", fake_phase)
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda _f, _s: ("1/1", str(turn_idx["n"])))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", lambda _f, _s: list(cols_4))
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(
        extreme_battle,
        "read_column_vitals_bgr",
        lambda _f, _c, _s: (vitals_calls.append(turn_idx["n"]) or (40, -15)),
    )
    monkeypatch.setattr(
        extreme_battle,
        "_equip_ego_on_slot",
        lambda px, *_a, **_kw: (proactive_scans.append((turn_idx["n"], float(px))) and False),
    )
    monkeypatch.setattr(extreme_battle.auto, "input_handler", SimpleNamespace(key_press=lambda *_a, **_kw: None))
    monkeypatch.setattr(extreme_battle.auto, "mouse_click", lambda *_a, **_kw: None)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)

    summary = run_extreme_battle(
        floor=4,
        advisor=advisor,
        config=ExtremeBattleConfig(max_turns=2, morositas_min_floor=99),
    )
    assert summary.turns == 2
    assert summary.turn_logs[0]["tier"] == "guard"
    assert summary.turn_logs[1]["min_hp"] is None
    assert all(t == 1 for t in vitals_calls)
    assert len(proactive_scans) <= 2
    assert all(t == 1 for t, _ in proactive_scans)


def test_stage4_offline_regression_gate_and_causal_postmortem(tmp_path: Path) -> None:
    clean_res = evaluate_full_regression(candidate_memory={"combat_escalation_floor": 4, "pack_danger_overrides": {}})
    assert clean_res["passed"] is True
    assert clean_res["rust_failed"] == 0 and clean_res["rust_total"] >= 10

    bad_safe_res = evaluate_full_regression(candidate_memory={"pack_danger_overrides": {"电闪雷鸣": 40.0}})
    assert bad_safe_res["passed"] is False
    assert any("安全卡包" in v for v in bad_safe_res["violations"])

    bad_heal_res = evaluate_full_regression(candidate_memory={"tactical_params": {"proactive_heal_hp_threshold": 140}})
    assert bad_heal_res["passed"] is False

    mem_path = tmp_path / "learned_memory.json"
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")
    ok_rej, reasons_rej = wd.apply_gated_memory_patch({"pack_danger_overrides": {"电闪雷鸣": 40.0}})
    assert ok_rej is False and reasons_rej
    mem_after_rej = load_learned_memory(mem_path)
    assert "电闪雷鸣" not in mem_after_rej["pack_danger_overrides"]
    assert len(mem_after_rej["rejected_patches"]) == 1

    ok_acc, reasons_acc = wd.apply_gated_memory_patch(
        {"combat_escalation_floor": 3, "tactical_params": {"proactive_heal_hp_threshold": 65}}
    )
    assert ok_acc is True and reasons_acc == []
    mem_after_acc = load_learned_memory(mem_path)
    assert mem_after_acc["combat_escalation_floor"] == 3
    assert mem_after_acc["tactical_params"]["proactive_heal_hp_threshold"] == 65

    # Generate causal postmortem JSON + Markdown
    tel_path = tmp_path / "telemetry" / "battle_telemetry.jsonl"
    wd.record_battle_telemetry(
        {"floor": 6, "casualties": 2, "elapsed_sec": 230.0, "outcome": "casualty"},
        telemetry_path=tel_path,
    )
    wd.record_extreme_battle_summary(floor=6, summary={"turns": 5, "ego_overrides": 0, "outcome": "timeout"})
    report = wd.generate_run_postmortem(
        archetype="bleed",
        max_floor=6,
        trial_ledger={"coin_power": 2, "clash_power": 1, "final_power": 0},
        owned_gifts=["红染棉花"],
        telemetry_path=tel_path,
        output_dir=tmp_path / "pm",
        fixed_filename=True,
    )
    kinds = {f["kind"] for f in report["causal_findings"]}
    assert {"trial_power_creep", "missing_core_synthesis", "battle_exit_or_turn_stall"}.issubset(kinds)
    assert Path(report["json_path"]).is_file()
    assert Path(report["md_path"]).is_file()


def test_live_like_orange_sp_and_blue_hp_column_alignment(monkeypatch) -> None:
    """正理智橙球 + 蓝血条数值布局下，列探测必须锚定头像中心而非左移 81px。"""
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    expected_cxs = [extreme_battle._LATTICE_CENTER_1440 + off * extreme_battle._LATTICE_PITCH_1440 for off in range(-3, 4)]
    for cx in expected_cxs:
        sp_cx = int(round(cx + 37.0))
        hp_cx = int(round(cx - 37.0))
        # BGR orange SP orb centered at cx + 37 (wide filled circle)
        frame[1360:1406, sp_cx - 24 : sp_cx + 24] = (30, 120, 235)
        # BGR thin blue HP digits at cx - 37 (lower fill ratio, ~18-24% in 60px band)
        frame[1370:1395, hp_cx - 18 : hp_cx - 10] = (230, 130, 20)
        frame[1370:1395, hp_cx - 4 : hp_cx + 4] = (230, 130, 20)
        frame[1370:1395, hp_cx + 10 : hp_cx + 18] = (230, 130, 20)
        # Portrait & skill hex variance so _find / active check passes cleanly
        frame[1260:1340, int(round(cx - 35)) : int(round(cx + 35))] = (150, 150, 150)
        frame[1280:1320, int(round(cx - 20)) : int(round(cx + 20))] = (40, 40, 40)
        frame[1115:1180, int(round(cx - 30)) : int(round(cx + 30))] = (120, 120, 120)

    cols = detect_battle_columns_bgr(frame, scale=1.0)
    portraits = [c for c in cols if c["is_portrait"]]
    assert len(portraits) == 7
    for c, exp_cx in zip(portraits, expected_cxs):
        assert abs(c["cx"] - exp_cx) <= 2.0
        assert 30.0 <= (c["cx"] - c["hp_cx"]) <= 40.0
        assert 35.0 <= (c["sp_cx"] - c["cx"]) <= 44.0

    # Orange orb in hp crop rejects HP=45 leak
    col0 = dict(portraits[0])
    col0["hp_cx"] = col0["sp_cx"]
    monkeypatch.setattr(
        extreme_battle,
        "ocr",
        SimpleNamespace(run=lambda _img: SimpleNamespace(txts=["45"], boxes=[[0, 0]])),
    )
    hp, sp = extreme_battle.read_column_vitals_bgr(frame, col0, scale=1.0)
    assert hp is None and sp == 45

    # Real blue HP crop (non-orb sparse digits) reads real HP (e.g. 138)
    monkeypatch.setattr(
        extreme_battle,
        "ocr",
        SimpleNamespace(run=lambda _img: SimpleNamespace(txts=["138"], boxes=[[0, 0]])),
    )
    hp_ok, _ = extreme_battle.read_column_vitals_bgr(frame, portraits[0], scale=1.0)
    assert hp_ok == 138


def test_detect_screen_phase_chinese_victory_strings(monkeypatch) -> None:
    frame = np.full((1440, 2560, 3), 25, dtype=np.uint8)
    for label in ("战斗胜利", "优秀员工", "平行叠加模式"):
        seq = iter(["", label])
        monkeypatch.setattr(extreme_battle, "_default_ocr_text", lambda *_a, **_kw: next(seq, ""))
        assert extreme_battle._detect_screen_phase(frame, scale=1.0) == "victory"


def test_shop_heal_sinner_revive_lifecycle(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    import tasks.mirror.in_shop as in_shop

    mem_path = tmp_path / "mem.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.watchdog.memory["needs_shop_revive"] = True
    shop = in_shop.Shop.__new__(in_shop.Shop)
    shop.expert_advisor = advisor
    shop._get_cost = lambda in_heal=False, report_health=True: 500
    shop.RestartGame = RuntimeError

    # Case 1: Returns from heal submenu without reviving -> needs_shop_revive MUST remain True
    fake_shot = Image.new("RGB", (2560, 1440), (20, 20, 20))
    fake_auto_no = SimpleNamespace(
        screenshot=fake_shot,
        model="clam",
        take_screenshot=lambda: fake_shot,
        find_element=lambda path, **_kw: (100, 100) if "heal_sinner_return" in path else None,
        click_element=lambda *_a, **_kw: False,
        mouse_click=lambda *_a, **_kw: None,
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(in_shop, "auto", fake_auto_no)
    monkeypatch.setattr(in_shop, "retry", lambda: True)
    shop.heal_sinner()
    assert advisor.watchdog.memory["needs_shop_revive"] is True

    # Case 2: Revive all clicked & confirmed -> needs_shop_revive clears cleanly
    step = {"revived": False}

    def fake_find_yes(path, **_kw):
        if "heal_sinner_return" in path:
            return (2200, 1300)
        if "shop_coins" in path and step["revived"]:
            return (2200, 100)
        return None

    def fake_click_yes(path, **_kw):
        if path in {"复活全体罪人", "确认"}:
            step["revived"] = True
            return True
        if "heal_sinner_return" in path and step["revived"]:
            return True
        return False

    fake_auto_yes = SimpleNamespace(
        screenshot=fake_shot,
        model="clam",
        take_screenshot=lambda: fake_shot,
        find_element=fake_find_yes,
        click_element=fake_click_yes,
        mouse_click=lambda *_a, **_kw: None,
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(in_shop, "auto", fake_auto_yes)
    shop.heal_sinner()
    assert advisor.watchdog.memory["needs_shop_revive"] is False


def test_extract_trial_card_fields_filters_fragments() -> None:
    from tasks.mirror.mirror import Mirror

    gift_name, trial_section, has_trial = Mirror._extract_trial_card_fields(
        [
            "有嫉妒攻击技能的友方单位",
            "能拼点胜利时生效",
            "位）均带有",
            "红染棉花",
            "追加的苦难",
            "敌人攻击等级 +2",
        ]
    )
    assert gift_name == "红染棉花"
    assert has_trial is True
    assert "敌人攻击等级 +2" in trial_section


def test_settled_map_alive_debounces_transient_fade_and_confirms_real_casualty(monkeypatch) -> None:
    import tasks.mirror.mirror as mirror_mod

    def _make_bar(alive_n: int) -> np.ndarray:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        y1, y2 = int(360 * 0.885), int(360 * 0.950)
        x_start, x_end = int(640 * 0.145), int(640 * 0.855)
        slot_w = (x_end - x_start) // 12
        for idx in range(12):
            sx1 = x_start + idx * slot_w
            if idx < alive_n:
                frame[y1:y2, sx1 : sx1 + slot_w] = (180, 120, 40)
            else:
                frame[y1:y2, sx1 : sx1 + slot_w] = (40, 40, 40)
        return frame

    m = mirror_mod.Mirror.__new__(mirror_mod.Mirror)
    monkeypatch.setattr(
        mirror_mod,
        "auto",
        SimpleNamespace(
            find_element=lambda p, **_kw: (100, 100) if "legend_assets" in p else None,
            sleep=lambda _s: None,
        ),
    )

    # Sequence [9, 12] -> debounces transient fade to 12
    seq_fade = iter([_make_bar(9), _make_bar(12)])
    monkeypatch.setattr(m, "_capture_bar_shot", lambda: next(seq_fade, None))
    alive_fade, _ = m._read_settled_map_alive(wait_for_map=True)
    assert alive_fade == 12

    # Sequence [11, 11] on visible map -> confirms real 11/12
    seq_real = iter([_make_bar(11), _make_bar(11)])
    monkeypatch.setattr(m, "_capture_bar_shot", lambda: next(seq_real, None))
    alive_real, _ = m._read_settled_map_alive(wait_for_map=True)
    assert alive_real == 11

    # Sequence [9, 10, None] -> unsettled/unknown -> returns None
    seq_unsettled = iter([_make_bar(9), _make_bar(10), None])
    monkeypatch.setattr(m, "_capture_bar_shot", lambda: next(seq_unsettled, None))
    alive_unsettled, _ = m._read_settled_map_alive(wait_for_map=True)
    assert alive_unsettled is None

    # HealthGate casualty violation string
    gate = FloorHealthGate(use_starlight=False)
    gate.reset_floor(5)
    gate.record_battle_metrics(pre_alive=12, post_alive=10, casualties=2)
    rep = gate.evaluate_floor(5)
    assert rep.status == "halt"
    assert "本层累计减员 2 人" in rep.violations


def test_heal_ego_keywords_match_zh_cn_fluid_sac_and_pursuance() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # Paint 2-card wheel left_probe bright enough (>38.0) while keeping far_right dark
    frame[int(0.20 * 1440) : int(0.42 * 1440), int(0.25 * 2560) : int(0.38 * 2560)] = 90
    for kw in ("液囊", "执行", "荆棘花园"):
        calls = iter(["更多信息", "侵蚀 10%", "表象放射器", "侵蚀 12%", kw])
        target = extreme_battle.detect_ego_wheel_card_target(
            frame,
            ocr_fn=lambda _c, seq=calls: next(seq, ""),
            preferred_keywords=extreme_battle._HEAL_EGO_KEYWORDS,
            require_preferred_match=True,
        )
        assert target == (int(round(0.615 * 2560)), int(round(0.292 * 1440)))


def test_extreme_tier_low_hp_switches_to_defense_when_heal_ego_unavailable(tmp_path: Path, monkeypatch) -> None:
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "mem.json")
    advisor.health_gate.reset_floor(5)
    fake_frame = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    phases = iter(["select", "select", "victory"])
    clicks: list[tuple[int, int]] = []
    cols = [
        {
            "col_idx": 0,
            "cx": 1206.5,
            "owner_portrait_cx": 1206.5,
            "ribbon_x": 1262.5,
            "hp_cx": 1169.5,
            "sp_cx": 1243.5,
            "is_portrait": True,
            "has_s3_glow": False,
        }
    ]
    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda *_a, **_kw: next(phases, "victory"))
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda *_a, **_kw: ("1/1", "1"))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", lambda *_a, **_kw: list(cols))
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(extreme_battle, "read_column_vitals_bgr", lambda *_a, **_kw: (35, 25))
    monkeypatch.setattr(extreme_battle, "_equip_ego_on_slot", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle.auto, "input_handler", SimpleNamespace(key_press=lambda *_a, **_kw: None))
    monkeypatch.setattr(
        extreme_battle.auto,
        "mouse_click",
        lambda x, y, **_kw: clicks.append((int(x), int(y))),
    )
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)

    summary = run_extreme_battle(
        floor=5,
        advisor=advisor,
        config=ExtremeBattleConfig(max_turns=1, morositas_min_floor=99),
    )
    assert summary.turns == 1
    assert summary.turn_logs[0]["tier"] == "extreme"
    assert len(clicks) >= 1
    assert 1206.5 in summary.turn_logs[0]["defense_fallbacks"]


def test_detect_revivable_sinner_slots_and_ndarray_boxes_no_crash(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    import tasks.mirror.in_shop as in_shop

    frame_bgr = np.full((1440, 2560, 3), 35, dtype=np.uint8)
    dead_indices = [0, 1, 2, 4, 5, 6, 8, 9, 10, 11]
    for idx in range(12):
        cx = int(round(182.0 + idx * 155.5))
        if idx in dead_indices:
            frame_bgr[1255:1365, cx - 55 : cx + 55] = (35, 115, 205)
            frame_bgr[1280:1355, cx - 25 : cx + 25] = (70, 120, 140)
        else:
            frame_bgr[1255:1365, cx - 55 : cx + 55] = (55, 53, 50)

    detected = in_shop.detect_revivable_sinner_slots(frame_bgr)
    assert [slot[0] for slot in detected] == dead_indices

    mem_path = tmp_path / "mem.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.watchdog.memory["needs_shop_revive"] = True
    shop = in_shop.Shop.__new__(in_shop.Shop)
    shop.expert_advisor = advisor
    shop._get_cost = lambda in_heal=False, report_health=True: 2598
    shop.RestartGame = RuntimeError

    remaining = list(dead_indices)
    clicks: list[tuple[int, int]] = []
    # Simulate full 3-screen Limbus flow starting on pre-selected Screen 2:
    # screen in {"select", "result", "menu", "shop"}
    state = {"screen": "select", "selected": True, "healed_all": False, "false_heal_hits_on_result": 0}

    def _current_bgr() -> np.ndarray:
        img = np.full((1440, 2560, 3), 35, dtype=np.uint8)
        for idx in range(12):
            cx = int(round(182.0 + idx * 155.5))
            # On Screen 3 ('result'), living sinners glow orange-red while dead are dark!
            is_active_red = (idx not in remaining) if state["screen"] == "result" else (idx in remaining)
            if is_active_red:
                img[1255:1365, cx - 55 : cx + 55] = (35, 115, 205)
                img[1280:1355, cx - 25 : cx + 25] = (70, 120, 140)
            else:
                img[1255:1365, cx - 55 : cx + 55] = (55, 53, 50)
        return img

    def fake_mouse_click(x, y, **_kw):
        ix, iy = int(round(x)), int(round(y))
        clicks.append((ix, iy))
        if state["screen"] == "select":
            if remaining and abs(iy - 1315) <= 20:
                state["selected"] = not state["selected"]
                return
            if state["selected"] and ix >= 2000 and iy >= 1150 and remaining:
                remaining.pop(0)
                state["selected"] = False
                state["screen"] = "result"

    def fake_click_element(path, **_kw):
        if state["screen"] == "result":
            if "heal_all_sinner" in path:
                # Must NEVER be clicked while on Screen 3 ('result')!
                state["false_heal_hits_on_result"] += 1
                return True
            if path in {"额外恢复", "选择恢复类型"}:
                state["screen"] = "menu"
                return True
            if path == "离开":
                state["screen"] = "shop"
                return True
        elif state["screen"] == "menu":
            if path == "复活一名罪人":
                if remaining:
                    state["screen"] = "select"
                    state["selected"] = False
                return True
            if "heal_all_sinner" in path and not state["healed_all"]:
                state["healed_all"] = True
                state["screen"] = "result"
                return True
            if "heal_sinner_return" in path:
                state["screen"] = "shop"
                return True
        return False

    def fake_find_element(path, **_kw):
        if state["screen"] == "shop" and "shop_coins" in path:
            return (2200, 100)
        if state["screen"] == "menu" and "heal_sinner_return" in path:
            return (2200, 1300)
        if state["screen"] == "select" and path == "选择要复活":
            return (305, 783)
        if state["screen"] == "result":
            if path in {"额外恢复", "选择恢复类型"}:
                return (1751, 635)
            # Replicate live template false-positive of heal_all_sinner_assets on Result card
            if "heal_all_sinner" in path:
                return (2302, 722)
        return None

    def fake_ocr_run(_img):
        txts_out = ["治疗罪人"]
        boxes_out = [[[10, 10], [80, 10], [80, 40], [10, 40]]]
        if state["screen"] == "select":
            txts_out.append("选择要复活的罪人。")
            boxes_out.append([[146, 764], [463, 764], [463, 802], [146, 802]])
            if state["selected"]:
                txts_out.append("选择")
                boxes_out.append([[2191, 1252], [2343, 1252], [2343, 1337], [2191, 1337]])
        elif state["screen"] == "result":
            txts_out.extend(["结果", "额外恢复。", "离开"])
            boxes_out.extend(
                [
                    [[1780, 240], [1850, 240], [1850, 280], [1780, 280]],
                    [[1680, 610], [1830, 610], [1830, 660], [1680, 660]],
                    [[2191, 1252], [2343, 1252], [2343, 1337], [2191, 1337]],
                ]
            )
        return SimpleNamespace(txts=np.array(txts_out), boxes=np.array(boxes_out))

    fake_gray = Image.new("L", (2560, 1440), 35)
    monkeypatch.setattr(
        in_shop,
        "auto",
        SimpleNamespace(
            screenshot=fake_gray,
            model="clam",
            take_screenshot=lambda: fake_gray,
            find_element=fake_find_element,
            click_element=fake_click_element,
            mouse_click=fake_mouse_click,
            sleep=lambda _s: None,
        ),
    )
    monkeypatch.setattr(in_shop, "retry", lambda: True)
    monkeypatch.setattr(
        in_shop.ScreenShot,
        "take_screenshot",
        staticmethod(lambda gray=False: Image.fromarray(_current_bgr()[:, :, ::-1])),
    )
    monkeypatch.setattr(in_shop, "ocr", SimpleNamespace(run=fake_ocr_run))

    shop.heal_sinner()
    assert remaining == []
    # 1 pre-selected confirm + 9 x (portrait + confirm) = 19 clicks
    assert len(clicks) == 19
    assert state["false_heal_hits_on_result"] == 0
    assert state["healed_all"] is True
    assert state["screen"] == "shop"
    assert advisor.watchdog.memory["needs_shop_revive"] is False


def test_detect_screen_phase_shifted_4_sinner_select(monkeypatch) -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    seen_shapes: list[tuple[int, int, int]] = []

    def fake_ocr(crop, ocr_fn=None):
        seen_shapes.append(crop.shape)
        # First call is ui_crop (1100..2460, 940..1260) -> width=1360, height=320
        if crop.shape[1] >= 1300 and crop.shape[0] >= 300:
            return "胜率 伤害"
        return ""

    monkeypatch.setattr(extreme_battle, "_default_ocr_text", fake_ocr)
    assert extreme_battle._detect_screen_phase(frame, scale=1.0) == "select"
    assert seen_shapes[0][:2] == (320, 1360)


def test_full_wheel_preferred_ego_matches_5_card_fluid_sac(monkeypatch) -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # Full wheel crop origin in detect_ego_wheel_card_target: wx1=0.06*2560=153, wy1=0.25*1440=360
    # Place "液囊" inside wheel_crop so abs_cx ~= 0.81 * 2560 (=2074 -> crop_x = 2074 - 153 = 1921), crop_y = 0.58*1440 - 360 = 475
    target_rel_x = int(round(0.81 * 2560)) - int(0.06 * 2560)
    target_rel_y = int(round(0.58 * 1440)) - int(0.25 * 1440)

    def fake_ocr_run(crop):
        ch, cw = crop.shape[:2]
        # Header crop (0.11..0.32*h -> 302, 0.15..0.85*w -> 1792)
        if ch < 350 and cw > 1500:
            return SimpleNamespace(txts=np.array(["侵蚀概率 0%", "更多信息"]), boxes=np.array([[[10, 10], [80, 10], [80, 40], [10, 40]], [[90, 10], [160, 10], [160, 40], [90, 40]]]))
        # Full wheel crop (0.25..0.72*h -> 676, 0.06..0.94*w -> 2252)
        if ch > 600 and cw > 2000:
            return SimpleNamespace(
                txts=np.array(["表象放射器", "液囊"]),
                boxes=np.array(
                    [
                        [[200, 100], [340, 100], [340, 140], [200, 140]],
                        [
                            [target_rel_x - 40, target_rel_y - 20],
                            [target_rel_x + 40, target_rel_y - 20],
                            [target_rel_x + 40, target_rel_y + 20],
                            [target_rel_x - 40, target_rel_y + 20],
                        ],
                    ]
                ),
            )
        # Corrosion banner crop above card -> safe 12%
        if ch < 220 and cw < 500:
            return SimpleNamespace(txts=np.array(["12%"]), boxes=np.array([[[10, 10], [60, 10], [60, 40], [10, 40]]]))
        return SimpleNamespace(txts=np.array([]), boxes=np.array([]))

    monkeypatch.setattr(extreme_battle, "ocr", SimpleNamespace(run=fake_ocr_run))
    target = extreme_battle.detect_ego_wheel_card_target(
        frame,
        preferred_keywords=extreme_battle._HEAL_EGO_KEYWORDS,
        require_preferred_match=True,
    )
    assert target == (int(0.06 * 2560) + target_rel_x, int(round(0.292 * 1440)))


def test_shop_heal_sinner_ignores_transient_low_cost_ocr_glitch(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    import tasks.mirror.in_shop as in_shop

    mem_path = tmp_path / "mem.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.watchdog.memory["needs_shop_revive"] = True
    shop = in_shop.Shop.__new__(in_shop.Shop)
    shop.expert_advisor = advisor
    cost_seq = iter([2988, 28, 2888, 2888, 28, 28, 2788])
    shop._get_cost = lambda in_heal=False, report_health=True: next(cost_seq, 2788)
    shop.RestartGame = RuntimeError

    remaining = [0, 1]
    state = {"screen": "menu", "selected": False, "healed_all": False}

    def _current_bgr() -> np.ndarray:
        img = np.full((1440, 2560, 3), 35, dtype=np.uint8)
        for idx in range(12):
            cx = int(round(182.0 + idx * 155.5))
            is_active_red = (idx not in remaining) if state["screen"] == "result" else (idx in remaining)
            if is_active_red:
                img[1255:1365, cx - 55 : cx + 55] = (35, 115, 205)
                img[1280:1355, cx - 25 : cx + 25] = (70, 120, 140)
            else:
                img[1255:1365, cx - 55 : cx + 55] = (55, 53, 50)
        return img

    def fake_mouse_click(x, y, **_kw):
        ix, iy = int(round(x)), int(round(y))
        if state["screen"] == "select":
            if remaining and abs(iy - 1315) <= 20:
                state["selected"] = True
                return
            if state["selected"] and ix >= 2000 and iy >= 1150 and remaining:
                remaining.pop(0)
                state["selected"] = False
                state["screen"] = "result"

    def fake_click_element(path, **_kw):
        if state["screen"] == "result":
            if path in {"额外恢复", "选择恢复类型"}:
                state["screen"] = "menu"
                return True
            if path == "离开":
                state["screen"] = "shop"
                return True
        elif state["screen"] == "menu":
            if path == "复活一名罪人":
                if remaining:
                    state["screen"] = "select"
                return True
            if "heal_all_sinner" in path and not state["healed_all"]:
                state["healed_all"] = True
                state["screen"] = "result"
                return True
            if "heal_sinner_return" in path:
                state["screen"] = "shop"
                return True
        return False

    def fake_find_element(path, **_kw):
        if state["screen"] == "shop" and "shop_coins" in path:
            return (2200, 100)
        if state["screen"] == "menu" and "heal_sinner_return" in path:
            return (2200, 1300)
        if state["screen"] == "select" and path == "选择要复活":
            return (305, 783)
        if state["screen"] == "result" and path in {"额外恢复", "选择恢复类型"}:
            return (1751, 635)
        return None

    def fake_ocr_run(_img):
        txts_out = ["治疗罪人"]
        boxes_out = [[[10, 10], [80, 10], [80, 40], [10, 40]]]
        if state["screen"] == "select":
            txts_out.append("选择要复活的罪人。")
            boxes_out.append([[146, 764], [463, 764], [463, 802], [146, 802]])
            if state["selected"]:
                txts_out.append("选择")
                boxes_out.append([[2191, 1252], [2343, 1252], [2343, 1337], [2191, 1337]])
        elif state["screen"] == "result":
            txts_out.extend(["结果", "额外恢复。", "离开"])
            boxes_out.extend(
                [
                    [[1780, 240], [1850, 240], [1850, 280], [1780, 280]],
                    [[1680, 610], [1830, 610], [1830, 660], [1680, 660]],
                    [[2191, 1252], [2343, 1252], [2343, 1337], [2191, 1337]],
                ]
            )
        return SimpleNamespace(txts=np.array(txts_out), boxes=np.array(boxes_out))

    fake_gray = Image.new("L", (2560, 1440), 35)
    monkeypatch.setattr(
        in_shop,
        "auto",
        SimpleNamespace(
            screenshot=fake_gray,
            model="clam",
            take_screenshot=lambda: fake_gray,
            find_element=fake_find_element,
            click_element=fake_click_element,
            mouse_click=fake_mouse_click,
            sleep=lambda _s: None,
        ),
    )
    monkeypatch.setattr(in_shop, "retry", lambda: True)
    monkeypatch.setattr(
        in_shop.ScreenShot,
        "take_screenshot",
        staticmethod(lambda gray=False: Image.fromarray(_current_bgr()[:, :, ::-1])),
    )
    monkeypatch.setattr(in_shop, "ocr", SimpleNamespace(run=fake_ocr_run))

    shop.heal_sinner()
    assert remaining == []
    assert state["screen"] == "shop"
    assert advisor.watchdog.memory["needs_shop_revive"] is False


def test_back_init_menu_never_kills_isolated_gamescope_on_timeout(monkeypatch) -> None:
    import tasks.base.back_init_menu as bim
    import tasks.base.retry as retry_mod

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    monkeypatch.setattr(bim, "get_task_stall_timeout", lambda: 0.0)
    monkeypatch.setattr(
        bim,
        "auto",
        SimpleNamespace(
            model="clam",
            check_stop=lambda: None,
            sleep=lambda _s: None,
        ),
    )
    killed: list[str] = []
    monkeypatch.setattr(retry_mod, "kill_game", lambda: killed.append("kill"))
    monkeypatch.setattr(retry_mod, "restart_game", lambda: killed.append("restart"))

    ok = bim.back_init_menu(allow_restart=True)
    assert ok is False
    assert killed == []


def test_isolated_x11_backend_resets_display_on_broken_pipe_typeerror(monkeypatch) -> None:
    closed_calls: list[str] = []
    close_calls: list[str] = []

    class _BrokenRoot:
        def query_pointer(self):
            raise TypeError("'BrokenPipeError' object is not subscriptable")

    class _BrokenDisplay:
        def __init__(self, _name):
            self.display = SimpleNamespace(close_internal=lambda whom: closed_calls.append(whom))

        def screen(self):
            return SimpleNamespace(root=_BrokenRoot())

        def close(self):
            close_calls.append("close")

    monkeypatch.setattr(isolated_x11.display, "Display", _BrokenDisplay)
    backend = isolated_x11.IsolatedX11Backend(":2")

    with pytest.raises(TypeError, match="not subscriptable"):
        backend.position()

    assert backend._dpy is None
    assert closed_calls == ["client"]
    assert close_calls == []


def test_retry_check_times_skips_kill_game_in_isolated_mode(monkeypatch) -> None:
    import tasks.base.retry as retry_mod

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    monkeypatch.setattr(retry_mod, "get_task_stall_timeout", lambda: 30)
    killed: list[str] = []
    monkeypatch.setattr(retry_mod, "kill_game", lambda: killed.append("kill"))
    monkeypatch.setattr(retry_mod, "restart_game", lambda: killed.append("restart"))

    assert retry_mod.check_times(0.0, logs=False) is True
    assert killed == []


def test_back_init_menu_skips_kill_on_maintenance_in_isolated_mode_and_dismisses_defeat_modal(monkeypatch) -> None:
    import tasks.base.back_init_menu as bim
    import tasks.base.retry as retry_mod

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    monkeypatch.setattr(bim, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(bim, "retry", lambda: True)
    monkeypatch.setattr(
        bim,
        "auto",
        SimpleNamespace(
            model="clam",
            check_stop=lambda: None,
            sleep=lambda _s: None,
            click_element=lambda *_a, **_kw: False,
            find_element=lambda target, **_kw: (100, 100) if target == "base/notification_close_assets.png" else None,
        ),
    )
    killed: list[str] = []
    monkeypatch.setattr(retry_mod, "kill_game", lambda: killed.append("kill"))
    monkeypatch.setattr(retry_mod, "restart_game", lambda: killed.append("restart"))

    assert bim.back_init_menu(allow_restart=True) is False
    assert killed == []

    mouse_clicks: list[tuple[float, float]] = []
    clicked_targets: list[str] = []

    def _find_defeat(target, find_type=None, **_kw):
        if target == "battle/dead_all.png":
            if find_type == "image_with_multiple_targets":
                return [(500, 900), (500, 300), (500, 600)]
            return (500, 600)
        if target == "battle/dead_all_confirm_assets.png":
            return (1200, 1100)
        return None

    monkeypatch.setattr(
        bim,
        "auto",
        SimpleNamespace(
            find_element=_find_defeat,
            mouse_click=lambda x, y: mouse_clicks.append((x, y)),
            click_element=lambda target, **_kw: clicked_targets.append(target) or True,
            sleep=lambda _s: None,
        ),
    )

    assert bim.dismiss_battle_defeat_modal() is True
    assert mouse_clicks == [(500, 600)]
    assert clicked_targets == ["battle/dead_all_confirm_assets.png"]


def test_mirror_dismiss_battle_defeat_modal_clicks_middle_option_and_confirm(monkeypatch) -> None:
    import tasks.base.back_init_menu as bim
    import tasks.mirror.mirror as mirror_mod

    mouse_clicks: list[tuple[float, float]] = []
    clicked_targets: list[str] = []

    def _find_defeat(target, find_type=None, **_kw):
        if target == "battle/dead_all.png":
            if find_type == "image_with_multiple_targets":
                return [(800, 850), (800, 350), (800, 600)]
            return (800, 600)
        if target == "battle/dead_all_confirm_assets.png":
            return (1200, 1100)
        return None

    monkeypatch.setattr(
        bim,
        "auto",
        SimpleNamespace(
            find_element=_find_defeat,
            mouse_click=lambda x, y: mouse_clicks.append((x, y)),
            click_element=lambda target, **_kw: clicked_targets.append(target) or True,
            sleep=lambda _s: None,
        ),
    )

    m = object.__new__(mirror_mod.Mirror)
    assert m._dismiss_battle_defeat_modal() is True
    assert mouse_clicks == [(800, 600)]
    assert clicked_targets == ["battle/dead_all_confirm_assets.png"]


def test_extreme_battle_health_gate_no_double_count_on_defeat_and_standalone(tmp_path: Path) -> None:
    mem_path = tmp_path / "learned_memory.json"
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.current_pack_name = "未知高危试验包"

    # (a) Defeat reported by extreme_battle followed by mirror.on_battle_finished(used_extreme_battle=True)
    advisor.health_gate.reset_floor(7)
    advisor.on_extreme_battle_finished(
        floor=7,
        summary={"floor": 7, "turns": 3, "ego_overrides": 1, "turn_logs": [], "outcome": "defeat"},
    )
    advisor.on_battle_finished(
        floor=7,
        pre_alive=6,
        post_alive=0,
        elapsed_sec=40.0,
        used_extreme_battle=True,
        unmitigated_bad_clashes=0,
        async_coach=False,
    )
    assert advisor.health_gate.battles_count == 1
    assert advisor.health_gate.casualties == 6

    # (b) Standalone on_battle_finished(used_extreme_battle=True) without prior on_extreme_battle_finished
    advisor.health_gate.reset_floor(8)
    advisor.on_battle_finished(
        floor=8,
        pre_alive=6,
        post_alive=6,
        elapsed_sec=25.0,
        used_extreme_battle=True,
        unmitigated_bad_clashes=0,
        async_coach=False,
    )
    assert advisor.health_gate.battles_count == 1
    assert advisor.health_gate.casualties == 0


def test_shop_fuse_use_starlight_decoupled_from_use_starlight() -> None:
    from module.config import TeamSetting
    from tasks.mirror.in_shop import Shop

    s_decoupled = Shop(TeamSetting(use_starlight=True, shop_fuse_use_starlight=False))
    assert s_decoupled.shop_fuse_use_starlight is False
    assert s_decoupled.use_starlight is False

    s_fallback = Shop(TeamSetting(use_starlight=True, shop_fuse_use_starlight=None))
    assert s_fallback.shop_fuse_use_starlight is True

    s_explicit_on = Shop(TeamSetting(use_starlight=False, shop_fuse_use_starlight=True))
    assert s_explicit_on.shop_fuse_use_starlight is True


def test_hopeless_battle_rules_forbid_ego_and_trigger_give_up(monkeypatch) -> None:
    assert (
        extreme_battle._evaluate_hopeless_battle_state(
            total_cols=7,
            active_portraits=7,
            bad_count=4,
            hopeless_count=2,
            consec_hopeless_turns=0,
            prev_turn_all_unmitigated=False,
        )
        is None
    )
    assert (
        extreme_battle._evaluate_hopeless_battle_state(
            total_cols=7,
            active_portraits=7,
            bad_count=7,
            hopeless_count=7,
            consec_hopeless_turns=1,
            prev_turn_all_unmitigated=False,
        )
        is None
    )
    assert (
        extreme_battle._evaluate_hopeless_battle_state(
            total_cols=2,
            active_portraits=2,
            bad_count=2,
            hopeless_count=2,
            consec_hopeless_turns=1,
            prev_turn_all_unmitigated=False,
        )
        is not None
    )
    assert (
        extreme_battle._evaluate_hopeless_battle_state(
            total_cols=7,
            active_portraits=7,
            bad_count=7,
            hopeless_count=6,
            consec_hopeless_turns=2,
            prev_turn_all_unmitigated=False,
        )
        is not None
    )

    fake_frame = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    state = {"cols": 2, "equip_calls": 0, "give_up_calls": 0}

    def _fake_cols(_img, _scale=1.0):
        return [
            {
                "col_idx": i,
                "cx": 800.0 + i * 160.0,
                "ribbon_x": 840.0 + i * 160.0,
                "hp_cx": 768.0 + i * 160.0,
                "sp_cx": 842.0 + i * 160.0,
                "is_portrait": True,
                "owner_portrait_cx": 800.0 + i * 160.0,
            }
            for i in range(state["cols"])
        ]

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda _f, _s: "select")
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda _f, _s: ("1/1", "1"))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", _fake_cols)
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "绝对劣势")
    monkeypatch.setattr(extreme_battle, "read_column_vitals_bgr", lambda *_a, **_kw: (120, 10))
    monkeypatch.setattr(extreme_battle, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "pride", False))
    monkeypatch.setattr(extreme_battle, "slot_has_s3_glow", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle, "_try_activate_morositas", lambda _s: False)
    monkeypatch.setattr(extreme_battle, "_save_debug_jpeg", lambda *_a, **_kw: None)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        extreme_battle,
        "auto",
        SimpleNamespace(
            input_handler=SimpleNamespace(key_press=lambda _k: None),
            find_element=lambda *_a, **_kw: False,
            mouse_click=lambda *_a, **_kw: None,
        ),
    )

    def _fake_equip(*_a, **_kw):
        state["equip_calls"] += 1
        return False

    def _fake_give_up(_s):
        state["give_up_calls"] += 1
        return True

    monkeypatch.setattr(extreme_battle, "_equip_ego_on_slot", _fake_equip)
    monkeypatch.setattr(extreme_battle, "_give_up_hopeless_battle", _fake_give_up)

    cfg_test = extreme_battle.ExtremeBattleConfig(
        max_turns=3,
        turn_poll_interval_sec=0.0,
        enable_post_p_tactics=False,
        enable_focused_redirect=False,
    )

    # Case A: 2-portrait squad collapse -> 0 EGO probes, immediate hopeless_abort
    summary_a = extreme_battle.run_extreme_battle(11, advisor=None, config=cfg_test)
    assert summary_a.outcome == "hopeless_abort"
    assert state["equip_calls"] == 0
    assert state["give_up_calls"] == 1

    # Case B: 5-portrait all-bad turn 1 where EGO probes fail -> stops after 2 failed probes (never probes 3..5)
    state["cols"] = 5
    state["equip_calls"] = 0
    state["give_up_calls"] = 0
    summary_b = extreme_battle.run_extreme_battle(11, advisor=None, config=cfg_test)
    assert summary_b.outcome == "hopeless_abort"
    assert state["equip_calls"] == 2
    assert state["give_up_calls"] == 1

    # On the last floor neither the portrait count nor two unsuccessful
    # attempts may end the run before an actual result is visible.
    monkeypatch.setattr(extreme_battle, "_submit_battle_turn", lambda *a, **kw: True)
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda *_: ("1/1", ""))
    for size in (2, 5):
        state.update(cols=size, equip_calls=0, give_up_calls=0)
        phases = iter(["select", "victory"])
        monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda *_a, **_kw: next(phases))
        final = extreme_battle.run_extreme_battle(15, advisor=None, config=cfg_test)
        assert final.outcome == "victory"
        assert state["give_up_calls"] == 0

    # Reconciling a row with its posts must not start a settlement,
    # even if the remaining forecasts all look bad.
    def corrected(*args):
        return [dict(c, bar_adjusted=True) for c in _fake_cols(*args)]

    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", corrected)
    for size in (2, 5):
        state.update(cols=size, equip_calls=0, give_up_calls=0)
        phases = iter(["select", "victory"])
        monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda *_a, **_kw: next(phases))
        result = extreme_battle.run_extreme_battle(11, advisor=None, config=cfg_test)
        assert result.outcome == "victory" and state["give_up_calls"] == 0

    # F12: one surviving portrait controls five actions. They aren't
    # five separate losses even when all five show a bad prediction.
    def solo(*args):
        return [dict(c, is_portrait=i == 0, owner_portrait_cx=800.0, solo_chain=True)
                for i, c in enumerate(_fake_cols(*args))]

    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", solo)
    for verdict in ("favorable", "绝对劣势"):
        state.update(cols=5, equip_calls=0, give_up_calls=0)
        phases = iter(["select", "victory"])
        monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda *_: ("1/1", "9"))
        monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: verdict)
        result = extreme_battle.run_extreme_battle(12, advisor=None, config=cfg_test)
        assert result.outcome == "victory" and state["give_up_calls"] == 0
        assert state["equip_calls"] == (0 if verdict == "favorable" else 1)
        assert result.turn_logs[0]["cols"] == 5


def test_mirror_fight_sets_forfeit_settle_on_hopeless_abort(monkeypatch) -> None:
    import tasks.mirror.mirror as mirror_mod

    monkeypatch.setattr(
        extreme_battle,
        "run_extreme_battle",
        lambda *_a, **_kw: extreme_battle.ExtremeBattleSummary(floor=11, outcome="hopeless_abort"),
    )

    m = object.__new__(mirror_mod.Mirror)
    m.hard_mode = True
    m.floor = 11
    m.settle_on_hopeless = True
    m._request_forfeit_settle = False
    m._pre_battle_map_alive = 2
    m.battle_total_time = 0.0
    m.avoid_skill_3 = False
    m.prioritize_skill_3 = False
    m.defense_first_round = False
    m.defense_for_solo_state = None
    m.expert_advisor = SimpleNamespace(
        is_enabled=True,
        get_combat_escalation_floor=lambda: 8,
        watchdog=SimpleNamespace(memory={"needs_shop_revive": True}),
        on_battle_finished=lambda **_kw: None,
    )
    m._read_settled_map_alive = lambda wait_for_map=True: (2, None)

    m._fight()
    assert m._request_forfeit_settle is True


def test_true_rgb_classic_wide_orange_glow_does_not_shift_hp_onto_sp() -> None:
    """Wide orange fire/skill glow on true-RGB Classic frame must not shift hp_cx onto the +45 blue SP orb."""
    import cv2

    golden_path = Path(__file__).resolve().parent / "fixtures" / "golden" / "run4_f11_t2_p.png"
    img = cv2.imread(str(golden_path))
    assert img is not None
    # Inject several wide (>50px) orange patches into y=1360..1410 to bias median_orange_w >= 38
    patched = img.copy()
    for px in (250, 1920, 2060):
        patched[1360:1410, px : px + 60] = (30, 120, 235)

    cols = extreme_battle.detect_battle_columns_bgr(patched, scale=patched.shape[0] / 1440.0)
    portraits = [c for c in cols if c["is_portrait"]]
    assert len(portraits) == 7
    vitals = [
        extreme_battle.read_column_vitals_bgr(patched, c, scale=patched.shape[0] / 1440.0)
        for c in portraits
    ]
    assert [sp for _, sp in vitals] == [45, 45, 45, 45, 17, 45, 45]
    assert all(hp is not None and hp >= 100 for hp, _ in vitals)


def test_extreme_battle_detects_mirror_settlement_as_victory(monkeypatch) -> None:
    """F5/F15 Boss 击杀后若立即跳至战斗统计/领奖或无尽模式弹窗，应直接判定为 victory 而非干等超时。"""
    frame = np.full((1440, 2560, 3), 25, dtype=np.uint8)
    monkeypatch.setattr(
        extreme_battle,
        "_default_ocr_text",
        lambda crop: "战斗统计 领取奖励" if crop.shape[0] > 400 else "",
    )
    assert extreme_battle._detect_screen_phase(frame, 1.0) == "victory"

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda _f, _s: "animating")
    monkeypatch.setattr(extreme_battle, "_save_debug_jpeg", lambda *_a, **_kw: None)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        extreme_battle,
        "auto",
        SimpleNamespace(
            input_handler=SimpleNamespace(key_press=lambda _k: None),
            find_element=lambda asset, *_a, **_kw: (
                (1280, 720)
                if asset == "mirror/claim_reward/battle_statistics_assets.png"
                else False
            ),
            mouse_click=lambda *_a, **_kw: None,
        ),
    )

    cfg_test = extreme_battle.ExtremeBattleConfig(
        max_turns=3,
        turn_poll_interval_sec=0.0,
        turn_poll_timeout_sec=5.0,
        enable_post_p_tactics=False,
        enable_focused_redirect=False,
    )
    summary = extreme_battle.run_extreme_battle(5, advisor=None, config=cfg_test)
    assert summary.outcome == "victory"
    assert summary.turns == 0


def test_hp_ocr_rejects_alpha_garbage_and_falls_back_to_tight(monkeypatch) -> None:
    """HP OCR 保留宽框优先以防左裁三位数，同时拒绝字母幻觉（'MLS'/'2L6L'）并自动回退紧缩框。"""
    frame = np.full((1440, 2560, 3), 20, dtype=np.uint8)

    for noise in ("MLS", "2L6L"):
        monkeypatch.setattr(extreme_battle, "_default_ocr_text", lambda _img, ocr_fn=None, n=noise: n)
        hp, sp = extreme_battle._read_vitals_at_centers_bgr(frame, 1491.2, 1565.0, 26, 999, scale=1.0)
        assert (hp, sp) == (None, None)

    def _fake_wide_noise_tight_ok(proc: np.ndarray, ocr_fn=None) -> str:
        # 1440p: tight HP=(120, 164), wide HP=(132, 200), SP=(132, 152)
        if proc.shape[0] <= 124 and proc.shape[1] <= 170:
            return "197"
        if proc.shape[1] >= 180:
            return "2L6L"
        return "45"

    monkeypatch.setattr(extreme_battle, "_default_ocr_text", _fake_wide_noise_tight_ok)
    hp, sp = extreme_battle._read_vitals_at_centers_bgr(frame, 680.6, 755.0, 26, 999, scale=1.0)
    assert (hp, sp) == (197, 45)

    def _fake_wide_ok_tight_clipped(proc: np.ndarray, ocr_fn=None) -> str:
        if proc.shape[0] <= 124 and proc.shape[1] <= 170:
            return "3"
        if proc.shape[1] >= 180:
            return "143"
        return "45"

    monkeypatch.setattr(extreme_battle, "_default_ocr_text", _fake_wide_ok_tight_clipped)
    hp, sp = extreme_battle._read_vitals_at_centers_bgr(frame, 842.8, 916.0, 26, 999, scale=1.0)
    assert (hp, sp) == (143, 45)
    assert extreme_battle.ExtremeBattleConfig().turn_poll_timeout_sec >= 165.0


def test_pack_danger_fuzzy_matches_cjk_ocr_typos(tmp_path: Path) -> None:
    """高危卡包单字 OCR 误识（如 '历与作品'/'时间杀人日时间复刻'）应仍命中持久化危险惩罚。"""
    from module.expert.self_audit import save_learned_memory

    mem_path = tmp_path / "learned_memory.json"
    save_learned_memory(
        {
            "pack_danger_overrides": {
                "刀与作品": 40.0,
                "时间杀人时间复刻": 24.0,
            }
        },
        mem_path,
    )
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")
    assert wd.extra_pack_danger("O !WARNING! 历与作品") == 40.0
    assert wd.extra_pack_danger("时间杀人日时间复刻") == 24.0
    assert wd.extra_pack_danger("电闪雷鸣") == 0.0
    assert wd.extra_pack_danger("当斩") == 0.0


def test_extreme_battle_stuck_game_turn_uses_mouse_fallback_and_breaks_stalled(monkeypatch) -> None:
    """当 game_turn 连续停滞且 Enter 无法离开选牌页时，应自动鼠标点胜率/START 并于第 5 轮停在 stalled。"""
    fake_frame = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    clicks: list[tuple[int, int]] = []
    keys: list[str] = []

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda _f, _s: "select")
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda _f, _s: ("1/1", "2"))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", lambda *_a, **_kw: [])
    monkeypatch.setattr(extreme_battle, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "pride", False))
    monkeypatch.setattr(extreme_battle, "slot_has_s3_glow", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        extreme_battle,
        "auto",
        SimpleNamespace(
            input_handler=SimpleNamespace(key_press=lambda k: keys.append(k)),
            find_element=lambda asset, *_a, **_kw: (
                (1990, 1135)
                if asset == "battle/win_rate_card.png"
                else ((1855, 1110) if asset == "battle/gear_right.png" else False)
            ),
            mouse_click=lambda x, y: clicks.append((int(x), int(y))),
        ),
    )

    cfg_test = extreme_battle.ExtremeBattleConfig(
        max_turns=25,
        turn_poll_interval_sec=0.0,
        enable_post_p_tactics=False,
        enable_focused_redirect=False,
    )
    summary = extreme_battle.run_extreme_battle(4, advisor=None, config=cfg_test)
    assert summary.outcome == "stalled"
    assert summary.turns <= 5
    assert len(clicks) > 0


def test_shop_after_level_iv_keeps_fuse_switch_and_system_inventory_y(monkeypatch) -> None:
    """达到主/副四级饰品且 after_level_IV_select=2 时仅关闭激进合成、保留体系合成，且体系合成应选分界线下方库存。"""
    import tasks.mirror.in_shop as in_shop

    team = SimpleNamespace(
        team_system=1,
        sinner_order=[1, 2, 3, 4, 5, 6, 7],
        use_starlight=False,
        shop_fuse_use_starlight=False,
        shop_strategy=2,
        do_not_heal=False,
        do_not_buy=False,
        do_not_fuse=False,
        do_not_sell=False,
        do_not_enhance=False,
        aggressive_save_systems=True,
        only_aggressive_fuse=False,
        do_not_system_fuse=False,
        only_system_fuse=False,
        after_level_IV=True,
        after_level_IV_select=2,
        shopping_strategy=False,
        shopping_strategy_select=1,
        second_system=True,
        second_system_select=7,
        second_system_setting=0,
        second_system_action=[1, 1, 1, 1],
        skill_replacement=False,
        skill_replacement_select=0,
        skill_replacement_mode=0,
        max_keyword_refresh=1,
        max_normal_refresh=1,
        ignore_shop=False,
        aggressive_also_enhance=False,
        **{f"system_{s}": False for s in in_shop.all_systems.values()},
    )
    shop = in_shop.Shop(team)
    assert shop.fuse_switch is True

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=np.zeros((1440, 2560, 3), dtype=np.uint8),
        find_element=lambda asset, **_kw: (1200, 600) if "_level_IV.png" in asset else False,
        take_screenshot=lambda: fake_auto.screenshot,
        mouse_to_blank=lambda: None,
        mouse_click_blank=lambda **_kw: None,
    )
    monkeypatch.setattr(in_shop, "auto", fake_auto)

    shop.fuse_useless_gifts_aggressive()
    assert shop.fuse_IV is True
    assert shop.fuse_second_IV is True
    assert shop.fuse_aggressive_switch is False
    assert shop.fuse_switch is True  # Must stay True so fuse_system_gifts can craft 血雾/明镜止水

    # Verify fuse_system_gifts clicks inventory items BELOW dividing_line (y > 500), never above (y < 500)
    clicks: list[tuple[int, int]] = []
    sys_calls = {"n": 0}
    monkeypatch.setattr(in_shop, "retry", lambda: True)
    monkeypatch.setattr(shop, "enter_fuse", lambda: None)

    def _sys_find(asset, **_kw):
        if asset == "mirror/shop/fuse_label.png":
            return [(500, 250), (500, 500)]
        if asset.startswith("mirror/shop/enhance_gifts/"):
            sys_calls["n"] += 1
            if sys_calls["n"] == 1:
                return [(800, 320), (800, 720), (1000, 720)]  # y=320 above recipe line; y=720 inventory below
            return []
        return False

    fake_auto2 = SimpleNamespace(
        model="clam",
        screenshot=np.zeros((1440, 2560, 3), dtype=np.uint8),
        find_element=_sys_find,
        click_element=lambda asset, **_kw: asset == "mirror/road_in_mir/ego_gift_get_confirm_assets.png",
        take_screenshot=lambda: fake_auto2.screenshot,
        mouse_drag=lambda *_a, **_kw: None,
        mouse_to_blank=lambda: None,
        mouse_click=lambda x, y: clicks.append((int(x), int(y))),
        mouse_click_blank=lambda **_kw: None,
    )
    monkeypatch.setattr(in_shop, "auto", fake_auto2)
    shop.fuse_system_gifts()
    assert clicks
    assert len(clicks) <= 4
    assert all(y > 500 for _, y in clicks)


def test_fuse_system_gifts_terminates_when_mock_sticks(monkeypatch) -> None:
    """即使 UI 查找永久命中饰品，fuse_system_gifts 也必须在有限轮次上限内安全退出。"""
    import tasks.mirror.in_shop as in_shop

    team = SimpleNamespace(
        team_system=1,
        sinner_order=[1, 2, 3, 4, 5, 6, 7],
        use_starlight=False,
        shop_fuse_use_starlight=False,
        shop_strategy=2,
        do_not_heal=False,
        do_not_buy=False,
        do_not_fuse=False,
        do_not_sell=False,
        do_not_enhance=False,
        aggressive_save_systems=True,
        only_aggressive_fuse=False,
        do_not_system_fuse=False,
        only_system_fuse=False,
        after_level_IV=False,
        after_level_IV_select=0,
        shopping_strategy=False,
        shopping_strategy_select=1,
        second_system=False,
        second_system_select=0,
        second_system_setting=0,
        second_system_action=[1, 1, 1, 1],
        skill_replacement=False,
        skill_replacement_select=0,
        skill_replacement_mode=0,
        max_keyword_refresh=1,
        max_normal_refresh=1,
        ignore_shop=False,
        aggressive_also_enhance=False,
        **{f"system_{s}": False for s in in_shop.all_systems.values()},
    )
    shop = in_shop.Shop(team)
    fuse_rounds = {"n": 0}
    monkeypatch.setattr(in_shop, "retry", lambda: True)
    monkeypatch.setattr(shop, "enter_fuse", lambda: None)

    def _sticky_find(asset, **_kw):
        if asset == "mirror/shop/fuse_label.png":
            fuse_rounds["n"] += 1
            return [(500, 250), (500, 500)]
        if asset.startswith("mirror/shop/enhance_gifts/"):
            return [(800, 720), (1000, 720)]
        return False

    fake_auto = SimpleNamespace(
        model="clam",
        screenshot=np.zeros((1440, 2560, 3), dtype=np.uint8),
        find_element=_sticky_find,
        click_element=lambda asset, **_kw: asset == "mirror/road_in_mir/ego_gift_get_confirm_assets.png",
        take_screenshot=lambda: fake_auto.screenshot,
        mouse_drag=lambda *_a, **_kw: None,
        mouse_to_blank=lambda: None,
        mouse_click=lambda *_a, **_kw: None,
        mouse_click_blank=lambda **_kw: None,
    )
    monkeypatch.setattr(in_shop, "auto", fake_auto)
    shop.fuse_system_gifts()
    assert 1 <= fuse_rounds["n"] <= 20


def test_hp_ocr_rejects_standalone_il_and_prefers_tight_over_sub15(monkeypatch) -> None:
    """HP OCR 应拒绝单字母 'I'/'l' 误读为 1，并在宽框残缺读数 < 15 时优先采用紧缩框完整数字。"""
    frame = np.full((1440, 2560, 3), 20, dtype=np.uint8)
    for bad_ch in ("I", "l"):
        monkeypatch.setattr(extreme_battle, "_default_ocr_text", lambda _img, ocr_fn=None, c=bad_ch: c)
        hp, _sp = extreme_battle._read_vitals_at_centers_bgr(frame, 680.6, 755.0, 26, 999, scale=1.0)
        assert hp is None

    def _wide_sub15_tight_ok(proc: np.ndarray, ocr_fn=None) -> str:
        if proc.shape[0] <= 124 and proc.shape[1] <= 170:
            return "214"
        if proc.shape[1] >= 180:
            return "1"
        return "45"

    monkeypatch.setattr(extreme_battle, "_default_ocr_text", _wide_sub15_tight_ok)
    hp, sp = extreme_battle._read_vitals_at_centers_bgr(frame, 680.6, 755.0, 26, 999, scale=1.0)
    assert (hp, sp) == (214, 45)


@pytest.mark.usefixtures("golden_1440p")
def test_extreme_battle_tries_alt_row_before_ego_and_protects_extra_slot_portrait(monkeypatch) -> None:
    """第一行劣势时应先试切另一行技能（转优即跳过 EGO）；额外行动槽仍劣时不得覆写主头像位置。"""
    from dataclasses import replace

    frame = np.full((1440, 2560, 3), 35, dtype=np.uint8)
    clicks: list[tuple[int, int]] = []
    equip_calls: list[float] = []
    state = {"flipped": False, "mode": "flip_wins", "turn": 0}

    def _fake_cols(_f, _s):
        if state["mode"] == "flip_wins":
            return [
                {
                    "col_idx": 0,
                    "cx": 720.1,
                    "ribbon_x": 776.2,
                    "hp_cx": 680.6,
                    "sp_cx": 762.1,
                    "is_portrait": True,
                    "owner_portrait_cx": 720.1,
                }
            ]
        return [
            {
                "col_idx": 0,
                "cx": 720.1,
                "ribbon_x": 776.2,
                "hp_cx": 680.6,
                "sp_cx": 762.1,
                "is_portrait": True,
                "owner_portrait_cx": 720.1,
            },
            {
                "col_idx": 1,
                "cx": 882.2,
                "ribbon_x": 938.3,
                "hp_cx": 680.6,
                "sp_cx": 762.1,
                "is_portrait": False,
                "owner_portrait_cx": 720.1,
            },
        ]

    def _fake_ribbon(_f, ribbon_cx_1440=0.0, col_x_1440=0.0, scale=1.0, **kwargs):
        if state["mode"] == "flip_wins":
            return "favorable" if state["flipped"] else "绝对劣势"
        return "favorable" if abs(col_x_1440 - 720.1) < 10.0 else "绝对劣势"

    def _fake_click(x, y):
        clicks.append((int(x), int(y)))
        if abs(int(y) - 1025) <= 5:
            state["flipped"] = True

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda _f, _s: "select")
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda _f, _s: ("1/1", str(max(1, state["turn"]))))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", _fake_cols)
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", _fake_ribbon)
    monkeypatch.setattr(extreme_battle, "read_column_vitals_bgr", lambda *_a, **_kw: (240, 45))
    monkeypatch.setattr(extreme_battle, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "pride", state["flipped"]))
    monkeypatch.setattr(extreme_battle, "slot_has_s3_glow", lambda *_a, **_kw: False)
    monkeypatch.setattr(extreme_battle, "_equip_ego_on_slot", lambda sx, *_a, **_kw: equip_calls.append(float(sx)) or True)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        extreme_battle,
        "auto",
        SimpleNamespace(
            input_handler=SimpleNamespace(key_press=lambda _k: None),
            find_element=lambda *_a, **_kw: False,
            mouse_click=_fake_click,
        ),
    )

    cfg_test = extreme_battle.ExtremeBattleConfig(
        max_turns=1,
        turn_poll_interval_sec=0.0,
        enable_post_p_tactics=False,
        enable_focused_redirect=False,
        morositas_min_floor=99,
    )
    sum_flip = extreme_battle.run_extreme_battle(5, advisor=None, config=cfg_test)
    assert sum_flip.ego_overrides == 0
    assert equip_calls == []
    assert sum_flip.resonance_toggles == 1
    assert any(abs(x - 720) <= 2 and abs(y - 1025) <= 2 for x, y in clicks)

    clicks.clear()
    equip_calls.clear()
    state["flipped"] = False
    state["mode"] = "extra_slot"
    sum_extra = extreme_battle.run_extreme_battle(5, advisor=None, config=cfg_test)
    assert equip_calls == []
    assert sum_extra.ego_overrides == 0
    assert not any(abs(x - 720) <= 5 and abs(y - extreme_battle._SLOT_PORTRAIT_Y_1440) <= 5 for x, y in clicks)
    assert any(abs(x - 882) <= 2 and y == 1025 for x, y in clicks)

    # F11: a secondary slot with a poor forecast belongs to the only
    # surviving portrait. Do not replace its assigned target by toggling.
    def solo(*args):
        primary, extra = _fake_cols(*args)
        return [dict(primary, solo_chain=True)] + [
            dict(extra, col_idx=i, cx=720.1 + 162.1*i, solo_chain=True) for i in range(1, 5)
        ]

    clicks.clear()
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", solo)
    monkeypatch.setattr(extreme_battle, "plan_post_p_board", lambda *a, **kw: {
        "actions": [{"slot_idx": 1, "action": "toggle_row", "target_row": 1}]
    })
    result = extreme_battle.run_extreme_battle(11, advisor=None, config=replace(cfg_test, enable_post_p_tactics=True))
    assert result.turn_logs[0]["cols"] == 5 and not result.turn_logs[0]["toggled_slots"]
    assert not any(y in (1025, 1145) for x, y in clicks)
    assert not equip_calls


def test_detect_screen_phase_tight_card_fallback_when_wide_ocr_empty(monkeypatch) -> None:
    """Focused 战斗中右下角『胜率』下移且宽框 OCR 为空时，紧缩右下动作区兜底应正确判为 select。"""
    frame = np.full((1440, 2560, 3), 24, dtype=np.uint8)
    frame[1150:1360, 2000:2400] = (40, 120, 210)  # non-uniform std >= 12 inside tight card_crop

    def _fake_ocr(crop: np.ndarray, ocr_fn=None) -> str:
        # Wide ui_crop (w=1360) returns empty; tight card_crop (w=500, h=290) reads 胜率
        if crop.shape[1] <= 600 and crop.shape[0] <= 320:
            return "胜率"
        return ""

    monkeypatch.setattr(extreme_battle, "_default_ocr_text", _fake_ocr)
    assert extreme_battle._detect_screen_phase(frame, 1.0) == "select"


def test_isolated_display_missing_socket_raises_without_game_win_error(tmp_path: Path, monkeypatch) -> None:
    """隔离显示套接字消失后截图应在阈限内抛出 withOutGameWinError，恢复正常帧时计数清零。"""
    import threading

    from PIL import Image

    from module.automation import automation as auto_mod
    from module.automation import isolated_display as iso_mod
    from module.my_error.my_error import withOutGameWinError

    sock_dir = tmp_path / "x11"
    sock_dir.mkdir()
    assert iso_mod.is_isolated_display_socket_alive(":2", socket_dir=sock_dir) is False
    (sock_dir / "X2").touch()
    assert iso_mod.is_isolated_display_socket_alive(":2", socket_dir=sock_dir) is True

    inst = auto_mod.Automation.__new__(auto_mod.Automation)
    inst._screenshot_lock = threading.RLock()
    inst._latest_screenshot = None
    inst._latest_screenshot_monotonic = 0.0
    inst._stop_event = threading.Event()
    inst.screenshot = None
    inst.last_screenshot_time = 0.0
    inst._iso_missing_since = None
    inst._iso_missing_count = 0

    clock = [100.0]
    alive = [True]
    frame_ok = Image.new("L", (64, 64), 10)

    monkeypatch.setattr(auto_mod, "get_isolated_x11_display", lambda: ":2")
    monkeypatch.setattr(auto_mod, "is_isolated_display_socket_alive", lambda iso: alive[0])
    monkeypatch.setattr(auto_mod.ScreenShot, "take_screenshot", staticmethod(lambda gray=True: frame_ok if alive[0] else None))
    monkeypatch.setattr(auto_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(auto_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(inst, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    assert inst.take_screenshot() is frame_ok
    alive[0] = False
    for _ in range(4):
        clock[0] += 4.0
        assert inst.take_screenshot() is None
    clock[0] += 4.0  # 5th miss & >=15s elapsed -> fail-fast
    try:
        inst.take_screenshot()
        raise AssertionError("expected withOutGameWinError")
    except withOutGameWinError:
        pass

    # Recovery frame resets counters
    alive[0] = True
    clock[0] += 2.0
    assert inst.take_screenshot() is frame_ok
    assert inst._iso_missing_count == 0
    assert inst._iso_missing_since is None


def test_launch_isolated_limbus_appmanifest_update_detection_and_clear(tmp_path: Path) -> None:
    """appmanifest 待更新判定与延迟更新时间清零门控应准确识别周四补丁队列。"""
    from scripts import launch_isolated_limbus as launch_mod

    acf = tmp_path / "appmanifest_1973530.acf"
    acf.write_text(
        '"AppState"\n{\n\t"appid"\t\t"1973530"\n\t"StateFlags"\t\t"6"\n\t"buildid"\t\t"27030324"\n'
        '\t"TargetBuildID"\t\t"27252913"\n\t"AutoUpdateBehavior"\t\t"0"\n\t"ScheduledAutoUpdate"\t\t"1796893459"\n}\n',
        encoding="utf-8",
    )
    manifest = launch_mod.parse_appmanifest(acf)
    assert launch_mod.is_appmanifest_update_pending(manifest) is True
    assert launch_mod.clear_scheduled_auto_update(acf) is True
    assert acf.with_suffix(".acf.bak").is_file()
    updated = launch_mod.parse_appmanifest(acf)
    assert updated["ScheduledAutoUpdate"] == "0"
    assert updated["AutoUpdateBehavior"] == "2"
    assert launch_mod.clear_scheduled_auto_update(acf) is False

    acf_ready = tmp_path / "ready.acf"
    acf_ready.write_text(
        '"AppState"\n{\n\t"StateFlags"\t\t"4"\n\t"buildid"\t\t"27252913"\n\t"TargetBuildID"\t\t"27252913"\n}\n',
        encoding="utf-8",
    )
    assert launch_mod.is_appmanifest_update_pending(launch_mod.parse_appmanifest(acf_ready)) is False


def test_back_init_menu_handles_outdated_client_and_active_download_ocr(monkeypatch) -> None:
    """back_init_menu OCR 补丁守卫应识别旧版本、正在下载及安全确认下载，并避开放弃文字。"""
    from tasks.base import back_init_menu as back_mod

    clicks = []
    monkeypatch.setattr(back_mod.auto, "mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(back_mod.auto, "sleep", lambda _s: None)

    assert (
        back_mod._handle_patch_or_download_overlay_ocr(
            ["当前游戏客户端不是最新版本。", "请更新客户端。", "关闭"],
            [[[100, 100], [300, 100], [300, 140], [100, 140]]] * 3,
            2560,
            1440,
        )
        == "outdated_client"
    )
    assert (
        back_mod._handle_patch_or_download_overlay_ocr(
            ["11.57 MB/S", "DOWNLOADING UPDATE 89.45% 0/1", "NOW LOADING..."],
            [[[100, 100], [300, 100], [300, 140], [100, 140]]] * 3,
            2560,
            1440,
        )
        == "downloading"
    )
    res_dl = back_mod._handle_patch_or_download_overlay_ocr(
        ["需要下载2.56GB的数据。", "确认", "清除所有缓存"],
        [
            [[800, 600], [1400, 600], [1400, 660], [800, 660]],
            [[1450, 900], [1530, 900], [1530, 940], [1450, 940]],
            [[2100, 1360], [2300, 1360], [2300, 1400], [2100, 1400]],
        ],
        2560,
        1440,
    )
    assert res_dl == "confirm_download"
    assert clicks == [(1490, 920)]

    clicks.clear()
    res_abandon = back_mod._handle_patch_or_download_overlay_ocr(
        ["是否放弃需要下载的数据", "确认"],
        [
            [[800, 600], [1400, 600], [1400, 660], [800, 660]],
            [[1450, 900], [1530, 900], [1530, 940], [1450, 940]],
        ],
        2560,
        1440,
    )
    assert res_abandon == "none"
    assert clicks == []


def test_path_manager_pic_path_auto_initializes_when_empty() -> None:
    """PathManager 未显式 initialize_paths 时访问 pic_path 应自动惰性初始化而非返回空列表。"""
    from utils.path_manager import PathManager

    pm = PathManager()
    saved = (
        list(pm.active_paths),
        pm.is_dark_eliminated,
        pm.is_zh_cn_eliminated,
        pm.current_theme,
        pm.current_language,
    )
    try:
        pm.active_paths = []
        pm.is_dark_eliminated = False
        pm.is_zh_cn_eliminated = False
        paths = pm.pic_path
        assert paths == PathManager.DEFAULT_ACTIVE_PATHS
        assert len(paths) == 6
    finally:
        (
            pm.active_paths,
            pm.is_dark_eliminated,
            pm.is_zh_cn_eliminated,
            pm.current_theme,
            pm.current_language,
        ) = saved


def test_back_init_menu_dismisses_settings_modal_before_returning_lobby(monkeypatch) -> None:
    """主界面弹出「设置」遮罩时 _dismiss_settings_menu_ocr 应点击「返回」关弹窗，正常大厅则放行。"""
    from types import SimpleNamespace

    from tasks.base import back_init_menu as back_mod

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    clicks = []
    esc_calls = []
    monkeypatch.setattr(back_mod.auto, "mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(back_mod.auto, "key_press", lambda k: esc_calls.append(k))
    monkeypatch.setattr(back_mod.auto, "sleep", lambda _s: None)

    monkeypatch.setattr(
        back_mod.ocr,
        "run",
        lambda _crop: SimpleNamespace(
            txts=["设置", "PC快捷键", "输入兑换码", "返回", "退出游戏"],
            boxes=[
                [[400, 30], [600, 30], [600, 70], [400, 70]],
                [[400, 120], [600, 120], [600, 160], [400, 160]],
                [[400, 260], [600, 260], [600, 300], [400, 300]],
                [[400, 380], [600, 380], [600, 420], [400, 420]],
                [[400, 500], [600, 500], [600, 540], [400, 540]],
            ],
        ),
    )
    assert back_mod._dismiss_settings_menu_ocr(frame) is True
    # Crop origin is x1=int(2560*0.28)=716, y1=int(1440*0.22)=316; box center in crop=(500, 400)
    assert clicks == [(716 + 500, 316 + 400)]
    assert esc_calls == []

    clicks.clear()
    monkeypatch.setattr(
        back_mod.ocr,
        "run",
        lambda _crop: SimpleNamespace(
            txts=["玻璃窗", "驾驶席"],
            boxes=[
                [[100, 100], [200, 100], [200, 140], [100, 140]],
                [[300, 100], [400, 100], [400, 140], [300, 140]],
            ],
        ),
    )
    assert back_mod._dismiss_settings_menu_ocr(frame) is False
    assert clicks == []


def test_extreme_battle_handles_mid_battle_abnormality_choice_event(monkeypatch) -> None:
    """极难战斗中途触发异想体检定或选项事件时，_handle_mid_battle_event_if_present 应正确推进。"""
    from tasks.event import event_handling

    present = set()
    clicked = []
    calls = []

    monkeypatch.setattr(extreme_battle.auto, "find_element", lambda target, **_kw: target in present)
    monkeypatch.setattr(
        extreme_battle.auto,
        "click_element",
        lambda target, **_kw: (clicked.append(target) or True) if target in present else False,
    )
    monkeypatch.setattr(extreme_battle.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(event_handling, "click_option_avoiding_unknown", lambda: calls.append("avoid_unknown") or True)
    monkeypatch.setattr(event_handling, "decision_event_handling", lambda: calls.append("decision") or True)

    # 1. Choice event
    present.clear()
    present.add("event/choices_assets.png")
    assert extreme_battle._handle_mid_battle_event_if_present() is True
    assert calls == ["avoid_unknown"]

    # 2. Abnormality check event + commence button
    present.clear()
    calls.clear()
    clicked.clear()
    present.update({"event/perform_the_check_feature_assets.png", "event/commence_assets.png"})
    assert extreme_battle._handle_mid_battle_event_if_present() is True
    assert calls == ["decision"]
    assert clicked == ["event/commence_assets.png"]

    # 3. Continue button only
    present.clear()
    calls.clear()
    clicked.clear()
    present.add("event/continue_assets.png")
    assert extreme_battle._handle_mid_battle_event_if_present() is True
    assert clicked == ["event/continue_assets.png"]

    # 4. Normal battle screen (no event templates)
    present.clear()
    calls.clear()
    clicked.clear()
    assert extreme_battle._handle_mid_battle_event_if_present() is False


def test_extreme_battle_red_faction_ego_keywords_and_team_heal_priority(monkeypatch) -> None:
    """移除低泣出治疗池、群奶液囊优先于单奶提灯，且拼点兜底优先障眼把戏/冰结之爪/液囊。"""
    assert "低泣" not in extreme_battle._HEAL_EGO_KEYWORDS
    assert "液囊" in extreme_battle._TEAM_HEAL_EGO_KEYWORDS
    assert "液囊" in extreme_battle._SP_EGO_KEYWORDS
    assert "提灯" not in extreme_battle._TEAM_HEAL_EGO_KEYWORDS
    assert "提灯" in extreme_battle._SELF_HEAL_EGO_KEYWORDS
    for kw in ("障眼把戏", "冰结之爪"):
        assert kw in extreme_battle._AOE_BURST_EGO_KEYWORDS
        assert kw in extreme_battle._CLASH_BREAK_EGO_KEYWORDS

    fake_frame = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    phases = iter(["select", "select", "victory"])
    cols = [
        {
            "col_idx": 0,
            "cx": 720.1,
            "owner_portrait_cx": 720.1,
            "ribbon_x": 776.0,
            "hp_cx": 683.0,
            "sp_cx": 757.0,
            "is_portrait": True,
            "has_s3_glow": False,
        },
        {
            "col_idx": 1,
            "cx": 882.2,
            "owner_portrait_cx": 882.2,
            "ribbon_x": 938.0,
            "hp_cx": 845.0,
            "sp_cx": 919.0,
            "is_portrait": True,
            "has_s3_glow": False,
        },
    ]
    equipped_calls: list[tuple[float, tuple[str, ...]]] = []

    def _fake_equip(slot_x_1440, _scale, _cfg, preferred_keywords=(), require_preferred_match=False):
        equipped_calls.append((float(slot_x_1440), tuple(preferred_keywords)))
        if abs(float(slot_x_1440) - 882.2) < 5.0 and "液囊" in preferred_keywords:
            return True
        if abs(float(slot_x_1440) - 720.1) < 5.0 and "提灯" in preferred_keywords:
            return True
        return False

    monkeypatch.setattr(extreme_battle, "_safe_color_screenshot", lambda retries=1: fake_frame)
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda *_a, **_kw: next(phases, "victory"))
    monkeypatch.setattr(extreme_battle, "_read_wave_turn", lambda *_a, **_kw: ("1/1", "1"))
    monkeypatch.setattr(extreme_battle, "detect_battle_columns_bgr", lambda *_a, **_kw: list(cols))
    monkeypatch.setattr(extreme_battle, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(
        extreme_battle,
        "read_column_vitals_bgr",
        lambda _f, col, _s: (45, 25) if col["col_idx"] == 0 else (180, 30),
    )
    monkeypatch.setattr(extreme_battle, "_equip_ego_on_slot", _fake_equip)
    monkeypatch.setattr(extreme_battle.auto, "input_handler", SimpleNamespace(key_press=lambda *_a, **_kw: None))
    monkeypatch.setattr(extreme_battle.auto, "mouse_click", lambda *_a, **_kw: None)
    monkeypatch.setattr(extreme_battle.time, "sleep", lambda _s: None)

    summary = run_extreme_battle(
        floor=5,
        advisor=None,
        config=ExtremeBattleConfig(max_turns=1, morositas_min_floor=99, enable_focused_redirect=False),
    )
    assert summary.proactive_heals == 1
    assert any(
        abs(sx - 882.2) < 5.0 and "液囊" in kws and "提灯" not in kws
        for sx, kws in equipped_calls
    )













