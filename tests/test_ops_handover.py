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
