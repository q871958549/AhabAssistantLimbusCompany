"""镜牢地图道路识别回归测试。

复现 farm_20261218 第 1 层卡死：巴士停在起点、identify_road 经
``find_element(model="aggressive")`` 返回空导致 plan_keyboard_step 无方向。
修复后 aggressive 失效时由灰度 matchTemplate 兜底，卡死帧必须给出方向；
无连线区域仍返回空。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "golden"
STUCK_FRAME = GOLDEN_DIR / "f1_stuck_road_1080p.jpg"
ROAD_TEMPLATE_DIR = REPO_ROOT / "assets" / "images" / "default" / "share" / "mirror" / "road_in_mir"

# 卡死帧实测坐标（farm_20261218_120456，2560×1440 原始分辨率）按 900/1440 换算。
_SCALE = 900 / 1440
BUS = (round(938 * _SCALE), round(528 * _SCALE))  # 巴士中心 (938, 528)
SHOP = (round(1446 * _SCALE), round(566 * _SCALE))  # 唯一节点 shop@(1446, 566)
# 同帧实测无任何连线的区域：三模板最高分 < 0.2，兜底阈值 0.85 之下。
EMPTY_BUS = (1140, 436)
EMPTY_TARGET = (1465, 436)


def _load_search_road(monkeypatch, *, aggressive_fails: bool = True):
    """导入 tasks.mirror.search_road，auto 桩模拟运行时的截图与匹配链路。"""
    frame = Image.open(STUCK_FRAME).convert("RGB")

    class FakeAuto:
        def __init__(self) -> None:
            self.screenshot = frame
            self.aggressive_calls: list[tuple[str, tuple]] = []

        def take_screenshot(self, *_args, **_kwargs):
            return frame

        def find_element(self, target, my_crop=None, model=None, **_kwargs):
            if model == "aggressive":
                self.aggressive_calls.append((target, my_crop))
                if aggressive_fails:
                    # 复现运行期故障：aggressive 特征匹配被吞错后返回空。
                    return None
            if "mybus_default_distance" in str(target):
                return BUS
            return None

    fake_auto = FakeAuto()

    automation_mod = ModuleType("module.automation")
    automation_mod.auto = fake_auto

    config_mod = ModuleType("module.config")
    config_mod.cfg = SimpleNamespace(set_win_size=900, mirror_keyboard_navigation=True)

    logger_mod = ModuleType("module.logger")
    logger_mod.log = SimpleNamespace(
        debug=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
        info=lambda *_args, **_kwargs: None,
        error=lambda *_args, **_kwargs: None,
    )

    my_error_mod = ModuleType("module.my_error.my_error")

    class InputAttributeError(Exception):
        pass

    my_error_mod.InputAttributeError = InputAttributeError

    retry_mod = ModuleType("tasks.base.retry")
    retry_mod.retry = lambda *_args, **_kwargs: True
    retry_mod.check_times = lambda *_args, **_kwargs: False

    monkeypatch.setitem(sys.modules, "module.automation", automation_mod)
    monkeypatch.setitem(sys.modules, "module.config", config_mod)
    monkeypatch.setitem(sys.modules, "module.logger", logger_mod)
    monkeypatch.setitem(sys.modules, "module.my_error.my_error", my_error_mod)
    monkeypatch.setitem(sys.modules, "tasks.base.retry", retry_mod)
    # Re-importing by name also overwrites tasks.mirror.search_road on
    # the parent package. Keep this stubbed module local to the test.
    spec = importlib.util.spec_from_file_location("road_replay", REPO_ROOT / "tasks/mirror/search_road.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "sleep", lambda _sec: None)

    # 兜底路径延迟导入 utils.image_utils；用桩替换模板加载，避免依赖 CWD 与主题状态。
    def fake_load_image(image_path, resize=True, return_path=False):
        img = cv2.imread(str(ROAD_TEMPLATE_DIR / Path(image_path).name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        if resize:
            img = cv2.resize(img, None, fx=_SCALE, fy=_SCALE, interpolation=cv2.INTER_AREA)
        return img

    image_utils_mod = ModuleType("utils.image_utils")
    image_utils_mod.ImageUtils = SimpleNamespace(load_image=staticmethod(fake_load_image))
    monkeypatch.setitem(sys.modules, "utils.image_utils", image_utils_mod)
    return mod, fake_auto


def test_identify_road_falls_back_to_grayscale_match_on_stuck_frame(monkeypatch) -> None:
    """卡死帧上 aggressive 返回空时，兜底匹配必须找回 bus→shop 的中路连线。"""
    mod, fake_auto = _load_search_road(monkeypatch)

    connections = mod.identify_road(BUS, [[("shop", SHOP)]], mod.Row.MID, reuse_frame=True)

    assert connections, "卡死帧 identify_road 不得为空（第 1 层空转根因）"
    column, source, target = connections[0]
    assert (column, source, target) == (1, mod.Row.MID, mod.Row.MID)
    # 兜底确实走了 aggressive 失败后的灰度路径。
    assert fake_auto.aggressive_calls, "应先尝试 aggressive 匹配"
    assert any("mid.png" in call[0] for call in fake_auto.aggressive_calls)


def test_plan_keyboard_step_returns_direction_on_stuck_frame(monkeypatch) -> None:
    """卡死帧经 plan_keyboard_step 必须产出方向 M，而不是 None 触发盲按。"""
    mod, fake_auto = _load_search_road(monkeypatch)
    monkeypatch.setattr(
        mod,
        "identify_nodes",
        lambda bus_x, *, frame=None: [("shop", SHOP)],
    )
    advisor = SimpleNamespace(is_enabled=True, decision_ledger=None)

    assert mod.plan_keyboard_step(advisor, 1) == "M"
    assert fake_auto.aggressive_calls


def test_identify_road_returns_empty_on_frame_without_roads(monkeypatch) -> None:
    """无连线区域即使兜底也不得凭空造出连线。"""
    mod, _fake_auto = _load_search_road(monkeypatch)

    connections = mod.identify_road(EMPTY_BUS, [[("shop", EMPTY_TARGET)]], mod.Row.MID, reuse_frame=True)

    assert connections == []


def test_feature_matching_guards_missing_descriptors_and_noncontiguous_inputs() -> None:
    """描述符缺失/行数不足直接判负；非连续输入不再触发 FLANN buildIndex_ 异常。"""
    from utils.image_utils import ImageUtils

    blank = np.zeros((160, 160), np.uint8)
    tiny = np.zeros((8, 8), np.uint8)
    assert ImageUtils.feature_matching(tiny, blank) == (False, 0)

    base = np.random.default_rng(7).integers(0, 255, (240, 320), dtype=np.uint8)
    view = base[::2, ::2]  # 非连续视图
    assert not view.flags["C_CONTIGUOUS"]
    result = ImageUtils.feature_matching(view, base[10:130, 20:220])
    assert isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], bool)