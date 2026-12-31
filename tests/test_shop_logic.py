from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw


def _make_shelf_img(*, draw_arrow: bool, fill: int = 20) -> Image.Image:
    """Create a 1000x500 synthetic shop screenshot with optional beige down-arrow in ROI."""
    arr = np.full((500, 1000, 3), fill, dtype=np.uint8)
    if draw_arrow:
        # ROI is (0.650*W, 0.690*H, 0.686*W, 0.732*H) -> x=650..686, y=345..366
        arr[347:364, 654:682] = [235, 200, 145]
    return Image.fromarray(arr)


def _load_in_shop(monkeypatch, *, not_skip_whitegossypium: bool = False):
    """Import tasks.mirror.in_shop with isolated stubs."""
    clicks: list[tuple] = []
    elem_clicks: list[str] = []
    scrolls: list[int] = []
    swipes: list[tuple] = []

    class FakeAuto:
        def __init__(self) -> None:
            self.model = "clam"
            self.screenshot = _make_shelf_img(draw_arrow=False)
            self.screenshots_queue: list[Image.Image] = []
            self.find_map: dict[str, list[object]] = {}
            self.click_map: dict[str, list[bool]] = {}
            self.ocr_texts: list[str] = []
            self.lang_texts: list[str] = []

        def take_screenshot(self, **_kwargs):
            if self.screenshots_queue:
                self.screenshot = self.screenshots_queue.pop(0)
            return self.screenshot

        def sleep(self, _sec: float) -> None:
            return None

        def mouse_to_blank(self, *_args, **_kwargs) -> None:
            return None

        def mouse_click_blank(self, *_args, **_kwargs) -> bool:
            return True

        def mouse_scroll_at(self, x, y, direction=-3) -> bool:
            self.wheel_position = (x, y)
            return self.mouse_scroll(direction)

        def mouse_click(self, x, y, *_args, **_kwargs) -> bool:
            clicks.append((x, y))
            return True

        def mouse_action_with_pos(self, pos, *_args, **_kwargs) -> bool:
            clicks.append(tuple(pos))
            return True

        def key_press(self, *_args, **_kwargs) -> None:
            return None

        def mouse_scroll(self, direction: int = -3) -> bool:
            scrolls.append(direction)
            return True

        def mouse_swipe_for_scroll(self, x, y, duration=0.3, dx=0, dy=0) -> None:
            swipes.append((x, y, duration, dx, dy))

        def mouse_drag(self, *_args, **_kwargs) -> None:
            return None

        def find_element(self, path: str, **_kwargs):
            if kwargs_ts := _kwargs.get("take_screenshot"):
                if kwargs_ts:
                    self.take_screenshot()
            seq = self.find_map.get(path)
            if isinstance(seq, list) and seq:
                val = seq.pop(0) if len(seq) > 1 else seq[0]
                return val
            return None

        def click_element(self, path: str, **kwargs) -> bool:
            if kwargs.get("take_screenshot"):
                self.take_screenshot()
            elem_clicks.append(path)
            seq = self.click_map.get(path)
            if isinstance(seq, list) and seq:
                return bool(seq.pop(0) if len(seq) > 1 else seq[0])
            return False

        def get_text_from_screenshot(self, *_args, **_kwargs):
            return list(self.ocr_texts)

        def find_language_text(self, cn, en=None, **_kwargs) -> bool:
            joined = " ".join(self.lang_texts).lower()
            candidates = list(cn if isinstance(cn, (list, tuple)) else [cn])
            if en:
                candidates.extend(en if isinstance(en, (list, tuple)) else [en])
            return any(str(tok).lower() in joined for tok in candidates)

    fake_auto = FakeAuto()

    automation_mod = ModuleType("module.automation")
    automation_mod.__path__ = ["module/automation"]
    automation_mod.auto = fake_auto

    screenshot_mod = ModuleType("module.automation.screenshot")
    screenshot_mod.ScreenShot = SimpleNamespace(
        take_screenshot=staticmethod(lambda gray=False: fake_auto.screenshot),
        take_screenshot_x11=staticmethod(lambda gray=False: fake_auto.screenshot),
    )

    class FakeTeamSetting:
        pass

    config_mod = ModuleType("module.config")
    config_mod.TeamSetting = FakeTeamSetting
    config_mod.cfg = SimpleNamespace(
        set_win_size=1440,
        mouse_action_interval=0.05,
        not_skip_whitegossypium=not_skip_whitegossypium,
    )

    logger_mod = ModuleType("module.logger")
    logger_mod.log = SimpleNamespace(
        debug=lambda *_a, **_kw: None,
        info=lambda *_a, **_kw: None,
        warning=lambda *_a, **_kw: None,
        error=lambda *_a, **_kw: None,
    )

    my_error_mod = ModuleType("module.my_error.my_error")

    class InputAttributeError(Exception):
        pass

    my_error_mod.InputAttributeError = InputAttributeError

    ocr_mod = ModuleType("module.ocr")
    ocr_mod.ocr = SimpleNamespace(run=lambda *_a, **_kw: SimpleNamespace(txts=[]))

    tasks_mod = ModuleType("tasks")
    tasks_mod.__path__ = ["tasks"]
    tasks_mod.all_systems = {0: "burn", 1: "bleed", 2: "tremor"}
    tasks_mod.system_cn_zh = {"burn": "烧伤", "bleed": "流血", "tremor": "震颤"}
    tasks_mod.all_sinners_name = [f"S{i}" for i in range(12)]
    tasks_mod.all_sinners_name_zh = [f"罪人{i}" for i in range(12)]

    back_mod = ModuleType("tasks.base.back_init_menu")
    back_mod.back_init_menu = lambda: None

    retry_mod = ModuleType("tasks.base.retry")
    retry_mod.retry = lambda *_a, **_kw: True

    mirror_pkg = ModuleType("tasks.mirror")
    mirror_pkg.__path__ = ["tasks/mirror"]
    mirror_pkg.fusion_result = []
    mirror_pkg.must_be_abandoned = []
    mirror_pkg.must_purchase = ["mirror/shop/must_buy_1.png"]

    img_utils_mod = ModuleType("utils.image_utils")
    img_utils_mod.ImageUtils = SimpleNamespace()

    for name, mod in [
        ("module.automation", automation_mod),
        ("module.automation.screenshot", screenshot_mod),
        ("module.config", config_mod),
        ("module.logger", logger_mod),
        ("module.my_error.my_error", my_error_mod),
        ("module.ocr", ocr_mod),
        ("tasks", tasks_mod),
        ("tasks.base.back_init_menu", back_mod),
        ("tasks.base.retry", retry_mod),
        ("tasks.mirror", mirror_pkg),
        ("utils.image_utils", img_utils_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    # Restore an initially absent module too. A normal import would otherwise
    # leave the stubbed three-system shop cached for subsequent replay tests.
    path = Path(__file__).resolve().parents[1] / "tasks/mirror/in_shop.py"
    spec = importlib.util.spec_from_file_location("tasks.mirror.in_shop", path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    team_setting = SimpleNamespace(
        team_system=0,
        sinner_order=list(range(1, 13)),
        shop_sell_list=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        shop_strategy=1,
        do_not_heal=False,
        do_not_buy=False,
        do_not_fuse=False,
        do_not_sell=False,
        do_not_enhance=False,
        aggressive_save_systems=False,
        only_aggressive_fuse=False,
        do_not_system_fuse=False,
        only_system_fuse=False,
        shopping_strategy=False,
        shopping_strategy_select=0,
        second_system=True,
        second_system_select=1,
        second_system_setting=0,
        second_system_action=[1, 1, 1, 1],
        skill_replacement=True,
        skill_replacement_select=2,
        skill_replacement_mode=0,
        after_level_IV=True,
        after_level_IV_select=2,
        max_keyword_refresh=0,
        max_normal_refresh=0,
        ignore_shop=[0, 0, 0, 0, 0],
        aggressive_also_enhance=False,
    )
    shop = mod.Shop(team_setting)
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 500)
    return mod, shop, fake_auto, clicks, elem_clicks, scrolls


def test_infinity_enhance_balance_uses_correct_header_or_declines(monkeypatch):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    auto.screenshot = Image.new("L", (2560, 1440))
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(2220, 311)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(1609, 1171)]
    actual = mod.Shop._get_cost.__get__(shop, mod.Shop)
    seen = []
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: (seen.append(box), ["6168"])[1])
    assert actual() == 6168 and seen == [(2016, 151, 2231, 257)]
    for raw in (["6168", "7"], ["??"], []):
        monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: raw)
        assert actual() == -1
    monkeypatch.setattr(shop, "_get_cost", actual)
    monkeypatch.setattr(mod, "_is_region_enabled_bright", lambda *a, **kw: True)
    assert shop.ego_gift_to_power_up() is False
    assert not clicks


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("case", ["ring", "top_only", "bottom_only", "solid", "outside", "with_arrow"])
def test_upgrade_ignores_only_enclosed_currency_spokes(monkeypatch, height, case):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    s = height / 1440
    pixels = np.full((1440, 2560), 22, dtype=np.uint8)
    x = 2074 if case == "outside" else 1980
    # The wide, flat spoke is not a separator. Both rims must cover its entire width.
    pixels[201:210, x:x+16] = 230
    if case != "bottom_only":
        pixels[171:176, x-3:x+19] = 230
    if case != "top_only":
        pixels[235:240, x-3:x+19] = 230
    if case == "solid":
        pixels[166:181, x-3:x+19] = 230
    if case == "with_arrow":
        for y in range(-9, 10):
            pixels[205+y, 2074:2092-2*abs(y)] = 221
    auto.screenshot = Image.fromarray(pixels).resize((round(2560*s), height))
    calls = []

    def read(box):
        calls.append(box)
        if case == "with_arrow":
            if box[0] == round(1830*s):
                return ["715", "663"]
            return ["715"] if box[2] < 2080*s else ["663"]
        return ["715"]

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    if case == "ring":
        assert mod._upgrade_header(auto.screenshot) == (715, None)
        assert len(calls) == 1
    elif case == "with_arrow":
        assert mod._upgrade_header(auto.screenshot) == (715, 52)
        assert len(calls) == 3
    else:
        assert mod._upgrade_header(auto.screenshot) == (-1, None)
        assert not calls


@pytest.mark.parametrize("height", [1440, 1080, 720])
def test_selected_upgrade_checks_both_sides_of_the_arrow(monkeypatch, height):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    s = height / 1440
    frame = np.full((1440, 2560), 23, dtype=np.uint8)
    for y in range(-9, 10):
        frame[205 + y, 2074:2092 - 2 * abs(y)] = 221
    auto.screenshot = Image.fromarray(frame).resize((round(2560 * s), height))
    for amounts, left, right, expected in [
        (["3506", "3454"], ["3506"], ["3454"], (3506, 52)),
        (["3506", "3436"], ["3506"], ["3436"], (3506, 70)),
        (["06", "3454"], ["3506"], ["3454"], (-1, None)),
        (["3506", "3454"], ["3506"], ["3451"], (-1, None)),
        (["3506", "3454"], [], ["3454"], (-1, None)),
        (["3506", "3454"], ["3506", "7"], ["3454"], (-1, None)),
        (["3506", "3506"], ["3506"], ["3506"], (-1, None)),
        (["3436", "3506"], ["3436"], ["3506"], (-1, None)),
        (["3506", "454"], ["3506"], ["454"], (-1, None)),
        (["3454"], ["3506"], ["3454"], (-1, None)),
    ]:
        def read(box):
            if box[0] == round(1830 * s):
                return amounts
            return left if box[2] < 2080 * s else right

        monkeypatch.setattr(auto, "get_text_from_screenshot", read)
        assert mod._upgrade_header(auto.screenshot) == expected


def test_upgrade_arrow_ocr_noise_only_retries_the_read_and_checks_each_side(monkeypatch):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    for y in range(-9, 10):
        pixels[205 + y, 2074:2092 - 2 * abs(y)] = 221
    auto.screenshot = Image.fromarray(pixels)
    answers = {1830: ["3427-", "3343", "?"], 1918: ["3427"], 2098: ["3343"]}
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: answers[box[0]])

    def read(strip):
        assert strip.size == (322, 90)
        assert np.asarray(strip).max() == 24
        return SimpleNamespace(txts=["3427", "3343"])

    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod._upgrade_header(auto.screenshot) == (3427, 84)
    assert np.asarray(auto.screenshot).max() == 221
    answers[1918] = ["3421"]
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    answers[1830] = ["3427", "3343", "3"]
    monkeypatch.setattr(mod.ocr, "run", lambda _: pytest.fail("ambiguous numeric values"))
    assert mod._upgrade_header(auto.screenshot) == (-1, None)


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("wide", [False, True])
def test_three_digit_upgrade_excludes_icon_without_discarding_a_digit(monkeypatch, height, wide):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    shift = 9 if wide else 0
    pixels[174:236, 1894 - shift:1965 - shift] = 205
    pixels[180:230, 1982 - shift:1995] = 110
    pixels[180:230, 2004:2025] = 110
    pixels[180:230, 2034:2055] = 110
    for y in range(-9, 10):
        pixels[205 + y, 2074:2092 - 2 * abs(y)] = 221
    scale = height / 1440
    size = (round(2560 * scale), height)
    auto.screenshot = Image.fromarray(pixels).resize(size)
    pair = ["256", "106"] if wide else ["190", "140"]
    whole = ["?", *pair, "1"]
    balance, preview = pair[:1], pair[1:]
    expected = (256, 150) if wide else (190, 50)
    arrow_box = np.array([[2067, 185], [2099, 185], [2099, 225], [2067, 225]]) * scale
    arrow_box -= [round(1830 * scale), round(151 * scale)]

    def read(box):
        if box[0] == round(1830 * scale):
            return whole
        if box[2] < 2080 * scale:
            assert abs(box[0] - (1970 - shift) * scale) <= 2
            return balance
        return preview

    def masked(strip):
        if strip.width > 400 * scale:
            return SimpleNamespace(txts=whole, boxes=[arrow_box] * len(whole))
        assert abs(strip.width - (270 + shift) * scale) <= 2
        assert np.asarray(strip).max() < 145
        return SimpleNamespace(txts=pair)

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    monkeypatch.setattr(mod.ocr, "run", masked)
    assert mod._upgrade_header(auto.screenshot) == expected
    # The 878 -> 818 separator was read as a trailing question mark.
    # A second question mark can come from the coin at lower resolution.
    whole[-1] = "?"
    assert mod._upgrade_header(auto.screenshot) == expected
    whole.remove("?")
    assert mod._upgrade_header(auto.screenshot) == expected
    arrow_box[:, 0] += 32 * scale
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    whole[-1] = "1"
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    arrow_box[:, 0] -= 32 * scale
    assert mod._upgrade_header(auto.screenshot) == expected
    whole[-1] = "7"
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    whole.insert(0, "?")
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    whole.pop(0)
    whole.pop()
    whole[0] += "#"
    assert mod._upgrade_header(auto.screenshot) == expected
    whole[:] = ["?", pair[0] + "-", pair[1]]
    assert mod._upgrade_header(auto.screenshot) == expected
    whole[1] = "344-"
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    whole[1] = pair[0] + "-"
    balance[:] = ["hhE"]
    native = SimpleNamespace(txts=pair[:1], scores=(.995,))

    def normalize(image):
        if image.height == 106 and image.width < 120:
            return native
        return masked(image)

    monkeypatch.setattr(mod.ocr, "run", normalize)
    assert mod._upgrade_header(auto.screenshot) == (expected if scale < 1 else (-1, None))
    native.scores = (.96,)
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    native.scores = (.995,)
    native.txts = ["344"]
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    native.txts = pair[:1]
    balance[:] = ["344"]
    assert mod._upgrade_header(auto.screenshot) == (-1, None)
    balance[:] = pair[:1]
    whole[:] = ["?", *pair]
    assert mod._upgrade_header(auto.screenshot) == expected
    for field in (balance, preview, pair, whole):
        old = field[-1]
        field[-1] = "150"
        assert mod._upgrade_header(auto.screenshot) == (-1, None)
        field[-1] = old

    pixels[180:230, 1969 - shift:1976 - shift] = 110
    auto.screenshot = Image.fromarray(pixels).resize(size)
    monkeypatch.setattr(mod.ocr, "run", lambda _: pytest.fail("no clear gap before digits"))
    assert mod._upgrade_header(auto.screenshot) == (-1, None)


@pytest.mark.parametrize(("height", "whole", "artifact"), [
    (1440, ["182", "98", "?"], "米"),
    (1080, ["182", "98"], "?"),
    (720, ["?", "182", "98", "?"], "?"),
])
def test_upgrade_coin_before_three_digits_with_two_digit_preview(monkeypatch, height, whole, artifact):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    scale = height / 1440
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    pixels[172:239, 1904:1976] = 210
    for left, right in ((1991, 2006), (2013, 2036), (2043, 2067)):
        pixels[180:230, left:right] = 110
    for y in range(-9, 10):
        pixels[205 + y, 2084:2102 - 2 * abs(y)] = 220
    size = (round(2560 * scale), height)
    auto.screenshot = Image.fromarray(pixels).resize(size)
    left, right, raw, masked = ["182"], ["98"], [artifact, "182"], ["182", "98"]

    def read(box):
        x = box[0] / scale
        if abs(x - 1830) < 2:
            return whole
        if abs(x - 1928) < 2:
            return raw
        if abs(x - 1981) < 3:
            return left
        assert abs(x - 2108) < 3
        return right

    def read_mask(strip):
        assert abs(strip.width / scale - 259) < 3
        assert np.asarray(strip).max() < 145
        return SimpleNamespace(txts=masked)

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    monkeypatch.setattr(mod.ocr, "run", read_mask)
    assert mod._upgrade_header(auto.screenshot) == (182, 84)
    for values in (left, right, masked, raw):
        saved = values[-1]
        values[-1] = "183"
        assert mod._upgrade_header(auto.screenshot) == (-1, None)
        values[-1] = saved
    pixels[180:230, 1980:1987] = 110
    auto.screenshot = Image.fromarray(pixels).resize(size)
    assert mod._upgrade_header(auto.screenshot) == (-1, None)


def test_clean_upgrade_pair_reads_left_once_and_never_trims_numeric_conflicts(monkeypatch):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    for y in range(-9, 10):
        pixels[205 + y, 2084:2102 - 2 * abs(y)] = 220
    auto.screenshot = Image.fromarray(pixels)
    seen = []
    answers = {1830: ["190", "90"], 1928: ["190"], 2108: ["90"]}
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: seen.append(box[0]) or answers[box[0]])
    monkeypatch.setattr(mod.ocr, "run", lambda _: pytest.fail("unexpected masked read"))
    assert mod._upgrade_header(auto.screenshot) == (190, 100)
    assert seen == [1830, 1928, 2108]
    answers[1928] = ["1", "190"]
    assert mod._upgrade_header(auto.screenshot) == (-1, None)


@pytest.mark.parametrize("texts,boxes", [
    (["196", "121", "1"], None),
    (["196", "121", "1"], np.zeros((2, 4, 2))),
    (["196", "121", "1"], np.full((3, 4, 2), np.nan)),
    (["196", "127", "1"], np.zeros((3, 4, 2))),
])
def test_upgrade_extra_digit_requires_matching_box_evidence(monkeypatch, texts, boxes):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    for y in range(-9, 10):
        pixels[205 + y, 2079:2097 - 2 * abs(y)] = 221
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda _: ["196", "121", "1"])
    monkeypatch.setattr(mod.ocr, "run", lambda _: SimpleNamespace(txts=texts, boxes=boxes))
    assert mod._upgrade_header(Image.fromarray(pixels)) == (-1, None)


@pytest.mark.parametrize("pair,balance,expected", [
    (["2973", "2903"], [], (2973, 70)),
    (["2973", "2903"], ["2971"], (-1, None)),
    (["2973", "2889"], [], (-1, None)),
    (["2978", "2903"], [], (-1, None)),
    (["2903"], [], (-1, None)),
])
def test_dim_upgrade_only_recovers_missing_fields(monkeypatch, pair, balance, expected):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    pixels = np.full((1440, 2560), 24, dtype=np.uint8)
    for y in range(-9, 10):
        pixels[205 + y, 2074:2092 - 2 * abs(y)] = 221
    auto.screenshot = Image.fromarray(pixels)
    answers = {1830: ["2973", "2903", "?"], 1918: balance, 1903: ["2973"], 2098: ["2903"]}
    seen = []
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: (seen.append(box[0]), answers[box[0]])[1])
    readings = iter([["2903"], pair])
    monkeypatch.setattr(mod.ocr, "run", lambda strip: SimpleNamespace(txts=next(readings)))
    assert mod._upgrade_header(auto.screenshot) == expected
    if balance:
        assert 1903 not in seen


@pytest.mark.parametrize("scale", [1, .75, .5])
def test_purchase_name_uses_only_the_plate_below_the_item(monkeypatch, scale):
    mod, *_ = _load_in_shop(monkeypatch)
    frame = Image.new("L", (round(2560 * scale), round(1440 * scale)))
    box = tuple(round(n * scale) for n in (680, 723, 1011, 871))
    frame.paste(180, box)
    button = (1507 * scale, 968 * scale)
    monkeypatch.setattr(mod, "_gift_names", lambda: {"荆棘套索", "仿造发电机"})
    for result, expected in [(["荆棘套索"], "荆棘套索"), (["曾加3级破裂强度并对其放"], ""),
                             (["荆棘套索", "仿造发电机"], ""), ([], "")]:
        def read(plate):
            assert plate.getextrema() == (180, 180)
            return SimpleNamespace(txts=result)

        monkeypatch.setattr(mod.ocr, "run", read)
        assert mod._purchase_title(frame, button) == expected
    monkeypatch.setattr(mod.ocr, "run", lambda _: pytest.fail("wrong page"))
    for pos in (None, (1204 * scale, 1063 * scale)):
        assert not mod._purchase_title(frame, pos)


@pytest.mark.parametrize("state", ["fresh", "lost", "unchanged", "receipt_only"])
def test_purchase_uses_fresh_post_receipt_shelf_before_recording_item(monkeypatch, tmp_path, state):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 700)
    purchase = "mirror/shop/purchase_assets.png"
    receipt = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    auto.find_map["mirror/shop/must_buy_1.png"] = [(510, 300)]
    auto.find_map[purchase] = [(1507, 968)]
    auto.click_map[purchase] = auto.click_map[receipt] = [True]
    shelf, overlay = (_make_shelf_img(draw_arrow=False, fill=c) for c in (200, 40))
    acquired = []
    shop.expert_advisor.record_acquired_gift = lambda name, source: acquired.append((name, source))
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "" if state == "receipt_only" else "仿造发电机")
    monkeypatch.setattr(mod, "_fusion_receipt_name", lambda shot: "绿色鞘翅" if shot is overlay else "")
    misses = []

    def take(**kwargs):
        if receipt in actions and state == "lost":
            misses.append(1)
            assert len(misses) <= 2, "do not wait indefinitely for a missing shelf"
            return None
        auto.screenshot = overlay if purchase in actions and receipt not in actions else shelf
        return auto.screenshot

    def cost(**kwargs):
        assert auto.screenshot is shelf
        return 700 if receipt not in actions or state == "unchanged" else 446

    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(shop, "_get_cost", cost)
    shop.buy_gifts()
    assert actions.count(purchase) == 1
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    if state in ("lost", "unchanged"):
        assert visit["unconfirmed"] == 1 and not acquired
    else:
        assert visit["purchase"] == {"count": 1, "spent": 254}
        assert acquired == [("绿色鞘翅" if state == "receipt_only" else "仿造发电机", "shop")]


@pytest.mark.parametrize("title,system,allow_white,blocked", [
    ("赤红纠缠的蜘蛛巢", "charge", True, True),
    ("白棉花", "bleed", False, True),
    ("白棉花++", "bleed", True, False),
    ("白棉花", "charge", False, False),
    ("红染棉花", "bleed", False, False),
    ("被扣留的颂歌", "bleed", False, False),
    ("1B型八角螺栓", "charge", False, False),
])
def test_purchase_filter_reads_one_verified_nameplate(monkeypatch, title, system, allow_white, blocked):
    mod, _, auto, *_ = _load_in_shop(monkeypatch, not_skip_whitegossypium=allow_white)
    auto.screenshot = Image.new("L", (2560, 1440))
    crops = []

    def read(plate):
        crops.append(plate.size)
        return SimpleNamespace(txts=[title], scores=[.995])

    monkeypatch.setattr(mod.ocr, "run", read)
    monkeypatch.setattr(auto, "find_language_text", lambda *a, **kw: pytest.fail("unexpected full frame OCR"))
    assert mod._blocked_purchase(system, button=(1507, 968)) is blocked
    assert crops == [(331, 148)]


@pytest.mark.parametrize("texts,scores,button", [
    (["护腕"], [.79], (1507, 968)), (["护腕"], [float("nan")], (1507, 968)),
    (["护腕"], [], (1507, 968)), (["护腕"], [.99], (1550, 1200)),
    (["护腕", "白棉花"], [.99, .99], (1507, 968)),
    (["物理屏蔽"], [.99], (1507, 968)), (["Wrist Guards"], [.99], (1507, 968)),
    ([], [], (1507, 968)), (["护腕"], [.99], None),
])
def test_purchase_filter_retains_full_check_when_ambiguous(monkeypatch, texts, scores, button):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = Image.new("L", (2560, 1440))
    monkeypatch.setattr(mod.ocr, "run", lambda image: SimpleNamespace(txts=texts, scores=scores))
    seen = []

    def scan(zh, en, *, all_text):
        assert all_text
        seen.append((zh, en))
        return zh == "白棉花"

    monkeypatch.setattr(auto, "find_language_text", scan)
    assert mod._blocked_purchase("bleed", button=button)
    assert seen == [("赤红纠缠", ["crimson", "entangled"]), ("白棉花", ["white", "gossypium"])]


@pytest.mark.parametrize("case", ["whole", "missing", "reserve", "filter", "sold", "faint", "broken", "other"])
def test_noir_keyword_opens_one_verified_card_not_the_badge(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 1944)
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system_setting = 1
    shop.expert_advisor.owned_gifts = []
    shelf = Image.new("L", (2560, 1440))
    draw = ImageDraw.Draw(shelf)
    draw.rectangle((1166, 770, 1329, 914), outline=58 if case == "faint" else 142, width=3)
    if case == "broken":
        draw.rectangle((1160, 800, 1171, 895), fill=0)
    badge = (1295, 885) if case != "other" else (1395, 885)
    auto.find_map["mirror/shop/enhance_gifts/shop_slash.png"] = [[badge]]
    purchase = "mirror/shop/purchase_assets.png"
    auto.find_map[purchase] = [None] if case == "missing" else [(1507, 968)]
    auto.click_map[purchase] = [True]
    panel = Image.new("L", shelf.size, 25)
    def take(**kw):
        auto.screenshot = panel if clicks and purchase not in buttons and case != "missing" else shelf
        return auto.screenshot

    logs, dismissed = [], []
    monkeypatch.setattr(mod.log, "info", logs.append)
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(auto, "mouse_click_blank", lambda **kw: dismissed.append(kw))
    monkeypatch.setattr(auto, "mouse_action_with_pos", lambda p, **kw: clicks.append((p, kw.get("offset"))))
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1841 if purchase in buttons else 1944)
    monkeypatch.setattr(mod, "_is_shop_slot_purchased", lambda *a: case == "sold")
    monkeypatch.setattr(mod, "_blocked_purchase", lambda *a, **kw: case == "filter")
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: case == "reserve")
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "磨损的砥石")
    shop.buy_gifts()
    visit = book.floors[1]["shops"][0]
    if case == "sold":
        assert not clicks and not visit["debits"]
        return
    expected = (badge, True) if case in ("faint", "broken", "other") else ((1248, 842), False)
    assert clicks == [expected]
    bought = case not in ("missing", "reserve", "filter")
    assert buttons.count(purchase) == len(visit["debits"]) == int(bought)
    if case == "missing":
        assert not dismissed and visit["missing_panel"]["candidate"] == list(badge)
    if case in ("reserve", "filter"):
        assert dismissed == [dict(times=1)]
        reason = "预算" if case == "reserve" else "禁购"
        assert any(reason in line and "1944" in line for line in logs)


@pytest.mark.parametrize("state", ["verified", "missing", "delayed", "blocked", "over_budget"])
def test_tracked_shop_shares_only_filter_and_quote_frame(monkeypatch, tmp_path, state):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 740)
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.max_keyword_refresh = shop.max_normal_refresh = 0
    purchase = "mirror/shop/purchase_assets.png"
    auto.find_map["mirror/shop/must_buy_1.png"] = [(610, 300)]
    auto.click_map[purchase] = [True]
    pos = (1507, 968)
    auto.find_map[purchase] = {"missing": [None], "delayed": [None, pos]}.get(state, [pos])
    frames, views = [], []

    def take(**kwargs):
        auto.screenshot = Image.new("L", (2560, 1440))
        if clicks and purchase not in actions:
            frames.append(auto.screenshot)
        return auto.screenshot

    def read_title(frame, button, *, minimum_score=0):
        views.append(("filter" if minimum_score else "bought", frame))
        return "白棉花" if state == "blocked" else "护腕"

    def unaffordable(frame, *args, **kwargs):
        views.append(("price", frame))
        return state == "over_budget"

    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(mod, "_purchase_title", read_title)
    monkeypatch.setattr(mod, "_is_button_unaffordable", unaffordable)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 740 if purchase not in actions else 90)
    shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert ("missing_panel" in visit) == (state == "missing")
    if state in ("verified", "delayed"):
        assert actions.count(purchase) == 1
        assert len(frames) == (3 if state == "delayed" else 2)
        assert [label for label, _ in views] == ["filter", "price", "bought"]
        assert views[0][1] is views[1][1] and views[2][1] is not views[0][1]
    else:
        assert purchase not in actions
        if state == "missing":
            assert not views and len(frames) == 2
            assert visit["missing_panel"]["before"] == 740
            assert visit["missing_panel"]["candidate"] == [610, 300]
            assert visit["missing_panel"]["source"] == "priority"
            assert not visit["purchase"]["count"] and not visit["unconfirmed"]


@pytest.mark.parametrize("scale", [1, .75, .5])
@pytest.mark.parametrize("kind", ["keyword", "tier"])
def test_missing_purchase_panel_uses_only_existing_frames_and_never_claims_a_debit(
    tmp_path, monkeypatch, kind, scale,
):
    from scripts.ops.mirror_report import review_cycle

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 230)
    shop.fuse_aggressive_switch = kind == "tier"
    shop.system = "bleed"
    slot = (round(1208 * scale), round(497 * scale))
    name = "level_IV_to_buy" if kind == "tier" else "enhance_gifts/shop_bleed"
    auto.find_map[f"mirror/shop/{name}.png"] = [[slot]]
    shots = []

    def take(**kwargs):
        value = 40 + len(shots) if clicks else 20
        if clicks:
            shots.append(value)
        auto.screenshot = Image.new("L", (round(2560 * scale), round(1440 * scale)), value)
        return auto.screenshot

    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 230)
    shop.buy_gifts()
    assert clicks == [slot] and shots == [40, 41]
    assert not any("purchase_assets" in a or "refresh" in a for a in actions)
    book.record(1, "shop_close", amount=80)
    result = review_cycle(tmp_path, dict(mode="farm_hard", outcome="completed"))
    visit = result["decisions"][0]["shops"][0]
    assert result["shop_discrepancies"] == [{"floor": 1, "visit": 1, "delta": -150}]
    assert result["unconfirmed_debits"] == 0 and visit["purchase"] == {"count": 0, "spent": 0}
    assert any("购买页" in msg for msg in result["review"])
    info = visit["missing_panel"]
    assert info["source"] == kind and info["candidate"] == list(slot)
    assert info["before"] == 230
    assert set(info["images"]) == {"shelf", "first", "second"}
    for key, level in zip(("shelf", "first", "second"), (20, 40, 41)):
        with Image.open(tmp_path / info["images"][key]) as im:
            assert im.getextrema() == (level, level)
            assert im.width < round(2560 * scale) and im.height < round(1440 * scale)


def test_missing_purchase_panel_preserves_old_files_and_does_not_leak_across_visits(tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    book = DecisionLedger(tmp_path)
    old = tmp_path / "shelf_f5_visit1_first.png"
    old.write_bytes(b"old")
    frame = Image.new("L", (1280, 720))
    book.record(5, "shop_open", amount=230)
    book.record(5, "missing_panel", before=-1, candidate=(120, 340), source="tier",
                shelf=None, first=frame, second=frame)
    book.record(5, "shop_close", amount=80)
    book.record(5, "shop_open", amount=80)
    first, second = compact_decisions(tmp_path, all_floors=True)[0]["shops"]
    assert old.read_bytes() == b"old" and not first["missing_panel"]["images"]
    assert first["missing_panel"]["before"] is None
    assert "missing_panel" not in second


@pytest.mark.parametrize("lost_panel,remaining", [(True, 3454), (False, 3455), (False, 3506)])
def test_upgrade_without_corresponding_debit_never_repeats(monkeypatch, tmp_path, lost_panel, remaining):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 3506)
    shop.endless_rich_shop = True
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610, 115), None if lost_panel else (610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(650, 410), None]
    headers = iter([(3506, 52), (remaining, 104)])
    monkeypatch.setattr(mod, "_upgrade_header", lambda shot: next(headers))
    monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: pytest.fail("no shelf fallback"))
    assert shop.ego_gift_to_power_up() is False
    assert clicks == [(300, 350), (650, 410)]
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1 and visit["enhance"]["count"] == 0
    assert visit["unconfirmed_actions"][0]["quote"] == 52


@pytest.mark.parametrize("state", [
    "late", "unchanged", "conflict", "missing", "modal", "lost", "stale", "no_frame", "preview",
])
def test_delayed_upgrade_reads_once_without_repeating_input(monkeypatch, tmp_path, state):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 852)
    shop.endless_rich_shop = True
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    sort, confirm = (610, 115), (650, 410)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [sort, sort, None if state == "lost" else sort]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [confirm, None, confirm if state == "modal" else None]
    selected = iter([False, True])
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: next(selected))
    observed, captures = [], []

    def capture(**kw):
        captures.append(len(observed))
        if len(observed) == 2 and state == "no_frame":
            return None
        if state != "stale":
            auto.screenshot = auto.screenshot.copy()
        return auto.screenshot

    def header(shot):
        observed.append(shot)
        if len(observed) == 1:
            return 852, 35
        if len(observed) == 2:
            return {"unchanged": (852, 35), "conflict": (818, 70)}.get(state, (-1, None))
        return {"missing": (-1, None), "preview": (852, 35)}.get(state, (817, 70))

    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(mod, "_upgrade_header", header)
    monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: pytest.fail("no shelf fallback"))
    assert shop.ego_gift_to_power_up() is (state == "late")
    assert clicks == [(300, 350), confirm]
    assert captures.count(2) == int(state not in ("unchanged", "conflict"))
    assert len(observed) == (3 if state in ("late", "missing", "preview") else 2)
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["unconfirmed"] == int(state != "late")
    assert visit["enhance"] == ({"count": 1, "spent": 35} if state == "late" else {"count": 0, "spent": 0})
    if state == "late":
        assert not list(tmp_path.glob("*.png"))
    else:
        states = [s["state"] for s in visit["unconfirmed_actions"][0]["upgrade_readings"]]
        assert states[0] == "quote"
        assert states[-1] == {
            "unchanged": "read", "conflict": "read", "missing": "unreadable",
            "modal": "confirm", "lost": "no_panel", "stale": "no_fresh_frame",
            "no_frame": "no_fresh_frame", "preview": "read",
        }[state]


@pytest.mark.parametrize("next_quote", [(817, 70), (852, 35), (817, None), (816, 70)])
def test_second_upgrade_requires_continuous_balance_and_new_quote(monkeypatch, tmp_path, next_quote):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 852)
    shop.endless_rich_shop = True
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    # The second button frame must also be clear before starting a new upgrade.
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(650, 410), None, None, (650, 410), None]
    headers = iter([(852, 35), (817, 70), next_quote, (747, None)])
    monkeypatch.setattr(mod, "_upgrade_header", lambda shot: next(headers))
    both = next_quote == (817, 70)
    assert shop.ego_gift_to_power_up() is both
    assert clicks == [(300, 350), (650, 410)] * (2 if both else 1)
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["unconfirmed"] == 0
    assert visit["enhance"] == ({"count": 2, "spent": 105} if both else {"count": 1, "spent": 35})


def test_infinity_checks_rim_and_uses_center_instead_of_bottom_right_badge(monkeypatch):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system = "bleed"
    image = np.full((1440, 2560), 14, np.uint8)
    for x, y in ((1549, 882), (1916, 882), (2099, 699)):
        tile = image[y - 76:y + 76, x - 76:x + 76]
        tile[6:-6, 6:-6] = 72
        tile[16:-16, 16:-16] = 24
    auto.screenshot = Image.fromarray(image)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(2220, 311)]
    tags = [(1607, 940), (1974, 940), (2157, 757), (2157, 940)]
    auto.find_map["mirror/shop/enhance_gifts/bleed.png"] = [tags]
    assert mod._is_enhance_card_dimmed(auto.screenshot, tags[0], 1)
    assert mod._upgrade_target(auto.screenshot, tags[0], 1) == (1549, 882)
    assert mod._upgrade_target(auto.screenshot, tags[-1], 1) is None
    attempts = []
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: attempts.append(clicks[-1]) or True)
    monkeypatch.setattr(auto, "mouse_scroll", lambda *_: False)
    shop.enhance_gifts()
    assert attempts == [(2099, 699), (1549, 882), (1916, 882)]


def test_infinity_buys_team_before_generic_tiers_and_reserves_enhancement_budget(monkeypatch):
    _mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system = "bleed"
    shop.second_system_select = "slash"
    shop.second_system_setting = 1
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/enhance_gifts/shop_bleed.png"] = [[(540, 320)]]
    auto.find_map["mirror/shop/enhance_gifts/shop_slash.png"] = [[(720, 320)]]
    auto.find_map["mirror/shop/level_IV_to_buy.png"] = [[(920, 320)]]
    auto.click_map["mirror/shop/purchase_assets.png"] = [True]
    costs = iter([2700, 2100, 1500])
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(costs, 1500))
    shop.buy_gifts()
    assert clicks[:2] == [(540, 320), (720, 320)]
    assert (920, 320) not in clicks


@pytest.mark.parametrize("case", ["hollow", "ordinary", "other_system", "must_buy", "unreadable", "same_card"])
def test_hollow_checks_poise_and_sinking_before_spending_on_generic_tiers(monkeypatch, case):
    mod, shop, auto, clicks, actions, scrolls = _load_in_shop(monkeypatch)
    shop.farm_hard = shop.fuse_aggressive_switch = True
    shop.hollow_farm = case != "ordinary"
    shop.system = "poise"
    shop.second_system_select = "sinking" if case != "other_system" else "slash"
    shop.second_system_setting = 1
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    poise, sinking, tier, must = (540, 320), (720, 320), (920, 320), (680, 480)
    if case == "must_buy":
        auto.find_map[mod.must_purchase[0]] = [must]
    auto.find_map["mirror/shop/enhance_gifts/shop_poise.png"] = [[poise]]
    auto.find_map["mirror/shop/enhance_gifts/shop_sinking.png"] = [[sinking]]
    auto.find_map["mirror/shop/level_IV_to_buy.png"] = [[poise if case == "same_card" else tier]]
    auto.click_map["mirror/shop/purchase_assets.png"] = [True]
    reads = iter([500, -1, -1] if case == "unreadable" else [500, 310, 125 if case == "same_card" else 55])
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(reads, 125))
    shop.buy_gifts()
    expected = {"ordinary": [tier, poise], "other_system": [tier, poise], "must_buy": [must, poise],
                "unreadable": [poise]}.get(case, [poise, sinking])
    assert clicks == expected and actions.count("mirror/shop/purchase_assets.png") == len(expected)
    assert not scrolls


@pytest.mark.parametrize("case", [
    "empty", "arrow_lost", "other_frame", "missing_after", "keyword", "normal", "grayscale", "dual", "after_buy",
])
def test_hollow_skips_only_unused_page_and_refresh_checks(monkeypatch, case):
    mod, shop, auto, clicks, actions, scrolls = _load_in_shop(monkeypatch)
    shop.hollow_farm = shop.farm_hard = True
    shop.system, shop.second_system_select, shop.second_system_setting = "poise", "sinking", 1
    if case == "dual":
        shop.hollow_farm = shop.farm_hard = False
        shop.endless_rich_shop = True
        shop.system, shop.second_system_select = "bleed", "charge"
    shop.max_keyword_refresh = int(case == "keyword")
    shop.max_normal_refresh = int(case == "normal")
    reads, frames, retries = [], [], []

    def capture(gray=True):
        frames.append(gray)
        auto.screenshot = _make_shelf_img(draw_arrow=case == "arrow_lost" and len(frames) == 2)
        if case == "grayscale" and len(frames) == 2:
            auto.screenshot = auto.screenshot.convert("L")
        return auto.screenshot

    original_find = auto.find_element
    def find(path, **kw):
        if case == "other_frame" and path.endswith("/shop_sinking.png"):
            auto.screenshot = _make_shelf_img(draw_arrow=False)
        return original_find(path, **kw)

    if case == "after_buy":
        auto.find_map["mirror/shop/enhance_gifts/shop_poise.png"] = [[(540, 320)]]
        auto.click_map["mirror/shop/purchase_assets.png"] = [True]
    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: reads.append(1) or (120 if clicks else 230))
    monkeypatch.setattr(mod, "retry", lambda: retries.append(1) or case != "missing_after")
    if case == "missing_after":
        with pytest.raises(shop.RestartGame):
            shop.buy_gifts()
        return
    shop.buy_gifts()
    assert retries == [1]
    if case == "after_buy":
        assert clicks == [(540, 320)] and len(reads) == 2
        assert frames[-2:] == [False, False] and not scrolls
        return
    assert not clicks and not actions and not scrolls
    assert len(reads) == (2 if case in {"keyword", "normal", "dual"} else 1)
    assert frames == ([True, False, False] if case in {"arrow_lost", "other_frame", "grayscale"} else [True, False])


def test_shop_shelf_has_more_below_detects_down_arrow(monkeypatch) -> None:
    """Detects beige down-arrow in shelf bottom-center ROI."""
    mod, *_ = _load_in_shop(monkeypatch)
    assert mod._shop_shelf_has_more_below(_make_shelf_img(draw_arrow=True)) is True
    assert mod._shop_shelf_has_more_below(_make_shelf_img(draw_arrow=False)) is False
    assert mod._shop_shelf_has_more_below(None) is False


def test_buy_gifts_requires_confirmed_budget_before_any_input(monkeypatch) -> None:
    _mod, shop, fake_auto, clicks, elem_clicks, scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=True, fill=20)
    fake_auto.find_map["mirror/shop/must_buy_1.png"] = [(600, 400)]
    reads = []
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: reads.append(1) or -1)
    shop.buy_gifts()
    assert len(reads) == 2
    assert not clicks and not elem_clicks and not scrolls


def test_buy_gifts_discards_old_balance_after_losing_sight_of_shelf(monkeypatch) -> None:
    _mod, shop, fake_auto, _clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    monkeypatch.setattr(_mod, "must_purchase", ["mirror/shop/must_buy_1.png", "mirror/shop/must_buy_2.png"])
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=60)
    fake_auto.find_map["mirror/shop/must_buy_1.png"] = [(600, 400), (850, 400), None]
    fake_auto.find_map["mirror/shop/must_buy_2.png"] = [(990, 400), None]
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True, True, True]
    # A transient miss may recover. After buying, two misses invalidate 6388.
    reads = iter([-1, 6388, -1, -1])
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(reads, 6388))
    shop.buy_gifts()
    assert elem_clicks.count("mirror/shop/purchase_assets.png") == 1


def test_buy_gifts_scrolls_when_down_arrow_present(monkeypatch) -> None:
    """When shelf shows down-arrow, buy_gifts scrolls once and buys revealed items."""
    _mod, shop, fake_auto, _clicks, elem_clicks, scrolls = _load_in_shop(monkeypatch)
    top_arrow = _make_shelf_img(draw_arrow=True, fill=20)
    bottom_plain = _make_shelf_img(draw_arrow=False, fill=60)
    bottom_plain.paste((170, 150, 10), (520, 190, 843, 250))
    fake_auto.find_map["mirror/shop/shop_coins_assets.png"] = [(1106, 271)]
    # As on X11, default screenshots are grayscale. Only scrolling reveals the next page.
    def capture(gray=True):
        page = bottom_plain if scrolls else top_arrow
        fake_auto.screenshot = page.convert("L") if gray else page
        return fake_auto.screenshot

    monkeypatch.setattr(fake_auto, "take_screenshot", capture)
    fake_auto.find_map["mirror/shop/must_buy_1.png"] = [None, (600, 400), None]
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True]

    shop.buy_gifts()
    assert scrolls == [-6]
    assert fake_auto.wheel_position == (1710, 700)
    assert elem_clicks.count("mirror/shop/purchase_assets.png") == 1


def test_shop_misses_share_one_frame_and_still_check_all_systems(monkeypatch):
    mod, shop, auto, clicks, actions, scrolls = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = shop.fuse_aggressive_switch = True
    shop.second_system_setting = 1
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 3309)
    monkeypatch.setattr(mod, "must_purchase", [f"gift_{i}.png" for i in range(5)])
    frames, scans = [], []

    def capture(gray=True):
        auto.screenshot = _make_shelf_img(draw_arrow=False, fill=30)
        frames.append(gray)
        return auto.screenshot

    def inspect(path, **kw):
        assert not kw.get("take_screenshot")
        scans.append((path, len(frames)))
        return None

    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(auto, "find_element", inspect)
    shop.buy_gifts()
    assert len(scans) >= 15 and len({n for _, n in scans}) == 1
    assert frames == [True, False, False]
    assert not clicks and not actions and not scrolls


@pytest.mark.parametrize("lost", [False, True])
def test_shop_never_reuses_shelf_after_input_or_capture_failure(monkeypatch, lost):
    mod, shop, auto, clicks, _, scrolls = _load_in_shop(monkeypatch)
    monkeypatch.setattr(mod, "must_purchase", ["first", "second"])
    frames, scans = [], []

    def capture(gray=True):
        if clicks and not gray and lost:
            return None
        frames.append(gray)
        auto.screenshot = _make_shelf_img(draw_arrow=False)
        return auto.screenshot

    original_find = auto.find_element

    def search(path, **kw):
        if path in ("first", "second"):
            scans.append((path, len(frames), frames[-1]))
            return (520, 310) if path == "first" else (820, 310)
        return original_find(path, **kw)

    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(auto, "find_element", search)
    shop.buy_gifts()
    assert scans[0] == ("first", 2, False)
    assert not scrolls
    if lost:
        assert len(scans) == 1 and clicks == [(520, 310)]
    else:
        assert scans[1][1] > scans[0][1] and scans[1][2] is False
        assert clicks == [(520, 310), (820, 310)]


def test_no_extra_page_if_scroll_does_not_move_colored_shelf(monkeypatch):
    _, shop, auto, clicks, actions, scrolls = _load_in_shop(monkeypatch)
    top = _make_shelf_img(draw_arrow=True)
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(1106, 271)]

    def capture(gray=True):
        auto.screenshot = top.convert("L") if gray else top
        return auto.screenshot

    monkeypatch.setattr(auto, "take_screenshot", capture)
    auto.find_map["mirror/shop/must_buy_1.png"] = [None, (610, 400)]
    shop.buy_gifts()
    assert scrolls == [-6] and not clicks and not actions


def test_inventory_scroll_must_reveal_new_items_before_rescanning(monkeypatch):
    _, shop, auto, _, _, scrolls = _load_in_shop(monkeypatch)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=170)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(810, 100)]
    shop.enhance_gifts()
    assert scrolls == [-6] and auto.wheel_position == (700, 260)


def test_list_motion_rejects_hover_missing_and_resized_captures(monkeypatch):
    mod, *_ = _load_in_shop(monkeypatch)
    first = _make_shelf_img(draw_arrow=True)
    hover = first.copy()
    hover.paste((230, 150, 20), (520, 185, 616, 245))
    roi = (420, 150, 920, 360)
    for after in (hover, None, first.resize((900, 450)), first.convert("L")):
        assert not mod._list_changed(first, after, roi)
    assert not mod._list_changed(first, _make_shelf_img(draw_arrow=False, fill=120), roi)
    hover.paste((230, 150, 20), (703, 185, 790, 245))
    assert mod._list_changed(first, hover, roi)
    assert not mod._list_changed(hover, hover.point(lambda pixel: pixel / 2), roi)


def test_shelf_scroll_stops_on_modal_or_missing_shop(monkeypatch):
    mod, _, auto, clicks, actions, scrolls = _load_in_shop(monkeypatch)
    top = _make_shelf_img(draw_arrow=True)
    modal = _make_shelf_img(draw_arrow=False)
    modal.paste((240, 230, 210), (500, 170, 880, 290))
    auto.screenshot = top
    auto.screenshots_queue = [modal]
    assert not mod._scroll_shop_shelf_down(1)
    assert not scrolls
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(1106, 271), None]
    assert not mod._scroll_shop_shelf_down(1)
    assert scrolls == [-6] and not clicks and not actions


def test_ego_gift_to_power_up_skips_maxed_and_caps_at_two(monkeypatch) -> None:
    """Verify maxed skips, single-click bailout when no confirm appears, 2-step cap, and low-Cost False."""
    _mod, shop, fake_auto, clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)

    # 1) Already maxed via left-pane OCR -> 0 clicks
    fake_auto.ocr_texts = ["已强化最大"]
    assert shop.ego_gift_to_power_up() is True
    assert elem_clicks == [] and clicks == []

    # 2) Clicking power_up produces no confirm popup -> returns True immediately
    fake_auto.ocr_texts = ["燃烧之魂"]
    fake_auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    fake_auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [None]
    assert shop.ego_gift_to_power_up() is True
    assert clicks.count((300, 350)) == 1

    # 3) Normal 0 -> + -> ++ upgrade stops at 2 iterations
    elem_clicks.clear()
    clicks.clear()
    fake_auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    fake_auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [
        (100, 100),
        None,
        (100, 100),
        None,
    ]
    assert shop.ego_gift_to_power_up() is True
    assert clicks.count((300, 350)) == 2
    assert clicks.count((100, 100)) == 2

    # 4) Confirm dialog refuses to close (insufficient Cost) -> returns False
    clicks.clear()
    fake_auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(100, 100)] * 10
    assert shop.ego_gift_to_power_up() is False


def test_enhance_gifts_clicks_first_gift_before_power_up(monkeypatch) -> None:
    """Verify enhance_gifts selects f_gift before calling ego_gift_to_power_up()."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.find_map["mirror/shop/sort_button_assets.png"] = [(500, 200)]
    fake_auto.find_map["mirror/shop/enhance_gifts/big_burn.png"] = [(777, 444), None]
    order: list[str] = []

    orig_click = fake_auto.mouse_click

    def tracked_click(x, y, *a, **kw):
        order.append(f"click:{x},{y}")
        return orig_click(x, y, *a, **kw)

    monkeypatch.setattr(fake_auto, "mouse_click", tracked_click)
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: (order.append("power_up"), True)[1])

    shop.enhance_gifts()
    assert "click:777,444" in order
    idx = order.index("click:777,444")
    assert order[idx + 1] == "power_up"


def test_buy_gifts_skips_blacklisted_and_second_system_white_gossypium(monkeypatch) -> None:
    """Skip Crimson Entangled Spiderweb anywhere and White Gossypium on 2nd-system Bleed."""
    _mod, shop, fake_auto, _clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.fuse_IV = True
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_bleed.png"] = [[(600, 500), (800, 500)]]

    orig_action = fake_auto.mouse_action_with_pos

    def fake_action(pos, *_a, **_kw):
        fake_auto.lang_texts = ["赤红纠缠的蜘蛛巢"] if pos[0] == 600 else ["白棉花"]
        return orig_action(pos)

    monkeypatch.setattr(fake_auto, "mouse_action_with_pos", fake_action)
    shop.buy_gifts()
    assert "mirror/shop/purchase_assets.png" not in elem_clicks


def test_shop_init_protects_second_system_from_sell_list(monkeypatch) -> None:
    """When second_system is active, its gifts must never appear in shop_sell_list."""
    mod, *_ = _load_in_shop(monkeypatch)
    ts = SimpleNamespace(
        team_system=0,
        sinner_order=list(range(1, 13)),
        shop_sell_list=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        system_bleed=True,
        system_tremor=True,
        shop_strategy=1,
        do_not_heal=False,
        do_not_buy=False,
        do_not_fuse=False,
        do_not_sell=False,
        do_not_enhance=False,
        aggressive_save_systems=False,
        only_aggressive_fuse=False,
        do_not_system_fuse=False,
        only_system_fuse=False,
        shopping_strategy=False,
        shopping_strategy_select=0,
        second_system=True,
        second_system_select=1,
        second_system_setting=1,
        second_system_action=[1, 1, 1, 1],
        skill_replacement=True,
        skill_replacement_select=2,
        skill_replacement_mode=0,
        after_level_IV=True,
        after_level_IV_select=2,
        max_keyword_refresh=2,
        max_normal_refresh=1,
        ignore_shop=[0, 0, 0, 0, 0],
        aggressive_also_enhance=False,
    )
    shop = mod.Shop(ts)
    assert "bleed" not in shop.shop_sell_list
    assert "tremor" in shop.shop_sell_list


def test_buy_gifts_does_not_truncate_or_shift_after_purchase(monkeypatch) -> None:
    """Buying must_purchase + 2 Burn gifts must click exact original coords without slicing or shifting."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.second_system_action = [1, 0, 1, 1]
    fake_auto.find_map["mirror/shop/must_buy_1.png"] = [(600, 400)]
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True, True, True]
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(700, 300), (850, 300)]]

    shop.buy_gifts()
    assert (700, 300) in clicks
    assert (850, 300) in clicks


def test_buy_gifts_alternates_keyword_refresh_for_dual_system(monkeypatch) -> None:
    """Dual-system keyword refreshes must alternate between primary (burn) and secondary (bleed)."""
    _mod, shop, fake_auto, _clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.max_keyword_refresh = 2
    shop.second_system_action = [1, 0, 1, 1]
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    fake_auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    fake_auto.find_map["mirror/shop/keyword/keyword_bleed.png"] = [(600, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_bleed.png"] = [True]
    fake_auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True, True]
    fake_auto.find_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [None]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)

    shop.buy_gifts()
    kw_clicks = [c for c in elem_clicks if "mirror/shop/keyword/keyword_" in c]
    assert kw_clicks == [
        "mirror/shop/keyword/keyword_burn.png",
        "mirror/shop/keyword/keyword_bleed.png",
    ]


def test_fuse_gift_runs_system_fusion_first_and_includes_second_system(monkeypatch) -> None:
    """fuse_gift() runs fuse_system_gifts() before useless fusion and matches bleed recipes."""
    mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    monkeypatch.setitem(mod.__dict__, "fusion_result", ["mirror/shop/fusion_result/bleed_1.png"])

    call_order: list[str] = []
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    monkeypatch.setattr(shop, "fuse_useless_gifts", lambda: call_order.append("useless"))

    def tracked_sys_fuse():
        call_order.append("system")
        fake_auto.find_map["mirror/shop/fuse_label.png"] = [[(100, 700), (200, 700)], [(100, 700)]]
        fake_auto.find_map["mirror/shop/fusion_result/bleed_1.png"] = [(600, 400)]
        fake_auto.click_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [True]
        return orig_sys_fuse()

    orig_sys_fuse = shop.fuse_system_gifts
    monkeypatch.setattr(shop, "fuse_system_gifts", tracked_sys_fuse)

    shop.fuse_gift()
    assert call_order == ["system", "useless"]
    assert (600, 400) in clicks


@pytest.mark.parametrize("mode", ["farm_hard", "endless_rich_shop", "ordinary"])
@pytest.mark.parametrize("thumb,size", [
    ((2248, 484), (2560, 1440)), ((2248, 604), (2560, 1440)), ((2248, 484), (1920, 1080)),
    ((1890, 484), (2560, 1440)), (None, (2560, 1440)),
])
def test_fixed_fusion_skips_only_a_verified_top_drag_and_still_reads_fresh_labels(monkeypatch, mode, thumb, size):
    _, shop, auto, clicks, confirmations, _ = _load_in_shop(monkeypatch)
    if mode != "ordinary":
        setattr(shop, mode, True)
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    before, after = (Image.new("L", size, i) for i in (10, 20))
    auto.screenshots_queue = [before, after]
    auto.find_map["mirror/shop/gifts_list_block.png"] = [thumb]
    auto.find_map["mirror/shop/fuse_label.png"] = [[(1269, 462)]]
    drags, reads = [], []
    monkeypatch.setattr(auto, "mouse_drag", lambda x, y, **kw: drags.append((x, y, kw)))
    monkeypatch.setattr(shop, "_record_recipe_gap", lambda first, *a: reads.append((first, auto.screenshot)))
    shop.fuse_system_gifts()
    skip = mode != "ordinary" and size == (2560, 1440) and thumb == (2248, 484)
    assert drags == ([] if skip or not thumb else [(*thumb, {"drag_time": 1, "dy": -500})])
    assert reads == [(before if thumb else None, after)]
    assert not clicks and not confirmations


@pytest.mark.parametrize("mode", ["farm_hard", "endless_rich_shop"])
@pytest.mark.parametrize("matches,selected,below", [
    ([(1740, 590)], (1740, 590), False),
    ([(733, 580), (1356, 860)], None, True),
    ([(733, 580)], None, False),
    ([(1356, 731)], None, False),
    ([(1356, 455)], None, False),
    ([(1356, 590), (1548, 590)], None, False),
    ([(1356, 865), (1548, 590)], None, True),
])
def test_fixed_recipe_requires_an_unambiguous_panel_match_between_labels(monkeypatch, mode, matches, selected, below):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    setattr(shop, mode, True)
    shop.system, shop.second_system_select = "bleed", "charge"
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    name = "mirror/shop/fusion_result/charge_hard_1.png"
    monkeypatch.setattr(mod, "fusion_result", [name])
    auto.screenshot = Image.new("L", (2560, 1440))
    auto.find_map["mirror/shop/fuse_label.png"] = [[(1269, 731), (1269, 462)], [(1269, 462)]]
    auto.click_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [True]
    scans, gaps = [], []
    orig = auto.find_element

    def find(path, **kwargs):
        if path != name:
            return orig(path, **kwargs)
        box = kwargs.get("my_crop")
        scans.append(box)
        if kwargs.get("find_type") != "image_with_multiple_targets":
            return matches[0]
        left, top, right, bottom = box
        return [(x, y) for x, y in matches if left < x < right and top < y < bottom]

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(shop, "_record_recipe_gap", lambda first, labels, lower: gaps.append(lower))
    shop.fuse_system_gifts()
    assert clicks == ([selected] if selected else [])
    assert scans == [shop._fusion_list_bounds()]
    assert gaps == [["charge_hard_1.png"] if below else []]


@pytest.mark.parametrize("mode", ["farm_hard", "endless_rich_shop"])
def test_ops_never_substitutes_inventory_badges_for_recipes(monkeypatch, mode):
    mod, shop, auto, clicks, confirmations, _ = _load_in_shop(monkeypatch)
    setattr(shop, mode, True)
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    monkeypatch.setattr(mod, "fusion_result", ["mirror/shop/fusion_result/bleed_1.png"])
    auto.find_map["mirror/shop/fuse_label.png"] = [[(100, 200), (200, 500)]]
    auto.find_map[mod.fusion_result[0]] = [(600, 720)]
    auto.find_map["mirror/shop/enhance_gifts/bleed.png"] = [[(800, 720), (1000, 720)]]
    monkeypatch.setattr(mod, "retry", lambda: pytest.fail("no inventory submission without a recipe"))
    shop.fuse_system_gifts()
    assert not clicks and not confirmations


@pytest.mark.parametrize("case", [
    "unmatched", "below", "one_label", "no_label", "no_block", "no_panel", "partial", "already_observed",
    "no_recording", "other_team", "mist", "write_failed", "both_charge",
])
def test_missing_core_records_existing_fusion_views_without_repeating_inputs(monkeypatch, case):
    mod, shop, auto, clicks, confirmations, _ = _load_in_shop(monkeypatch)
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.endless_rich_shop = case != "other_team"
    shop.farm_hard = not shop.endless_rich_shop
    shop.second_system_setting = 1
    shop._decision_floor = 6
    observed = ["1B型八角螺栓", "物理屏蔽力场", "护腕+"]
    if case == "partial":
        observed.pop()
    elif case == "already_observed":
        observed.append("第一类永动机++")
    elif case == "mist":
        observed = ["虔诚", "烟霾与铁丝网", "锈蚀的笼头"]
    elif case == "both_charge":
        observed += ["简历", "避雷针", "绝缘子"]
    stages, drags = [], []

    def record(stage, metadata, screenshot):
        if case == "write_failed":
            raise OSError("storage full")
        stages.append((stage, metadata, screenshot))

    shop.expert_advisor = SimpleNamespace(owned_gifts=observed.copy(),
                                          record_stage=None if case == "no_recording" else record)
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    monkeypatch.setattr(auto, "mouse_drag", lambda *a, **kw: drags.append(True))
    monkeypatch.setattr(mod, "fusion_result", ["mirror/shop/fusion_result/charge_2.png"])
    before, after, unused = [Image.new("L", (64, 36), i) for i in range(3)]
    auto.screenshots_queue = [before, after, unused]
    if case not in {"no_block", "no_panel"}:
        auto.find_map["mirror/shop/gifts_list_block.png"] = [(950, 310)]
    count = {"no_panel": 0, "no_label": 0, "one_label": 1}.get(case, 2)
    auto.find_map["mirror/shop/fuse_label.png"] = [[(20, 5), (20, 20)][:count]]
    if case == "below":
        auto.find_map[mod.fusion_result[0]] = [(14, 25)]
    shop.fuse_system_gifts()
    assert not clicks and not confirmations
    assert len(drags) == int(case not in {"no_block", "no_panel"})
    assert auto.screenshots_queue == [unused]
    assert shop.expert_advisor.owned_gifts == observed
    if case in {"partial", "already_observed", "no_recording", "other_team", "no_panel", "write_failed"}:
        assert not stages
        return
    expected = (["list"] if drags else []) + (["labels"] if count else [])
    assert [meta["view"] for _, meta, _ in stages] == expected
    for stage, meta, shot in stages:
        assert stage == "mirror_recipe_gap_f6"
        assert meta["targets"] == {"mist": ["血雾"], "both_charge": ["第一类永动机", "第五类永动机"]}.get(
            case, ["第一类永动机"])
        assert meta["labels"] == count
        assert meta["below"] == (["charge_2.png"] if case == "below" else [])
        assert shot is (before if meta["view"] == "list" else after)


@pytest.mark.parametrize("header,names,expected", [
    (["获得E.G.O饰品！"], ["朱红蛾群"], "朱红蛾群"),
    (["获得EGO饰品"], ["血雾"], "血雾"),
    (["合成E.G.O饰品"], ["血雾"], None),
    (["获得E.G.O饰品！"], ["血雾", "朱红蛾群"], None),
    (["获得E.G.O饰品！"], ["朱红蛾群?"], None),
    (["获得E.G.O饰品！"], [], None),
])
def test_fusion_uses_the_receipt_not_the_selected_recipe(monkeypatch, tmp_path, header, names, expected):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.farm_hard = True
    acquired = []
    shop.expert_advisor = SimpleNamespace(decision_ledger=DecisionLedger(tmp_path),
                                         record_acquired_gift=lambda name, source: acquired.append((name, source)))
    shop._decision_floor = 3
    shop.expert_advisor.decision_ledger.record(3, "shop_open", amount=535)
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    monkeypatch.setattr(mod, "fusion_result", ["mirror/shop/fusion_result/bleed_hard_2.png"])
    monkeypatch.setattr(mod, "_gift_names", lambda: {"朱红蛾群", "血雾"})
    auto.find_map["mirror/shop/fuse_label.png"] = [[(100, 200), (200, 500)], [(100, 200)]]
    auto.find_map[mod.fusion_result[0]] = [(600, 400)]
    auto.click_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [False, True]
    frames = []

    def refresh():
        frames.append(1)
        auto.screenshot = Image.new("L", (1280, 720), len(frames))

    def read(crop):
        assert crop[0, 0] == 2
        return SimpleNamespace(txts=header if crop.shape[1] == 280 else names)

    monkeypatch.setattr(mod, "retry", refresh)
    monkeypatch.setattr(mod.ocr, "run", read)
    shop.fuse_system_gifts()
    assert clicks == [(600, 400)] and len(frames) == 2
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["fusion_prompts"] == [{"method": "system", "recipe": "bleed_hard_2.png", "gift": expected}]
    assert acquired == ([(expected, "fusion")] if expected else [])
    assert visit["purchase"]["spent"] == 0


@pytest.mark.parametrize("case", [
    "known", "fading", "unknown", "previous", "wrong_level", "wrong_header", "wrong_action", "additional_text",
    "other_view", "wrong_anchor", "second_missing", "different", "stuck", "lost", "no_confirmation",
    "same_frame", "second_action", "header_lingers",
])
def test_verified_post_recipe_bonus_is_not_a_second_fusion(monkeypatch, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    shop._decision_floor = 8
    shop.endless_rich_shop = True
    button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    evidence = []
    shop.expert_advisor = SimpleNamespace(record_stage=lambda *a, **kw: evidence.append(a[0]))
    frames = [Image.new("L", (2560, 1440), n) for n in range(1, 6)]
    if case != "different":
        frames[1].paste(1, (600, 309, 1966, 947))
    if case == "same_frame":
        frames[1] = frames[0]
    auto.screenshot = frames[0]
    auto.screenshots_queue = frames[1:]
    if case == "second_missing":
        auto.screenshots_queue[0] = None
    if case == "lost":
        auto.screenshots_queue[1] = None

    def find(name, **kw):
        if name == button and case != "no_confirmation":
            if case == "wrong_anchor":
                return 1204, 800
            if auto.screenshot.getpixel((0, 0)) <= (3 if case == "fading" else 2) or case == "stuck":
                return 1204, 1063
        if name == "mirror/shop/gifts_list_block.png":
            return 2248, 484

    def identify(shot, *, verify_bonus):
        assert not verify_bonus
        if case == "unknown":
            return None
        return "微茫的残影"

    def read(crop):
        text = {
            699: "商店" if case == "wrong_header" or (case == "other_view" and crop[0, 0] > 2) else "合成E.G.O饰品",
            560: "获得E.G.O饰品！" if case == "header_lingers" else "",
            870: "视作3级E.G.O饰品，可在商店中进行售卖或作为合成材料使用。" if case == "wrong_level"
            else "视作2级E.G.O饰品，可在商店中进行售卖或作为合成材料使用。",
            440: "购买" if case == "wrong_action" or (case == "second_action" and crop[0, 0] == 2) else "确认",
        }[crop.shape[1]]
        return SimpleNamespace(txts=[text, "购买"] if case == "additional_text" else [text])

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_fusion_receipt_name", identify)
    monkeypatch.setattr(mod.ocr, "run", read)
    previous = "微茫的残影" if case == "previous" else "绝缘子"
    if case in ("known", "fading", "no_confirmation", "previous"):
        assert shop._clear_fusion_bonus(previous) == (case != "no_confirmation")
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop._clear_fusion_bonus(previous)
    did_click = case in ("known", "fading", "stuck", "lost", "other_view", "header_lingers")
    assert clicks == ([(1204, 1063)] if did_click else [])
    assert not actions


@pytest.mark.parametrize("case", [
    "ok", "with_residual", "second_bonus", "paid_desc", "prompt_desc", "bad_header", "unknown",
])
def test_clear_fusion_bonus_handles_verified_general_bonus_gift(monkeypatch, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    shop._decision_floor = 6
    shop.endless_rich_shop = True
    button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    acquired = []
    shop.expert_advisor = SimpleNamespace(
        record_acquired_gift=lambda name, source: acquired.append((name, source))
    )
    bonus = Image.new("L", (2560, 1440), 1)
    bonus_confirm = bonus.copy()
    bonus_confirm.paste(1, (600, 309, 1966, 947))
    residual = Image.new("L", (2560, 1440), 2)
    residual_confirm = residual.copy()
    residual_confirm.paste(2, (600, 309, 1966, 947))
    second = Image.new("L", (2560, 1440), 3)
    second_confirm = second.copy()
    second_confirm.paste(3, (600, 309, 1966, 947))
    menu = Image.new("L", (2560, 1440), 9)
    auto.screenshot = bonus
    if case == "with_residual":
        auto.screenshots_queue = [bonus_confirm, residual, residual_confirm, menu]
    elif case == "second_bonus":
        auto.screenshots_queue = [bonus_confirm, second, second_confirm, menu]
    else:
        auto.screenshots_queue = [bonus_confirm, menu]

    def find(name, **kw):
        if name == button and auto.screenshot.getpixel((0, 0)) != 9:
            return 1204, 1063
        if name == "mirror/shop/gifts_list_block.png":
            return 2248, 484

    def identify(shot, *, verify_bonus):
        if case == "unknown":
            return None
        tag = shot.getpixel((0, 0))
        return {1: "次元知觉变体", 2: "微茫的残影", 3: "血雾"}.get(tag)

    def read(crop):
        tag = int(crop[0, 0])
        if crop.shape[1] == 699:
            return SimpleNamespace(txts=["合成E.G.O饰品"])
        if crop.shape[1] == 440:
            return SimpleNamespace(txts=["确认"])
        if crop.shape[1] == 560:
            if tag == 9:
                return SimpleNamespace(txts=[""])
            return SimpleNamespace(txts=["获得E.G.O饰品！消耗星芒" if case == "bad_header" else "获得E.G.O饰品！"])
        if tag == 2:
            return SimpleNamespace(txts=["视作2级E.G.O饰品，可在商店中进行售卖或作为合成材料使用。"])
        desc = {
            "paid_desc": "消耗星芒后获得额外伤害",
            "prompt_desc": "是否确认继续合成？",
        }.get(case, "打击1技能与2技能的攻击等级+(硬币数-1)(最多+2)")
        return SimpleNamespace(txts=[desc])

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_fusion_receipt_name", identify)
    monkeypatch.setattr(mod.ocr, "run", read)
    if case in ("ok", "with_residual"):
        assert shop._clear_fusion_bonus("失血性休克") is True
        assert clicks == [(1204, 1063)] * (2 if case == "with_residual" else 1)
        assert acquired == [("次元知觉变体", "fusion_bonus")]
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop._clear_fusion_bonus("失血性休克")
        assert clicks == ([(1204, 1063)] if case == "second_bonus" else [])
        assert acquired == ([("次元知觉变体", "fusion_bonus")] if case == "second_bonus" else [])
    assert not actions


@pytest.mark.parametrize("case", ["reversed", "missing_boxes", "unrelated", "different_lines"])
def test_split_fusion_title_is_sorted_only_on_one_line(monkeypatch, case):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = Image.new("L", (2560, 1440))
    boxes = np.array([[[310, 6], [615, 10], [614, 121], [307, 116]],
                      [[124, 17], [349, 10], [352, 111], [127, 118]]])
    if case == "different_lines":
        boxes[0, :, 1] += 46
    result = SimpleNamespace(txts=(".G.O饰品", "合成E." if case != "unrelated" else "售卖E."),
                             boxes=None if case == "missing_boxes" else boxes)
    monkeypatch.setattr(mod.ocr, "run", lambda crop: result)
    assert (mod._fusion_field((915, 149, 1614, 280)) == "合成EGO饰品") == (case == "reversed")


@pytest.mark.parametrize("case", [
    "ok", "alternate", "both", "attempted", "orbit_owned", "hourglass_owned", "wrong_core", "no_match",
    "already_seen", "no_history", "wrong_team", "no_label", "starlight", "absent",
    "stale", "no_preview", "changed_preview", "no_button", "modal", "wrong_receipt", "no_receipt",
    "shifted_x", "shifted_y", "wrong_verb", "extra_verb", "dim_verb", "unknown_odds", "extra_odds",
    "decimal_odds", "wrong_tier", "not_guaranteed", "dim_odds", "missing_score", "changed_odds",
    "changed_title", "same_frame",
])
def test_dark_charge_recipe_requires_a_free_matching_preview_and_exact_reward(monkeypatch, case):
    from tasks.mirror import fusion_preview as fp

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    shop._decision_floor = 9
    shop.endless_rich_shop = True
    shop.system = "bleed"
    shop.second_system_select = "slash" if case == "wrong_team" else "charge"
    shop.second_system_setting = 1
    shop.shop_fuse_use_starlight = case == "starlight"
    records, received = [], []
    history = [] if case in ("no_history", "alternate") else ["护腕", "物理屏蔽力场", "1B型八角螺栓"]
    if case in ("alternate", "both", "attempted", "orbit_owned", "hourglass_owned"):
        history.extend(["简历", "避雷针", "绝缘子"])
    if case in ("already_seen", "hourglass_owned"):
        history.append("第一类永动机")
    if case == "orbit_owned":
        history.append("第五类永动机")
    shop.expert_advisor = SimpleNamespace(owned_gifts=history, record_stage=lambda *a, **kw: records.append(a[0]),
                                         record_acquired_gift=lambda name, source: received.append(name))
    icons = [fp.RecipeIcon("orbit", 1356), fp.RecipeIcon("hourglass", 1548)]
    if case == "no_match":
        icons.pop()
    calls = []
    def available(*args):
        calls.append(1)
        return [] if case == "absent" or (case == "stale" and len(calls) > 1) else icons

    monkeypatch.setattr(fp, "available_icons", available)
    monkeypatch.setattr(fp, "matches_preview", lambda *a: case != "no_preview"
                        and not (case == "changed_preview" and len(records) == 1))
    monkeypatch.setattr(mod, "_fusion_field", lambda b: {
        915: "合成EGO饰品", 1241: "可合成" if case != "no_label" else "所持", 1240: "所持EGO饰品",
        923: "关闭", 990: "", 1060: "确认"}[b[0]])
    gift = {"alternate": "第五类永动机", "hourglass_owned": "第五类永动机", "attempted": "第五类永动机",
            "wrong_core": "第五类永动机", "wrong_receipt": "绝缘子"}.get(case, "第一类永动机")
    monkeypatch.setattr(mod, "_fusion_receipt_name", lambda shot: gift)

    def read(crop):
        if crop.shape == (88, 140):
            words = {"wrong_verb": ["售卖"], "extra_verb": ["合成", "购买"]}.get(case, ["合成"])
            return SimpleNamespace(txts=words, scores=[.93 if case == "dim_verb" else .99] * len(words))
        assert crop.shape == (86, 405)
        words = {
            "unknown_odds": [], "extra_odds": ["IV", "确定", "100%", "5"],
            "decimal_odds": ["IV", "确定", "10.0%"], "wrong_tier": ["III", "确定", "100%"],
            "not_guaranteed": ["IV", "概率", "100%"],
        }.get(case, ["IV", "100%", "确定"])
        return SimpleNamespace(txts=words, scores=None if case == "missing_score"
                               else [.93 if case == "dim_odds" else .99] * len(words))

    monkeypatch.setattr(mod.ocr, "run", read)
    confirm = (1531, 1169)
    def find(path, **kw):
        if "enhance_and_fuse" in path:
            assert kw == {"model": "normal", "threshold": .90}
            if case == "shifted_x":
                return 1480, 1169
            if case == "shifted_y":
                return 1531, 1190
            return confirm if case != "no_button" else None
        if case == "modal" or (confirm in clicks and case != "no_receipt"):
            return (1204, 1063)
        return None

    monkeypatch.setattr(auto, "find_element", find)
    auto.screenshot = Image.new("L", (2560, 1440))
    if case != "same_frame":
        auto.screenshots_queue = [auto.screenshot.copy() for _ in range(5 if case == "no_preview" else 3)]
        if case in ("changed_odds", "changed_title"):
            auto.screenshots_queue[-1].putpixel((970, 942 if case == "changed_odds" else 209), 255)
    attempted = {"hourglass"} if case == "attempted" else set()
    success = case in ("ok", "alternate", "both", "orbit_owned", "hourglass_owned", "attempted")
    def run():
        return shop._try_charge_preview(auto.screenshot.copy(), [], attempted)
    if case in ("wrong_team", "no_label", "starlight", "already_seen", "no_history", "absent", "modal", "no_match"):
        assert run() is None and not clicks
    elif case in ("stale", "wrong_receipt", "wrong_core", "no_receipt"):
        with pytest.raises(mod.FusionDialogBlocked):
            run()
        assert clicks == ([] if case == "stale" else [(1548, 590), confirm])
        if case != "stale":
            assert records == ["mirror_charge_preview_f9", "mirror_charge_unverified_f9"]
    elif case in ("changed_title", "same_frame"):
        with pytest.raises(mod.FusionDialogBlocked):
            run()
        assert clicks == [(1548, 590)]
    elif not success:
        assert run() is False and clicks == [(1548, 590), (1000, 1170)]
    else:
        assert run() == gift
        assert clicks == [(1356 if gift == "第五类永动机" else 1548, 590), confirm, (1204, 1063)]
        assert records == ["mirror_charge_preview_f9", "mirror_charge_reward_f9"]
    assert received == ([gift] if success else [])
    assert not actions


@pytest.mark.parametrize("case", [
    "complete", "live", "wrong_preview", "wrong_item", "other_question", "extra_cost", "unsteady",
    "old", "moved", "unverified", "unknown_reward", "no_reward", "ownership_lost",
    "wrong_board", "wrong_history", "already_acquired", "wrong_machine", "mutated_preview", "bad_saved_odds",
])
def test_finish_free_charge_only_once_after_matching_question_and_receipt(monkeypatch, case):
    from tasks.mirror import fusion_preview as fp

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    names, records = [], []
    original = ["简历", "避雷针", "绝缘子"]
    if case == "wrong_history":
        original = ["护腕", "物理屏蔽力场", "1B型八角螺栓"]
    if case == "already_acquired":
        original.append("第五类永动机")
    shop.expert_advisor = SimpleNamespace(owned_gifts=original, record_acquired_gift=lambda name, source: names.append(name),
                                         record_stage=lambda tag, data, screenshot: records.append(tag))
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.second_system_setting, shop.shop_fuse_use_starlight = 1, False
    shop.endless_rich_shop = True
    shop.paid_shop_floor = shop.exit_only_floor = 13
    if case == "wrong_board":
        shop.paid_shop_floor = 12
    preview, pending, question, verify, reward, page = [Image.new("L", (2560, 1440)) for _ in range(6)]
    if case == "unsteady":
        verify.putpixel((1250, 500), 255)
    if case == "wrong_preview":
        pending.putpixel((900, 600), 240)
    auto.screenshots_queue = [question, question if case == "old" else verify, reward, page, page.copy()]
    if case == "no_reward":
        auto.screenshots_queue = [question, verify] + [question.copy() for _ in range(6)]
    monkeypatch.setattr(fp, "matches_confirmation", lambda *a: case != "wrong_item")
    marker = (1531, 1164)
    def find(path, **kwargs):
        if "enhance_and_fuse" in path:
            return (1450, 1164) if case == "moved" and auto.screenshot is verify else marker
        if "gifts_list_block" in path:
            return (2248, 484)
        if auto.screenshot is reward:
            return (1204, 1063)
        return None

    reads = []

    def read(crop):
        reads.append((crop.shape, int(crop[0, 0])))
        lines = {
            (86, 405): ["IV", "100%", "确定"], (88, 140): ["合成" if crop[0, 0] == 1 else "确认"],
            (159, 677): ["选择饰品", "3/5"], (164, 400): ["预期"], (88, 129): ["取消"],
            (244, 1500): ["是否购买E.G.O饰品？" if case == "other_question" else "是否合成E.G.O饰品？"],
        }[crop.shape]
        if case == "extra_cost" and crop.shape == (244, 1500):
            lines.append("消耗星芒")
        if case == "bad_saved_odds" and crop.shape == (86, 405):
            lines[1] = "10.0%"
        weak = case == "unverified" and auto.screenshot is verify
        return SimpleNamespace(txts=lines, scores=[.85 if weak else .99] * len(lines))

    preview.putpixel((1540, 1123), 1)
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod.ocr, "run", read)
    receipt = {"unknown_reward": "绝缘子", "wrong_machine": "第一类永动机"}.get(case, "第五类永动机")
    monkeypatch.setattr(mod, "_fusion_receipt_name", lambda _: receipt)
    monkeypatch.setattr(mod, "_fusion_field", lambda b: {1060: "确认", 915: "合成EGO饰品", 923: "关闭", 990: ""}[b[0]])

    def owner():
        if case == "ownership_lost":
            raise mod.FusionDialogBlocked("owner changed")

    def run():
        shop.finish_pending_charge(13, preview, pending, "orbit", check_owner=owner)
    if case == "complete":
        run()
        assert shop._resumed_charge == ("第五类永动机", "charge_orbit")
        assert clicks == [marker, (1204, 1063), (1000, 1170)]
        with pytest.raises(mod.FusionDialogBlocked):
            run()
        assert len(clicks) == 3
    elif case in ("live", "mutated_preview"):
        shop._decision_floor = 13
        evidence = mod._ChargePreview(preview)
        auto.screenshot = preview
        assert evidence.guaranteed and evidence.fuse
        if case == "mutated_preview":
            preview.putpixel((589, 887), 254)
            with pytest.raises(mod.FusionDialogBlocked):
                shop._finish_charge_preview(evidence, "orbit")
            assert not clicks
        else:
            assert shop._finish_charge_preview(evidence, "orbit") == "第五类永动机"
            assert clicks == [marker, (1204, 1063)]
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            run()
        assert clicks == ([marker] if case in ("unknown_reward", "wrong_machine", "no_reward") else [])
    if case in ("complete", "live"):
        assert records == ["mirror_charge_reward_f13"]
        assert reads.count(((86, 405), 0)) == reads.count(((88, 140), 1)) == 1
        assert reads.count(((88, 140), 0)) == 2  # independent live confirmation frames
    assert names == (["第五类永动机"] if case in ("complete", "live") else [])
    assert not actions


@pytest.mark.parametrize("case", [
    "ok", "two", "other_reward", "wrong_previous", "changed", "missing_machine", "bad_effect", "still_visible",
    "wrong_saved", "residual_first", "weak_title", "weak_header", "weak_effect", "extra_line", "loose_header",
    "missing_dialog", "no_score", "owner_lost",
])
def test_charge_bonus_never_submits_another_recipe(monkeypatch, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    names = []
    machine = "第五类永动机"
    shop.expert_advisor = SimpleNamespace(owned_gifts=[] if case == "missing_machine" else [machine],
                                         record_acquired_gift=lambda name, **kw: names.append(name))
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.second_system_setting, shop.shop_fuse_use_starlight = 1, False
    shop.endless_rich_shop = True
    shop.paid_shop_floor = shop.exit_only_floor = 13
    gift, bonus, residual, menu = [Image.new("L", (2560, 1440), n) for n in range(4)]
    auto.screenshots_queue = [bonus.copy(), bonus.copy()]
    if case == "wrong_saved":
        bonus.putpixel((1234, 876), 33)
    if case == "residual_first":
        auto.screenshots_queue = [residual.copy(), residual.copy()]
        bonus = residual.copy()
    if case == "changed":
        auto.screenshots_queue[-1].putpixel((1234, 876), 33)
    if case == "two":
        auto.screenshots_queue.extend([residual.copy(), residual.copy()])
    if case == "still_visible":
        auto.screenshots_queue.extend([bonus.copy() for _ in range(10)])
    auto.screenshots_queue.extend([menu.copy() for _ in range(3)])

    titles = {0: "绝缘子" if case == "wrong_previous" else machine,
              1: "血雾" if case == "other_reward" else "宣判之刻", 2: "微茫的残影"}

    def find(path, **kw):
        if "ego_gift_get_confirm" in path:
            return (1204, 1063) if auto.screenshot.getpixel((0, 0)) in titles else None
        if "gifts_list_block" in path:
            return 2248, 484
        pytest.fail(f"unexpected request {path}")

    monkeypatch.setattr(auto, "find_element", find)
    reads = []

    def read(crop):
        value = int(crop[0, 0])
        field = {560: "header", 372: "title", 870: "effect"}[crop.shape[1]]
        reads.append((field, value))
        words = {
            "header": ["获得E.G.O饰品" if value == 1 and case == "loose_header" else "获得E.G.O饰品！"],
            "title": [titles[value]],
            "effect": ["[第3、第4顺位人格专属]", "错误效果" if case == "bad_effect"
                       else "单方面攻击时，斩击技能造成的伤害+10%"],
        }[field]
        if case == "extra_line" and field == "header" and value == 1:
            words.append("消耗星芒")
        scores = [.93 if value == 1 and case == f"weak_{field}" else .99] * len(words)
        return SimpleNamespace(txts=words, scores=None if case == "no_score" else scores)

    monkeypatch.setattr(mod, "_gift_names", lambda: {machine, "宣判之刻", "血雾", "绝缘子", "微茫的残影"})
    monkeypatch.setattr(mod.ocr, "run", read)
    monkeypatch.setattr(mod, "_fusion_field", lambda b: {
        915: "合成EGO饰品", 923: "关闭", 990: "", 1060: "确认",
        1040: "视作2级EGO饰品可在商店中进行售卖或作为合成材料使用"}[b[0]])
    monkeypatch.setattr(shop, "_finish_charge_preview", lambda *a, **k: pytest.fail("never resubmit"))

    def owner():
        if case == "owner_lost":
            raise mod.FusionDialogBlocked("owner changed")

    def run():
        dialog = None if case == "missing_dialog" else bonus
        shop.finish_pending_charge(13, gift, dialog, "orbit", check_owner=owner, bonus_only=True)

    if case in ("ok", "two"):
        run()
        assert clicks == [(1204, 1063)] * (2 if case == "two" else 1) + [(1000, 1170)]
        assert shop._resumed_charge == (machine, "charge_orbit")
        assert [field for field, value in reads if value == 1] == ["header", "title", "effect"]
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            run()
        assert clicks == ([(1204, 1063)] if case == "still_visible" else [])
        if case == "still_visible":
            assert reads.count(("effect", 1)) == 1
    assert names == (["宣判之刻"] if case in ("ok", "two", "still_visible") else [])
    assert not actions


@pytest.mark.parametrize("overlay", ["before_scroll", "after_scroll", "unknown"])
def test_bonus_overlay_invalidates_obscured_recipe_matches(monkeypatch, overlay):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.endless_rich_shop, shop._decision_floor = True, 8
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    frames = [Image.new("L", (64, 36), n) for n in range(6)]
    auto.screenshots_queue = frames[:]
    blocked = frames[3 if overlay == "after_scroll" else 2]
    drags, receipts, probes = [], [], []
    monkeypatch.setattr(auto, "mouse_drag", lambda *a, **kw: drags.append(auto.screenshot))
    monkeypatch.setattr(mod, "fusion_result", ["mirror/shop/fusion_result/charge_1.png"])
    auto.find_map["mirror/shop/gifts_list_block.png"] = [(2248, 484)]
    auto.find_map["mirror/shop/fuse_label.png"] = [[(100, 200), (100, 720)]]
    auto.find_map[mod.fusion_result[0]] = [(530, 408), None]
    auto.click_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [True]
    monkeypatch.setattr(shop, "_record_fusion_prompt",
                        lambda shot, method, recipe: receipts.append((method, recipe)) or "绝缘子")
    gaps = []
    monkeypatch.setattr(shop, "_record_recipe_gap", lambda shot, *a: gaps.append(shot))

    def check(previous):
        probes.append(previous)
        if auto.screenshot is blocked:
            assert previous == "绝缘子"
            if overlay == "unknown":
                raise mod.FusionDialogBlocked
            auto.screenshots_queue = frames[4:]
            return True
        return False

    monkeypatch.setattr(shop, "_clear_fusion_bonus", check)
    if overlay == "unknown":
        with pytest.raises(mod.FusionDialogBlocked):
            shop.fuse_gift()
        assert not gaps
    else:
        shop.fuse_system_gifts()
        assert gaps == [frames[4]]
        assert probes[-1] is None
    assert all(s is not blocked for s in drags)
    assert clicks == [(530, 408)]
    assert receipts == [("system", "charge_1.png")]


@pytest.mark.parametrize("method,high_tier", [("normal", False), ("normal", True), ("aggressive", True)])
def test_random_fusion_records_only_the_displayed_result_once(monkeypatch, tmp_path, method, high_tier):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    acquired = []
    shop.expert_advisor = SimpleNamespace(decision_ledger=DecisionLedger(tmp_path),
                                         record_acquired_gift=lambda name, source: acquired.append((name, source)))
    shop._decision_floor = 4
    shop.expert_advisor.decision_ledger.record(4, "shop_open", amount=1676)
    shop.fuse_aggressive_switch = method == "aggressive"
    auto.screenshot = Image.new("L", (2560, 1440))
    receipt = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    auto.find_map[receipt] = [(1204, 1063)]
    auto.click_map[receipt] = [True]  # even a lingering dialog is just one observation
    auto.find_map["mirror/shop/fuse_label.png"] = [[(400, 200)], []]
    if high_tier:
        auto.find_map["mirror/shop/fuse_90%_assets.png"] = [(600, 600)]
        auto.find_map["mirror/shop/fusion_level_IV_gift_assets.png"] = [(600, 500)]
    monkeypatch.setattr(mod, "must_be_abandoned", ["disposable"])
    auto.find_map["disposable"] = [[(100, 400), (320, 400), (540, 400)], []]
    monkeypatch.setattr(mod, "_gift_names", lambda: {"骄慢残片"})
    monkeypatch.setattr(auto, "find_language_text", lambda *a: pytest.fail("fragment name already read"))
    crops = []

    def read(crop):
        crops.append(crop.shape)
        return SimpleNamespace(txts=["获得E.G.O饰品！" if len(crops) == 1 else "骄慢残片"])

    monkeypatch.setattr(mod.ocr, "run", read)
    if method == "aggressive":
        shop.fuse_useless_gifts_aggressive()
    else:
        shop.fuse_useless_gifts()
    assert crops == [(157, 560), (108, 372)]
    assert clicks.count((1204, 1063)) == 1 and buttons.count(receipt) == 1
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["fusion_prompts"] == [{"method": method, "recipe": None, "gift": "骄慢残片"}]
    assert acquired == [("骄慢残片", "fusion")]
    assert visit["purchase"]["spent"] == 0 and not shop.fuse_IV


def test_fragment_receipt_keeps_language_fallback_on_an_unreadable_name(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    shop._decision_floor = 5
    shop.expert_advisor = SimpleNamespace(decision_ledger=DecisionLedger(tmp_path))
    shop.expert_advisor.decision_ledger.record(5, "shop_open", amount=650)
    monkeypatch.setattr(mod, "_fusion_receipt_name", lambda shot: None)
    monkeypatch.setattr(auto, "find_language_text", lambda zh, en: "fragment" in en)
    assert shop._fragment_receipt("normal")
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["fusion_prompts"] == [{"method": "normal", "recipe": None, "gift": None}]


def test_get_cost_parses_noisy_ocr_and_falls_back_to_coin_anchor(monkeypatch) -> None:
    """_get_cost extracts digits from noisy OCR strings and falls back to coin-icon anchor."""
    mod, shop, fake_auto, *_ = _load_in_shop(monkeypatch)
    real_get_cost = mod.Shop._get_cost.__get__(shop, mod.Shop)
    monkeypatch.setattr(
        mod,
        "ImageUtils",
        SimpleNamespace(load_image=lambda _p: object(), get_bbox=lambda _img: (100, 100, 200, 140)),
    )

    # 1) Fixed bbox returns noisy string "*5,980"
    fake_auto.ocr_texts = ["*5,980"]
    assert real_get_cost() == 5980

    # 2) Fixed bbox returns empty; coin anchor returns "4210"
    fake_auto.find_map["mirror/shop/shop_coins_assets.png"] = [(1070, 273)]
    calls = {"n": 0}

    def fake_get_text(bbox, **_kw):
        calls["n"] += 1
        return [] if calls["n"] == 1 else ["4210."]

    monkeypatch.setattr(fake_auto, "get_text_from_screenshot", fake_get_text)
    assert real_get_cost() == 4210


def test_buy_gifts_scales_refreshes_when_rich_and_keeps_reserve(monkeypatch) -> None:
    """With Cost >= 1800 and max_keyword_refresh=2, scales up to 4 refreshes and stops at 1100 reserve."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.max_keyword_refresh = 2
    shop.second_system_action = [1, 0, 1, 1]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)
    costs = iter([5800, 5800, 4500, 4500, 3000, 3000, 1900, 1900, 1100, 1100])
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: next(costs, 1100))

    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    fake_auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    fake_auto.find_map["mirror/shop/keyword/keyword_bleed.png"] = [(600, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_bleed.png"] = [True]
    fake_auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True] * 6
    fake_auto.find_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [None]

    shop.buy_gifts()
    assert clicks.count((800, 100)) == 4


def test_buy_gifts_skips_disabled_refresh_and_does_not_rescan(monkeypatch) -> None:
    """Disabled refresh ('无法刷新'/dimmed) or unchanged shelf stops without rescanning."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.max_keyword_refresh = 2
    shop.max_normal_refresh = 2
    shop.second_system_action = [1, 0, 1, 1]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)

    # Case A: keyword refresh shows "无法刷新", normal refresh dimmed (fill=20) -> 0 clicks
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=20)
    fake_auto.ocr_texts = ["无法刷新"]
    fake_auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    fake_auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]
    shop.buy_gifts()
    assert clicks == []

    # Case B: normal refresh is bright but clicking it does not change shelf pixels -> stops immediately
    clicks.clear()
    scan_calls = {"n": 0}
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.ocr_texts = []
    fake_auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [None]
    fake_auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]

    orig_find = fake_auto.find_element

    def counted_find(path, **kw):
        if path == "mirror/shop/enhance_gifts/shop_burn.png":
            scan_calls["n"] += 1
        return orig_find(path, **kw)

    monkeypatch.setattr(fake_auto, "find_element", counted_find)
    shop.buy_gifts()
    assert clicks.count((700, 100)) == 1
    assert scan_calls["n"] == 1


def test_buy_gifts_skips_already_purchased_slots(monkeypatch) -> None:
    """Header '已购买' skips sold cards with 0 clicks, and multi-target Tier III/IV never repeats."""
    _mod, shop, fake_auto, clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.second_system_action = [1, 0, 1, 1]
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 1500)
    fake_auto.find_map["mirror/shop/level_IV_to_buy.png"] = [[(200, 300), (550, 300)]]
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(700, 300), (960, 300)]]

    def fake_ocr(roi, **_kw):
        # First card in each row has "已购买" above x=200 and x=700 (cards spaced >=260px apart)
        if roi[0] <= 200 <= roi[2] or roi[0] <= 700 <= roi[2]:
            return ["已购买"]
        return []

    monkeypatch.setattr(fake_auto, "get_text_from_screenshot", fake_ocr)
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [False, True]

    shop.buy_gifts()
    assert (200, 300) not in clicks
    assert clicks.count((550, 300)) == 1
    assert (700, 300) not in clicks
    assert clicks.count((960, 300)) == 1
    assert "mirror/shop/purchase_assets.png" in elem_clicks


def test_ego_gift_to_power_up_skips_dimmed_button_and_non_upgradable_text(monkeypatch) -> None:
    """Returns True with 0 clicks on non-upgradable OCR or dimmed power_up button."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]

    # Case A: "不可强化" text in left pane
    fake_auto.ocr_texts = ["不可强化"]
    assert shop.ego_gift_to_power_up() is True
    assert clicks == []

    # Case B: normal text, but button area around (300, 350) is dimmed
    fake_auto.ocr_texts = ["未知饰品"]
    arr = np.full((500, 1000, 3), 200, dtype=np.uint8)
    arr[300:400, 200:400] = [75, 75, 75]
    fake_auto.screenshot = Image.fromarray(arr)
    assert shop.ego_gift_to_power_up() is True
    assert clicks == []


def test_enhance_gifts_skips_dimmed_inventory_cards(monkeypatch) -> None:
    """Darkened cards in enhance grid are skipped while bright cards are selected and enhanced."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    arr = np.full((500, 1000, 3), 30, dtype=np.uint8)
    arr[290:410, 690:810] = [200, 200, 200]  # bright card at (750, 350)
    fake_auto.screenshot = Image.fromarray(arr)
    fake_auto.find_map["mirror/shop/sort_button_assets.png"] = [(500, 200)]
    fake_auto.find_map["mirror/shop/enhance_gifts/burn.png"] = [[(600, 350), (750, 350)]]
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: True)

    shop.enhance_gifts()
    assert (600, 350) not in clicks
    assert (750, 350) in clicks


def test_buy_gifts_buys_poise_tremor_when_rich_and_caps_outer_passes(monkeypatch) -> None:
    """Rich/super-rich shelves buy unprotected poise/tremor gifts and exit within 10 outer passes."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.max_normal_refresh = 20
    shop.second_system_action = [1, 0, 1, 1]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 2200)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]
    fake_auto.click_map["mirror/shop/refresh_confirm_assets.png"] = [True] * 25
    fake_auto.find_map["mirror/shop/refresh_confirm_assets.png"] = [None]
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_poise.png"] = [[(620, 320)]] + [None] * 15
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_tremor.png"] = [[(780, 320)]] + [None] * 15
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True, True]
    shelf_flip = {"n": 0}

    def alternating_shot(**kw):
        shelf_flip["n"] += 1
        fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=180 if shelf_flip["n"] % 2 else 220)
        return fake_auto.screenshot

    monkeypatch.setattr(fake_auto, "take_screenshot", alternating_shot)
    shop.buy_gifts()
    assert (620, 320) in clicks
    assert (780, 320) in clicks
    assert clicks.count((700, 100)) <= 10


def test_enhance_gifts_prioritizes_piece_and_includes_poise(monkeypatch) -> None:
    """enhance_gifts upgrades piece_of_relationship first and also scans unprotected poise."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/sort_button_assets.png"] = [(500, 200)]
    fake_auto.find_map["mirror/shop/must_purchase/piece_of_relationship.png"] = [(610, 310), None]
    fake_auto.find_map["mirror/shop/enhance_gifts/poise.png"] = [[(760, 310)], None]
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: True)

    shop.enhance_gifts()
    assert (610, 310) in clicks
    assert (760, 310) in clicks
    assert clicks.index((610, 310)) < clicks.index((760, 310))


def test_buy_gifts_stops_on_low_cost_and_unaffordable_refresh(monkeypatch) -> None:
    """Broke state skips buying/refresh; red Cost text or low post-refresh reserve skips refresh."""
    _mod, shop, fake_auto, clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(620, 300)]]
    fake_auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]

    # Case A: cost=80 (< 100) exits immediately with zero shelf or refresh clicks
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 80)
    shop.buy_gifts()
    assert clicks == []
    assert elem_clicks == []

    # Case B: cost=260, red Cost pixels on refresh button -> 0 clicks on refresh (700, 100)
    clicks.clear()
    arr = np.full((500, 1000, 3), 200, dtype=np.uint8)
    arr[95:140, 640:760] = [235, 40, 40]
    fake_auto.screenshot = Image.fromarray(arr)
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 260)
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [None]
    shop.buy_gifts()
    assert (700, 100) not in clicks

    # Case C: cost=300, refresh OCR shows cost=200 (300 < 200 + 150 reserve) -> skipped
    clicks.clear()
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.ocr_texts = ["200"]
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 300)
    shop.buy_gifts()
    assert (700, 100) not in clicks


def test_tier_price_checks_ignore_red_art_and_accept_amber_but_reject_red_digits(monkeypatch):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 3956)
    pixels = np.full((1440, 2560, 3), 12, dtype=np.uint8)
    pixels[840:899, 1200:1280] = (235, 30, 30)
    pixels[933:951, 1235:1291] = (235, 121, 2)
    pixels[933:951, 1541:1597] = (235, 36, 32)
    auto.screenshot = Image.fromarray(pixels)
    auto.find_map["mirror/shop/level_III_to_buy.png"] = [[(1210, 801), (1517, 801)]]
    assert not mod._has_red_cost_text(auto.screenshot, (1220, 925, 1300, 960))
    assert mod._has_red_cost_text(auto.screenshot, (1526, 925, 1606, 960))
    shop.buy_gifts()
    assert clicks == [(1210, 801)]


def test_buy_gifts_skips_unaffordable_card_price_and_red_purchase(monkeypatch) -> None:
    """Shelf price > cost skips card; red purchase button aborts purchase click cleanly."""
    _mod, shop, fake_auto, clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 140)
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(580, 300), (820, 300)]]
    fake_auto.find_map["mirror/shop/purchase_assets.png"] = [(260, 420)]

    # Draw red Cost text on purchase button region around (260, 420) far from cards
    arr = np.full((500, 1000, 3), 200, dtype=np.uint8)
    arr[415:465, 200:320] = [230, 35, 35]
    fake_auto.screenshot = Image.fromarray(arr)

    def fake_ocr(roi, **_kw):
        # Card 1 at (580, 300) price ROI below y=335 says "250"; card 2 at (820, 300) says "120"
        if roi[0] <= 580 <= roi[2] and roi[1] >= 320:
            return ["250"]
        if roi[0] <= 820 <= roi[2] and roi[1] >= 320:
            return ["120"]
        return []

    monkeypatch.setattr(fake_auto, "get_text_from_screenshot", fake_ocr)
    shop.buy_gifts()
    assert (580, 300) not in clicks
    assert (820, 300) in clicks
    assert "mirror/shop/purchase_assets.png" not in elem_clicks


def test_enhance_gifts_skips_low_cost_and_max_badge_and_red_button(monkeypatch) -> None:
    """Low Cost (<75) skips enhance screen; '++' badge cards are skipped; red power_up returns False cleanly."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/sort_button_assets.png"] = [(500, 200)]

    # Case A: cost=60 exits before entering enhance UI
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 60)
    assert shop.enhance_gifts() is True
    assert clicks == []

    # Case B: '++' badge on (600, 350) skipped; bright unmaxed (750, 350) clicked
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: 400)
    fake_auto.find_map["mirror/shop/enhance_gifts/burn.png"] = [[(600, 350), (750, 350)]]

    def fake_ocr(roi, **_kw):
        if roi[0] >= 605 and roi[2] <= 675 and roi[3] <= 345:
            return ["++"]
        return []

    monkeypatch.setattr(fake_auto, "get_text_from_screenshot", fake_ocr)
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: True)
    shop.enhance_gifts()
    assert (600, 350) not in clicks
    assert (750, 350) in clicks

    # Case C: ego_gift_to_power_up sees red Cost pixels on power_up button with cost=50 -> returns False with 0 clicks
    clicks.clear()
    _mod2, shop2, fake_auto2, clicks2, _el2, _sc2 = _load_in_shop(monkeypatch)
    arr = np.full((500, 1000, 3), 200, dtype=np.uint8)
    arr[345:395, 250:350] = [235, 30, 30]
    fake_auto2.screenshot = Image.fromarray(arr)
    fake_auto2.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    monkeypatch.setattr(shop2, "_get_cost", lambda **_kw: 50)
    assert shop2.ego_gift_to_power_up() is False
    assert clicks2 == []


@pytest.mark.parametrize("mode", ["farm_hard", "endless_rich_shop"])
@pytest.mark.parametrize("layout", ["inventory", "overlay", "recipe"])
def test_fusion_header_strip_excludes_scrollbar_and_dungeon_background(monkeypatch, mode, layout):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    setattr(shop, mode, True)
    auto.screenshot = Image.new("L", (2560, 1440), 20)
    autoscan = auto.find_element
    seen = []
    labels = {"inventory": [(1269, 462)], "overlay": [], "recipe": [(1269, 462), (1269, 731)]}[layout]
    monkeypatch.setattr(shop, "enter_fuse", lambda: True)
    monkeypatch.setattr(shop, "_record_recipe_gap", lambda shot, found, below: seen.append(found))

    def find(path, **kwargs):
        if path.endswith("/fuse_label.png"):
            assert kwargs["take_screenshot"] and kwargs["threshold"] == .85
            x, y, right, bottom = kwargs.get("my_crop", (0, 0, 2560, 1440))
            return [(i, j) for i, j in [*labels, (2234, 477), (169, 236), (793, 218)]
                    if x <= i-14 and i+15 < right and y <= j-44 and j+44 < bottom]
        return autoscan(path, **kwargs)

    monkeypatch.setattr(auto, "find_element", find)
    shop.fuse_system_gifts()
    assert not clicks and seen == [labels]


@pytest.mark.parametrize("mode", ["farm_hard", "endless_rich_shop"])
@pytest.mark.parametrize("header,slots", [(462, 10), (731, 5), (918, 0)])
def test_aggressive_fusion_only_attempts_visible_inventory(monkeypatch, header, slots, mode):
    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    setattr(shop, mode, True)
    shop.the_first_line_position = 697 if header != 462 else 966
    auto.screenshot = Image.new("L", (2560, 1440), 20)
    auto.screenshot.paste(120, (1444, header-16, 1532, header+16))
    centers = [(1364 + i % 5 * 190, header + 135 + i // 5 * 190) for i in range(10)]
    for x, y in centers[1:]:
        auto.screenshot.putpixel((x, y), 170)
    auto.find_map["mirror/shop/fuse_label.png"] = [[(1269, header)]]
    shop.fuse_useless_gifts_aggressive()
    assert clicks == centers[1:slots]
    assert shop.the_first_line_position == header + 235


@pytest.mark.parametrize("scope", ["farm_hard", "endless_rich_shop", "ordinary", "other_size"])
def test_discard_scan_is_limited_to_the_inventory_boundary(monkeypatch, scope):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.farm_hard = scope in ("farm_hard", "other_size")
    shop.endless_rich_shop = scope == "endless_rich_shop"
    shop.fuse_aggressive_switch = False
    shop.shop_sell_list = ["burn"]
    monkeypatch.setattr(mod, "must_be_abandoned", ["disposable"])
    auto.screenshot = Image.new("L", (1920, 1080) if scope == "other_size" else (2560, 1440))
    scans = []
    orig = auto.find_element

    def find(name, **kwargs):
        if name == "disposable" or name.endswith("/burn.png"):
            scans.append(kwargs.get("my_crop"))
            return [(1356, 590)] if name == "disposable" else []
        return orig(name, **kwargs)

    monkeypatch.setattr(auto, "find_element", find)
    shop.fuse_useless_gifts()
    assert not clicks and len(scans) == 2
    if scope in ("ordinary", "other_size"):
        assert scans == [None, None]
    else:
        for left, top, right, bottom in scans:
            assert 1110 < left <= 1260 and 330 < top <= 420
            assert 2205 <= right < 2230 and 985 <= bottom < 1050


@pytest.mark.parametrize("labels", [[], [(1269, 462)]])
def test_missing_fusion_header_cannot_reuse_a_previous_visits_grid(monkeypatch, labels):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.farm_hard = shop.fuse_aggressive_switch = True
    shop.the_first_line_position = 697
    auto.screenshot = Image.new("L", (2560, 1440), 20)
    auto.find_map["mirror/shop/fuse_label.png"] = [labels]
    shop.fuse_useless_gifts_aggressive()
    assert shop.the_first_line_position is None
    monkeypatch.setattr(mod, "must_be_abandoned", ["disposable"])
    auto.find_map["disposable"] = [[(1356, 865), (1548, 865), (1740, 865)]]
    shop.fuse_useless_gifts()
    assert not clicks


def test_fuse_level_IV_skips_starlight_when_disabled(monkeypatch) -> None:
    """use_starlight=False disables Starlight confirmation even during Level IV synthesis."""
    _mod, shop, fake_auto, _clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    assert shop.use_starlight is False
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/fuse_label.png"] = [[(400, 200)]]
    fake_auto.find_map["mirror/shop/fuse_90%_assets.png"] = [(600, 600)]
    fake_auto.find_map["mirror/shop/fusion_level_IV_gift_assets.png"] = [(600, 500)]
    fake_auto.find_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [None, (700, 700)]
    fake_auto.click_map["mirror/shop/fuse_use_starlight_assets.png"] = [True]
    fake_auto.click_map["mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png"] = [True]
    fake_auto.click_map["mirror/road_in_mir/ego_gift_get_confirm_assets.png"] = [True]

    shop.fuse_useless_gifts_aggressive()
    assert "mirror/shop/fuse_use_starlight_assets.png" not in elem_clicks
    assert "mirror/shop/enhance_and_fuse_and_sell_confirm_assets.png" in elem_clicks


def test_after_fuse_IV_and_enter_fuse_accept_int_second_system_action(monkeypatch) -> None:
    """second_system_action=[1,1,1,1] (ints) enables second-system IV synthesis instead of falling back to sell mode."""
    _mod, shop, fake_auto, _clicks, elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    assert shop.second_system is True
    assert shop.second_system_select == "bleed"
    assert shop.second_system_action == [1, 1, 1, 1]
    assert shop.after_level_IV is True
    assert shop.after_level_IV_select == 2

    shop.after_fuse_IV()
    assert shop.fuse_IV is True
    assert shop.fuse_switch is True
    assert shop.fuse_aggressive_switch is True

    fake_auto.click_map["mirror/shop/keyword/keyword_bleed.png"] = [True]
    fake_auto.click_map["mirror/shop/fuse_gift_confirm_assets.png"] = [True]
    shop.enter_fuse()
    assert "mirror/shop/keyword/keyword_bleed.png" in elem_clicks


def test_get_cost_rejects_pure_letter_labels_and_uses_heal_wide_fallback(monkeypatch) -> None:
    """_get_cost rejects pure-letter OCR like 'OST'/'SINICOST' and uses wide top-right pill fallback in heal."""
    mod, shop, fake_auto, *_ = _load_in_shop(monkeypatch)
    real_get_cost = mod.Shop._get_cost.__get__(shop, mod.Shop)
    monkeypatch.setattr(
        mod,
        "ImageUtils",
        SimpleNamespace(load_image=lambda _p: object(), get_bbox=lambda _img: (100, 100, 200, 140)),
    )
    fake_auto.screenshot = Image.new("RGB", (2560, 1440), (20, 20, 20))

    # 1) Pure-letter UI labels must never translate into fake numbers via O->0/S->5/I->1
    fake_auto.ocr_texts = ["OST"]
    assert real_get_cost(in_heal=True, report_health=False) == -1
    fake_auto.ocr_texts = ["SINICOST"]
    assert real_get_cost(in_heal=True, report_health=False) == -1

    # 2) Valid numeric / minimal-noise Cost remains supported
    fake_auto.ocr_texts = ["*5,980"]
    assert real_get_cost(in_heal=False, report_health=False) == 5980
    fake_auto.ocr_texts = ["598O"]
    assert real_get_cost(in_heal=False, report_health=False) == 5980

    # 3) Clipped single digit on tight heal bbox is rescued by wide top-right pill fallback
    def fake_get_text(bbox, **_kw):
        # Wide fallback spans x1 >= 0.80*2560 = 2048 -> return full "409"; tight mock bbox returns "9"
        if bbox[0] >= 2000:
            return ["409"]
        return ["9"]

    monkeypatch.setattr(fake_auto, "get_text_from_screenshot", fake_get_text)
    assert real_get_cost(in_heal=True, report_health=False) == 409


def test_heal_sinner_seeds_main_shop_cost_and_ignores_unseeded_single_digit_misread(monkeypatch) -> None:
    """heal_sinner seeds Cost from Main Shop and rejects single-digit '9' misreads without red price text."""
    mod, shop, fake_auto, _clicks, elem_clicks, _ = _load_in_shop(monkeypatch)
    shop.expert_advisor = SimpleNamespace(
        watchdog=SimpleNamespace(memory={"needs_shop_revive": True}),
        memory_path=None,
    )
    fake_auto.screenshot = Image.new("RGB", (2560, 1440), (20, 20, 20))

    # stage 0: Main Shop (cost=800 -> seeded) -> click heal_sinner -> stage 1
    # stage 1: Screen 1 -> 复活一名罪人 + 确认 -> stage 2 (last_known_cost=700)
    # stage 2: Screen 3 (额外恢复, cost OCR misreads '9') -> ignored -> click 额外恢复 -> stage 3
    # stage 3: Screen 1 -> 复活一名罪人 + 确认 -> stage 4 (last_known_cost=600)
    # stage 4: Screen 3 -> click 额外恢复 -> stage 5
    # stage 5: Screen 1 -> 复活一名罪人 returns False (no_dead_left) -> heal_all -> stage 6 -> return -> Main Shop
    stage = {"n": 0}
    revive_calls = {"n": 0}

    def fake_find(path: str, **kwargs):
        if kwargs.get("take_screenshot"):
            fake_auto.take_screenshot()
        s = stage["n"]
        if path == "mirror/shop/shop_coins_assets.png":
            return (200, 100) if s in (0, 6) else None
        if path == "mirror/shop/heal_sinner/heal_sinner_return_assets.png":
            return (100, 100) if s in (1, 3, 5) else None
        if path == "额外恢复":
            return (1600, 700) if s in (2, 4) else None
        if path == "mirror/shop/heal_sinner/heal_all_sinner_assets.png":
            return (1500, 300) if s == 5 else None
        return None

    def fake_click(path: str, **kwargs) -> bool:
        if kwargs.get("take_screenshot"):
            fake_auto.take_screenshot()
        elem_clicks.append(path)
        s = stage["n"]
        if path == "mirror/shop/heal_sinner/heal_sinner_assets.png" and s == 0:
            stage["n"] = 1
            return True
        if path == "复活一名罪人" and s in (1, 3):
            if revive_calls["n"] >= 2:
                return False
            return True
        if path == "确认" and s in (1, 3):
            revive_calls["n"] += 1
            stage["n"] = 2 if revive_calls["n"] == 1 else 4
            return True
        if path == "额外恢复" and s in (2, 4):
            stage["n"] = 3 if s == 2 else 5
            return True
        if path == "mirror/shop/heal_sinner/heal_all_sinner_assets.png" and s == 5:
            return True
        if path == "mirror/shop/heal_sinner/heal_sinner_return_assets.png" and s == 5:
            stage["n"] = 6
            return True
        return False

    fake_auto.find_element = fake_find
    fake_auto.click_element = fake_click
    monkeypatch.setattr(
        mod.ocr,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            txts=("选择要复活的罪人。", "选择") if stage["n"] in (1, 3) else ("结果",),
            boxes=(
                np.array(
                    [
                        [[100, 200], [300, 200], [300, 240], [100, 240]],
                        [[2200, 1270], [2340, 1270], [2340, 1320], [2200, 1320]],
                    ]
                )
                if stage["n"] in (1, 3)
                else np.zeros((1, 4, 2))
            ),
        ),
    )
    monkeypatch.setattr(shop, "_get_cost", lambda in_heal=False, report_health=True: 800 if not in_heal else 9)

    import module.expert.self_audit as _sa

    monkeypatch.setattr(_sa, "save_learned_memory", lambda *_a, **_kw: None)
    shop.heal_sinner()

    assert revive_calls["n"] == 2
    assert elem_clicks.count("额外恢复") == 2
    assert stage["n"] == 6


@pytest.mark.parametrize("known,price,returned,confirmed", [
    (False, "100", "800", True), (True, "100", "800", True),
    (True, "10?", "800", False), (False, "100", "700", False),
    (True, "100", "", False),
])
def test_hard_floor6_shop_forces_heal_and_detects_bar_revive(
    monkeypatch, tmp_path, known, price, returned, confirmed,
) -> None:
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    import module.expert.self_audit as _sa
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, _fake_auto, _clicks, _elem_clicks, _ = _load_in_shop(monkeypatch)
    shop.do_not_heal = True
    shop.do_not_sell = True
    shop.do_not_buy = True
    shop.do_not_fuse = True
    shop.do_not_enhance = True
    shop.skill_replacement = False
    shop.expert_advisor = SimpleNamespace(
        hard_mode=True,
        watchdog=SimpleNamespace(memory={"needs_shop_revive": False}),
        memory_path=tmp_path / "learned_memory.json",
    )

    heal_calls: list[bool] = []
    monkeypatch.setattr(shop, "heal_sinner", lambda always_check_revive=False: heal_calls.append(bool(always_check_revive)))
    shop.in_shop(8)
    assert heal_calls == [True]

    mod2, shop2, fake_auto, _clicks2, clicked, _ = _load_in_shop(monkeypatch)
    shop2.do_not_heal = True
    _track_shop(shop2, fake_auto, tmp_path, 900)
    shop2.expert_advisor.watchdog = SimpleNamespace(memory={"needs_shop_revive": known})
    shop2.expert_advisor.memory_path = tmp_path / "learned_memory.json"
    fake_auto.screenshot = Image.new("RGB", (2560, 1440), (15, 15, 15))
    fake_auto.take_screenshot = lambda: fake_auto.screenshot
    monkeypatch.setattr(_sa, "save_learned_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        mod2.ScreenShot,
        "take_screenshot",
        staticmethod(lambda gray=False: Image.new("RGB", (2560, 1440), (15, 15, 15))),
    )

    stage = {"n": 0}
    dead_state = {"revived": False}

    def read_field(box):
        if box == (2215, 180, 2420, 275):
            assert stage["n"] in (2, 4), "result animation cannot confirm a debit"
            return "900" if stage["n"] == 2 else returned
        if box == (2348, 800, 2435, 888):
            return price
        return ""

    monkeypatch.setattr(shop2, "_shop_field", read_field)

    def fake_find(target, **kwargs):
        if kwargs.get("take_screenshot"):
            fake_auto.take_screenshot()
        s = stage["n"]
        if target == "mirror/shop/shop_coins_assets.png":
            return (100, 100) if s in (0, 5) else None
        if target == "mirror/shop/heal_sinner/heal_sinner_return_assets.png":
            return (200, 200) if s in (1, 4) else None
        if target == "选择要复活":
            return (300, 300) if s == 2 else None
        if target in {"额外恢复", "选择恢复类型"}:
            return (400, 400) if s == 3 else None
        return None

    def fake_click(target, **_kw):
        clicked.append(target)
        s = stage["n"]
        if target == "mirror/shop/heal_sinner/heal_sinner_assets.png" and s == 0:
            stage["n"] = 1
            return True
        if target == "复活一名罪人" and s == 1 and not dead_state["revived"]:
            stage["n"] = 2
            return True
        if target == "额外恢复" and s == 3:
            stage["n"] = 4
            return True
        if target == "mirror/shop/heal_sinner/heal_all_sinner_assets.png" and s == 4:
            return True
        if target == "mirror/shop/heal_sinner/heal_sinner_return_assets.png" and s == 4:
            stage["n"] = 5
            return True
        return False

    fake_auto.find_element = fake_find
    fake_auto.click_element = fake_click
    monkeypatch.setattr(
        mod2,
        "detect_revivable_sinner_slots",
        lambda _bgr: [] if dead_state["revived"] else [(2, 494, 1315)],
    )
    monkeypatch.setattr(shop2, "_get_cost", lambda in_heal=False, report_health=True: 900 if not in_heal else 800)
    monkeypatch.setattr(
        mod2.ocr,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            txts=("选择要复活", "选择") if stage["n"] == 2 else ("结果",),
            boxes=(
                np.array(
                    [
                        [[100, 200], [300, 200], [300, 240], [100, 240]],
                        [[2200, 1270], [2340, 1270], [2340, 1320], [2200, 1320]],
                    ]
                )
                if stage["n"] == 2
                else np.zeros((1, 4, 2))
            ),
        ),
    )

    orig_click_select = fake_auto.mouse_click

    def track_select_click(x, y):
        orig_click_select(x, y)
        if stage["n"] == 2 and x >= 2000:
            dead_state["revived"] = True
            stage["n"] = 3

    fake_auto.mouse_click = track_select_click
    shop2.heal_sinner(always_check_revive=True)

    assert "复活一名罪人" in clicked
    assert "mirror/shop/heal_sinner/heal_all_sinner_assets.png" in clicked
    assert stage["n"] == 5
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit.get("single_revive") == ({"count": 1, "spent": 100} if confirmed else None)
    assert sum(a["kind"] == "single_revive" for a in visit.get("unconfirmed_actions", ())) == int(not confirmed)
    assert sum(x >= 2000 for x, _ in _clicks2) == 1


def test_heal_sinner_option3_probe_falls_back_when_disabled(monkeypatch, tmp_path) -> None:
    """When Screen-1 Option-3 click does not open Screen-2, no false dead sinners are queued."""
    from types import SimpleNamespace

    from PIL import Image

    import module.expert.self_audit as _sa

    mod, shop, fake_auto, _clicks, clicked, _ = _load_in_shop(monkeypatch)
    shop.do_not_heal = True
    shop.expert_advisor = SimpleNamespace(
        hard_mode=True,
        watchdog=SimpleNamespace(memory={"needs_shop_revive": False}),
        memory_path=tmp_path / "learned_memory.json",
    )
    fake_auto.screenshot = Image.new("RGB", (2560, 1440), (15, 15, 15))
    fake_auto.take_screenshot = lambda: fake_auto.screenshot
    monkeypatch.setattr(_sa, "save_learned_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(shop, "_get_cost", lambda in_heal=False, report_health=True: 900 if not in_heal else 800)

    stage = {"n": 0}

    def fake_find(target, **kwargs):
        if kwargs.get("take_screenshot"):
            fake_auto.take_screenshot()
        s = stage["n"]
        if target == "mirror/shop/shop_coins_assets.png":
            return (100, 100) if s in (0, 2) else None
        if target == "mirror/shop/heal_sinner/heal_sinner_return_assets.png":
            return (200, 200) if s == 1 else None
        return None  # 选择要复活 never opens

    def fake_click(target, **_kw):
        clicked.append(target)
        s = stage["n"]
        if target == "mirror/shop/heal_sinner/heal_sinner_assets.png" and s == 0:
            stage["n"] = 1
            return True
        if target == "复活一名罪人" and s == 1:
            return True  # click happens once, Screen 2 never opens
        if target == "mirror/shop/heal_sinner/heal_all_sinner_assets.png" and s == 1:
            return True
        if target == "mirror/shop/heal_sinner/heal_sinner_return_assets.png" and s == 1:
            stage["n"] = 2
            return True
        return False

    fake_auto.find_element = fake_find
    fake_auto.click_element = fake_click
    detect_calls = {"n": 0}
    monkeypatch.setattr(
        mod,
        "detect_revivable_sinner_slots",
        lambda _bgr: detect_calls.__setitem__("n", detect_calls["n"] + 1) or [(0, 100, 1315)],
    )

    shop.heal_sinner(always_check_revive=True)
    assert clicked.count("复活一名罪人") == 1
    assert detect_calls["n"] == 0
    assert "mirror/shop/heal_sinner/heal_all_sinner_assets.png" in clicked
    assert stage["n"] == 2


def test_get_cost_quiet_suppresses_error_and_health_gate(monkeypatch) -> None:
    """quiet=True / report_health=False sub-screen cost reads emit zero log.error or health failures."""
    from types import SimpleNamespace

    from PIL import Image

    mod, shop, fake_auto, *_ = _load_in_shop(monkeypatch)
    monkeypatch.setattr(shop, "_get_cost", mod.Shop._get_cost.__get__(shop, mod.Shop))
    monkeypatch.setattr(
        mod,
        "ImageUtils",
        SimpleNamespace(load_image=lambda _p: None, get_bbox=lambda _img: (0, 0, 10, 10)),
    )
    fake_auto.ocr_texts = []
    fake_auto.screenshot = Image.new("RGB", (2560, 1440), (10, 10, 10))
    errors: list[str] = []
    debugs: list[str] = []
    monkeypatch.setattr(mod.log, "error", lambda msg, *_a, **_kw: errors.append(str(msg)))
    monkeypatch.setattr(mod.log, "debug", lambda msg, *_a, **_kw: debugs.append(str(msg)))
    health_calls: list[object] = []
    shop.expert_advisor = SimpleNamespace(
        health_gate=SimpleNamespace(record_shop_cost_read=lambda val: health_calls.append(val))
    )

    assert shop._read_cost_quiet(report_health=False) == -1
    assert errors == []
    assert any("子界面跳过剩余金钱识别" in d for d in debugs)
    assert health_calls == []


def test_after_fuse_IV_dual_tier_IV_completion(monkeypatch) -> None:
    """after_level_IV_select==2 switches to second-system fuse before, and non-aggressive after."""
    mod, shop, *_ = _load_in_shop(monkeypatch)
    infos: list[str] = []
    monkeypatch.setattr(mod.log, "info", lambda msg, *_a, **_kw: infos.append(str(msg)))
    shop.after_level_IV = True
    shop.after_level_IV_select = 2
    shop.second_system = True
    shop.second_system_action = [1, 1, 1, 1]
    shop.fuse_second_IV = False
    shop.fuse_aggressive_switch = False

    shop.after_fuse_IV()
    assert shop.fuse_aggressive_switch is True
    assert not any("设置出错" in m for m in infos)

    shop.fuse_second_IV = True
    shop.after_fuse_IV()
    assert shop.fuse_aggressive_switch is False
    assert any("双体系四级饰品均已合成" in m for m in infos)
    assert not any("设置出错" in m for m in infos)


def test_endless_rich_shop_buys_fodder_with_reserve_and_relaxes_refreshes(monkeypatch) -> None:
    """15F endless_rich_shop mode buys low-tier fodder above 1500 reserve and relaxes refreshes up to 8 at >=4500."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.fuse_aggressive_switch = True
    shop.max_keyword_refresh = 1
    shop.max_normal_refresh = 0
    shop.system = "bleed"
    shop.second_system = True
    shop.second_system_select = "slash"
    shop.second_system_action = [1, 1, 1, 1]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)

    # First pass at 5200 Cost -> buys charge fodder, then refreshes up to 8 passes before Cost drops
    costs = iter([5200, 5050, 5050, 4900, 4900, 4750, 4750, 4600, 4600, 4550, 4550, 4520, 4520, 4510, 4510, 4505, 4505, 1100, 1100])
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: next(costs, 1100))

    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_charge.png"] = [[(920, 320)]] + [None] * 20
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True] * 3
    fake_auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    fake_auto.find_map["mirror/shop/keyword/keyword_bleed.png"] = [(500, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_bleed.png"] = [True]
    fake_auto.find_map["mirror/shop/keyword/keyword_slash.png"] = [(600, 250)]
    fake_auto.click_map["mirror/shop/keyword/keyword_slash.png"] = [True]
    fake_auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True] * 12
    fake_auto.find_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [None]

    shop.buy_gifts()
    assert (920, 320) in clicks
    assert clicks.count((800, 100)) == 8


def test_endless_rich_shop_fodder_respects_1500_reserve_and_runs_enhance_after_fuse(monkeypatch) -> None:
    """Fodder buying stops when Cost < 1500; in_shop executes enhance_gifts when aggressive_also_enhance=True."""
    _mod, shop, fake_auto, clicks, _elem_clicks, _scrolls = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.fuse_aggressive_switch = True
    shop.aggressive_also_enhance = True
    shop.do_not_enhance = False
    shop.max_keyword_refresh = 0
    shop.max_normal_refresh = 0
    shop.system = "bleed"
    shop.second_system = True
    shop.second_system_select = "slash"
    shop.second_system_action = [1, 1, 1, 1]
    monkeypatch.setattr(shop, "replacement_skill", lambda: None)

    # Cost starts at 2600 -> buys first fodder (burn), budget drops to 1400 (<1500 reserve) -> skips charge fodder!
    costs = iter([2600, 1400, 1400, 1400])
    monkeypatch.setattr(shop, "_get_cost", lambda **_kw: next(costs, 1400))
    fake_auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(640, 320)]]
    fake_auto.find_map["mirror/shop/enhance_gifts/shop_charge.png"] = [[(920, 320)]]
    fake_auto.click_map["mirror/shop/purchase_assets.png"] = [True, True]

    shop.buy_gifts()
    assert (640, 320) in clicks
    assert (920, 320) not in clicks

    # Now verify in_shop calls both fuse_gift and enhance_gifts when aggressive_also_enhance=True
    stages: list[str] = []
    shop.skill_replacement = False
    shop.do_not_heal = True
    shop.do_not_sell = True
    shop.do_not_buy = True
    shop.do_not_fuse = False
    shop.fuse_switch = True
    monkeypatch.setattr(shop, "fuse_gift", lambda: stages.append("fuse"))
    monkeypatch.setattr(shop, "enhance_gifts", lambda: stages.append("enhance"))
    fake_auto.find_map["mirror/shop/shop_coins_assets.png"] = [(100, 100)]
    fake_auto.find_map["mirror/road_in_mir/legend_assets.png"] = [(50, 50)]
    shop.in_shop(layer=11)
    assert stages == ["fuse", "enhance"]


@pytest.mark.parametrize(("texts", "blocked"), [
    (["√", "强化"], False),
    (["购买", "180"], False),
    (["购买 3", "181"], True),
    (["购买 1,200"], True),
    (["经费不足", "100"], True),
])
def test_shop_button_checks_status_and_price_from_one_read(monkeypatch, texts, blocked):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    reads = []
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: reads.append(box) or texts)
    assert mod._is_button_unaffordable(auto.screenshot, (300, 240), 1, 200, reserve_after=20, max_cost=1500) is blocked
    assert reads == [(160, 195, 440, 315)]


@pytest.mark.parametrize("retry", [["购买", "201"], ["无法购买", "100"]])
def test_shop_button_rechecks_empty_read_and_never_caches_next_offer(monkeypatch, retry):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    reads = []
    answers = iter([[], retry, ["购买", "120"]])

    def read(box):
        reads.append(box)
        return next(answers)

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    assert mod._is_button_unaffordable(auto.screenshot, (300, 240), 1, 200)
    assert not mod._is_button_unaffordable(auto.screenshot, (300, 240), 1, 200)
    assert len(reads) == 3


def test_infinity_protects_upgrades_using_only_a_single_reliable_price(monkeypatch):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)

    def blocked(balance, texts, pos=(300, 240)):
        auto.ocr_texts = texts
        return mod._is_button_unaffordable(auto.screenshot, pos, 1, balance, reserve_after=1500)

    assert not blocked(1680, ["购买", "180"])
    assert blocked(1679, ["180"])
    assert blocked(1680, ["购买 180", "240"])
    assert blocked(1680, ["未识别"])
    assert blocked(1680, ["180"], None)
    assert blocked(2700, ["1,200"])
    assert blocked(2700, ["无法购买", "180"])
    assert not blocked(2499, [])


def test_infinity_keyword_refresh_matches_purchase_unlock_and_budget(monkeypatch):
    _, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.max_keyword_refresh = 2
    shop.max_normal_refresh = 0
    shop.second_system_setting = 0
    shop.second_system_action = [1, 1, 1, 1]
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    auto.find_map["mirror/shop/keyword/keyword_bleed.png"] = [(600, 250)]
    auto.click_map["mirror/shop/keyword/keyword_bleed.png"] = [True]
    auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True]
    for fused, buy, quote, expected in (
        (False, 1, "180", ["burn", "burn"]),
        (True, 1, "180", ["burn", "bleed"]),
        (True, 0, "180", ["burn", "burn"]),
        (True, 1, "181", ["burn"]),
        (True, 1, "???", ["burn"]),
    ):
        clicks.clear()
        actions.clear()
        auto.ocr_texts = [quote]
        shop.fuse_IV = fused
        shop.second_system_action[1] = buy
        costs = iter([2600, 2600, 1680, 1680, 1500, 1500])
        monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(costs, 1500))
        shop.buy_gifts()
        assert clicks.count((800, 100)) == len(expected)
        assert [a for a in actions if "/keyword/" in a] == [f"mirror/shop/keyword/keyword_{k}.png" for k in expected]

def test_infinity_upgrade_ranks_known_team_tiers_and_preserves_unreadable_slots(monkeypatch):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system = "bleed"
    shop.second_system = False
    image = np.full((1440, 2560), 14, np.uint8)
    cards = [(2099, 699), (1549, 882), (1916, 882), (2099, 882)]
    for (x, y), rank in zip(cards, (1, 2, 0, 3)):
        tile = image[y - 76:y + 76, x - 76:x + 76]
        tile[6:-6, 6:-6] = 72
        tile[16:-16, 16:-16] = 24
        for i in range(rank):
            left = x - 55 + 12 * i - 6 * (rank - 1)
            image[y - 68:y - 27, left:left + 6] = 187
    tags = [(x + 58, y + 58) for x, y in cards]
    for h in (1440, 1080):
        s = h / 1440
        screen = Image.fromarray(image).resize((round(2560 * s), h))
        scaled = [(round(x * s), round(y * s)) for x, y in tags]
        assert [mod._upgrade_tier(screen, tag, s) for tag in scaled] == [1, 2, None, 3]
        assert mod._rank_upgrade_tags(screen, scaled, s) == [scaled[i] for i in (3, 1, 2, 0)]
        assert mod._upgrade_tier(Image.new("L", screen.size, 240), scaled[0], s) is None
    auto.screenshot = Image.fromarray(image)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(2220, 311)]
    auto.find_map["mirror/shop/enhance_gifts/bleed.png"] = [tags]
    attempts = []
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: attempts.append(clicks[-1]) or True)
    monkeypatch.setattr(auto, "mouse_scroll", lambda *_: False)
    shop.enhance_gifts()
    assert attempts == [cards[i] for i in (3, 1, 2, 0)]

def test_shop_observes_only_visible_balances_and_verified_debits(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    _mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    shop.expert_advisor = SimpleNamespace(decision_ledger=DecisionLedger(tmp_path), hard_mode=True)
    shop.endless_rich_shop = True
    shop.skill_replacement = False
    shop.do_not_sell = shop.do_not_fuse = True
    shop.max_keyword_refresh = shop.max_normal_refresh = 0
    shop.second_system = False
    shop.aggressive_also_enhance = True
    shop.system = "burn"
    monkeypatch.setattr(shop, "heal_sinner", lambda **kw: None)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(200, 300)]
    auto.find_map["mirror/shop/leave_assets.png"] = [(740, 300)]
    auto.find_map["mirror/shop/enhance_gifts/shop_burn.png"] = [[(560, 310)]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [(600, 420)]
    auto.click_map["mirror/shop/purchase_assets.png"] = [True]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(100, 100), None, (100, 100), None]
    auto.find_map["mirror/road_in_mir/legend_assets.png"] = [None, (160, 100)]
    auto.click_map["mirror/shop/leave_assets.png"] = [True]
    balance = iter([3000, 3000, 2700, 2700, 2700, 2450, 2450, 2150, 2150])
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(balance))
    monkeypatch.setattr(shop, "enhance_gifts", shop.ego_gift_to_power_up)
    shop.in_shop(13)
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["entry"] == 3000 and visit["exit"] == 2150 and visit["returned"]
    assert visit["purchase"] == {"count": 1, "spent": 300}
    assert visit["enhance"] == {"count": 2, "spent": 550}
    assert visit["unconfirmed"] == 0 and shop._decision_floor is None


def test_failed_recipe_entry_skips_duplicate_fusion_navigation(monkeypatch):
    _, shop, _, clicks, *_ = _load_in_shop(monkeypatch)
    calls = []
    monkeypatch.setattr(shop, "enter_fuse", lambda: calls.append("enter") or False)
    monkeypatch.setattr(shop, "fuse_useless_gifts", lambda: calls.append("random"))
    assert shop.fuse_gift() is False
    assert calls == ["enter"] and not clicks


def _track_shop(shop, auto, tmp_path, balance):
    from scripts.ops.mirror_decisions import DecisionLedger

    book = DecisionLedger(tmp_path)
    book.record(1, "shop_open", amount=balance)
    shop.expert_advisor = SimpleNamespace(decision_ledger=book, hard_mode=True)
    shop._decision_floor = 1
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(200, 300)]
    return book


@pytest.mark.parametrize(("quote", "message", "remaining", "confirmed"), [
    ("100", "全体罪人的体力与理智值恢复了。", 1256, True),
    ("100", "全体罪人的体力与理智值恢复了。", 1156, False),
    ("100", "全体罪人的体力与理智值恢复了。", -1, False),
    ("100", "选择要复活的罪人", 1256, False),
    ("10?", "全体罪人的体力与理智值恢复了。", 1256, False),
])
def test_party_heal_uses_quote_result_and_returned_shelf_without_more_clicks(
    monkeypatch, tmp_path, quote, message, remaining, confirmed,
):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, buttons, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 1356)
    stage = [0]
    auto.screenshot = Image.new("L", (2560, 1440))
    menu = "mirror/shop/heal_sinner/heal_sinner_return_assets.png"
    heal = "mirror/shop/heal_sinner/heal_all_sinner_assets.png"
    shelf = "mirror/shop/shop_coins_assets.png"
    fields = {(2215, 180, 2420, 275): "1356", (2331, 539, 2437, 614): quote,
              (69, 674, 1288, 880): message, (1620, 517, 2455, 652): "额外恢复。"}

    def take():
        stage[0] += 1
        assert stage[0] <= 3
        return auto.screenshot

    def lookup(path, **kw):
        if kw.get("take_screenshot"):
            take()
        if stage[0] == 2 and confirmed and kw.get("find_type") == "text":
            raise AssertionError("the confirmed result needs no second full-screen text search")
        return (5, 5) if (stage[0], path) in [(1, menu), (2, "额外恢复"), (3, shelf)] else None

    def cost(**kw):
        assert stage[0] != 2, "animation may hide the last digit"
        return 1356 if stage[0] == 1 else remaining

    auto.click_map = {heal: [True], "离开": [True]}
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: [fields[box]])
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(auto, "find_element", lookup)
    monkeypatch.setattr(shop, "_get_cost", cost)
    shop.heal_sinner()
    assert buttons == [heal, "离开"] and stage[0] == 3
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit.get("party_heal") == ({"count": 1, "spent": 100} if confirmed else None)
    assert visit["unconfirmed"] == int(not confirmed)


def test_skill_confirm_uses_new_frame_and_never_double_submits(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 520)
    shop.skill_replacement_mode = 3
    auto.find_map["mirror/shop/skill_replacement_coins.png"] = [[(40, 50), (80, 50), (120, 50)]]
    auto.find_map["mirror/shop/super_shop_skill_replacement_1_assets.png"] = [(1548, 636)]
    auto.find_map["mirror/shop/ID_skill_replace_0_purchased_assets.png"] = [(1557, 458)]
    confirms = []

    def confirm(path, **kw):
        assert kw.get("take_screenshot") is True
        confirms.append(path)
        return True

    monkeypatch.setattr(auto, "click_element", confirm)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 270)
    assert shop._replace_selected_skill(before=520, slot=1)
    assert confirms == ["mirror/shop/skill_replacement_confirm_assets.png"]
    assert clicks == [(80, 50)]
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["skill_replacement"] == {"count": 1, "spent": 250}
    assert visit["unconfirmed"] == 0


def test_skill_missing_completion_marker_keeps_delta_unattributed(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    ledger = _track_shop(shop, auto, tmp_path, 520)
    shop.skill_replacement_mode = 4
    auto.find_map["mirror/shop/skill_replacement_coins.png"] = [[(40, 50), (80, 50), (120, 50)]]
    auto.click_map["mirror/shop/skill_replacement_confirm_assets.png"] = [False, True]
    assert shop._replace_selected_skill(before=520)
    assert clicks == [(120, 50), (80, 50)]
    ledger.record(1, "shop_close", amount=270)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert "skill_replacement" not in visit
    assert visit["unconfirmed"] == 1 and visit["unattributed_delta"] == -250


def _two_skill_panels(shop, auto, monkeypatch, tmp_path):
    _track_shop(shop, auto, tmp_path, 1764)
    shop.skill_replacement_mode = 0
    auto.screenshot = Image.new("L", (2560, 1440))
    auto.find_map["mirror/shop/skill_replacement_coins.png"] = [[(830, 429), (1483, 429), (2133, 429)]]
    asset = "mirror/shop/skill_replacement_confirm_assets.png"
    auto.click_map[asset] = [True]
    auto.find_map[asset] = [(1510, 1084), None]
    auto.find_map["mirror/shop/super_shop_skill_replacement_1_assets.png"] = [(1548, 636)]
    auto.find_map["mirror/shop/ID_skill_replace_0_purchased_assets.png"] = [(1557, 458)]
    fields = {
        (1210, 250, 1378, 318): "SKILL1x2",
        (2153, 395, 2233, 463): "84",
        (2162, 394, 2233, 464): "",
        (2165, 395, 2227, 463): "",
        (438, 206, 1090, 338): "替换李箱的技能",
        (932, 947, 1623, 1030): "是否消耗84经费进行技能替换？",
        (1540, 1041, 1725, 1127): "购买",
        (1935, 225, 2057, 325): "1764",
        (2104, 223, 2227, 333): "1680",
    }
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: [fields[box]])
    return fields, asset


@pytest.mark.parametrize("slot,ordinary", [(0, False), (0, True), (1, False), (2, False)])
@pytest.mark.parametrize("issue", [None, "quantity", "different", "purchase", "cancel", "frame", "missing_title"])
def test_empty_s1_never_opens_the_disabled_quote(monkeypatch, tmp_path, issue, slot, ordinary):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    shop._skill_search_checked = slot == 0 and not ordinary
    fields[(1540, 1041, 1725, 1127)] = "购买" if issue == "purchase" else "确认"
    fields[(947, 1040, 1187, 1127)] = "未知" if issue == "cancel" else "取消"
    counts = iter(["SKILL1x0", "SKILL1x2" if issue == "quantity" else "SKILL1X0"])
    titles = iter(["" if issue == "missing_title" else "替换李箱的技能",
                   "替换堂吉诃德的技能" if issue == "different" else "替换李箱的技能"])

    def read(box):
        if box == (1192, 248, 1392, 325):
            return ["口", "SKILL1X0"]
        if box == (1210, 250, 1378, 318):
            return [next(counts)]
        if box == (438, 206, 1090, 338):
            return [next(titles)]
        return [fields[box]]

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    if issue == "frame":
        monkeypatch.setattr(auto, "take_screenshot", lambda: None)
    shelf = Image.new("L", (2560, 1440), 88)
    auto.screenshots_queue = [auto.screenshot, auto.screenshot, shelf]
    assert not shop._replace_selected_skill(before=2331, slot=slot, ordinary=ordinary)
    assert not buttons
    assert clicks == ([(1067, 1084)] if issue is None else [])
    assert (auto.screenshot is shelf) == (issue is None and slot in (1, 2))
    assert shop.replacement == 0


@pytest.mark.parametrize("tokens,skip", [
    (["口", "SKILL 1x0"], True), (["0", "SKILL1x0"], False), (["口", "SKILL1x2"], False),
    (["口", "SKILL1x0", "SKILL2x2"], False), (["SKILL 1x0", "口"], False),
])
def test_only_s1_stock_can_ignore_a_leading_square(monkeypatch, tmp_path, tokens, skip):
    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    fields[(1540, 1041, 1725, 1127)] = "确认"
    fields[(947, 1040, 1187, 1127)] = "取消"
    stock = (1210, 250, 1378, 318)
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: tokens if box == stock else [fields[box]])
    auto.screenshots_queue = [auto.screenshot]
    assert shop._shop_field(stock) == ""
    assert shop._skip_exhausted_skill() is skip
    assert clicks == ([(1067, 1084)] if skip else [])


def test_available_s1_search_keeps_the_verified_purchase_path(monkeypatch, tmp_path):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    fields[(1210, 250, 1378, 318)] = "SKILL1x2"
    shop._skill_search_checked = True
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1680)
    assert shop._replace_selected_skill(before=1764)
    assert buttons == [asset] and clicks == [(2133, 429), (1510, 1084)]


@pytest.mark.parametrize("new,valid", [(["944"], True), (["944", "?"], False), (["994"], False), ([], False)])
def test_skill_balance_excludes_separator_and_still_requires_one_exact_amount(monkeypatch, tmp_path, new, valid):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换浮士德的技能"
    fields[(438, 206, 1090, 338)] = title
    fields[(932, 947, 1623, 1030)] = "是否消耗120经费进行技能替换？"
    fields[(1935, 225, 2057, 325)] = "1064"
    reads = []

    def read(box):
        if box[1] == 223:
            reads.append(box)
            if box[0] <= 2101:
                return ["944", "?"]
            return new
        return [fields[box]]

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    error = shop._skill_quote_error((title, 120), 1064)
    assert error == (None if valid else "预计余额与报价不符")
    assert reads == [(2104, 223, 2227, 333)] and not clicks and not buttons


@pytest.mark.parametrize("case", ["ok", "old", "new", "dim", "extra", "arrow", "other_digit", "missing", "wrong_shape"])
def test_compact_skill_balance_needs_all_three_digits_arrow_and_remaining_glyph(monkeypatch, case):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    array = np.zeros((1440, 2560), np.uint8)
    for x in (2003, 2034, 2064, 2140):
        array[254:305, x:x+22] = 160
        array[262:273, x+6:x+16] = 0
    for row in range(20):
        array[269+row, 2103:2103+2*min(row+1, 20-row)] = 160
    if case == "arrow":
        array[:, 2103:2123] = 0
    if case == "extra":
        array[260:280, 2179:2190] = 160
    if case == "other_digit":
        array[280:300, 2140:2155] = 0
    if case == "missing":
        array[:, 2130:] = 0
    frame = Image.fromarray(array)
    if case == "wrong_shape":
        frame = frame.resize((1280, 720))

    def read(crop):
        value = ("888" if case == "new" else "999") if crop.shape[1] == 117 else ("24" if case == "old" else "249")
        return SimpleNamespace(txts=(value,), scores=(.94 if case == "dim" else .99,))

    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod.compact_skill_balance(frame, 249, 240) is (case == "ok")
    assert not mod.compact_skill_balance(frame, 248, 240)
    assert not mod.compact_skill_balance(frame, 249, 239)
    assert not mod.compact_skill_balance(frame, 249, 120)
    assert not clicks and not actions


@pytest.mark.parametrize("first,inner,wide,valid", [
    ("1474.", "1474", "1474", True), ("1474.", "1474", "1474.", False),
    ("1474.", "147", "1474", False), ("1474.", "1474", "1471", False),
    ("1477.", "1474", "1474", False), ("1474?", "1474", "1474", False),
])
def test_dotted_skill_prediction_needs_two_independent_clean_reads(monkeypatch, tmp_path, first, inner, wide, valid):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换希斯克利夫的技能"
    fields.update({(438, 206, 1090, 338): title, (932, 947, 1623, 1030): "是否消耗84经费进行技能替换？",
                   (1935, 225, 2057, 325): "1558", (2104, 223, 2227, 333): first,
                   (2104, 234, 2221, 320): inner, (2104, 225, 2234, 325): wide})
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: [fields[box]])
    error = shop._skill_quote_error((title, 84), 1558)
    assert error == (None if valid else "预计余额与报价不符")
    assert not clicks and not buttons


@pytest.mark.parametrize("first,second,quote,valid", [
    ("84", "84", "84", True), ("84", "B4", "84", False), ("84", "34", "84", False),
    ("34", "34", "84", False), ("89", "89", "84", False), ("84", "84", "89", False),
])
def test_skill_price_needs_two_numeric_reads_and_the_separate_quote(
        monkeypatch, tmp_path, first, second, quote, valid):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    fields[(2153, 395, 2233, 463)] = "B4"
    fields[(2162, 394, 2233, 464)] = first
    fields[(2165, 395, 2227, 463)] = second
    fields[(932, 947, 1623, 1030)] = f"是否消耗{quote}经费进行技能替换？"
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1680)
    if valid:
        assert shop._replace_selected_skill(before=1764, slot=1)
    else:
        with pytest.raises(mod.SkillQuoteRejected):
            shop._replace_selected_skill(before=1764, slot=1)
    assert buttons == [asset]
    assert clicks == [(2133, 429)] + ([(1510, 1084)] if valid else [])


def test_skill_purchase_needs_distinct_matching_quote_and_rechecks_animation(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    amounts = iter([89, 1680])
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(amounts))
    assert shop._replace_selected_skill(before=1764, slot=1)
    assert buttons == [asset] and clicks == [(2133, 429), (1510, 1084)]
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["skill_replacement"] == {"count": 1, "spent": 84}
    assert visit["unconfirmed"] == 0
    receipt = shop.expert_advisor.decision_ledger.floors[1]["shops"][0]["debits"][0]
    assert receipt["selection"] == {"sinner": "李箱", "source": "shelf"}


@pytest.mark.parametrize(("box", "value"), [
    ((2153, 395, 2233, 463), "B4"),
    ((932, 947, 1623, 1030), "是否消耗84狂气进行技能替换？"),
    ((932, 947, 1623, 1030), "是否消耗240经费进行技能替换？"),
    ((1540, 1041, 1725, 1127), "确认"),
    ((1935, 225, 2057, 325), "1763"),
    ((2104, 223, 2227, 333), "1600"),
])
def test_stale_skill_choice_or_unverified_purchase_never_submits(monkeypatch, tmp_path, box, value):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    fields[box] = value
    with pytest.raises(RuntimeError, match="未提交购买"):
        shop._replace_selected_skill(before=1764, slot=1)
    assert buttons == [asset] and clicks == [(2133, 429)]
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1 and "skill_replacement" not in visit


@pytest.mark.parametrize("issue,expected", [
    ("option", "技能选项或原价未读清"), ("prompt", "购买提示或报价不符"),
    ("button", "未识别到购买按钮"), ("sinner", "技能替换对象不符"),
    ("old", "当前余额未读清"), ("shelf", "当前余额与货架不符"), ("new", "预计余额与报价不符"),
])
def test_rejected_choice_keeps_both_original_frames_and_first_failure(monkeypatch, tmp_path, issue, expected):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    choice = Image.new("L", (2560, 1440), 31)
    quote = Image.new("L", (2560, 1440), 94)
    auto.screenshots_queue = [choice, choice, quote]
    if issue == "option":
        fields[(2153, 395, 2233, 463)] = "?"
    if issue == "prompt":
        fields[(932, 947, 1623, 1030)] = "是否消耗84狂气进行技能替换？"
    if issue == "button":
        fields[(1540, 1041, 1725, 1127)] = "确认"
    if issue == "sinner":
        def read(box):
            if box == (438, 206, 1090, 338) and auto.screenshot is quote:
                return ["替换良秀的技能"]
            return [fields[box]]
        monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    if issue == "old":
        fields[(1935, 225, 2057, 325)] = ""
    if issue == "new":
        fields[(2104, 223, 2227, 333)] = "1608"
    with pytest.raises(mod.SkillQuoteRejected, match="未提交购买"):
        shop._replace_selected_skill(before=1763 if issue == "shelf" else 1764, slot=1)
    assert buttons == [asset] and clicks == [(2133, 429)] and not auto.screenshots_queue
    visit, = compact_decisions(tmp_path)[0]["shops"]
    note = visit["skill_refusal"]
    assert note["reason"] == expected and note["slot"] == 1 and visit["unconfirmed"] == 1
    assert "skill_replacement" not in visit
    for field, value in [("choice_frame", 31), ("quote_frame", 94)]:
        with Image.open(tmp_path / note[field]) as shot:
            assert shot.getpixel((0, 0)) == value


def test_charge_materials_are_protected_before_bloody_mist(monkeypatch):
    from scripts.ops.run_mirror_cycle import _configure_mirror_team

    base = SimpleNamespace(second_system_setting=0, second_system_select=7)
    base.model_copy = lambda deep: SimpleNamespace(**vars(base))
    team = _configure_mirror_team(base, 2, "endless_15f")
    assert team.team_number == 2
    assert team.team_system == team.opening_items_system == 1
    assert team.second_system_select == 6 and team.second_system_setting == 1
    assert team.second_system_action == [1] * 4
    assert [team.sinner_order.index(i) for i in range(1, 7)] == [6, 9, 11, 5, 1, 0]
    farm2 = _configure_mirror_team(base, 2, "farm_hard")
    assert farm2.team_number == 2 and farm2.second_system_select == 6 and farm2.second_system_setting == 1
    rot1 = _configure_mirror_team(base, 1, "endless_15f")
    assert rot1.team_number == 3 and rot1.team_system == rot1.opening_items_system == 6
    assert rot1.second_system_select == 2 and rot1.second_system_setting == 1
    assert _configure_mirror_team(base, 1, "farm_hard").team_number == 3
    assert not hasattr(base, "team_number")
    _, shop, *_ = _load_in_shop(monkeypatch)
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.aggressive_save_systems = team.aggressive_save_systems
    shop.second_system_setting = team.second_system_setting
    assert not shop.fuse_IV and shop._protected_keywords() == ("bleed", "charge")
    shop.second_system_setting = 0
    assert shop._protected_keywords() == ("bleed",)
    shop.fuse_IV = True
    assert shop._protected_keywords() == ("bleed", "charge")
    shop.aggressive_save_systems = False
    assert not shop._protected_keywords()


@pytest.mark.parametrize("exit_only", [False, True])
def test_paid_shop_resume_does_not_repeat_skill_heal_sale_or_buy(monkeypatch, exit_only):
    _, shop, auto, *_ = _load_in_shop(monkeypatch)
    shop.paid_shop_floor = 7
    if exit_only:
        shop.exit_only_floor = 7
    shop.fuse_switch = True
    shop.aggressive_also_enhance = True
    attempts = []
    for name in ("replacement_skill", "heal_sinner", "sell_gifts", "buy_gifts", "fuse_gift", "enhance_gifts"):
        monkeypatch.setattr(shop, name, lambda *a, step=name, **kw: attempts.append(step))
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(200, 300)]
    auto.find_map["mirror/road_in_mir/legend_assets.png"] = [(160, 100)]
    shop.in_shop(7)
    assert attempts == ([] if exit_only else ["fuse_gift", "enhance_gifts"])
    assert shop.skill_replacement
    attempts.clear()
    shop.in_shop(8)
    assert attempts[:3] == ["replacement_skill", "heal_sinner", "buy_gifts"]


def test_skill_quote_recovery_skips_only_affected_floor_including_refresh(monkeypatch):
    _, shop, auto, *_ = _load_in_shop(monkeypatch)
    shop.skip_skill_floor = 3
    shop.do_not_sell = shop.do_not_heal = shop.do_not_enhance = shop.do_not_fuse = True
    attempts = []
    monkeypatch.setattr(shop, "replacement_skill", lambda: attempts.append("skill"))
    monkeypatch.setattr(shop, "buy_gifts", lambda: attempts.append(("refresh", shop.skill_replacement)))
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(200, 300)]
    auto.find_map["mirror/road_in_mir/legend_assets.png"] = [(160, 100)]
    shop.in_shop(3)
    assert attempts == [("refresh", False)] and shop.skill_replacement
    shop.in_shop(4)
    assert attempts[1:] == ["skill", ("refresh", True)]


def test_skill_purchase_still_open_never_charges_twice(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    auto.find_map[asset] = [(1510, 1084)]
    with pytest.raises(RuntimeError, match="停止重复提交"):
        shop._replace_selected_skill(before=1764, slot=1)
    assert buttons == [asset] and clicks == [(2133, 429), (1510, 1084)]
    assert "skill_refusal" not in compact_decisions(tmp_path)[0]["shops"][0]
    assert not list(tmp_path.glob("skill_refusal*.png"))


def test_skill_purchase_cannot_credit_unrelated_final_delta(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, *_ = _load_in_shop(monkeypatch)
    _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1200)
    assert shop._replace_selected_skill(before=1764, slot=1)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1 and "skill_replacement" not in visit


def test_keyword_refresh_measures_balance_before_skill_selection(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 520)
    shop.max_keyword_refresh = 1
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True]
    cost = [520]
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: cost[0])
    monkeypatch.setattr(shop, "_observed_shop_balance", lambda: 420 if cost[0] == 520 else 270)
    monkeypatch.setattr(shop, "replacement_skill", lambda: cost.__setitem__(0, 270))
    shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["keyword_refresh"] == {"count": 1, "spent": 100}


@pytest.mark.parametrize("start,mode,keywords,ordinary", [
    (1577, "farm_hard", 1, [0, 45]),
    (1577, "default", 1, [0, 45, 60, 75]),
    (1577, "endless_15f", 1, [0, 45, 60, 75]),
    (1800, "farm_hard", 1, [0, 45, 60, 75]),
    (1890, "farm_hard", 2, [0, 45, 60, 75]),
    (1634, "farm_hard", 1, [0, 45]),
    (1635, "farm_hard", 1, [0, 45, 60]),
])
def test_farm_rechecks_current_budget_for_bonus_refreshes(monkeypatch, tmp_path, start, mode, keywords, ordinary):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, start)
    shop.max_keyword_refresh, shop.max_normal_refresh = 1, 2
    shop.farm_hard = mode == "farm_hard"
    shop.endless_rich_shop = mode == "endless_15f"
    shop.skill_replacement = shop.second_system = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    auto.click_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [True]
    auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]
    clicks, prices = [], []

    def quote(shot, pos, scale):
        return 90 if pos == (800, 100) else [0, 45, 60, 75][len(prices)]

    def click(x, y):
        price = quote(None, (x, y), 1)
        clicks.append(price)
        if x == 700:
            prices.append(price)
        auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200 + 10 * (len(clicks) % 2))

    monkeypatch.setattr(mod, "_refresh_quote", quote)
    monkeypatch.setattr(auto, "mouse_click", click)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: start - sum(clicks))
    shop.buy_gifts()
    assert clicks == [90] * keywords + ordinary
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["free_refreshes"] == 1 and visit["unconfirmed"] == 0
    assert visit["normal_refresh"]["spent"] == sum(ordinary)


def test_normal_refresh_unchanged_shelf_has_no_confirmed_charge(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 500)
    shop.max_normal_refresh = 1
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]
    shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1 and "normal_refresh" not in visit


@pytest.mark.parametrize("case", ["free", "paid", "missing", "late", "slow_close", "pending", "no_change", "near"])
def test_dual_refresh_single_roll_has_one_confirmation_and_a_verified_target(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 500)
    shop._decision_floor = 2
    book.record(2, "shop_open", amount=500)
    shop.system, shop.second_system_select, shop.second_system_setting = "bleed", "charge", 1
    shop.endless_rich_shop = True
    shop.expert_advisor.owned_gifts = ["虔诚", "烟霾与铁丝网"] if case == "near" else []
    shop.max_keyword_refresh = 1
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    for system in ("bleed", "charge"):
        target = f"mirror/shop/keyword/keyword_{system}.png"
        auto.find_map[target] = [(500, 250)]
        auto.click_map[target] = [False, True] if case == "late" else [case != "missing"]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.click_map[confirm] = [True]
    if case in ("slow_close", "pending"):
        auto.find_map[confirm] = [(610, 310), None if case == "slow_close" else (610, 310)]
    price = 50 if case == "paid" else 0
    monkeypatch.setattr(mod, "_refresh_quote", lambda *a: price)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 500-price)

    def refresh():
        if confirm in actions and case != "no_change":
            auto.screenshot = auto.screenshot.copy()
            auto.screenshot.paste((70, 40, 20), (480, 180, 860, 280))
        return True

    monkeypatch.setattr(mod, "retry", refresh)
    shop.buy_gifts()
    assert actions.count(confirm) == int(case != "missing")
    requested = "bleed" if case == "near" else "charge"
    assert [p for p in actions if "/keyword/" in p] == [
        f"mirror/shop/keyword/keyword_{requested}.png"] * (2 if case in ("late", "missing") else 1)
    visit = compact_decisions(tmp_path)[-1]["shops"][0]
    confirmed = case not in ("missing", "pending", "no_change")
    assert visit.get("keyword_requests", []) == ([requested] if confirmed else [])
    assert visit["unconfirmed"] == int(case in ("pending", "no_change"))
    assert not visit["purchase"]["count"]
    assert "keyword_refresh" not in visit or visit["keyword_refresh"] == {"count": 1, "spent": 50}


@pytest.mark.parametrize("condition", ["two_free", "unknown", "static", "wrong_charge", "missing_option"])
def test_verified_dual_roll_alternates_without_repeating_an_uncertain_purchase(monkeypatch, tmp_path, condition):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 800)
    book.record(1, "keyword_refresh", before=800, after=800, quote=0, shelf_changed=True,
                selection={"requested_system": "bleed"})
    book.record(1, "shop_close", amount=800)
    book.record(3, "shop_open", amount=800)
    shop._decision_floor = 3
    shop.system, shop.second_system_select, shop.second_system_setting = "bleed", "charge", 1
    shop.endless_rich_shop = True
    shop.expert_advisor.owned_gifts = []
    shop.max_keyword_refresh = 2
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    for target in ("charge", "bleed"):
        asset = f"mirror/shop/keyword/keyword_{target}.png"
        auto.find_map[asset] = [(500, 250)]
        auto.click_map[asset] = [condition != "missing_option"]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.click_map[confirm] = [True]
    monkeypatch.setattr(mod, "_refresh_quote", lambda *a: 50 if condition == "wrong_charge" else 0)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 800)
    monkeypatch.setattr(shop, "_visible_shelf_balance",
                        lambda: {"unknown": None, "wrong_charge": 740}.get(condition, 800))

    def refresh():
        if confirm in actions and condition != "static":
            auto.screenshot = auto.screenshot.copy()
            color = (70, 40, 20) if actions.count(confirm) == 1 else (200, 150, 170)
            auto.screenshot.paste(color, (480, 180, 860, 280))
        return True

    monkeypatch.setattr(mod, "retry", refresh)
    shop.buy_gifts()
    assert len(clicks) == (2 if condition == "two_free" else 1)
    assert actions.count(confirm) == {"two_free": 2, "missing_option": 0}.get(condition, 1)
    visit = compact_decisions(tmp_path)[-1]["shops"][0]
    assert visit.get("keyword_requests", []) == (["charge", "bleed"] if condition == "two_free" else [])


@pytest.mark.parametrize("outcome", ["changed", "fade", "same", "missing_balance", "not_submitted"])
def test_free_keyword_refresh_needs_new_stock_after_confirmation(monkeypatch, tmp_path, outcome):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 500)
    shop.max_keyword_refresh = 1
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.click_map[confirm] = [outcome != "not_submitted"]
    monkeypatch.setattr(mod, "_refresh_quote", lambda *a: 0)
    if outcome == "missing_balance":
        monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: None)

    def refresh():
        if confirm in actions:
            if outcome == "fade":
                auto.screenshot = auto.screenshot.point(lambda p: p / 2)
            elif outcome != "same":
                auto.screenshot = auto.screenshot.copy()
                auto.screenshot.paste((70, 40, 20), (480, 180, 860, 280))
        return True

    monkeypatch.setattr(mod, "retry", refresh)
    shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert actions.count(confirm) == 1 and "keyword_refresh" not in visit
    assert visit.get("free_keyword_refreshes", 0) == int(outcome == "changed")
    assert visit["unconfirmed"] == int(outcome not in ("changed", "not_submitted"))


def test_keyword_refresh_does_not_repeat_when_dialog_is_leaving(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 500)
    shop.max_keyword_refresh = 1
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    auto.find_map["mirror/shop/keyword/keyword_burn.png"] = [(500, 250)]
    auto.click_map["mirror/shop/keyword/keyword_burn.png"] = [True]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.find_map[confirm] = [(610, 310), None]
    auto.click_map[confirm] = [True]
    shop.buy_gifts()
    assert actions.count(confirm) == 1
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1 and "keyword_refresh" not in visit


def test_normal_refresh_changed_shelf_and_visible_debit(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 500)
    shop.max_normal_refresh = 1
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    auto.find_map["mirror/shop/refresh_assets.png"] = [(700, 100)]
    amount = [500]

    def click(x, y):
        assert (x, y) == (700, 100)
        auto.screenshot = _make_shelf_img(draw_arrow=False, fill=180)
        amount[0] = 450

    monkeypatch.setattr(auto, "mouse_click", click)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: amount[0])
    shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["normal_refresh"] == {"count": 1, "spent": 50}


def test_ordinary_skill_uses_its_own_sold_label_without_reopening(monkeypatch):
    _, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    auto.find_map["mirror/shop/skill_replacement_assets.png"] = [(1243, 637)]
    find = auto.find_element
    crops = []

    def lookup(path, **kwargs):
        if path.endswith("ID_skill_replace_0_purchased_assets.png"):
            x1, y1, x2, y2 = kwargs["my_crop"]
            crops.append((x1, y1, x2, y2))
            if x1 <= 1247 < x2 and y1 <= 457 < y2:
                return (1247, 457)
            return None
        return find(path, **kwargs)

    def no_name_lookup(*args, **kwargs):
        raise AssertionError("sold card must not trigger name recognition")

    monkeypatch.setattr(auto, "find_element", lookup)
    monkeypatch.setattr(auto, "find_language_text", no_name_lookup)
    shop.replacement_skill()
    assert shop.replacement == 3 and not clicks and not actions
    assert crops == [(1109, 410, 1377, 513)]
    assert not shop._skill_card_sold((1553, 637))


def _special_shop_slots(auto, monkeypatch, sold):
    auto.find_map["mirror/shop/super_shop_assets.png"] = [(513, 248)]
    auto.find_map["mirror/shop/super_shop_skill_replacement_1_assets.png"] = [(1548, 636)]
    auto.find_map["mirror/shop/super_shop_skill_replacement_2_assets.png"] = [(1856, 636)]
    previous = auto.find_element

    def lookup(path, **kw):
        if path.endswith("ID_skill_replace_0_purchased_assets.png"):
            x1, y1, x2, y2 = kw["my_crop"]
            matches = [pos for pos in sold if x1 <= pos[0] < x2 and y1 <= pos[1] < y2]
            assert len(matches) <= 1
            return next(iter(matches), None)
        return previous(path, **kw)

    monkeypatch.setattr(auto, "find_element", lookup)


def test_special_shop_skips_all_three_sold_cards_without_portrait_clicks(monkeypatch):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _special_shop_slots(auto, monkeypatch, [(1247, 457), (1557, 458), (1867, 456)])

    def no_ocr(*args, **kwargs):
        raise AssertionError("do not read names on purchased cards")

    monkeypatch.setattr(auto, "find_language_text", no_ocr)
    shop.replacement_skill()
    assert shop.replacement == 3
    assert not buttons and not clicks


def test_special_shop_missing_search_or_panel_never_picks_a_portrait(monkeypatch):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _special_shop_slots(auto, monkeypatch, [(1557, 458), (1867, 456)])
    search = "mirror/shop/ID_skill_search_assets.png"
    for clicked in (False, True):
        buttons.clear()
        shop._skill_search_checked = False
        auto.click_map[search] = [clicked]
        shop.replacement_skill()
        shop.replacement_skill()
        assert shop.replacement == 2
        assert buttons == [search] and not clicks


def test_search_opens_once_and_stops_when_panel_disappears(monkeypatch):
    _, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _special_shop_slots(auto, monkeypatch, [(1557, 458), (1867, 456)])
    search = "mirror/shop/ID_skill_search_assets.png"
    auto.click_map[search] = [True]
    auto.find_map["mirror/shop/ID_skill_replace_search_return_assets.png"] = [(100, 200), (100, 200), None]
    shop.replacement_skill()
    assert buttons == [search]
    assert clicks == [(198, 1299), (353, 1299)]


@pytest.mark.parametrize("setting,limit", [(0, 1), (1, 3), (2, 7), (3, 12)])
def test_skill_search_follows_deployment_priorities_not_portrait_numbers(monkeypatch, setting, limit):
    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.sinner_team = [11, 6, 8, 1, 10, 7, 3, 5, 12, 2, 9, 4]
    shop.skill_replacement_select = setting
    search = "mirror/shop/ID_skill_search_assets.png"
    auto.click_map[search] = [True]
    auto.find_map["mirror/shop/ID_skill_replace_search_return_assets.png"] = [(20, 30)]
    shop.selected_id_skill_replacement(search)
    order = [663, 1581, 1121, 1889, 1277, 353, 968, 510, 1737, 818, 198, 1428]
    assert clicks == [(x, 1299) for x in order[:limit]]


def _early_dual_shop(shop, floor=1):
    shop.sinner_team = [11, 6, 8, 1, 10, 7, 3, 5, 12, 2, 9, 4]
    shop.skill_replacement_select = 3
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select, shop.second_system_setting = "bleed", "charge", 1
    shop._decision_floor = floor
    route = dict(direction="D", available={"D": "shop"}, path=["shop"], map_alive=12, enter_clicked=True)
    ledger = SimpleNamespace(floors={floor: dict(routes=[route])})
    shop.expert_advisor = SimpleNamespace(decision_ledger=ledger, owned_gifts=["烟霾与铁丝网"])
    return route


@pytest.mark.parametrize("case,balance,skip", [
    ("second_floor", 757, True), ("third_floor", 677, True),
    ("below", 789, True), ("at_budget", 790, False),
    ("no_heal", 690, False), ("no_heal", 689, True),
    ("unreadable", None, True), ("first_replacement", 677, False),
    ("old_visit", 677, False), ("attempt_only", 677, False), ("unknown_source", 677, False),
    ("later", 677, False), ("farm", 677, False), ("no_rolls", 677, False),
    ("no_buys", 677, False), ("wounded", 677, False), ("finished", 677, False),
    ("single_edge", 677, True), ("stale_edge", 677, False),
    ("unread_entry", 677, False), ("edge_loss", 677, False),
])
def test_early_dual_search_protects_gift_budget_after_verified_fixed_replacement(
        monkeypatch, tmp_path, case, balance, skip):
    from scripts.ops.mirror_decisions import DecisionLedger

    _, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    floor = {"later": 6, "second_floor": 2}.get(case, 3)
    route = _early_dual_shop(shop, floor)
    shop.do_not_heal = case == "no_heal"
    shop.endless_rich_shop = case != "farm"
    shop.do_not_buy = case == "no_buys"
    shop.max_keyword_refresh = int(case != "no_rolls")
    if case in ("single_edge", "stale_edge", "unread_entry", "edge_loss"):
        route.update(direction="U", available={"U": "focused_battle"}, path=["focused_battle"])
    if case == "stale_edge":
        route["enter_clicked"] = False
    if case == "edge_loss":
        route["confirmed_alive"] = 11
    if case == "wounded":
        route["map_alive"] = 11
    if case == "finished":
        shop.expert_advisor.owned_gifts.extend(["血雾", "第一类永动机"])
    book = shop.expert_advisor.decision_ledger = DecisionLedger(tmp_path)
    book.record(floor, "route", **route)
    after = 677 if balance is None else balance
    book.record(floor, "shop_open", amount=None if case == "unread_entry" else after+120)
    if case != "first_replacement":
        book.record(floor, "skill_replacement", before=after+120, after=None if case == "attempt_only" else after,
                    selection=None if case == "unknown_source" else dict(source="shelf", sinner="浮士德"))
    if case == "old_visit":
        book.record(floor, "shop_close", amount=after)
        book.record(floor, "shop_open", amount=after)
    search = "mirror/shop/ID_skill_search_assets.png"
    auto.click_map[search] = [True]
    auto.find_map["mirror/shop/ID_skill_replace_search_return_assets.png"] = [(20, 30)]
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: balance)
    monkeypatch.setattr(shop, "_replace_selected_skill", lambda **kw: True)
    shop.selected_id_skill_replacement(search)
    shop.selected_id_skill_replacement(search)
    assert actions.count(search) == (0 if skip else 1)
    assert clicks == ([] if skip else [(663, 1299)])


@pytest.mark.parametrize("condition,limit", [
    ("first", 7), ("fifth", 7), ("one_core", 7), ("both", 12), ("later", 12), ("missing", 12),
    ("unknown", 12), ("wounded", 12), ("conflict", 12), ("different_node", 12), ("unclicked", 12),
    ("farm", 12), ("slash", 12), ("single", 12), ("custom", 12), ("strict", 3),
])
def test_frontline_skill_budget_only_for_intact_early_dual_roster(monkeypatch, condition, limit):
    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    route = _early_dual_shop(shop, {"fifth": 5, "later": 6}.get(condition, 1))
    if condition == "one_core":
        shop.expert_advisor.owned_gifts.append("血雾")
    if condition == "both":
        shop.expert_advisor.owned_gifts.extend(["血雾+", "第一类永动机"])
    if condition == "missing":
        shop.expert_advisor.decision_ledger.floors.clear()
    if condition == "unknown":
        route["map_alive"] = None
    if condition == "wounded":
        route["map_alive"] = 11
    if condition == "conflict":
        route["confirmed_alive"] = 11
    if condition == "different_node":
        route["available"]["D"] = "normal_battle"
    if condition == "unclicked":
        route["enter_clicked"] = False
    if condition == "farm":
        shop.endless_rich_shop = False
    if condition == "slash":
        shop.second_system_select = "slash"
    if condition == "single":
        shop.second_system = False
    if condition == "custom":
        shop.shopping_strategy = True
    if condition == "strict":
        shop.skill_replacement_select = 1
    search = "mirror/shop/ID_skill_search_assets.png"
    auto.click_map[search] = [True]
    auto.find_map["mirror/shop/ID_skill_replace_search_return_assets.png"] = [(20, 30)]
    shop.selected_id_skill_replacement(search)
    order = [663, 1581, 1121, 1889, 1277, 353, 968, 510, 1737, 818, 198, 1428]
    assert clicks == [(x, 1299) for x in order[:limit]]


@pytest.mark.parametrize("name,allowed", [("李箱", False), ("良秀", True), ("良秀李箱", False)])
def test_frontline_skill_budget_checks_shelf_and_actual_quote(monkeypatch, tmp_path, name, allowed):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    _early_dual_shop(shop)
    monkeypatch.setattr(mod, "all_sinners_name_zh", ["李箱", "浮士", "堂吉", "良秀"] + ["其他"] * 8)
    shelf = "mirror/shop/skill_replacement_assets.png"
    auto.find_map[shelf] = [(1548, 636)]
    auto.lang_texts = [name]
    monkeypatch.setattr(shop, "_skill_card_sold", lambda pos: False)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 1764)
    monkeypatch.setattr(shop, "_replace_selected_skill", lambda **kw: None)
    shop.id_skill_replacement(shelf)
    assert bool(clicks) == ("良秀" in name)
    title = f"替换{name}的技能"
    fields[(438, 206, 1090, 338)] = title
    assert (shop._skill_quote_error((title, 84), 1764) is None) is allowed
    assert shop.skill_replacement_select == 3


def test_skill_search_omits_unselected_and_ambiguous_ranks(monkeypatch):
    _, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    shop.sinner_team = [2, 4, 7, 1, 0, 3, 0, 6, 5, 8, 0, 0]
    shop.skill_replacement_select = 1
    assert shop._skill_sinner_indices() == [3, 0, 5]
    shop.sinner_team[11] = 2
    assert shop._skill_sinner_indices() == [3, 5]
    shop.sinner_team = [0] * 12
    shop.selected_id_skill_replacement("mirror/shop/ID_skill_search_assets.png")
    assert not clicks


@pytest.mark.parametrize("title", ["替换良秀的技能", "替换李箱的技能", "替换良秀李箱的技能"])
def test_skill_search_checks_target_even_when_both_panels_agree(monkeypatch, tmp_path, title):
    mod, shop, auto, clicks, _, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "all_sinners_name_zh", ["李箱", "浮士", "堂吉", "良秀"] + ["其他"] * 8)
    fields[(438, 206, 1090, 338)] = title
    shop.sinner_team = [0, 0, 0, 1] + [0] * 8
    search = "mirror/shop/ID_skill_search_assets.png"
    auto.click_map[search] = [True]
    auto.find_map["mirror/shop/ID_skill_replace_search_return_assets.png"] = [(20, 30)]
    amounts = iter([1764, 1680])
    monkeypatch.setattr(shop, "_skill_purchased", lambda *a, **kw: len(clicks) >= 3)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(amounts))
    visit = shop.expert_advisor.decision_ledger.floors[1]["shops"][0]
    if title == "替换良秀的技能":
        shop.selected_id_skill_replacement(search)
        assert clicks == [(663, 1299), (2133, 429), (1510, 1084)]
        assert visit["debits"][0]["selection"] == {"sinner": "良秀", "source": "search"}
        assert visit["debits"][0]["cost"] == 84
    else:
        with pytest.raises(mod.SkillQuoteRejected):
            shop.selected_id_skill_replacement(search)
        assert clicks == [(663, 1299), (2133, 429)]
        assert visit["skill_refusal"]["reason"] == "技能替换对象不符"
        assert not visit["debits"]


def test_special_skill_debit_requires_label_on_the_requested_card(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 1587)
    sold = [(1557, 458)]
    _special_shop_slots(auto, monkeypatch, sold)
    auto.find_map["mirror/shop/skill_replacement_coins.png"] = [[(40, 50), (80, 50), (120, 50)]]
    auto.click_map["mirror/shop/skill_replacement_confirm_assets.png"] = [True]
    amounts = iter((1427, 1267))
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: next(amounts))
    assert shop._replace_selected_skill(before=1587, slot=2)
    sold.append((1867, 456))
    assert shop._replace_selected_skill(before=1587, slot=2)
    sold.append((1247, 457))
    assert shop._replace_selected_skill(before=1427, slot=0)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1
    assert visit["skill_replacement"] == {"count": 2, "spent": 320}
    assert shop.replacement == 2


def test_ordinary_skill_requires_fresh_card_and_label_for_debit(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 520)
    auto.find_map["mirror/shop/skill_replacement_coins.png"] = [[(40, 50), (80, 50), (120, 50)]]
    auto.find_map["mirror/shop/skill_replacement_assets.png"] = [None, (1243, 637)]
    auto.find_map["mirror/shop/ID_skill_replace_0_purchased_assets.png"] = [(1247, 457)]
    auto.click_map["mirror/shop/skill_replacement_confirm_assets.png"] = [True]
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 270)
    assert shop._replace_selected_skill(before=520, ordinary=True)
    assert shop._replace_selected_skill(before=520, ordinary=True)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 1
    assert visit["skill_replacement"] == {"count": 1, "spent": 250}
    assert shop.replacement == 3
    assert actions == ["mirror/shop/skill_replacement_confirm_assets.png"] * 2


def test_refresh_quote_reads_full_price_and_preserves_disabled_guards(monkeypatch):
    mod, _, auto, *_ = _load_in_shop(monkeypatch)
    auto.screenshot = Image.new("RGB", (2560, 1440), (200, 200, 200))
    pos = (1912, 243)
    seen = []

    def read(box):
        seen.append(box)
        return auto.ocr_texts

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    for words, value in ((["0"], 0), (["45"], 45), (["135"], 135), (["?"], None),
                         (["1", "35"], None), (["刷新"], None), (["045"], None)):
        auto.ocr_texts = words
        assert mod._refresh_quote(auto.screenshot, pos, 1) == value
        assert seen[-1] == (1988, 283, 2101, 343)
    assert mod._refresh_quote(auto.screenshot, (900, 240), 1) is None

    def disabled(amount, quote):
        return mod._is_refresh_button_disabled(auto.screenshot, pos, 1, amount, reserve_after=1500, quote=quote)

    auto.ocr_texts = ["35"]
    assert disabled(1634, 135) and not disabled(1635, 135)
    assert disabled(1544, 45) and not disabled(1545, 45)
    assert disabled(3000, 501) and disabled(None, 0)
    auto.ocr_texts = ["无法刷新"]
    assert disabled(2000, 0)
    auto.ocr_texts = []
    auto.screenshot.paste((235, 40, 40), (1870, 242, 1950, 280))
    assert disabled(2000, 0)


def test_free_refresh_requires_changed_shelf_and_visible_balance(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import compact_decisions

    _, shop, auto, _, _, _ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 893)
    shop.max_normal_refresh = 1
    shop.skill_replacement = False
    auto.ocr_texts = ["0"]
    auto.find_map["mirror/shop/refresh_assets.png"] = [(1912, 243)]
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 893)
    for size, fill in (((2560, 1440), 200), ((1280, 720), 180), ((2560, 1440), 180)):
        auto.screenshot = Image.new("L", (2560, 1440), 200)

        def click(x, y):
            assert (x, y) == (1912, 243)
            auto.screenshot = Image.new("L", size, fill)

        monkeypatch.setattr(auto, "mouse_click", click)
        shop.buy_gifts()
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["free_refreshes"] == 1 and visit["unconfirmed"] == 2
    assert "normal_refresh" not in visit


@pytest.mark.parametrize("seen,expected", [
    (["护腕", "1B型八角螺栓"], [(720, 320), (540, 320)]),
    (["虔诚", "锈蚀的笼头"], [(540, 320), (720, 320)]),
    (["第一类永动机"], [(540, 320), (720, 320)]),
])
def test_dual_shop_uses_missing_materials_only_to_order_existing_targets(monkeypatch, seen, expected):
    _, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select, shop.second_system_setting = "bleed", "charge", 1
    shop.expert_advisor = SimpleNamespace(owned_gifts=seen)
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/enhance_gifts/shop_bleed.png"] = [[(540, 320)]]
    auto.find_map["mirror/shop/enhance_gifts/shop_charge.png"] = [[(720, 320)]]
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1000)
    shop.buy_gifts()
    assert clicks[:2] == expected
    assert len(clicks) == 2


def test_hollow_farm_protects_resource_gifts_even_with_default_discard_rules(monkeypatch):
    mod, shop, *_ = _load_in_shop(monkeypatch)
    monkeypatch.setattr(mod, "must_be_abandoned", ["mirror/shop/must_be_abandoned/leave1_grand_welcome.png",
                                                   "mirror/shop/must_be_abandoned/leave2_oracle.png"])
    assert len(shop._discard_templates()) == 2
    shop.hollow_farm = True
    assert shop._discard_templates() == ["mirror/shop/must_be_abandoned/leave2_oracle.png"]
    assert any("grand_welcome" in p for p in shop._protected_templates())


def _skill_cards(right=False):
    image = Image.new("L", (2560, 1440))
    for x in (620, 1270, 1920):
        image.paste(50, (x-200, 985, x+200, 1009))
        if right and x == 1920:
            image.paste(115, (x-200, 985, x+200, 1012))
            image.paste(185, (x-200, 1001, x+200, 1008))
    return image


@pytest.mark.parametrize("issue", [
    None, "sinner", "stock", "balance", "price", "overlay", "button", "shelf", "charge", "missing", "delayed",
])
def test_missed_ordinary_skill_only_leaves_same_unselected_card(monkeypatch, tmp_path, issue):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, asset = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    first, second = _skill_cards(), _skill_cards(right=issue == "delayed")
    shelf = Image.new("L", first.size)
    auto.screenshots_queue = [first, first.copy(), second, None if issue == "missing" else shelf]
    fields.update({(2024, 224, 2186, 331): "588", (1540, 1041, 1725, 1127): "确认",
                   (947, 1040, 1187, 1127): "取消", (932, 947, 1623, 1030): ""})
    changes = {"sinner": (438, "替换良秀的技能"), "stock": (1210, "SKILL1X1"), "balance": (2024, "587"),
               "price": (2153, "83"), "overlay": (947, "退出"), "button": (1540, "购买")}

    def read(box):
        if auto.screenshot is second and issue in changes and box[0] == changes[issue][0]:
            return [changes[issue][1]]
        return [fields[box]]

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 587 if issue == "charge" else 588)
    auto.find_map["mirror/shop/skill_replacement_assets.png"] = [None if issue == "shelf" else (1243, 637)]
    if issue == "delayed":
        fields.update({(1935, 225, 2057, 325): "588", (2104, 223, 2227, 333): "504"})

        def delayed(box):
            if auto.screenshot is shelf:
                if box[0] == 932:
                    return ["是否消耗84经费进行技能替换？"]
                if box[0] == 1540:
                    return ["购买"]
            return read(box)

        monkeypatch.setattr(auto, "get_text_from_screenshot", delayed)
        assert shop._replace_selected_skill(before=588, ordinary=True)
        assert buttons == [asset] and clicks == [(1920, 610), (1510, 1084)]
        return
    if issue:
        with pytest.raises(mod.SkillQuoteRejected):
            shop._replace_selected_skill(before=588, ordinary=True)
    else:
        assert not shop._replace_selected_skill(before=588, ordinary=True)
    assert not buttons and shop.replacement == 0
    cancelled = issue in (None, "shelf", "charge", "missing")
    assert clicks == [(1920, 610)] + ([(1067, 1084)] if cancelled else [])


@pytest.mark.parametrize("case", [
    "ok", "old", "new", "changed", "weak", "arrow", "extra", "dim", "wrong_bill", "two_tokens", "unreadable",
    "wrong_sinner", "numeric_conflict", "wrong_price",
])
def test_three_digit_quote_requires_blank_read_and_complete_matched_quote(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换堂吉诃德的技能"
    fields.update({(438, 206, 1090, 338): title, (932, 947, 1623, 1030): "是否消耗120经费进行技能替换？"})
    frame = np.zeros((1440, 2560), np.uint8)
    for x in (1977, 2005, 2034, 2107, 2137, 2166):
        frame[254:305, x:x+22] = 60 if case == "dim" else 155
    for y in range(20):
        width = 2*min(y+1, 20-y)
        left = 2091 - width if case == "arrow" else 2071
        frame[269+y, left:left+width] = 155
    if case == "extra":
        frame[253:306, 2192:2202] = 160
    auto.screenshot = Image.fromarray(frame)
    reads = []

    def read(box):
        if box == (1935, 225, 2057, 325):
            return {"two_tokens": ["767", "?"], "unreadable": ["?"], "numeric_conflict": ["762"]}.get(case, [])
        return [fields[box]]

    def amount(crop):
        reads.append(crop.size)
        value = "767" if len(reads) <= 2 else "647"
        if len(reads) == {"old": 1, "changed": 2, "new": 3}.get(case):
            value = "737"
        return SimpleNamespace(txts=(value,), scores=(.9 if case == "weak" else .996,))

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    monkeypatch.setattr(mod.ocr, "run", amount)
    offer = ("替换李箱的技能" if case == "wrong_sinner" else title, 84 if case == "wrong_price" else 120)
    assert (shop._skill_quote_error(offer, 761 if case == "wrong_bill" else 767) is None) is (case == "ok")
    if case == "ok":
        assert len(reads) == len(set(reads)) == 4
    if case in ("wrong_sinner", "wrong_price", "two_tokens", "unreadable", "numeric_conflict"):
        assert not reads
    assert not clicks and not buttons


@pytest.mark.parametrize("case", [
    "ok", "wrong_prefix", "full_conflict", "ambiguous", "wrong_sinner", "wrong_price", "new_conflict",
    "weak", "first_old", "second_old", "first_new", "second_new", "arrow", "extra", "missing", "not_clipped",
])
def test_clipped_four_digit_balance_needs_visible_last_digit_and_two_exact_pairs(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换浮士德的技能"
    fields.update({
        (438, 206, 1090, 338): title,
        (932, 947, 1623, 1030): "是否消耗120经费进行技能替换？",
        (1935, 225, 2057, 325): {"wrong_prefix": "124", "full_conflict": "1237"}.get(case, "123"),
        (2104, 223, 2227, 333): "1117" if case == "new_conflict" else "1111",
    })
    frame = np.zeros((1440, 2560), np.uint8)
    frame[254:303, 1945:1954] = 160  # Coin rim
    for x, w in ((1971, 14), (1993, 22), (2023, 22), (2052, 13),
                 (2118, 14), (2138, 15), (2158, 15), (2178, 16)):
        frame[254:305, x:x+w] = 180
    for i in range(20):
        width = 2 * min(i+1, 20-i)
        x = 2103-width if case == "arrow" else 2083
        frame[269+i, x:x+width] = 180
    if case == "extra":
        frame[279:288, 2204:2212] = 180
    if case == "missing":
        frame[:, 2052:2065] = 0
    if case == "not_clipped":
        frame[:, 2052:2065] = 0
        frame[254:305, 2046:2056] = 180
    auto.screenshot = Image.fromarray(frame)
    reads = []

    def read(box):
        if case == "ambiguous" and box[0] == 1935:
            return ["123", "?"]
        return [fields[box]]

    def amount(crop):
        idx = len(reads)
        reads.append(crop.size)
        value = "1231" if idx < 2 else "1111"
        if case == ("first_old", "second_old", "first_new", "second_new")[idx]:
            value = "1237"
        return SimpleNamespace(txts=(value,), scores=(.91 if case == "weak" else .995,))

    monkeypatch.setattr(auto, "get_text_from_screenshot", read)
    monkeypatch.setattr(mod.ocr, "run", amount)
    offer = ("替换李箱的技能" if case == "wrong_sinner" else title, 84 if case == "wrong_price" else 120)
    assert (shop._skill_quote_error(offer, 1231) is None) is (case == "ok")
    if case == "ok":
        assert len(reads) == len(set(reads)) == 4
    if case in {"wrong_prefix", "full_conflict", "ambiguous", "wrong_sinner", "wrong_price", "new_conflict"}:
        assert not reads
    assert not clicks and not buttons


@pytest.mark.parametrize("case", ["ok", "weak", "conflict", "missing", "wrong_arrow", "extra", "old"])
def test_double_dotted_price_requires_intact_four_digits_and_clean_crops(monkeypatch, case):
    import numpy as np
    from PIL import Image

    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    arr = np.zeros((1440, 2560), np.uint8)
    for x in (1962, 1988, 2018, 2047, 2115, 2141, 2171, 2200):
        arr[254:305, x-8:x+8] = 185
    for i in range(20):
        arr[269+i, 2073:2093-2*min(abs(i-10), 9)] = 180
    if case == "wrong_arrow":
        arr[269:289, 2073:2093] = 185
    if case == "missing":
        arr[:, 2186:] = 0
    if case == "extra":
        arr[280:300, 2215:2220] = 200
    answers = iter(["1280" if case == "old" else "1287", "1047", "1041" if case == "conflict" else "1047"])
    monkeypatch.setattr(mod.ocr, "run", lambda f: SimpleNamespace(
        txts=(next(answers),), scores=(.80 if case == "weak" else .995,)))
    assert mod._four_digit_skill_balance(Image.fromarray(arr), 1287, 240) is (case == "ok")
    assert not clicks and not buttons


@pytest.mark.parametrize("issue", ["ok", "arrow", "dash", "preview", "changed", "same_frame", "low",
                                   "missing", "old", "after", "extra", "quote", "receipt", "modal",
                                   "left_extra", "timeout", "second", "debt"])
def test_negative_next_upgrade_verifies_only_the_finished_payment(monkeypatch, tmp_path, issue):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _track_shop(shop, auto, tmp_path, 111)
    shop.endless_rich_shop = True
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    confirm = (650, 410)
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [confirm, None, confirm if issue == "modal" else None]
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: False)
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: False)
    monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: pytest.fail("no shelf fallback"))

    pixels = np.zeros((1440, 2560), np.uint8)
    label = pixels[130:280, 1800:2260]
    label[49:102, 197:220] = 116
    label[49:102, 227:250] = 116
    if issue != "arrow":
        for i in range(21):
            label[65+i, 266:287-2*abs(10-i)] = 207
    if issue != "dash":
        label[76:82, 304:318] = 43
    label[50:102, 324:338] = 45
    label[50:102, 346:369] = 45
    if issue == "extra":
        label[50:102, 376:386] = 45
    if issue == "left_extra":
        label[50:102, 178:193] = 110
    if issue == "preview":
        label[50:102, 324:369] = 190
    first = Image.fromarray(pixels)
    second = first if issue == "same_frame" else first.copy()
    if issue == "changed":
        second.paste(0, (1997, 179, 2020, 232))
    before = Image.new("L", first.size, 210)
    frames = [before, first, second]
    reads = []

    def capture(**kw):
        auto.screenshot = frames[len(reads)]
        return auto.screenshot

    def header(shot):
        reads.append(shot)
        return (111, 42) if len(reads) == 1 else (-1, None)

    def recognize(image):
        i = len(crops)
        if issue == "timeout":
            raise RuntimeError("OCR timeout")
        crops.append(image.size)
        text = ["111", "69", "69", "15", "69", "15"][i]
        if issue == "missing":
            return SimpleNamespace(txts=None, scores=None)
        key = ("old", "quote", "after", "debt", "second", "receipt")[i]
        return SimpleNamespace(txts=("14" if issue == key else text,), scores=(.71 if issue == "low" else .999,))

    crops = []
    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(mod, "_upgrade_header", header)
    monkeypatch.setattr(mod.ocr, "run", recognize)
    assert shop.ego_gift_to_power_up() is False
    assert clicks == [(300, 350), confirm]
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["unconfirmed"] == int(issue != "ok")
    assert visit["enhance"]["spent"] == (42 if issue == "ok" else 0)
    assert len(reads) <= 3


@pytest.mark.parametrize("issue", [
    "ok", "dim", "arrow", "icon", "new_digit", "changed", "missing", "quote", "extra", "no_cost",
    "conflict", "reused", "modal", "weak", "old_header", "ambiguous",
])
def test_upgrade_matches_old_preview_to_new_balance_without_authorizing_a_retry(monkeypatch, issue):
    mod, _, _, clicks, buttons, _ = _load_in_shop(monkeypatch)

    def frame(after):
        label = np.zeros((1440, 2560), np.uint8)
        roi = label[130:280, 1800:2260]
        coin = 166 if after else 144
        if not after or issue != "icon":
            roi[39:111, coin-36:coin+36] = 180
            roi[45:105, coin-30:coin+30] = 20
        arrow = 286 if after else 283
        if not after or issue != "arrow":
            for i in range(21):
                roi[65+i, arrow:arrow+21-2*abs(i-10)] = 207
        for x in ([218, 246] if after else [195, 217, 246]):
            roi[49:102, x:x+(15 if x == 195 else 24)] = 116
            roi[57:90, x+7:x+14] = 20
        for x in ([322] if after else [317, 345]):
            roi[49:102, x:x+24] = 45 if issue == "dim" else 187
            roi[57:90, x+7:x+14] = 20
        if after and issue == "new_digit":
            roi[63:84, 218:242] = 20
        if after and issue == "extra":
            roi[49:102, 355:379] = 187
        if after and issue == "ambiguous":
            roi[49:102, 218:242] = 116
        return Image.fromarray(label)

    first = frame(False)
    follow = first.copy() if issue == "old_header" else frame(True)
    last = follow if issue == "reused" else follow.copy()
    if issue == "changed":
        last.paste(0, (2018, 179, 2042, 232))
    states = [("quote", first), ("unreadable", follow), ("confirm" if issue == "modal" else "unreadable", last)]
    values = iter(["72", "71" if issue == "conflict" else "72"])

    def read(_):
        if issue == "missing":
            return None
        return SimpleNamespace(txts=(next(values),), scores=(.89 if issue == "weak" else .995,))

    monkeypatch.setattr(mod.ocr, "run", read)
    cost = None if issue == "no_cost" else 34 if issue == "quote" else 35
    assert mod._delayed_upgrade_receipt(states, 107, cost) == (72 if issue == "ok" else None)
    assert not clicks and not buttons


@pytest.mark.parametrize("farm", [False, True])
def test_dyehouse_skill_is_frontline_only_and_keeps_support_skills(monkeypatch, farm):
    _, shop, *_ = _load_in_shop(monkeypatch)
    _early_dual_shop(shop)
    shop.sinner_team = [2, 7, 1, 3, 10, 4, 8, 6, 5, 9, 11, 12]
    shop.skill_replacement_select = 2
    shop.skill_replacement_mode = 0
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system = True
    shop.farm_hard, shop.endless_rich_shop = farm, not farm
    assert shop._skill_sinner_indices() == [2, 0, 3, 5]
    shop.noir_dyehouse = True
    assert shop._skill_sinner_indices() == [2, 0, 3, 5, 7]
    shop.expert_advisor.exhausted_s1 = {7}
    if not farm:
        assert shop._skill_sinner_indices() == [2, 0, 3, 5]
    shop.expert_advisor.exhausted_s1 = set()
    shop.sinner_team[6:8] = [6, 8]
    assert shop._skill_sinner_indices() == [2, 0, 3, 5]


def test_noir_keeps_support_skills_and_both_keyword_materials(monkeypatch):
    from scripts.ops.run_mirror_cycle import DEDICATED_CHARGE_TREMOR_ORDER

    _, shop, *_ = _load_in_shop(monkeypatch)
    _early_dual_shop(shop)
    shop.sinner_team = DEDICATED_CHARGE_TREMOR_ORDER
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system = shop.aggressive_save_systems = True
    shop.second_system_action = [1] * 4
    assert shop._protected_keywords() == ("charge", "tremor")
    assert shop._skill_sinner_indices() == [2, 0, 3, 5]
    assert shop._reserve_for_frontline()
    shop.expert_advisor.owned_gifts = ["第一类永动机", "暴雨"]
    assert not shop._reserve_for_frontline()


@pytest.mark.parametrize("case", ["ok", "old", "expected", "arrow", "extra", "missing", "weak", "prefix", "shelf"])
def test_skill_four_to_three_quote_must_match_shelf_and_two_full_amounts(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换李箱的技能"
    fields.update({(438, 206, 1090, 338): title,
                   (932, 947, 1623, 1030): "是否消耗120经费进行技能替换？",
                   (1935, 225, 2057, 325): "104" if case == "prefix" else "103",
                   (2104, 223, 2227, 333): "919"})
    frame = np.zeros((1440, 2560), np.uint8)
    for x, w in ((1966, 14), (1988, 22), (2019, 22), (2049, 22), (2124, 24), (2153, 15), (2175, 23)):
        frame[254:305, x:x+w] = 180
    for i in range(20):
        width = 2 * min(i+1, 20-i)
        x = 2108-width if case == "arrow" else 2088
        frame[269+i, x:x+width] = 180
    if case == "missing":
        frame[:, 2049:2071] = 0
    if case == "extra":
        frame[270:301, 2207:2212] = 180
    auto.screenshot = Image.fromarray(frame)
    reads = iter(["1038" if case == "old" else "1039", "1039", "919", "919" if case != "expected" else "918"])
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: [fields[box]])
    monkeypatch.setattr(mod.ocr, "run", lambda im: SimpleNamespace(
        txts=(next(reads),), scores=(.93 if case == "weak" else .99,)))
    assert (shop._skill_quote_error((title, 120), 1038 if case == "shelf" else 1039) is None) == (case == "ok")
    assert not clicks and not buttons


@pytest.mark.parametrize("balance", [57, 109, 116])
@pytest.mark.parametrize("fault", [
    "ok", "price", "wrong_balance", "discount", "dim", "arrow", "dash", "extra", "preview", "unreadable",
    "reused", "missing", "header", "moved", "transition", "confirm", "bad_digit", "weak",
])
def test_shortfall_preview_separates_dark_minus_from_current_credit(monkeypatch, balance, fault):
    mod, _, _, clicks, buttons, _ = _load_in_shop(monkeypatch)

    def frame():
        pixels = np.zeros((1440, 2560), np.uint8)
        strip = pixels[130:280, 1800:2260]
        wide = balance >= 100
        x, dash = (281, 320) if wide else (260, 297)
        current = [(190, 15), (212, 23), (242, 23)] if wide else [(194, 23), (222, 24)]
        remaining = [(340, 14), (360, 14)] if wide else [(319, 22), (350, 22)]
        if balance == 116:
            import cv2

            current, remaining = [(200, 15), (220, 16), (241, 26)], [(342, 22)]
            cv2.circle(strip, (149, 75), 34, 200, 3)
        for pos, width in current:
            strip[49:102, pos:pos+width] = 116
        if fault == "bad_digit":
            strip[:, 215:250] = 0
        if fault != "arrow":
            for i in range(21):
                strip[65+i, x:x+21-2*abs(10-i)] = 207
        if fault != "dash":
            strip[76:82, dash:dash+14] = 43
        for pos, width in remaining:
            strip[50:102, pos:pos+width] = 196 if fault == "preview" else 45
        if fault == "extra":
            strip[50:102, 378:390] = 42
        if fault == "dim":
            strip[50:102, :270] = 42
        if fault == "moved":
            strip[:, :] = np.roll(strip, 12, axis=1)
        return Image.fromarray(pixels)

    before = balance + 60
    quoted = Image.new("L", (2560, 1440))
    first = frame()
    last = first if fault == "reused" else first.copy()
    if fault == "transition":
        last.paste(0, (1995, 180, 2008, 207))
    samples = [("quote", quoted), ("unreadable", first), ("confirm" if fault == "confirm" else "unreadable", last)]
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda *_: None if fault == "header" else ([(182, 49, 15, 53)],
                        [(302, 49, 24, 53), (359, 49, 23, 53)]))
    magnitude = 444 if balance == 116 else 120-balance
    expected = [before, balance, balance, magnitude, balance, magnitude]
    def read(_):
        index = len(expected)
        value = expected.pop(0)
        if (index, fault) in {(6, "price"), (2, "wrong_balance"), (1, "discount")}:
            value += 1
        if fault == "missing":
            return None
        return SimpleNamespace(txts=(str(value),) if fault != "unreadable" else ("?", str(value)),
                               scores=(.90 if fault == "weak" else .999,))
    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod._delayed_upgrade_receipt(samples, before, 60) == (balance if fault == "ok" else None)
    assert not clicks and not buttons


@pytest.mark.parametrize("receipt,expected", [(None, 1), ("残片", 1), ("金瓮", 2)])
def test_noir_avoids_unchanged_second_fusion(monkeypatch, receipt, expected):
    _, shop, auto, *_ = _load_in_shop(monkeypatch)
    _early_dual_shop(shop, 14)
    shop.system, shop.second_system, shop.second_system_select = "charge", True, "tremor"
    shop.fuse_switch = shop.fuse_aggressive_switch = True
    shop.only_system_fuse = shop.only_aggressive_fuse = shop.do_not_system_fuse = shop.fuse_IV = False
    attempts = []
    shop.enter_fuse = lambda: True
    shop.fuse_system_gifts = lambda: True
    shop.fuse_useless_gifts_aggressive = lambda: attempts.append("aggressive")
    def regular():
        if receipt:
            shop._remember_fusion(receipt, "normal", None)
    shop.fuse_useless_gifts = regular
    shop.expert_advisor.decision_ledger = None
    shop.fuse_gift()
    assert len(attempts) == expected


def _managed_farm(shop, floor, gifts):
    _early_dual_shop(shop, floor)
    shop.farm_hard = shop.second_system = True
    shop.second_system_action = [1, 1, 1, 1]
    shop.endless_rich_shop = shop.hollow_farm = shop.shopping_strategy = False
    shop.expert_advisor.dual_farm = True
    shop.expert_advisor.owned_gifts = gifts
    shop.system, shop.second_system_select = "bleed", "charge"
    shop.fuse_aggressive_switch = shop.fuse_switch = True
    shop.only_aggressive_fuse = shop.only_system_fuse = shop.do_not_system_fuse = False


def test_last_farm_store_runs_fixed_recipes_only(monkeypatch):
    _, shop, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 5, [])
    actions = []
    shop.enter_fuse = lambda: True
    shop.fuse_system_gifts = lambda: actions.append("recipe")
    shop.fuse_useless_gifts_aggressive = lambda: actions.append("random")
    shop.fuse_useless_gifts = lambda: actions.append("normal")
    shop.fuse_gift()
    assert actions == ["recipe"]
    assert shop._skip_extra_skill_search(300)
    assert not shop._skip_extra_skill_search(650)


def test_wealth_does_not_trigger_blind_fifth_floor_rolls(monkeypatch):
    mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 5, ["血雾", "第一类永动机"])
    shop.skill_replacement = False
    shop.max_keyword_refresh, shop.max_normal_refresh = 1, 2
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=200)
    seen = []
    original = auto.find_element
    def find(name, *args, **kwargs):
        seen.append(name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 2000)
    shop.buy_gifts()
    assert not [s for s in seen if "refresh" in s or "level_III_to_buy" in s]
    assert any("shop_bleed" in s for s in seen)
    assert any("shop_charge" in s for s in seen)


@pytest.mark.parametrize("issue", [
    "ok", "stale", "reversed", "extra", "missing", "dim", "wrong_shelf", "wrong_price", "new", "old", "low",
    "blank", "other", "wrong_size", "changed",
])
def test_skill_quote_three_to_two_requires_both_whole_amounts(monkeypatch, tmp_path, issue):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    title = "替换堂吉诃德的技能"
    fields.update({(438, 206, 1090, 338): title, (932, 947, 1623, 1030): "是否消耗240经费进行技能替换？",
                   (1935, 225, 2057, 325): {"blank": "", "other": "37", "stale": "320"}.get(issue, "32")})
    data = np.zeros((1440, 2560), dtype=np.uint8)
    for x, w in [(1998, 22), (2028, 23), (2057, 13), (2125, 23), (2153, 15)]:
        data[254:305, x:x+w] = 50 if issue == "dim" else 160
    for row in range(20):
        width = 2 * min(row+1, 20-row)
        start = 2108 - width if issue == "reversed" else 2088
        data[269+row, start:start+width] = 170
    if issue == "extra":
        data[254:305, 2178:2199] = 180
    if issue == "missing":
        data[:, 2055:2078] = 0
    auto.screenshot = Image.fromarray(data)
    if issue == "wrong_size":
        auto.screenshot = auto.screenshot.resize((1280, 720))
    calls = []

    def read(crop):
        calls.append(crop.shape)
        text = "321" if len(calls) <= 2 else "81"
        if len(calls) == {"new": 3, "changed": 4, "old": 2}.get(issue):
            text = "82"
        return SimpleNamespace(txts=(text,), scores=(.94 if issue == "low" else .99,))

    monkeypatch.setattr(mod.ocr, "run", read)
    offer = (title, 120 if issue == "wrong_price" else 240)
    reason = shop._skill_quote_error(offer, 322 if issue == "wrong_shelf" else 321)
    assert (reason is None) is (issue == "ok")
    if issue == "ok":
        assert len(set(calls)) == 4
    assert not clicks


@pytest.mark.parametrize("header", [(160, None), (-1, None), (120, 180), (160, 70)])
def test_farm_requires_an_affordable_upgrade_quote_even_on_first_purchase(monkeypatch, header):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 4, ["红染棉花"])
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    monkeypatch.setattr(mod, "_upgrade_header", lambda shot: header)
    shop.ego_gift_to_power_up()
    assert clicks == ([(300, 350)] if header == (160, 70) else [])


@pytest.mark.parametrize("case", ["one_more", "no_gap", "spent", "funded", "unreadable", "new_visit", "other"])
def test_farm_shelf_skill_leaves_room_for_a_finishing_gift(monkeypatch, case):
    _, shop, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 3, ["护腕", "物理屏蔽力场"] if case == "one_more" else [])
    shop.expert_advisor.decision_ledger.floors[3]["shops"] = [
        dict(returned=case == "new_visit", debits=[dict(kind="skill_replacement")]
             if case in ("spent", "new_visit", "funded", "other") else [])
    ]
    if case == "other":
        shop.expert_advisor.dual_farm = False
    balance = {"unreadable": None, "funded": 490}.get(case, 321)
    assert shop._hold_farm_skill(balance) == (case in ("one_more", "spent", "unreadable"))
    if case != "other":
        assert shop._skill_sinner_indices() == [3, 9, 6, 11, 7, 1, 5]


@pytest.mark.parametrize("case", ["ready", "absent", "other_team", "paid", "farm_core", "incomplete"])
def test_managed_farm_uses_free_recipes_but_keeps_unverified_pairs_as_evidence_only(monkeypatch, case):
    from tasks.mirror import fusion_preview as fp

    _, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    history = ["心脏反应模块", "义体关节伺服电机"]
    if case == "incomplete":
        history.pop()
    if case == "farm_core":
        history = ["护腕", "物理屏蔽力场", "1B型八角螺栓"]
    _managed_farm(shop, 5, history)
    if case != "other_team":
        shop.system, shop.second_system_select = "charge", "tremor"
    shop.shop_fuse_use_starlight = case == "paid"
    notes, tried = [], []
    shop.expert_advisor.record_stage = lambda name, meta, **kw: notes.append(meta["targets"])
    auto.screenshot = Image.new("L", (2560, 1440))
    monkeypatch.setattr(fp, "available_icons", lambda *args: tried.append(1) or [])
    assert shop._try_charge_preview(auto.screenshot.copy(), [], set()) is None
    assert bool(tried) == (case == "farm_core")
    shop._record_recipe_gap(None, [] if case == "absent" else [(1269, 462), (1269, 731)], [])
    assert notes == {"ready": [["永动伺服电机"]], "farm_core": [["第一类永动机"]]}.get(case, [])
    assert not clicks


def test_short_farm_ranks_both_systems_on_the_same_upgrade_page(monkeypatch):
    mod, *_ = _load_in_shop(monkeypatch)
    image = Image.new("L", (2560, 1440))
    a, b, c, d = (1410, 500), (1620, 500), (1800, 500), (1990, 500)
    tiers = {a: 1, b: None, c: 3, d: 2}
    monkeypatch.setattr(mod, "_upgrade_tier", lambda shot, point, scale: tiers[point])
    candidates = [("charge", [a, b]), ("tremor", [c, d])]
    assert mod._farm_upgrade_choices(image, candidates, 1) == [
        ("tremor", [c]), ("charge", [b]), ("tremor", [d]), ("charge", [a])]
    assert mod._farm_upgrade_choices(image, [("bleed", [a]), ("charge", [a])], 1) == []


@pytest.mark.parametrize("case", ["ready", "unknown", "other", "dim", "two", "outside", "different_panel"])
def test_missing_gift_checks_panel_and_shelf_independently(monkeypatch, case):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 4, ["震荡手环"])
    shop.system, shop.second_system_select = "charge", "tremor"
    title = "黏性淤浆"
    values = {"unknown": (), "other": ("护腕",), "two": (title, "选择")}.get(case, (title,))
    frame = Image.new("L", (2560, 1440))
    def read(crop):
        return SimpleNamespace(txts=values, scores=(.86 if case == "dim" else .99,) * len(values))
    monkeypatch.setattr(mod.ocr, "run", read)
    badge = (1294, 1060 if case == "outside" else 880)
    spotted = mod._shelf_recipe_name(frame, badge, 1, {title})
    assert (spotted == title) == (case in ("ready", "different_panel"))
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **k: "护腕" if case == "different_panel" else title)
    assert mod._same_recipe_offer(frame, (1510, 965), spotted) == (case == "ready")
    assert not clicks


def test_noir_does_not_consume_pierce_while_carrying_slurry(monkeypatch):
    _, shop, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 4, ["黏性淤浆+"])
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.shop_sell_list = ["slash", "pierce"]
    shop.aggressive_save_systems = True
    assert shop._protected_keywords() == ("charge", "tremor", "pierce")
    assert shop._disposable_systems() == ["slash"]
    shop.expert_advisor.owned_gifts.append("暴雨")
    assert shop._protected_keywords() == ("charge", "tremor")
    assert shop._disposable_systems() == ["slash", "pierce"]


@pytest.mark.parametrize("case", ["exact", "wrong_panel", "other_card", "wrong_debit", "no_price", "late_panel"])
def test_only_the_named_slurry_may_be_bought_off_keyword(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 450)
    _managed_farm(shop, 1, ["震荡手环"])
    shop.expert_advisor.decision_ledger = book
    received = []
    shop.expert_advisor.record_acquired_gift = lambda name, **kw: received.append(name)
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.skill_replacement = False
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    auto.screenshot = Image.new("L", (2560, 1440), 150)
    badge, button = (1294, 880), (1512, 965)
    auto.find_map["mirror/shop/enhance_gifts/shop_pierce.png"] = [[badge]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [button, None if case == "late_panel" else button]
    auto.ocr_texts = [] if case == "no_price" else ["购买", "180"]
    monkeypatch.setattr(mod, "_shelf_recipe_name", lambda *args: "" if case == "other_card" else "黏性淤浆")
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "夜视镜" if case == "wrong_panel" else "黏性淤浆")
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: (280 if case == "wrong_debit" else 270)
                        if button in clicks else 450)
    shop.buy_gifts()
    assert clicks.count(button) == int(case in ("exact", "wrong_debit"))
    assert received == (["黏性淤浆"] if case == "exact" else [])
    assert len(book.floors[1]["shops"][0]["debits"]) == int(case == "exact")


@pytest.mark.parametrize("case", ["last", "no_quote", "complete", "other_gap", "not_enough"])
def test_last_roll_targets_actual_badge_and_reserves_item_cost(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 400)
    book.record(5, "shop_open", amount=400)
    _managed_farm(shop, 5, {"complete": ["暴雨"], "other_gap": ["黏性淤浆"]}.get(case, ["震荡手环"]))
    shop.expert_advisor.decision_ledger = book
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.max_keyword_refresh = shop.max_normal_refresh = 3
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    for target in ("pierce", "charge", "tremor"):
        asset = f"mirror/shop/keyword/keyword_{target}.png"
        auto.find_map[asset] = [(500, 250)]
        auto.click_map[asset] = [True]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.click_map[confirm] = [True]
    price = {"not_enough": 230, "no_quote": None}.get(case, 70)
    monkeypatch.setattr(mod, "_refresh_quote", lambda *a: price)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 400)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 330)
    shop.buy_gifts()
    expected = {"last": ["pierce"], "other_gap": ["tremor"]}.get(case, [])
    assert book.floors[5]["shops"][0].get("keyword_requests", []) == expected
    assert actions.count(confirm) == len(expected)


@pytest.mark.parametrize("case", [
    "fourth", "fifth", "early_cheap", "clipped", "expensive", "bad_keyword", "no_category", "valid",
    "priority", "short", "low_balance",
])
def test_late_farm_preserves_upgrade_budget_and_exact_team_targets(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    funds = 273 if case in ("fourth", "fifth", "clipped", "expensive", "bad_keyword", "low_balance") else 650
    book = _track_shop(shop, auto, tmp_path, funds)
    floor = 5 if case == "fifth" else 3 if case in ("early_cheap", "clipped", "expensive", "short") else 4
    book.record(floor, "shop_open", amount=funds)
    _managed_farm(shop, floor, [])
    shop.expert_advisor.decision_ledger = book
    shop.skill_replacement = shop.do_not_enhance = False
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    name = {"early_cheap": "骨桩", "priority": "缘分残片", "no_category": "", "valid": "护腕",
            "low_balance": "护腕", "short": "骨桩"}.get(case, "盛情款待")
    price = {"valid": 150, "clipped": 67, "short": 96, "low_balance": 157}.get(case, 267)
    auto.screenshot = Image.new("L", (2560, 1440), 150)
    badge, button = (1294, 880), (1512, 965)
    if case in ("bad_keyword", "valid", "low_balance", "no_category"):
        auto.find_map["mirror/shop/enhance_gifts/shop_charge.png"] = [[badge]]
    elif case == "priority":
        auto.find_map[mod.must_purchase[0]] = [badge]
    else:
        auto.find_map["mirror/shop/level_III_to_buy.png"] = [[badge]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [button]
    auto.click_map["mirror/shop/purchase_assets.png"] = [True]
    auto.ocr_texts = ["购买", str(price)]
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: name)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: funds-price
                        if button in clicks or "mirror/shop/purchase_assets.png" in actions else funds)
    shop.buy_gifts()
    buys = clicks.count(button) + actions.count("mirror/shop/purchase_assets.png")
    assert buys == int(case in ("valid", "early_cheap", "priority"))
    if case in ("fourth", "fifth"):
        assert not clicks


@pytest.mark.parametrize("case", [
    "ok", "no_coin", "missing", "other_token", "price", "other_number", "strong", "uncertain", "misplaced",
    "extra", "arrow", "low", "wrong_balance", "wrong_amount", "blank", "other_layout",
])
def test_farm_skill_recognizes_only_the_coin_ornament(monkeypatch, case):
    import cv2

    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    data = np.zeros((1440, 2560), dtype=np.uint8)
    if case != "no_coin":
        cv2.circle(data, (1929, 278), 36, 178, 6)
    for x, width in [(1988, 22), (2018, 22), (2047, 13), (2113, 14), (2135, 23), (2163, 15)]:
        if case == "missing" and x == 2047:
            continue
        data[254:305, x:x+width] = 161
    if case != "arrow":
        for y in range(20):
            data[269+y, 2078:2078+2*min(y+1,20-y)] = 182
    if case == "extra":
        data[254:305, 2183:2196] = 156
    texts = [{"other_number": "311"}.get(case, "301"), {"price": "1", "other_token": "X"}.get(case, "V")]
    boxes = np.array([[[39, 16], [121, 16], [121, 93], [39, 92]], [[2, 38], [21, 37], [23, 80], [5, 81]]])
    if case == "misplaced":
        boxes[1, :, 0] += 56
    reads = []

    def read(_):
        reads.append(1)
        if len(reads) == 1:
            return SimpleNamespace(txts=() if case == "blank" else texts, boxes=boxes,
                                   scores=[.90 if case == "uncertain" else .99, .94 if case == "strong" else .59])
        word = "301" if len(reads) <= 3 else "181"
        if (len(reads), case) in [(3, "wrong_balance"), (5, "wrong_amount")]:
            word = "182"
        return SimpleNamespace(txts=(word,), scores=(.86 if case == "low" else .99,))

    monkeypatch.setattr(mod.ocr, "run", read)
    frame = Image.fromarray(data)
    if case == "other_layout":
        frame = frame.resize((1280, 720))
    assert mod._coin_skill_quote(frame, 301, 120) is (case == "ok")
    assert not clicks and not actions


@pytest.mark.parametrize("issue", [
    "ok", "short", "reverse", "hidden", "shift", "fourth_wide", "first_wide", "right_wide", "clipped",
    "two", "weak", "wrong_debit", "changed_balance", "wrong_shelf", "other_digits", "different_amount",
])
def test_skill_quote_ending_in_one_requires_complete_aligned_fields(monkeypatch, tmp_path, issue):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    fields, _ = _two_skill_panels(shop, auto, monkeypatch, tmp_path)
    before = 1022 if issue == "other_digits" else 1021
    title = "替换李箱的技能"
    fields.update({(438, 206, 1090, 338): title,
                   (932, 947, 1623, 1030): "是否消耗120经费进行技能替换？",
                   (1935, 225, 2057, 325): "103" if issue == "wrong_shelf" else "102",
                   (2104, 223, 2227, 333): "900" if issue == "different_amount" else str(before - 120)})
    frame = np.zeros((1440, 2560), np.uint8)
    for x, w in ((1971, 14), (1993, 22), (2023, 23), (2052, 13), (2119, 24), (2150, 23), (2178, 15)):
        if x == 2052 and issue == "hidden":
            continue
        if x == {"fourth_wide": 2052, "first_wide": 1971, "right_wide": 2178}.get(issue):
            x, w = x-4, 22
        if x == 2052 and issue == "clipped":
            x += 6
        frame[254:305, x:x+w] = 178
    for i in range(20):
        width = 2 * min(i+1, 20-i)
        x = 2103-width if issue == "reverse" else 2083
        frame[269+i, x:x+width] = 180
    if issue == "short":
        frame[254:280, 2119:2143] = 0
    if issue == "shift":
        frame = np.roll(frame, 8, axis=1)
    auto.screenshot = Image.fromarray(frame)
    answers = iter([before, before + int(issue == "changed_balance"),
                    before - 120, before - 120 - int(issue == "wrong_debit")])
    def read(_):
        answer = str(next(answers))
        return SimpleNamespace(txts=(answer, "1") if issue == "two" else (answer,),
                               scores=(.92 if issue == "weak" else .995,))
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: [fields[box]])
    monkeypatch.setattr(mod.ocr, "run", read)
    assert (shop._skill_quote_error((title, 120), before) is None) == (issue == "ok")
    assert not clicks and not buttons


@pytest.mark.parametrize("issue", [
    "ok", "price", "changed", "other", "prior", "other_title", "dialog", "no_owner", "second_discount",
    "wrong_button", "other_effect", "absent", "no_recognition", "fresh_stars", "old_stars", "other_recipe",
])
@pytest.mark.parametrize("previous,bonus", [("震颤耦合", "翻新的商品"), ("绝缘子", "天使所私"), ("绝缘子", "返利礼券")])
def test_acknowledge_only_the_exact_unpaid_bonus(monkeypatch, issue, previous, bonus):
    mod, shop, auto, clicks, other, _ = _load_in_shop(monkeypatch)
    first = Image.new("L", (2560, 1440), 2)
    second = first.copy()
    original = first.copy()
    if issue == "changed":
        second.putpixel((1132, 530), 14)
    if issue == "prior":
        original.putpixel((950, 870), 14)
    if issue == "fresh_stars":
        second.putpixel((2060, 211), 14)
    if issue == "old_stars":
        original.putpixel((2060, 211), 14)
    if issue == "other_recipe":
        previous = "绝缘子" if previous == "震颤耦合" else "震颤耦合"
    menu = Image.new("L", first.size, 9)
    auto.screenshot = first
    auto.screenshots_queue = [second, first.copy(), menu] if issue == "second_discount" else [second, menu]
    button = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    acquired = []
    shop.expert_advisor = SimpleNamespace(record_acquired_gift=lambda name, source: acquired.append((name, source)))

    def find(key, **kwargs):
        if key == button and auto.screenshot.getpixel((0, 0)) == 2 and issue != "absent":
            return (980, 1050) if issue == "wrong_button" else (1204, 1063)
        if "gifts_list_block" in key:
            return (2248, 484)

    def read(box):
        if box[0] == 915:
            return "别的页面" if issue == "other_title" else "合成EGO饰品"
        if box[0] == 1060:
            return "取消" if issue == "dialog" else "确认"
        if auto.screenshot.getpixel((0, 0)) == 9:
            return ""
        return "获得EGO饰品！" if box[0] == 990 else "商店强化EGO饰品所需经费减少30%"

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_fusion_field", read)
    monkeypatch.setattr(mod, "_fusion_receipt_name", lambda *a, **kw: "微茫的残影" if issue == "other" else bonus)
    monkeypatch.setattr(mod, "_verified_bonus_card", lambda shot, name: name == bonus and issue not in ("no_recognition", "price", "other_effect"))
    guard = None if issue == "no_owner" else lambda: None
    if issue == "ok" or issue == "second_discount":
        assert shop._clear_fusion_bonus(previous, check_owner=guard, pending_bonus=original)
        assert acquired == [(bonus, "fusion_bonus")]
        assert clicks == [(1204, 1063)]
    elif issue == "absent":
        assert not shop._clear_fusion_bonus(previous, check_owner=guard, pending_bonus=original)
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop._clear_fusion_bonus(previous, check_owner=guard, pending_bonus=original)
        assert not clicks and not acquired
    assert not other


@pytest.mark.parametrize("issue", ["exact", "zero", "charge", "amount", "header", "title", "button", "dim", "extra"])
def test_shop_discount_requires_the_full_effect_not_a_currency_substring(monkeypatch, issue):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    def read(crop):
        word = {560: "获得E.G.O饰品！", 372: "翻新的商品", 440: "确认", 877: "商店强化E.G.O饰品所需经费减少30%"}[crop.shape[1]]
        if issue == "zero":
            word = word.replace("G.O饰品所需", "G.0饰品所需")
        if issue == "charge":
            word = word.replace("商店强化", "消耗30经费商店强化")
        if issue == "amount":
            word = word.replace("30%", "3%")
        if issue == "header":
            word = word.replace("获得", "购买")
        if issue == "title":
            word = word.replace("翻新的商品", "其他商品")
        if issue == "button":
            word = word.replace("确认", "取消")
        return SimpleNamespace(txts=(word, "花费") if issue == "extra" else (word,),
                               scores=(.91 if issue == "dim" else .99,))
    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod._verified_bonus_card(Image.new("L", (2560, 1440)), "翻新的商品") == (issue in ("exact", "zero"))
    assert not clicks and not actions


@pytest.mark.parametrize("case", [
    "ok", "passive", "wrong_floor", "other_team", "spend", "duplicate", "missing", "mismatch", "stale",
    "lost_control", "new_dialog", "missing_frame",
])
@pytest.mark.parametrize("floor,previous,bonus", [(9, "震颤耦合", "翻新的商品"), (2, "绝缘子", "天使所私"), (5, "绝缘子", "返利礼券")])
def test_recover_bonus_requires_exit_only_and_two_shelf_balances(monkeypatch, case, floor, previous, bonus):
    mod, shop, auto, clicks, other, _ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system, shop.second_system = "charge", True
    shop.second_system_select, shop.second_system_setting = "tremor", 1
    shop.shop_fuse_use_starlight = case == "spend"
    shop.exit_only_floor = shop.paid_shop_floor = floor
    if case == "other_team":
        shop.system = "bleed"
    if case == "wrong_floor":
        shop.exit_only_floor = 8
    gifts = [] if case == "missing" else [previous]
    if case == "duplicate":
        gifts.append(bonus)
    shop.expert_advisor = SimpleNamespace(owned_gifts=gifts)
    original = Image.new("L", (2560, 1440), 8)
    menu = original.copy()
    shelf = original.copy()
    auto.screenshots_queue = [None if case == "missing_frame" else original.copy(), menu, menu.copy(),
                              shelf, shelf if case == "stale" else shelf.copy()]
    emitted, owners = [], []

    def clear(name, *, check_owner, pending_bonus):
        assert pending_bonus is original and name == previous
        check_owner()
        emitted.append(name)
        return True

    def check():
        owners.append(True)
        if case == "lost_control" and len(owners) == 2:
            raise mod.FusionDialogBlocked("控制权变化")

    def find(path, **kwargs):
        return "gifts_list_block" in path or (case == "new_dialog" and "get_confirm" in path)

    amounts = iter([586, 585 if case == "mismatch" else 586])
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_fusion_field", lambda box: {915: "合成EGO饰品", 923: "关闭"}.get(box[0], ""))
    monkeypatch.setattr(shop, "_clear_fusion_bonus", clear)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: next(amounts))
    if case == "ok":
        shop.finish_pending_reward(floor, original, 586, bonus=bonus, check_owner=check)
        assert next(amounts, None) is None and len(owners) >= 5
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop.finish_pending_reward(floor, original, 586, bonus=bonus, check_owner=None if case == "passive" else check)
    assert emitted == ([previous] if case in {"ok", "stale", "mismatch", "new_dialog"} else [])
    assert clicks == ([(1000, 1170)] if case in {"ok", "stale", "mismatch"} else [])
    assert not other and shop._decision_floor is None


@pytest.mark.parametrize("fault", ["ok", "other", "price", "extra", "amount", "weak", "button", "title", "header"])
def test_poise_reward_requires_the_full_status_effect(monkeypatch, fault):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    effect = ("回合结束时，%呼吸法强度高于20级的友方单", "位消耗1级%呼吸法强度并获得1层呼吸法")

    def read(crop):
        words = {560: ("获得E.G.O饰品！",), 372: ("天使所私",), 440: ("确认",), 877: effect}[crop.shape[1]]
        if words == effect and fault == "extra":
            words += ("消耗经费",)
        if fault in ("amount", "price"):
            words = tuple(w.replace("消耗1级", "消耗1经费" if fault == "price" else "消耗10级") for w in words)
        if fault in ("button", "title", "header"):
            key = {"button": "确认", "title": "天使所私", "header": "获得E.G.O饰品！"}[fault]
            words = tuple(w.replace(key, "购买") for w in words)
        return SimpleNamespace(txts=words, scores=(.90 if fault == "weak" else .99,)*len(words))

    monkeypatch.setattr(mod.ocr, "run", read)
    title = "其他" if fault == "other" else "天使所私"
    assert mod._verified_bonus_card(Image.new("L", (2560, 1440)), title) == (fault == "ok")
    assert not clicks and not actions


@pytest.mark.parametrize("before,cost", [
    (131, 60), (102, 35), (109, 42), (117, 42), (108, 50), (160, 60), (126, 75), (140, 50), (154, 60), (117, 75), (114, 50),
])
@pytest.mark.parametrize("fault", ["ok", "weak", "missing_sign", "arrow", "shifted", "no_price", "moving",
                                    "extra", "magnitude", "new_balance", "bright", "stale", "modal",
                                    "detached_sign", "old", "next_price", "clipped_arrow", "shifted_icon"])
def test_centered_upgrade_reconciles_the_deduction_not_the_next_price(monkeypatch, before, cost, fault):
    import cv2

    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    # F8: the balance moves right to make room for a narrow 1 in the preview.
    coin, current, arrow, minus, remaining = {
        (117, 75): (91, [(181, 25), (212, 24)], 252, 289, [(310, 13), (331, 22), (362, 22)]),
        131: (109, [(196, 25), (223, 16)], 254, 292, [(314, 23), (344, 22)]),
        154: (102, [(191, 24), (221, 25)], 261, 299, [(321, 23), (351, 23)]),
        114: (102, [(191, 24), (221, 25)], 261, 299, [(321, 23), (351, 23)]),
        102: (119, [(208, 25), (237, 25)], 274, 312, [(334, 23)]),
        140: (106, [(196, 24), (226, 25)], 266, 304, [(324, 14), (346, 23)]),
        109: (111, [(200, 25), (229, 25)], 266, 304, [(324, 14), (344, 23)]),
        117: (119, [(206, 25), (234, 25)], 274, 312, [(334, 23)]),
        108: (102, [(191, 24), (221, 25)], 261, 299, [(321, 23), (352, 22)]),
        160: (91, [(179, 16), (201, 25), (232, 24)], 271, 310, [(331, 23), (362, 22)]),
        126: (106, [(196, 25), (225, 16)], 256, 294, [(316, 22), (346, 23)]),
    }[(before, cost) if (before, cost) == (117, 75) else before]
    image = np.zeros((1440, 2560), np.uint8)
    strip = image[130:280, 1800:2260]
    cv2.circle(strip, (coin+37-(6 if fault == "shifted_icon" else 0), 75), 34, 200, 5)
    for x, w in current:
        strip[49:102, x:x+w] = 116
    if fault != "arrow":
        for i in range(21):
            strip[65+i, arrow:arrow+21-2*abs(10-i)] = 207
    if fault == "clipped_arrow":
        strip[65:71, arrow:arrow+21] = 0
    if fault == "detached_sign":
        minus -= 8
    if fault != "missing_sign":
        strip[76:82, minus:minus+14] = 44
    for x, w in remaining:
        strip[50:102, x:x+w] = 200 if fault == "bright" else 45
    if fault == "shifted":
        strip[:] = np.roll(strip, -8, axis=1)
    if fault == "extra":
        strip[48:102, 388:399] = 50
    first = Image.fromarray(image)
    second = first if fault == "stale" else first.copy()
    if fault == "moving":
        second.putpixel((2050, 182), 88)
    quote = Image.new("L", first.size)
    samples = [("quote", quote), ("unreadable", first), ("confirm" if fault == "modal" else "unreadable", second)]
    fields = ([(193, 49, 15, 53), (215, 49, 23, 53), (246, 49, 23, 53)],
              [(321, 49, 25, 53), (350, 49, 24, 53)])
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda *_: None if fault == "no_price" else fields)
    balance = before - cost
    due = 2 * cost - balance
    magnitude = due * 111 if due < 10 else due
    expected = iter([before + (fault == "old"), balance + (fault == "next_price"),
                     balance, magnitude, balance + (fault == "new_balance"),
                     magnitude + (fault == "magnitude")])
    crops = []
    def read(roi):
        value = next(expected)
        crops.append(roi.size)
        weak = (fault == "weak" or (value == 140 and roi.width < 104)
                or before == 114 and len(crops) == 3 and roi.size != (88, 112)
                or before in (114, 154) and len(crops) == 5 and roi.size != (91, 110))
        return SimpleNamespace(txts=(str(value),), scores=(.92 if weak else .999,))
    upright = []

    class Engine:
        use_cls = True

        def __call__(self, pixels, *, use_cls):
            self.use_cls = use_cls
            assert use_cls is False
            upright.append(pixels.shape)
            return read(Image.fromarray(pixels))

    if before == 131:
        monkeypatch.setattr(mod.ocr, "engine", Engine(), raising=False)
    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod._delayed_upgrade_receipt(samples, before, cost) == (balance if fault == "ok" else None)
    if before == 131:
        assert mod.ocr.engine.use_cls is True
        if fault == "ok":
            assert upright == [(110, 92, 3), (124, 100, 3)]
    assert not clicks and not actions


@pytest.mark.parametrize("balance,cost,dimensions", [
    (111, 35, [(109, 114), (99, 118)]),
    (113, 42, [(105, 114), (109, 112)]),
    (114, 50, [(106, 114), (104, 104)]),
    (119, 50, [(105, 114), (109, 112)]),
    (122, 60, [(126, 138), (138, 162)]),
    (127, 60, [(123, 138), (135, 162)]),
    (137, 60, [(110, 114), (118, 118)]),
    (146, 60, [(112, 114), (120, 118)]),
])
@pytest.mark.parametrize("issue", ["ok", "weak", "changed", "conflict", "identical", "shift", "extra", "ambiguous"])
def test_narrow_upgrade_receipt_requires_both_independent_readings(monkeypatch, balance, cost, dimensions, issue):
    mod, _, _, clicks, buttons, _ = _load_in_shop(monkeypatch)

    def header(coin, left, arrow, right, *, posted=False):
        frame = np.zeros((1440, 2560), np.uint8)
        pixels = frame[130:280, 1800:2260]
        pixels[39:111, coin:coin+72] = 186
        pixels[45:105, coin+6:coin+66] = 20
        for i in range(21):
            pixels[65+i, arrow:arrow+21-2*abs(i-10)] = 197
        for digits, value in ((left, 113), (right, 187)):
            for x, width in digits:
                pixels[49:102, x:x+width] = value
                pixels[57:90, x+4:x+10] = 20
        if issue == "shift" and posted:
            pixels[:] = np.roll(pixels, 9, axis=1)
        if issue == "extra" and posted:
            pixels[49:102, 373:388] = 187
        if issue == "ambiguous" and posted:
            pixels[49:102, left[0][0]:left[0][0]+15] = 110
        return Image.fromarray(frame)

    coin, left, arrow, right = {
        111: (119, [(206, 15), (226, 15), (246, 15)], 278, [(314, 25), (343, 16)]),
        113: (109, [(196, 15), (217, 14), (239, 22)], 278, [(314, 25), (345, 24)]),
        114: (114, [(201, 15), (221, 15), (244, 23)], 283, [(318, 15), (340, 24)]),
        119: (114, [(201, 15), (222, 14), (244, 22)], 283, [(318, 15), (340, 24)]),
        122: (119, [(206, 15), (228, 24), (259, 23)], 298, [(335, 24)]),
        127: (123, [(211, 14), (233, 23), (261, 23)], 298, [(333, 24)]),
        137: (113, [(200, 15), (222, 23), (251, 23)], 288, [(323, 15), (343, 24)]),
        146: (103, [(191, 15), (213, 23), (242, 25)], 283, [(319, 24), (350, 24)]),
    }[balance]
    if balance == 146:
        quote = header(91, [(178, 23), (208, 23), (238, 23)], 278, [(313, 15), (335, 23), (364, 25)])
    elif balance in (127, 137):
        # Same quote geometry. The arrow shifts when the preview gains a digit.
        quote = header(98, [(185, 15), (207, 23), (236, 23)], 273, [(308, 15), (330, 24), (358, 24)])
    else:
        quote = header(99, [(186, 15), (208, 23), (238, 23)], 278, [(x-left[0][0]+314, w) for x, w in left])
    if issue == "ok" and balance in (122, 127):
        # The header is still centred, but the preview gap no longer matches.
        wrong = header(coin, left, arrow, [(338 if balance == 122 else 331, 24)], posted=True)
        assert mod._positive_upgrade_fields(wrong.crop((1800, 130, 2260, 280)), (3, 1)) is None
    posted = header(coin, left, arrow, right, posted=True)
    last = posted if issue == "identical" else posted.copy()
    if issue == "changed":
        last.paste(0, (2021, 179, 2050, 230))
    reads = []

    def read(crop):
        reads.append(crop.size)
        # The narrow 113 needs contrast before padding. The wider 114 is
        # already reliable on the original crop and must not be normalized.
        if balance in (113, 114, 119):
            assert crop.getextrema()[1] == (113 if balance == 114 else 255)
        # Recorded 169 -> 119, the tight second crop returned 119 with only .955 confidence.
        if balance == 119 and len(reads) == 2 and crop.size == (103, 104):
            return SimpleNamespace(txts=("119",), scores=(.955,))
        text = str(balance+1 if issue == "conflict" and len(reads) == 2 else balance)
        return SimpleNamespace(txts=(text,), scores=(.979 if issue == "weak" else .995,))

    monkeypatch.setattr(mod.ocr, "run", read)
    samples = [("quote", quote), ("unreadable", posted), ("unreadable", last)]
    accepted = issue == "ok"
    assert mod._delayed_upgrade_receipt(samples, balance+cost, cost) == (balance if accepted else None)
    if accepted:
        assert reads == dimensions
    assert not clicks and not buttons


@pytest.mark.parametrize("case", [
    "noir", "red", "no_cards", "quoted", "low", "missing_balance", "missing_panel", "other_position",
    "real_selection_unpriced", "confirm_open", "long_run",
])
def test_farm_unpriced_detail_emblem_does_not_hide_the_inventory(monkeypatch, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 4, ["摩擦残片"])
    if case != "red":
        shop.system, shop.second_system_select = "charge", "tremor"
    if case == "long_run":
        shop.endless_rich_shop, shop.farm_hard = True, False
    auto.screenshot = Image.new("L", (2560, 1440), 190)
    sort = "mirror/shop/sort_button_assets.png"
    auto.find_map[sort] = [(2220, 311), None] if case == "missing_panel" else [(2220, 311)]
    if case == "confirm_open":
        auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(650, 410)]
    emblem = (1770, 582) if case == "other_position" else (545, 582)
    auto.find_map[f"mirror/shop/enhance_gifts/big_{shop.system}.png"] = [emblem]
    if case != "no_cards":
        auto.find_map[f"mirror/shop/enhance_gifts/{shop.system}.png"] = [[(1790, 753), (2157, 753)]]
    header = {"quoted": (359, 60), "low": (50, None), "missing_balance": (-1, None)}.get(case, (359, None))
    monkeypatch.setattr(shop, "_get_cost", lambda *a, **kw: 359)
    monkeypatch.setattr(mod, "_upgrade_header", lambda shot: header)
    monkeypatch.setattr(auto, "mouse_scroll", lambda *a: False)
    attempts = []

    def attempt():
        attempts.append((clicks[-1], shop._upgrade_context.get("special")))
        return False  # a real card without a fresh quote must still stop the visit

    if case == "real_selection_unpriced":
        auto.find_map["mirror/shop/power_up_assets.png"] = [(1609, 1171)]
    else:
        monkeypatch.setattr(shop, "ego_gift_to_power_up", attempt)
    shop.enhance_gifts()
    if case in ("noir", "red", "no_cards", "real_selection_unpriced"):
        assert emblem not in clicks and not shop.first_gift_enhance
        assert clicks[2:] == ([] if case == "no_cards" else [(1732, 695)])
        if case in ("noir", "red"):
            assert attempts == [((1732, 695), None)]
    elif case in ("missing_panel", "low", "missing_balance", "confirm_open"):
        assert not clicks[2:] and not attempts
    else:
        assert attempts == [(emblem, "opening")]
    assert not buttons and (1609, 1171) not in clicks


@pytest.mark.parametrize("case", ["exact", "wrong_title", "changed_price", "missing_debit"])
def test_noir_rerun_part_rechecks_selected_panel(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 780)
    book.record(9, "shop_open", amount=780)
    _managed_farm(shop, 9, ["第一类永动机", "暴雨", "锈蚀的指针"])
    shop.farm_hard, shop.endless_rich_shop = False, True
    shop.expert_advisor.decision_ledger = book
    shop.expert_advisor.confirmed_pack = 9, "时间杀人时间复刻"
    received = []
    shop.expert_advisor.record_acquired_gift = lambda name, **kw: received.append(name)
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.skill_replacement = False
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    auto.screenshot = Image.new("L", (2560, 1440), 150)
    badge, button = (1294, 880), (1512, 965)
    auto.find_map["mirror/shop/enhance_gifts/shop_tremor.png"] = [[badge]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [button, button]
    monkeypatch.setattr(mod, "_shelf_recipe_name", lambda *a: "银色的表壳" if "银色的表壳" in a[-1] else "")
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "护腕" if case == "wrong_title" else "银色的表壳")
    quotes = iter([180, 280 if case == "changed_price" else 180])
    monkeypatch.setattr(mod, "_recipe_price", lambda *a: next(quotes))
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: (610 if case == "missing_debit" else 600)
                        if button in clicks else 780)
    shop.buy_gifts()
    assert clicks.count(button) == int(case in ("exact", "missing_debit"))
    assert received == (["银色的表壳"] if case == "exact" else [])
    assert len(book.floors[9]["shops"][0]["debits"]) == int(case == "exact")


@pytest.mark.parametrize("fault", [
    "same", "one_pixel", "wrong_glyph", "too_wide", "clipped", "left_edge", "right_edge", "wide_wrong", "two_edges",
])
def test_upgrade_glyphs_do_not_stretch_a_single_edge_pixel(monkeypatch, fault):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    # The captured 163 -> 121 -> 37 has a 24x54 preview "2", then a
    # 23x53 posted "2". Align the native interiors before resampling.
    rng = np.random.default_rng(121)
    glyph = rng.integers(15, 192, (54, 24), np.uint8)
    pixels = np.zeros((150, 460), np.uint8)
    pixels[49:103, 335:359] = glyph
    old = (335, 49, 24, 54)
    new = (220, 49, 23, 53)
    if fault == "same":
        new = (220, 49, 24, 54)
    # 197 -> 137 -> 17 has a one-column edge on the 3, with equal heights.
    if fault in ("left_edge", "right_edge", "wide_wrong"):
        new = (220, 49, 23, 54)
    if fault == "two_edges":
        new = (220, 49, 22, 54)
    if fault == "too_wide":
        new = (220, 49, 21, 53)
    if fault == "clipped":
        new = (220, 49, 23, 50)
    w, h = new[2:]
    actual = np.zeros_like(pixels)
    offset = int(fault == "left_edge")
    sample = glyph[:h, offset:offset+w]
    actual[49:49+h, 220:220+w] = np.flip(sample) if fault in ("wrong_glyph", "wide_wrong") else sample
    frames = iter([([], [old]), ([new], [])])
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda *a: next(frames))
    result = mod._moved_upgrade_digits(Image.fromarray(pixels), Image.fromarray(actual), 163, 121, 37)
    assert bool(result) == (fault in ("same", "one_pixel", "left_edge", "right_edge"))
    assert not clicks and not actions


def test_confirmed_empty_s1_is_scoped_to_this_shop_advisor_and_skill_mode(monkeypatch):
    from scripts.ops.run_mirror_cycle import DEDICATED_CHARGE_TREMOR_ORDER

    _, shop, *_ = _load_in_shop(monkeypatch)
    _early_dual_shop(shop)
    shop.sinner_team = DEDICATED_CHARGE_TREMOR_ORDER
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.endless_rich_shop = shop.second_system = True
    shop.skill_replacement_mode = 0
    shop.expert_advisor.exhausted_s1 = {2, 0}
    assert shop._skill_sinner_indices() == [3, 5]
    shop.skill_replacement_mode = 1
    assert shop._skill_sinner_indices() == [2, 0, 3, 5]


def test_fifteenth_shelf_prioritizes_live_benefits():
    from module.expert.noir_route import final_purchase

    for name in ("试用计划指南", "尘归尘", "赤色指令", "寻死者", "剧毒外皮", "白棉花", ""):
        assert not final_purchase(name, "tier", None, noir=True)
    assert final_purchase("保密协议", "tier", None, noir=True)
    assert final_purchase("中指规矩", "tier", None, noir=True)
    assert final_purchase("震荡手环", "keyword", "tremor", noir=True)
    assert not final_purchase("赤红纠缠", "keyword", "bleed", noir=False)


@pytest.mark.parametrize("fault", ["ok", "changed", "stale", "stars", "wrong", "position", "owner", "same",
                                    "payment", "shelf", "second", "passive", "unreadable", "foreign"])
def test_mist_receipt_never_replays_the_unreadable_charge(monkeypatch, fault):
    mod, shop, auto, clicks, other, _ = _load_in_shop(monkeypatch)
    shop.endless_rich_shop = True
    shop.system, shop.second_system = "charge", True
    shop.second_system_select, shop.second_system_setting = "tremor", 1
    shop.shop_fuse_use_starlight = fault == "payment"
    shop.exit_only_floor = shop.paid_shop_floor = 4
    gifts = ["烟霾与铁丝网"] if fault == "same" else []
    acquired = []
    shop.expert_advisor = SimpleNamespace(owned_gifts=gifts,
        record_acquired_gift=lambda name, source: acquired.append((name, source)))
    original = Image.new("L", (2560, 1440), 12)
    first = original.copy()
    second = first if fault == "stale" else first.copy()
    if fault == "changed":
        second.putpixel((1110, 530), 88)
    if fault == "stars":
        second.putpixel((2047, 181), 15)
    if fault == "foreign":
        original.putpixel((900, 800), 10)
    plain = Image.new("L", (2560, 1440), 2)
    auto.screenshots_queue = [first, second, first.copy() if fault == "second" else plain,
                              plain.copy(), plain.copy(), plain.copy()]

    def find(key, **kwargs):
        if "ego_gift_get_confirm" in key and auto.screenshot.getpixel((0, 0)) == 12:
            return (900, 1050) if fault == "position" else (1204, 1063)
        if "gifts_list_block" in key:
            return (2248, 484)

    def owner():
        if fault == "owner":
            raise mod.FusionDialogBlocked("changed owner")

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_verified_mist_card", lambda shot, stars: stars == 298 and fault != "unreadable")
    monkeypatch.setattr(mod, "_fusion_field", lambda b: {915: "合成EGO饰品", 923: "关闭"}.get(b[0], ""))
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 29 if fault == "shelf" else 19)
    if fault == "ok":
        shop.finish_pending_mist(4, original, 19, 298, check_owner=owner)
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop.finish_pending_mist(5 if fault == "wrong" else 4, original, 19, 298,
                                     check_owner=None if fault == "passive" else owner)
    sent = fault in ("ok", "second", "shelf")
    assert acquired == ([("烟霾与铁丝网", "fusion_reward")] if fault in ("ok", "shelf") else [])
    assert clicks == ([(1204, 1063)] if sent else []) + ([(1000, 1170)] if fault in ("ok", "shelf") else [])
    assert not other


@pytest.mark.parametrize("issue", ["ok", "dim", "different", "button", "effect", "stars", "header", "price"])
def test_mist_receipt_demands_exact_effect_and_counters(monkeypatch, issue):
    mod, _, _, clicks, other, _ = _load_in_shop(monkeypatch)
    data = {
        (290, 870): ("友方单位通过技能效果使敌方单位增加的流血", "强度变为2倍。",
                     "回合结束时，使带有流血或特殊流血的敌方单", "位在下回合速度值-2。"),
        (157, 560): ("获得E.G.O饰品！",), (108, 372): ("烟霾与铁丝网",), (97, 350): ("烟霾与铁丝网",),
        (130, 440): ("确认",), (113, 144): ("298",), (114, 140): ("298",),
    }
    if issue == "different":
        data[97, 350] = ("血雾",)
    if issue == "button":
        data[130, 440] = ("取消",)
    if issue == "effect":
        data[290, 870] = data[290, 870][::-1]
    if issue == "header":
        data[157, 560] = ("是否合成E.G.O饰品？",)
    if issue == "price":
        data[290, 870] += ("购买",)
    if issue == "stars":
        data[114, 140] = ("299",)

    def read(crop):
        lines = data[crop.shape]
        return SimpleNamespace(txts=lines, scores=[.91 if issue == "dim" else .99]*len(lines))

    monkeypatch.setattr(mod.ocr, "run", read)
    frame = Image.new("L", (2560, 1440), 3)
    assert mod._verified_mist_card(frame, 298) == (issue == "ok")
    assert not clicks and not other


@pytest.mark.parametrize("fault", ["ok", "fade", "blank", "contradict", "no_button", "wrong", "stale", "no_title"])
def test_direct_charge_waits_for_two_identical_rewards(monkeypatch, fault):
    mod, shop, auto, clicks, other, _ = _load_in_shop(monkeypatch)
    shop._decision_floor = 4
    first = Image.new("L", (2560, 1440), 10)
    second = first.copy()
    auto.screenshot = first
    auto.screenshots_queue = [first if fault == "stale" else second, second.copy(), second.copy()]
    rows = []
    stage = []
    shop.expert_advisor = SimpleNamespace(record_acquired_gift=lambda name, source: rows.append((name, source)),
                                         record_stage=lambda label, meta, screenshot: stage.append((label, meta)))
    monkeypatch.setattr(auto, "find_element", lambda *a, **kw: None if fault == "no_button" else (1204, 1063))
    monkeypatch.setattr(mod, "_fusion_field", lambda box: "" if fault == "no_title" else
                        "合成EGO饰品" if box[0] == 915 else "确认")

    def name(shot):
        if fault == "blank" or (fault == "fade" and shot is first):
            return None
        if fault == "wrong" or (fault == "contradict" and shot is second):
            return "烟霾与铁丝网"
        return "第一类永动机"

    monkeypatch.setattr(mod, "_fusion_receipt_name", name)
    if fault in ("ok", "fade"):
        assert shop._direct_charge_receipt() == "第一类永动机"
        assert clicks == [(1204, 1063)] and rows == [("第一类永动机", "fusion")]
        assert len(stage) == 1 and stage[0][1]["name"] == "第一类永动机"
    else:
        with pytest.raises(mod.FusionDialogBlocked):
            shop._direct_charge_receipt()
        assert not clicks and not rows
    assert not other


@pytest.mark.parametrize("fault", ["ok", "twin", "preview", "tier", "contrast", "stale", "other", "unstable",
                                   "popup", "one", "size", "first", "second", "missing", "icon_edge"])
def test_owned_hourglass_requires_stable_iv_art_outside_the_recipe_preview(fault):
    from pathlib import Path

    from tasks.mirror.fusion_preview import held_hourglass

    path = Path(__file__).resolve().parents[1] / "assets/images/default/share/mirror/shop/fusion_result"
    template = np.asarray(Image.open(path / "charge_hard_1.png").convert("L"))
    board = np.full((1440, 2560), 19, np.uint8)
    board[983:1038, 521:576] = 154
    board[990:1031, 528:569] = 20
    y = {"first": 512, "second": 695}.get(fault, 879)
    x = 1475
    board[y:y+100, x:x+149] = template[:100]
    if fault == "twin":
        board[y:y+100, 1283:1432] = template[:100]
    if fault == "tier":
        board[y:y+52, x:x+38] = 10
    if fault == "other":
        board[y+20:y+97, x+20:x+130] = 20
    if fault == "preview":
        board[y:y+100, x:x+149] = 0
        board[525:625, 460:609] = template[:100]
    if fault == "contrast":
        board[y:y+100, x:x+149] //= 5
    if fault == "popup":
        board[983:1038, 521:576] = 20
    if fault == "icon_edge":
        board[y:y+100, x:x+149] = 0
        board[y:y+100, 1508:1657] = template[:100]
    first = Image.fromarray(board)
    second = first.copy()
    if fault == "stale":
        second = first
    if fault == "unstable":
        second.putpixel((1555, y + 58), 42)
        first.putpixel((1555, y + 58), 44)
    if fault == "size":
        first = first.resize((1280, 720))
    ok = fault in {"ok", "first", "second"}
    assert held_hourglass(first, None if fault == "one" else second,
                          template if fault != "missing" else None) == ((x, y) if ok else None)


@pytest.mark.parametrize("fault", ["ok", "already_seen", "label", "no_receipt", "duplicates", "farm", "mismatch",
                                   "wrong_header", "unknown_title", "silent", "other_recipe", "uncertain"])
def test_inventory_observation_does_not_credit_a_fusion_or_send_input(monkeypatch, tmp_path, fault):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze
    from tasks.mirror import fusion_preview

    mod, shop, auto, clicks, other, _ = _load_in_shop(monkeypatch)
    shop.system, shop.second_system, shop.second_system_select, shop.second_system_setting = "charge", True, "tremor", 1
    shop.endless_rich_shop, shop.farm_hard = fault != "farm", fault == "farm"
    shop._decision_floor = 6
    gifts = ["1B型八角螺栓", "物理屏蔽力场", "护腕"]
    if fault == "already_seen":
        gifts.append("第一类永动机+")
    if fault == "other_recipe":
        gifts = ["震荡手环", "黏性淤浆"]
    ledger = DecisionLedger(tmp_path)
    ledger.record(6, "shop_open", amount=234)
    got = []

    def remember(name, source):
        got.append((name, source))
        gifts.append(name)

    shop.expert_advisor = SimpleNamespace(owned_gifts=gifts, record_acquired_gift=remember, decision_ledger=ledger,
                                         record_stage=(None if fault=="silent" else lambda *a, **kw: None))
    before = Image.new("L", (2560, 1440), 10)
    auto.screenshot = before.copy()
    monkeypatch.setattr(fusion_preview, "held_hourglass", lambda *a: None if fault == "uncertain" else (1475, 879))
    monkeypatch.setattr(mod.ImageUtils, "load_image", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(mod, "_fusion_field", lambda box: "" if fault == "unknown_title" else "合成EGO饰品")
    monkeypatch.setattr(mod, "_charge_fusion_text", lambda *a: fault != "wrong_header")
    labels = [(1269, 462)]
    if fault == "label":
        labels = [(1269, 731)]
    if fault == "duplicates":
        labels += [(1269, 731)]
    if fault == "mismatch":
        before = auto.screenshot
    shop._record_recipe_gap(before, labels, [])
    if fault == "no_receipt":
        shop._record_recipe_gap(before, labels, [])
    ledger.record(6, "shop_close", amount=234)
    rows = compact_decisions(tmp_path)
    ok = fault in ("ok", "no_receipt", "silent")
    assert got == ([("第一类永动机", "inventory")] if ok else [])
    visit = rows[0]["shops"][0]
    assert bool(visit.get("inventory_cores")) == ok
    assert not visit.get("fusion_prompts") and visit["purchase"]["count"] == 0
    result = analyze(dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                          owned_gifts=gifts), rows)["core_gifts"]["第一类永动机"]
    assert result["receipts"] == 0 and result.get("inventory_checks", 0) == int(ok)
    assert not clicks and not other and not auto.screenshots_queue


@pytest.mark.parametrize("floor,previous,extra,expected", [
    (10, "charge", ["第五类永动机"], "charge"),
    (11, "charge", ["第五类永动机"], "tremor"),
    (14, "charge", ["第五类永动机+", "第一类永动机"], "tremor"),
    (15, "charge", ["第五类永动机", "震颤耦合"], "tremor"),
    (15, "tremor", ["第五类永动机"], "charge"),
    (15, None, ["第五类永动机"], "charge"),
    (15, "bleed", ["第五类永动机"], "charge"),
    (15, "charge", ["避雷针", "简历"], "charge"),
    (15, "charge", ["简历", "绝缘子", "避雷针"], "charge"),
    (16, "charge", ["第五类永动机"], "charge"),
    (None, "charge", ["第五类永动机"], "charge"),
])
def test_noir_deep_roll_keeps_purchase_and_receipt_priority(floor, previous, extra, expected):
    from module.expert.gift_routes import core_progress, keyword_order, refresh_order

    seen = ["暴雨", "护腕", "1B型八角螺栓", "物理屏蔽力场", *extra]
    before = seen.copy()
    assert refresh_order(seen, floor, previous, noir=True) == (expected, "charge" if expected == "tremor" else "tremor")
    assert keyword_order(seen, noir=True) == ("charge", "tremor")
    assert seen == before
    assert core_progress(seen, noir=True)["第一类永动机"]["seen"] == ("第一类永动机" in extra)
    # Missing force field or Downpour must retain the existing recipe route.
    for exclude in ("物理屏蔽力场", "暴雨"):
        pending = [g for g in seen if g not in (exclude, "第一类永动机")]
        assert refresh_order(pending, floor, previous, noir=True) == keyword_order(pending, noir=True)


@pytest.mark.parametrize("condition,expected", [
    ("verified", "tremor"), ("uncertain", "charge"), ("open", "charge"), ("unknown_balance", "charge"),
    ("special", "charge"), ("other_floor", "tremor"), ("stale", None), ("unpaid", None),
])
def test_noir_final_shop_uses_one_existing_roll_and_only_closed_receipts(monkeypatch, tmp_path, condition, expected):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 1426)
    book.record(1, "shop_close", amount=1426)
    book.record(14, "shop_open", amount=1426)
    book.record(14, "keyword_refresh", before=1426, after=1426, quote=0, shelf_changed=condition != "uncertain",
                selection={"requested_system": "charge"})
    if condition != "open":
        book.record(14, "shop_close", amount=None if condition == "unknown_balance" else 219)
    book.record(15, "shop_open", amount=1225)
    shop._decision_floor = 15
    shop.system, shop.second_system_select, shop.second_system_setting = "charge", "tremor", 1
    shop.endless_rich_shop = True
    shop.expert_advisor.owned_gifts = ["第一类永动机", "暴雨", "第五类永动机", "震颤耦合"]
    if condition in ("special", "other_floor"):
        shop.expert_advisor.confirmed_pack = (15 if condition == "special" else 14, "WARP快车谋杀案复刻")
    shop.max_keyword_refresh, shop.max_normal_refresh = 1, 2
    shop.skill_replacement = False
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
    for target in ("charge", "tremor"):
        asset = f"mirror/shop/keyword/keyword_{target}.png"
        auto.find_map[asset] = [(500, 250)]
        auto.click_map[asset] = [True]
    confirm = "mirror/shop/refresh_keyword_confirm_assets.png"
    auto.click_map[confirm] = [True]
    monkeypatch.setattr(mod, "_refresh_quote", lambda *a: 120 if condition == "unpaid" else 0)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 1125)
    monkeypatch.setattr(shop, "_visible_shelf_balance", lambda: 1125)

    def refresh():
        if confirm in actions and condition != "stale":
            auto.screenshot = auto.screenshot.copy()
            auto.screenshot.paste((70, 40, 20), (480, 180, 860, 280))
        return True

    monkeypatch.setattr(mod, "retry", refresh)
    shop.buy_gifts()
    visit = book.floors[15]["shops"][0]
    assert len(clicks) == actions.count(confirm) == 1
    assert visit.get("keyword_requests", []) == ([expected] if expected else [])
    assert visit.get("free_keyword_refreshes", 0) == int(expected is not None)
    assert not visit["debits"]
    assert visit["unconfirmed"] == int(expected is None)


@pytest.mark.parametrize("issue", [
    "ok", "arrow", "bad_arrow", "weak", "left", "right", "moved", "minus", "missing", "price", "coin",
    "same", "blank", "untracked", "malformed", "duplicate", "unsupported", "wrong_quote", "preexisting",
])
def test_only_stable_preselection_can_recover_compact_upgrade(monkeypatch, issue):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    first = Image.new("L", (2560,1440), 15)
    last = first.copy() if issue!="same" else first
    if issue=="moved":
        last.putpixel((2041,196),99)
    fields = ([(201,49,15,53),(221,49,15,53),(244,49,23,53)],[(318,49,15,53),(340,49,24,53)])
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda im, dim: None if issue in ("minus","coin") else fields)
    monkeypatch.setattr(mod, "_token_over_upgrade_arrow", lambda *p: issue!="bad_arrow")
    tokens = ["?", "114-", "14"]
    if issue in ("arrow", "bad_arrow"):
        tokens = ["?","114","14","1"]
    if issue=="unsupported":
        tokens = ["?","114","14","2"]
    if issue=="wrong_quote":
        tokens = ["?","114-","15"]
    if issue=="duplicate":
        tokens.append("4")
    if issue=="malformed":
        tokens = ["?","114-","-14"]
    reads = iter(["144" if issue=="left" else "114","14","114","19" if issue=="right" else "14"])
    def ocr_read(crop):
        return SimpleNamespace(txts=[] if issue=="blank" else [next(reads)], scores=[.979 if issue=="weak" else .998])
    monkeypatch.setattr(mod.ocr, "run", ocr_read)
    balance = None if issue=="untracked" else 141 if issue=="price" else 114
    if issue=="missing":
        first=None
    if issue=="preexisting":
        balance=True
    result = mod._compact_first_quote(first,last,balance,tokens,2084,2102)
    assert result == ((114,100) if issue in ("ok","arrow") else (-1,None))
    assert not clicks and not actions


@pytest.mark.parametrize("issue", [
    "ok", "single", "different", "ledger", "strong", "no_overlap", "no_arrow", "low_preview",
    "left", "right", "incomplete", "weak", "unknown", "invalid", "other_cost", "minus", "width",
])
def test_first_upgrade_excludes_a_weak_box_spanning_the_price_arrow(monkeypatch, issue):
    mod, _, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    from PIL import ImageDraw

    first = Image.new("L", (2560, 1440), 15)
    pen = ImageDraw.Draw(first)
    pen.polygon([(2084, 195), (2084, 215), (2103, 205)], fill=180)
    last = first if issue == "single" else first.copy()
    if issue == "different":
        first.putpixel((2025, 213), 200)
    first_box = 231 if issue == "no_overlap" else 291
    boxes = np.array([[[145, 11], [first_box, 11], [first_box, 98], [145, 98]],
                      [[277, 15], [358, 15], [358, 92], [277, 92]]])
    if issue == "no_arrow":
        last = Image.new("L", (2560, 1440))
    fields = ([(193, 49, 23, 53), (222, 49, 14, 53), (244, 49, 23, 53)],
              [(320, 49, 23, 53), (350, 49, 24, 53)])
    if issue == "width":
        fields[0][0] = (177, 49, 23, 53)
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda *_: None if issue == "minus" else fields)
    tokens = ["52", "94" if issue == "other_cost" else "95"]
    if issue == "invalid":
        tokens[0] = "216"
    monkeypatch.setattr(auto, "get_text_from_screenshot", lambda box: tokens if box[0] == 1830 else [])
    reads = iter(["214" if issue == "left" else "215", "95", "215", "96" if issue == "right" else "95"])

    def read(crop):
        if crop.size == (418, 106):
            return SimpleNamespace(txts=tokens, boxes=boxes, scores=[.96 if issue == "strong" else .62,
                                                                     .85 if issue == "low_preview" else .999])
        return SimpleNamespace(txts=[] if issue == "incomplete" else [next(reads)],
                               scores=[.979 if issue == "weak" else .999])

    monkeypatch.setattr(mod.ocr, "run", read)
    initial = None if issue == "unknown" else (first, 216 if issue == "ledger" else 215)
    assert mod._upgrade_header(last, initial=initial) == ((215, 120) if issue == "ok" else (-1, None))
    assert not clicks and not actions


@pytest.mark.parametrize("case", ["ok","panel","unverified","closed","no_quote","modal","missing"])
def test_unsubmitted_upgrade_diagnostic_is_not_a_debit(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    _managed_farm(shop,1,[])
    book = _track_shop(shop, auto, tmp_path, 578)
    shop.expert_advisor.dual_farm = True
    shop._upgrade_context = dict(system="charge",tier=2,special=None)
    book.record(1,"purchase",before=578,after=237 if case!="unverified" else None,gift="摇晃的酒桶")
    if case=="closed":
        book.record(1,"shop_close",amount=237)
    frame = Image.new("L",(2560,1440),210)
    auto.screenshot = frame
    auto.screenshots_queue = [frame,frame.copy()]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [None if case=="panel" else (610,115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(1609,1171)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(400,600)] if case=="modal" else [None]
    monkeypatch.setattr(shop,"_read_cost_quiet",lambda **kw:-1)
    seen=[]
    def header(shot,**kw):
        seen.append(kw.get("initial"))
        return (237,None) if case=="no_quote" else (-1,None)
    monkeypatch.setattr(mod,"_upgrade_header",header)
    if case=="missing":
        shop._upgrade_context=None
    assert shop.ego_gift_to_power_up() is False
    assert not clicks and not actions
    if case=="ok":
        assert seen[0][0] is frame and seen[0][1]==237
    if case in ("unverified","closed","missing","modal"):
        assert not any(seen)
    visit=compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["enhance"]==dict(count=0,spent=0)
    assert visit["unconfirmed"]==int(case=="unverified")
    if case in ("closed","panel","modal"):
        assert "upgrade_skip" not in visit
        return
    record=visit["upgrade_skip"]
    assert record["reason"]==("quote" if case=="no_quote" else "balance")
    assert record["selection"]==shop._upgrade_context
    headers=record["headers"]
    assert len(headers)==2
    for sample in headers:
        image=tmp_path/sample["header"]
        assert image.name.startswith("upgrade_skip_f1_visit1_")
        assert Image.open(image).size==(460,150)
    book.record(1,"shop_close",amount=237)
    review=analyze(dict(mode="farm_hard",team=1,battle_events=[]),compact_decisions(tmp_path))
    assert any("未提交强化" in s for s in review["review"])
    assert review["unconfirmed_debits"]==int(case=="unverified")


@pytest.mark.parametrize("case", ["stable","changed","second","broken","stale","special","modal","insufficient"])
def test_compact_upgrade_only_starts_on_reconciled_inventory_selection(monkeypatch,tmp_path,case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    _managed_farm(shop,1,[])
    book = _track_shop(shop,auto,tmp_path,200)
    shop.expert_advisor.dual_farm = True
    shop._upgrade_context = dict(system="charge",tier=2,special="opening" if case=="special" else None)
    opening = 151 if case=="second" else 114
    start = 201 if case=="broken" else 200
    book.record(1,"purchase",before=start,after=opening,gift="护腕")
    first=Image.new("L",(2560,1440),210)
    auto.screenshot=first
    auto.screenshots_queue=[first,first if case=="stale" else first.copy(),first.copy(),first.copy(),first.copy()]
    auto.find_map["mirror/shop/sort_button_assets.png"]=[(610,115)]
    auto.find_map["mirror/shop/power_up_assets.png"]=[(1609,1171)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"]=[(900,840)] if case=="modal" else [None,(900,840),None]
    seen=[]
    def header(image,*,initial=None):
        seen.append(initial)
        if initial:
            assert initial[0] is first and initial[1]==opening
            if case=="changed":
                return (-1,None)
            return (151,70) if case=="second" else (114,100)
        return (-1,None)
    monkeypatch.setattr(mod,"_upgrade_header",header)
    monkeypatch.setattr(mod,"_is_button_unaffordable",lambda *a,**kw:case=="insufficient")
    monkeypatch.setattr(shop,"_upgrade_balance_after",lambda: (81 if case=="second" else 14,"read"))
    monkeypatch.setattr(mod,"retry",lambda: True)
    shop.ego_gift_to_power_up()
    if case in ("stable","second"):
        assert clicks==[(1609,1171),(900,840)]
        assert book.floors[1]["shops"][0]["debits"][-1]["kind"]=="enhance"
        if case=="second":
            assert seen[1:]==[None]
    else:
        assert not clicks


def test_noir_farm_skill_budget_does_not_report_a_purchase(monkeypatch):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    _managed_farm(shop,3,["震荡手环"])
    shop.system,shop.second_system_select="charge","tremor"
    messages=[]
    monkeypatch.setattr(mod.log,"info",messages.append)
    monkeypatch.setattr(shop,"_skill_purchased",lambda *_:False)
    monkeypatch.setattr(shop,"_visible_shelf_balance",lambda:478)
    shop.selected_id_skill_replacement("search")
    assert not clicks and not actions
    assert len(messages)==1 and "478" in messages[0] and "扣款" not in messages[0]


@pytest.mark.parametrize("case", [
    "ok", "wrong_arrow", "missing_box", "moved", "stale", "not_initial", "unknown_balance", "wrong_price",
    "changed_preview", "weak_balance", "weak_preview", "no_scores", "wrong_token", "extra", "unreadable",
    "wrong_current", "wrong_next", "low_field", "missing_coin", "truncated", "wrong_mask", "another_charge",
    "malformed_score", "bad_scores",
])
def test_upgrade_omitted_current_needs_the_arrow_ledger_and_both_prices(monkeypatch, case):
    mod, _, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    # The dim field was missing and the separator was returned as a final 7.
    pixels = np.full((1440, 2560), 14, np.uint8)
    header = pixels[130:280, 1800:2260]
    if case != "missing_coin":
        header[39:111, 99:171] = 189
        header[45:105, 105:165] = 17
    for i in range(21):
        header[65+i, 283:304-2*abs(i-10)] = 188
    for x, width, value in [(187, 23, 110), (217, 23, 110), (246, 23, 110),
                            (318, 15, 183), (338, 15, 183), (358, 24, 183)]:
        header[49:102, x:x+width] = value
    if case == "truncated":
        header[:, 358:382] = 14
    first = Image.fromarray(pixels)
    last = first if case == "stale" else first.copy()
    if case == "moved":
        last.putpixel((2001, 198), 107)
    balance = 238 if case == "wrong_price" else 237
    if case == "unknown_balance":
        balance = None
    auto.ocr_texts = ["?", "117", "8" if case == "wrong_token" else "7"]
    if case == "extra":
        auto.ocr_texts.append("1")
    boxes = np.zeros((3, 4, 2))
    boxes[-1] = [[249, 34], [276, 35], [275, 66], [249, 66]]
    if case == "wrong_arrow":
        boxes[-1, :, 0] += 52

    reads = []

    def read(image):
        if image.size == (418, 106):
            return SimpleNamespace(txts=auto.ocr_texts, boxes=None if case == "missing_box" else boxes)
        if image.size == (322, 90):
            scores = [.61, .97 if case == "weak_balance" else .997, .979 if case == "weak_preview" else .997]
            values = ["?", "238" if case == "wrong_mask" else str(balance),
                      "127" if case == "changed_preview" else "117"]
            if case == "another_charge":
                values.append("120")
            if case == "malformed_score":
                scores[2] = None
            if case == "bad_scores":
                scores = "abc"
            return SimpleNamespace(txts=values, scores=None if case == "no_scores" else scores)
        reads.append(image.size)
        text = "237" if len(reads) % 2 else "117"
        if (case == "wrong_current" and len(reads) == 3) or (case == "wrong_next" and len(reads) == 4):
            text = "217"
        return SimpleNamespace(txts=[] if case == "unreadable" else [text],
                               scores=[.979 if case == "low_field" and len(reads) == 4 else .998])

    monkeypatch.setattr(mod.ocr, "run", read)
    initial = None if case == "not_initial" else (first, balance)
    assert mod._upgrade_header(last, initial=initial) == ((237, 120) if case == "ok" else (-1, None))
    if case == "ok":
        assert reads == [(118, 114), (100, 114), (126, 118), (108, 118)]
    assert not clicks and not actions


@pytest.mark.parametrize("case", [
    "ok", "farm", "wrong_token", "shift", "spoof", "untracked", "stale", "broken", "open", "closed", "missing",
    "low", "preview", "weak", "price", "wrong_tier", "special", "not_charge", "duplicate", "wrong_balance",
    "after_debit", "no_confirm", "not_paid", "cannot_pay", "dirty", "no_arrow", "moved",
])
def test_two_digit_upgrade_offers_require_fresh_selection_and_continuous_funds(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 1, [])
    book = _track_shop(shop, auto, tmp_path, 174)
    shop.expert_advisor.dual_farm = case == "farm"
    if case != "farm":
        shop.endless_rich_shop, shop.farm_hard = True, False
        shop.system, shop.second_system_select = "charge", "tremor"
    balance = 74 if case == "low" else 90
    selection = dict(system="charge", tier=2, special=None)
    if case != "untracked":
        book.record(1, "enhance", before=173 if case == "broken" else 174, after=balance,
                    quote=(173 if case == "broken" else 174)-balance, selection=selection)
    if case == "dirty":
        book.record(1, "purchase", before=balance, after=None, gift="护腕")
    if case == "closed":
        book.record(1, "shop_close", amount=balance)
    shop._upgrade_context = dict(selection)
    if case == "wrong_tier":
        shop._upgrade_context["tier"] = 3
    if case == "special":
        shop._upgrade_context["special"] = "opening"
    if case == "not_charge":
        shop._upgrade_context["system"] = "tremor"

    frame = np.full((1440, 2560), 15, np.uint8)
    band = frame[130:280, 1800:2260]
    band[39:111, 114:186] = 188
    band[45:105, 120:180] = 20
    if case != "no_arrow":
        for i in range(21):
            band[65+i, 273:294-2*abs(i-10)] = 188
    for x, width, value in [(203, 23, 110), (233, 23, 110), (309, 24, 185), (340, 24, 185)]:
        band[49:102, x:x+width] = value
    if case == "shift":
        band[:] = np.roll(band, 12, axis=1)
    first = Image.fromarray(frame)
    last = first if case == "stale" else first.copy()
    if case == "moved":
        last.putpixel((2004, 192), 51)
    auto.screenshot = first
    auto.screenshots_queue = [first, last, last.copy(), last.copy(), last.copy()]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [None if case == "missing" else (610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(1609, 1171)]
    confirm = (900, 840)
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = (
        [confirm] if case == "open" else [None, None if case == "no_confirm" else confirm, None])
    auto.ocr_texts = ["?", str(balance if case != "wrong_balance" else 91),
                      str(balance - (41 if case == "price" else 42)), "2" if case == "wrong_token" else "1"]
    if case == "duplicate":
        auto.ocr_texts.append("1")
    boxes = np.zeros((4, 4, 2))
    boxes[-1] = [[237, 34], [267, 34], [267, 66], [238, 67]]
    if case == "spoof":
        boxes[-1, :, 0] += 45
    readings = []

    def read(image):
        if image.size == (418, 106):
            return SimpleNamespace(txts=auto.ocr_texts, boxes=boxes)
        readings.append(image.size)
        word = "90" if len(readings) % 2 else "48"
        if case == "preview" and len(readings) == 4:
            word = "49"
        return SimpleNamespace(txts=[word], scores=[.979 if case == "weak" else .999])

    monkeypatch.setattr(mod.ocr, "run", read)
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: False)
    monkeypatch.setattr(mod, "_is_region_enabled_bright", lambda *a, **kw: True)
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: case == "cannot_pay")
    monkeypatch.setattr(mod, "retry", lambda: True)
    monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: -1)
    monkeypatch.setattr(shop, "_upgrade_balance_after", lambda: (90 if case == "not_paid" else 48, "read"))
    if case == "after_debit":
        assert mod._upgrade_header(last) == (-1, None)
        return
    shop.ego_gift_to_power_up()
    accepted = case in ("ok", "farm")
    expected = [(1609, 1171), confirm] if accepted or case == "not_paid" else []
    if case == "no_confirm":
        expected = [(1609, 1171)]
    assert clicks == expected and not actions
    debits = book.floors[1]["shops"][0]["debits"]
    fresh = [v for v in debits if v["before"] == 90]
    assert [v["cost"] for v in fresh] == ([42] if accepted else [])
    if accepted:
        assert len(readings) == 4
        assert fresh[0]["after"] == 48


def _noir_upgrade_visit(tmp_path, floor=6, cash=651):
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops.mirror_decisions import DecisionLedger
    advisor = MirrorExpertAdvisor("charge", True, memory_path=tmp_path / "skills")
    advisor.noir_push = True
    advisor.secondary_archetype = "tremor"
    advisor.confirmed_pack = (floor, "电闪雷鸣")
    advisor.owned_gifts = ["第一类永动机", "暴雨"]
    advisor.decision_ledger = book = DecisionLedger(tmp_path)
    book.record(floor, "pack_exit", title="电闪雷鸣", left_screen=True)
    book.record(floor, "route", direction="M", path=["shop"], map_alive=12, enter_clicked=True)
    book.record(floor, "shop_open", amount=cash)
    return advisor


@pytest.mark.parametrize("case", ["ok", "first", "last", "before", "after", "unverified", "same_pack", "needs_revive",
                                  "incomplete", "pair", "watch", "retry", "long", "costly", "defeat", "history", "red",
                                  "mismatch", "unsafe", "farm", "off", "closed", "unknown", "wrong_path", "depleted"])
def test_noir_route_reserve_at_upgrade_is_a_funded_next_floor_opportunity(tmp_path, case):
    floor = {"first": 5, "last": 9, "before": 4, "after": 10}.get(case, 6)
    a = _noir_upgrade_visit(tmp_path, floor)
    target = "时间杀人时间复刻"
    row = a.decision_ledger.floors[floor]
    key = (floor+1, target)
    if case == "unverified":
        a.confirmed_pack = None
    if case == "same_pack":
        a.confirmed_pack = (floor, target)
        row["pack_exit"]["title"] = target
    if case == "needs_revive":
        a.watchdog.memory["needs_shop_revive"] = True
    if case == "incomplete":
        a.owned_gifts.pop()
    if case == "pair":
        a.owned_gifts += ["锈蚀的指针", "银色的表壳"]
    if case == "watch":
        a.owned_gifts += ["怀表：Type E"]
    if case == "retry":
        a.pack_retries[key] = 1
    if case == "long":
        a.long_pack_floors.add(key)
    if case == "costly":
        a.mass_revives[key] = 300
    if case == "defeat":
        a.watchdog.memory["extreme_battles"] = [dict(floor=floor+1, archetype="charge", pack_name=target, outcome="defeat")]
    if case == "history":
        a.watchdog.memory["pack_danger_overrides"] = {target: 28}
    if case == "red":
        a.archetype, a.secondary_archetype = "bleed", "charge"
    if case == "mismatch":
        row["pack_exit"]["title"] = "其他"
    if case == "unsafe":
        a._kb_pack_rules = [dict(keyword=target, base_danger=18., min_safe_floor=1, max_safe_floor=6,
                                 lethal_unbreakable=False)]
    if case == "farm":
        a.dual_farm = True
    if case == "off":
        a.noir_push = False
    if case == "closed":
        row["shops"][-1]["returned"] = True
    if case == "unknown":
        row["routes"][-1]["map_alive"] = None
    if case == "wrong_path":
        row["routes"][-1]["path"] = ["battle"]
    if case == "depleted":
        row["routes"][-1]["map_alive"] = 10
    assert a.upgrade_route_reserve(floor) == (600 if case in ("ok", "first", "last") else 0)


@pytest.mark.parametrize("case", ["second", "first", "exact", "special", "high", "unknown_tier", "custom",
                                  "not_noir", "no_quote", "no_panel", "rich", "underfunded"])
def test_preserve_rerun_budget_on_low_tier_upgrades_only(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze
    start = {"first": 634, "exact": 726, "rich": 885, "underfunded": 450}.get(case, 651)
    advisor = _noir_upgrade_visit(tmp_path, cash=start)
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    shop.expert_advisor = advisor
    shop._decision_floor = 6
    shop.endless_rich_shop = True
    shop.shopping_strategy = case == "custom"
    shop.second_system = case != "not_noir"
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system_setting = 1
    tier = {"high": 4, "unknown_tier": None}.get(case, 2)
    shop._upgrade_context = dict(system="tremor", tier=tier, special="opening" if case=="special" else None)
    auto.screenshot = _make_shelf_img(draw_arrow=False, fill=210)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [None if case == "no_panel" else (610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(300, 350)]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [(650, 410), None, None, (650, 410), None]
    headers = iter([(start, None if case == "no_quote" else 42), (start-42, 84), (start-42, 84), (start-126, None)])
    monkeypatch.setattr(mod, "_upgrade_header", lambda shot: next(headers))
    monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: start)
    count = {"first": 0, "second": 1, "no_quote": 0, "no_panel": 0}.get(case, 2)
    assert shop.ego_gift_to_power_up() is (count == 2)
    assert clicks == [(300, 350), (650, 410)] * count
    total = [0, 42, 126][count]
    advisor.decision_ledger.record(6, "shop_close", amount=start-total)
    row, = compact_decisions(tmp_path)
    visit, = row["shops"]
    assert visit["enhance"] == {"count": count, "spent": total}
    assert not visit.get("unconfirmed") and not visit.get("unattributed_delta")
    assert ("upgrade_reserve" in visit) == (case in ("first", "second"))
    if case == "second":
        assert visit["upgrade_reserve"] == dict(before=609, quote=84, reserve=600)
        report = analyze({"outcome":"running", "mode":"endless_15f", "team":3, "max_floor":6}, [row])
        assert any("预留" in msg and "609" in msg and "84" in msg for msg in report["review"])


@pytest.mark.parametrize("case", [
    "ok", "free", "no_ledger", "mismatch", "gap", "missing_price", "cost", "other_slot", "missing_discount",
    "red", "not_managed", "farm", "duplicate", "another_cost", "receipt_only", "stale", "changed_header",
    "weak", "partial", "reading", "left", "preview", "wrong_position", "no_arrow", "bad_size", "clipped",
    "open", "uncertain", "ambiguous", "changed_shelf", "no_confirm", "not_paid", "low_balance",
])
def test_noir_four_digit_upgrade_requires_own_open_visit_and_two_complete_fields(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 3155)
    book.record(1, "shop_close", amount=3155)
    book.record(8, "shop_open", amount=3155)
    last = 2336 if case == "mismatch" else 2335
    book.record(8, "purchase", before=3154 if case == "gap" else 3155, after=last, gift="蚀刻的指针")
    if case == "uncertain":
        book.record(8, "purchase", before=last, after=None)
    if case in ("free", "another_cost", "missing_price", "changed_shelf", "ambiguous"):
        book.record(8, "keyword_refresh", before=last, after=last-1 if case == "changed_shelf" else last,
                    quote={"another_cost":55, "missing_price":None}.get(case,0), shelf_changed=False)
    if case == "ambiguous":
        book.record(8, "keyword_refresh", before=last, after=last, quote=0, shelf_changed=False)
    shop.expert_advisor.owned_gifts = [] if case == "missing_discount" else ["翻新的商品"]
    shop.expert_advisor.upgrade_route_reserve = lambda _: 0  # Already inside the rerun.
    shop.expert_advisor.noir_push = case != "not_managed"
    shop._decision_floor = 8
    shop.endless_rich_shop = case != "farm"
    shop.farm_hard = case == "farm"
    shop.shopping_strategy = False
    shop.system, shop.second_system_select = ("bleed", "charge") if case=="red" else ("charge", "tremor")
    shop.second_system, shop.second_system_setting = True, 1
    shop._upgrade_context = dict(system="poise",tier=3 if case == "other_slot" else 2,special=None)
    if case == "no_ledger":
        shop.expert_advisor.decision_ledger = None
    frame = np.full((1440,2560),15,np.uint8)
    strip = frame[130:280,1800:2260]
    strip[39:111,53:126] = 190
    strip[45:105,59:120] = 15
    if case != "no_arrow":
        for i in range(21):
            strip[65+i,273:294-2*abs(i-10)] = 188
    for x in (143,173,203,233):
        strip[49:102,x:x+23] = 110
    for x in (309,340,370,400):
        strip[49:102,x:x+24] = 185
    if case == "clipped":
        strip[49:102,143:166] = 15
    first = Image.fromarray(frame)
    if case=="bad_size":
        first=first.resize((1920,1080))
    last_frame = first if case=="stale" else first.copy()
    if case=="changed_header":
        last_frame.putpixel((1963,193),80)
    auto.screenshot = first
    auto.screenshots_queue = [first,last_frame,last_frame.copy(),last_frame.copy(),last_frame.copy()]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610,115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(1609,1171)]
    confirm = (900,840)
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = (
        [confirm] if case=="open" else [None, None if case=="no_confirm" else confirm,None])
    auto.ocr_texts = ["2292" if case=="cost" else "2293"]
    if case=="duplicate":
        auto.ocr_texts.append("1")
    boxes = np.array([[[261,12],[410,12],[410,97],[261,97]]],float)
    if case=="wrong_position":
        boxes[:,:,0]-=160
    calls = []
    def read(image):
        if image.size == (418,106):
            return SimpleNamespace(txts=auto.ocr_texts,scores=[.995],boxes=boxes)
        calls.append(image.size)
        word = "2335" if len(calls)%2 else "2293"
        if (case=="reading" and len(calls)==1) or (case=="left" and len(calls)==3):
            word="2338"
        if case=="preview" and len(calls)==4:
            word="2298"
        return SimpleNamespace(txts=[] if case=="partial" else [word], scores=[.97 if case=="weak" else .995])
    monkeypatch.setattr(mod.ocr,"run",read)
    monkeypatch.setattr(mod,"_is_selected_gift_maxed",lambda:False)
    monkeypatch.setattr(mod,"_is_region_enabled_bright",lambda *a,**kw:True)
    monkeypatch.setattr(mod,"_is_button_unaffordable",lambda *a,**kw:case=="low_balance")
    monkeypatch.setattr(mod,"retry",lambda:True)
    monkeypatch.setattr(shop,"_read_cost_quiet",lambda **kw:-1)
    monkeypatch.setattr(shop,"_upgrade_balance_after",lambda:(2335 if case=="not_paid" else 2293,"read"))
    if case=="receipt_only":
        assert mod._upgrade_header(last_frame)==(-1,None)
        return
    shop.ego_gift_to_power_up()
    accepted = case in ("ok","free")
    assert clicks.count((1609,1171)) == int(accepted or case in ("not_paid","no_confirm"))
    assert clicks.count(confirm) == int(accepted or case=="not_paid")
    debits = book.floors[8]["shops"][0]["debits"]
    assert [x["cost"] for x in debits if x["kind"]=="enhance"]==([42] if accepted else [])
    if case=="free":
        visit=compact_decisions(tmp_path)[-1]["shops"][0]
        assert visit["unconfirmed"]==1 and not visit.get("free_keyword_refreshes")


@pytest.mark.parametrize(
    "case",
    [
        "verified",
        "no_receipt",
        "different",
        "conflict",
        "no_header",
        "weak",
        "stale",
        "wrong_button",
        "wrong_title",
        "no_debit",
        "unknown",
        "story",
        "missing_kb",
        "two_titles",
        "reward_only",
        "enhanced",
        "stale_db",
        "red",
        "not_tracked",
        "unreadable",
        "exception",
        "weak_header",
        "duplicate",
    ],
)
def test_mirror_shop_receipt_only_recovers_corroborated_event_names(monkeypatch, tmp_path, case):
    from module.expert.game_kb import GameKB
    from scripts.ops.mirror_decisions import compact_decisions

    mod, shop, auto, _, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 3990)
    shop.endless_rich_shop = case != "not_tracked"
    shop.system, shop.second_system_select = ("bleed", "charge") if case == "red" else ("charge", "tremor")
    shop.second_system_setting = 1
    shop.expert_advisor.owned_gifts = []
    acquired = []
    shop.expert_advisor.record_acquired_gift = lambda name, source: acquired.append((name, source))
    name = "强制纠缠定序器" + ("+" if case == "enhanced" else "")

    class DB:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, kind, text):
            assert kind == "ego_gift"
            if case == "exception":
                import sqlite3

                raise sqlite3.DatabaseError()
            if case == "unknown":
                return None
            return dict(
                id="1012" if case == "story" else "9814", kind=kind, name=name + "!" if case == "stale_db" else name
            )

    monkeypatch.setattr(GameKB, "load", lambda: None if case == "missing_kb" else DB())
    monkeypatch.setattr(mod, "_gift_names", lambda: frozenset({"护腕"}))
    purchase = "mirror/shop/purchase_assets.png"
    confirm = "mirror/road_in_mir/ego_gift_get_confirm_assets.png"
    auto.find_map["mirror/shop/must_buy_1.png"] = [(610, 300)]
    auto.find_map[purchase] = [(1260 if case == "wrong_button" else 1507, 968)]
    auto.click_map[purchase] = [True]
    auto.click_map[confirm] = [case != "no_receipt"]
    shelf, offer, reward = (Image.new("L", (2560, 1440), v) for v in (100, 20, 30))
    if case == "stale":
        reward = offer
    if case == "duplicate":
        reward = offer.copy()

    def take(**kwargs):
        auto.screenshot = shelf if confirm in actions else reward if purchase in actions else offer
        return auto.screenshot

    def read(crop):
        pic = np.asarray(crop)
        texts = []
        score = 0.997
        if pic[0, 0] == 20 and pic.shape[:2] in ((164, 347), (148, 331)) and case != "reward_only":
            texts = [name if case != "conflict" else "交织的时间"]
            if case == "weak":
                score = 0.58
        if pic[0, 0] == 30 or case == "duplicate":
            if pic.shape[:2] in ((173, 576), (157, 560)):
                score = 0.96082
                texts = ["获得E.G.O饰品！" if case != "no_header" else "购买E.G.O饰品"]
                if case == "weak_header":
                    score = 0.76
            if pic.shape[:2] in ((124, 388), (108, 372)) and case != "unreadable":
                texts = [name if case != "different" else "交织的时间"]
                if case == "two_titles":
                    texts.append("试验")
                if case == "wrong_title":
                    score = float("nan")
        return SimpleNamespace(txts=tuple(texts), scores=tuple(score for _ in texts))

    monkeypatch.setattr(mod.ocr, "run", read)
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 3990 if confirm not in actions or case == "no_debit" else 3841)
    shop.buy_gifts()
    assert actions.count(purchase) == actions.count(confirm) == 1
    ok = case in ("verified", "red")
    assert acquired == ([(name, "shop")] if ok else [])
    raw = book.floors[1]["shops"][0]
    brief = compact_decisions(tmp_path)[0]["shops"][0]
    if case == "no_debit":
        assert not raw["debits"] and not brief.get("unnamed_purchases")
        return
    assert brief["purchase"] == dict(count=1, spent=149)
    assert raw["debits"][0]["gift"] == (name if ok else "")
    if ok:
        assert not brief.get("unnamed_purchases")
    elif case != "not_tracked":
        [row] = brief["unnamed_purchases"]
        assert (row["cost"], row["before"], row["after"]) == (149, 3990, 3841)
        assert row["images"].get("offer")
        assert set(row["images"]) == ({"offer"} if case in ("no_receipt", "stale") else {"offer", "receipt"})
        for label, path in row["images"].items():
            with Image.open(tmp_path / path) as im:
                assert im.mode == "L" and im.size == ((347, 164) if label == "offer" else (388, 124))

@pytest.mark.parametrize("badge", ["tier", "keyword"])
@pytest.mark.parametrize(
    "case",
    [
        "sold",
        "moved",
        "modal",
        "info",
        "no_coins",
        "empty",
        "stable",
        "gone",
        "shift",
        "stale",
        "insufficient",
        "charged",
        "ambiguous",
    ],
)
def test_mirror_shop_rechecks_other_hits_after_selection(monkeypatch, tmp_path, badge, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 2413)
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system_setting = 1
    shop.expert_advisor.owned_gifts = []
    shop.max_keyword_refresh = shop.max_normal_refresh = 0
    first = (1598, 676)
    second = (1293, 984) if badge == "keyword" else (1210, 806)
    icon = "mirror/shop/" + ("enhance_gifts/shop_poise.png" if badge == "keyword" else "level_III_to_buy.png")
    buy = "mirror/shop/purchase_assets.png"
    shelf, panel, after = (Image.new("L", (2560, 1440), v) for v in (20, 50, 80))
    auto.screenshot = shelf
    checks = []
    takes = []
    after_charge = []

    def take(**kw):
        if not clicks:
            auto.screenshot = shelf
        elif not takes or len(clicks) > 1 or (case == "charged" and buy not in buttons):
            auto.screenshot = panel
        elif case == "empty":
            auto.screenshot = None
        else:
            auto.screenshot = panel if case == "stale" else after
        if clicks:
            takes.append(auto.screenshot)
        return auto.screenshot

    def find(path, **kw):
        if kw.get("take_screenshot"):
            take()
        shot = auto.screenshot
        if path == "mirror/shop/shop_coins_assets.png":
            return None if case == "no_coins" and shot is after else (1100, 250)
        if path == "mirror/road_in_mir/ego_gift_get_confirm_assets.png" and case == "info" and shot is after:
            return (1204, 1063)
        if path == buy and (shot is panel or (shot is after and case == "modal")):
            return (1507, 968)
        if path == icon:
            checks.append(shot)
            if shot is shelf:
                return [first, second]
            if case == "gone":
                return None
            if case == "ambiguous":
                return [second, (second[0] + 2, second[1] + 1)]
            return [(second[0] + {"moved": 75, "shift": 2}.get(case, 0), second[1])]
        return None

    def cost(**kw):
        if buy in buttons:
            after_charge.append(auto.screenshot)
            return 2264
        return 90 if clicks and case == "insufficient" else 2413

    def purchased(shot, pos, scale):
        return bool(tuple(pos) == second and shot is after and case == "sold")

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(shop, "_get_cost", cost)
    monkeypatch.setattr(mod, "_is_shop_slot_purchased", purchased)
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *args, **kw: case != "charged" or len(clicks) > 1)
    monkeypatch.setattr(mod, "_purchase_title", lambda *args, **kw: "护腕")
    auto.click_map[buy] = [True]
    shop.buy_gifts()
    expected = [first]
    if case in ("stable", "shift", "charged"):
        expected.append((second[0] + (2 if case == "shift" else 0), second[1]))
    assert clicks == expected
    assert buttons.count(buy) == int(case == "charged")
    visit = book.floors[1]["shops"][0]
    assert len(visit["debits"]) == int(case == "charged")
    assert not visit.get("missing_panel")
    if case in ("sold", "moved", "gone", "shift", "stable", "charged"):
        assert checks[0] is shelf and checks[1] is after
    if case == "charged":
        assert after_charge[0] is after
        assert all(
            a is b for a, b in zip(takes[:5], [panel, panel, after, after, panel], strict=True)
        )  # confirmation and post-debit, no third shelf read


@pytest.mark.parametrize(
    "case",
    [
        "exact",
        "final",
        "reserve",
        "low",
        "duplicate",
        "no_match",
        "unmanaged",
        "saved",
        "not_mature",
        "ready",
        "not_dual",
        "red",
        "single",
        "wrong_title",
        "changed_price",
        "missing_debit",
        "moved",
        "missing_price",
        "bought",
        "noir_pole",
        "first",
        "noir_resume",
        "two_gaps",
        "rerun",
        "costlier",
        "inadequate",
        "open",
        "stale_name",
    ],
)
def test_noir_t5_existing_shelf_priority_with_fresh_offer(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    floor = 15 if case in ("final", "inadequate") else 8 if case in ("low", "reserve") else 11
    opening = {"low": 804, "reserve": 805, "inadequate": 354}.get(case, 490)
    book = _track_shop(shop, auto, tmp_path, opening)
    book.record(floor, "shop_open", amount=opening)
    _early_dual_shop(shop, floor)
    shop.system, shop.second_system_select = ("bleed", "charge") if case == "red" else ("charge", "tremor")
    shop.second_system_setting = 0 if case == "not_dual" else 1
    shop.expert_advisor.decision_ledger = book
    shop.expert_advisor.noir_push = case != "unmanaged"
    shop.expert_advisor.confirmed_pack = (floor, "时间杀人时间复刻" if case == "rerun" else "解放的暴怒")
    shop.max_normal_refresh = shop.max_keyword_refresh = 0
    shop.skill_replacement = False
    wanted = "简历" if case == "noir_resume" else "微型电线杆"
    available = ["第一类永动机", "暴雨", "简历", "避雷针", "不间断电源装置"]
    if case == "not_mature":
        available.remove("暴雨")
    if case == "two_gaps":
        available.remove("避雷针")
    if case == "noir_resume":
        available.remove("简历")
        available.append("绝缘子")
    if case == "saved":
        available.append("第五类永动机")
    if case == "ready":
        available.append("微型电线杆++")
    shop.expert_advisor.owned_gifts = list(available)
    received = []
    shop.expert_advisor.record_acquired_gift = lambda name, source: received.append((name, source))
    a, b = (1294, 677), (1600, 677)
    button = (1507, 968)
    auto.screenshot = Image.new("L", (2560, 1440), 90)
    tag = "mirror/shop/enhance_gifts/shop_charge.png"
    auto.find_map[tag] = [[a] if case == "single" else [a, b], None]
    buy = "mirror/shop/purchase_assets.png"
    auto.find_map[buy] = [button, (1550, 955) if case == "moved" else button]
    auto.click_map[buy] = [False]
    reads = []

    def title(frame, pos, scale, names):
        reads.append(tuple(pos))
        if wanted not in names:
            return ""
        if case == "duplicate":
            return wanted
        if case == "no_match":
            return ""
        return wanted if tuple(pos) == (a if case == "first" else b) else ""

    monkeypatch.setattr(mod, "_shelf_recipe_name", title)
    monkeypatch.setattr(mod, "_is_shop_slot_purchased", lambda frame, pos, scale: tuple(pos) == b and case == "bought")
    monkeypatch.setattr(mod, "_has_red_cost_text", lambda *a: False)
    monkeypatch.setattr(mod, "_extract_first_int_from_roi", lambda *a, **kw: None)
    if case == "costlier":
        monkeypatch.setattr(mod, "_extract_first_int_from_roi", lambda *a, **kw: 705)
    panel_reads = []

    def panel(*args, **kw):
        panel_reads.append(1)
        if case == "wrong_title" or (case == "stale_name" and len(panel_reads) > 1):
            return "护腕"
        return wanted if clicks and clicks[0] == b else "护腕"

    monkeypatch.setattr(mod, "_purchase_title", panel)
    prices = iter([None if case == "missing_price" else 205, 220 if case == "changed_price" else 205])
    monkeypatch.setattr(mod, "_recipe_price", lambda *a: next(prices, None))
    monkeypatch.setattr(
        shop,
        "_get_cost",
        lambda **kw: opening if button not in clicks else opening - (210 if case == "missing_debit" else 205),
    )
    if case == "open":
        shop.shopping_strategy = True
    if case == "noir_pole":
        shop.expert_advisor.owned_gifts[4] += "++"
    shop.buy_gifts()
    paid = case in ("exact", "final", "reserve", "noir_pole", "noir_resume", "missing_debit")
    if case in ("costlier", "open"):
        assert not clicks
    else:
        preferred = paid or case in (
            "changed_price",
            "stale_name",
            "wrong_title",
            "moved",
            "missing_price",
            "low",
            "inadequate",
        )
        assert clicks and clicks[0] == (b if preferred else a)
    assert (button in clicks) == paid
    assert clicks.count(button) <= 1
    assert received == ([(wanted, "shop")] if paid and case != "missing_debit" else [])
    assert not any("refresh" in a for a in actions)
    visit = book.floors[floor]["shops"][0]
    assert len(visit["debits"]) == len(received)
    if case == "missing_debit":
        assert visit["unconfirmed"] == 1
    if case in ("saved", "ready", "two_gaps", "red", "not_dual", "single", "unmanaged"):
        assert not reads
    if received:
        assert visit["debits"][0]["cost"] == 205 and visit["debits"][0]["gift"] == wanted
        assert len(panel_reads) == 2 and clicks[:2] == [b, button]
        assert not visit.get("fusion_prompts")


def _four_digit_debit_frames(case):
    # F15 3826 → 3774. Both new headers say 3774 → 3669.
    def make(old):
        frame = np.full((1440, 2560), 15, np.uint8)
        strip = frame[130:280, 1800:2260]
        strip[39:111, 57:130] = 190
        strip[45:105, 63:124] = 15
        x = 277 if old else 269
        if old or case != "no_arrow":
            for i in range(21):
                strip[65+i, x:x+21-2*abs(i-10)] = 190
        for start in ((147, 177, 207, 237) if old else (147, 175, 201, 229)):
            strip[49:102, start:start+23] = 110
            strip[65:82, start+7:start+13] = 18
        for start in ((313, 342, 368, 396) if old else (305, 336, 366, 396)):
            strip[49:102, start:start+24] = 185
            strip[65:82, start+7:start+13] = 18
        if not old and case == "conflict":
            strip[54:68, 151:163] = 15
        if not old and case == "missing":
            strip[49:102, 147:170] = 15
        return Image.fromarray(frame)

    quote, first, second = make(True), make(False), make(False)
    if case == "changed":
        second.putpixel((2010, 196), 0)
    return quote, first, first if case == "stale" else second


@pytest.mark.parametrize("case", [
    "valid", "unknown", "missing", "stale", "changed", "weak", "weak_next", "wrong", "next", "no_arrow", "conflict",
    "drawn", "prior", "red", "farm", "special", "no_visit", "other_price", "gap", "not_noir", "other_floor", "new_card", "no_price", "wrong_balance",
])
def test_last_shop_verified_52_only_releases_the_next_card(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 3926)
    book.record(1, "shop_close", amount=3926)
    floor = 14 if case == "other_floor" else 15
    book.record(floor, "shop_open", amount=3926)
    book.record(floor, "party_heal", before=3926, after=3827 if case == "gap" else 3826, quote=100)
    if case == "prior":
        book.record(floor, "purchase", before=3826, after=None)
    if case == "no_visit":
        book.record(floor, "shop_close", amount=3826)
    shop.expert_advisor.noir_push = case != "not_noir"
    shop.expert_advisor.owned_gifts = ["翻新的商品"]
    shop._decision_floor = floor
    shop.endless_rich_shop = True
    shop.farm_hard = case == "farm"
    shop.shopping_strategy = False
    shop.system, shop.second_system_select = ("bleed", "charge") if case == "red" else ("charge", "tremor")
    shop.second_system, shop.second_system_setting = True, 1
    shop._upgrade_context = dict(system="charge", tier=3, special="opening" if case == "special" else None)
    quote, first, second = _four_digit_debit_frames(case)
    auto.screenshots_queue = [quote.copy(), quote, quote.copy(), first, second]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610, 115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [(1609, 1171)]
    confirm = (900, 840)
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [None, confirm, None, confirm if case == "drawn" else None]
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: False)
    monkeypatch.setattr(mod, "_is_region_enabled_bright", lambda *a, **kw: True)
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: False)
    monkeypatch.setattr(mod, "retry", lambda: True)
    monkeypatch.setattr(mod, "_upgrade_header", lambda *a, **kw: (3826, 53 if case == "other_price" else 52))
    monkeypatch.setattr(shop, "_upgrade_balance_after", lambda: (-1, "unreadable"))
    sizes = []

    def read(image):
        sizes.append(image.size)
        n = len(sizes)
        word = ("3774" if n % 2 else "3669")
        if (n == 3 and case == "wrong") or (n == 4 and case == "next"):
            word = "3775"
        weak = (case == "weak" and n == 1) or (case == "weak_next" and n == 4)
        return SimpleNamespace(txts=[] if case == "unknown" else [word], scores=[.97 if weak else .995])

    monkeypatch.setattr(mod.ocr, "run", read)
    if case in ("new_card", "no_price", "wrong_balance"):
        first_card, second_card = (1790, 753), (2157, 753)
        auto.screenshots_queue[:0] = [quote.copy(), quote.copy()]
        auto.find_map["mirror/shop/enhance_gifts/charge.png"] = [[first_card, second_card]]
        shop.second_system_action = [True]*4
        shop.first_gift_enhance = True
        shop.shop_sell_list = []
        monkeypatch.setattr(shop, "_get_cost", lambda *a, **kw: 3826)
        monkeypatch.setattr(shop, "_read_cost_quiet", lambda **kw: 3774 if second_card in clicks else 3826)
        monkeypatch.setattr(mod, "_rank_upgrade_tags", lambda frame, tags, scale: tags)
        monkeypatch.setattr(mod, "_upgrade_tier", lambda *a: 3)
        monkeypatch.setattr(mod, "_upgrade_target", lambda frame, tag, scale: tag)
        next_offer = {"new_card": (-1, None), "no_price": (3774, None), "wrong_balance": (3775, 42)}[case]
        monkeypatch.setattr(mod, "_upgrade_header", lambda *a, **kw: next_offer if second_card in clicks else (3826, 52))
        shop.enhance_gifts()
        # The next card has no independent price. Do not submit the old preview or repeat the first card.
        assert clicks[2:] == [first_card, (1609, 1171), confirm, second_card]
        assert book.floors[floor]["shops"][-1]["debits"][-1]["after"] == 3774
        followup = book.floors[floor]["shops"][-1]["upgrade_followup"]
        assert followup["stage"] == "next_gift" and followup["confirmed_balance"] == 3774
        assert followup["read_balance"] == (next_offer[0] if next_offer[0] >= 0 else None)
        assert followup["quote"] == next_offer[1]
        assert followup["reason"] == {"new_card": "balance", "no_price": "quote",
                                      "wrong_balance": "conflict"}[case]
        return
    released = shop.ego_gift_to_power_up()
    assert clicks == [(1609, 1171), confirm]
    assert released is (case == "valid")
    visit = book.floors[floor]["shops"][-1]
    if case == "valid":
        assert sizes == [(149, 118), (159, 118), (121, 84), (131, 84)]
        assert visit["debits"][-1]["after"] == 3774 and visit["unconfirmed"] == 0
    elif case in {"weak", "weak_next", "next", "wrong", "changed", "no_arrow", "conflict", "missing", "drawn", "stale"}:
        assert visit["unconfirmed"] == 1
        assert not any(d["kind"] == "enhance" for d in visit["debits"])


@pytest.mark.parametrize("noir", [True, False])
@pytest.mark.parametrize("case", [
    "paid", "short", "unchanged", "missing", "unpriced", "free", "faded", "hover", "delayed",
    "static", "hidden", "modal", "lost", "wrong_size", "missing_after", "free_not_free", "reverted",
    "press_refused", "deadline", "popup", "panel", "over_budget", "paid_reverted",
    "info_first", "info_final", "info_free", "hidden_late", "info_before", "new_connection",
])
def test_managed_normal_refresh_requires_a_verified_shelf_before_next_action(monkeypatch, tmp_path, noir, case):
    """F11 kept 1342 after both a 42 and a 52 quote. An animation alone cannot authorize the next roll."""
    mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    start = 1342
    floor = 11 if noir else 3
    book = _track_shop(shop, auto, tmp_path, start)
    book.record(1, "shop_close", amount=start)
    book.record(floor, "shop_open", amount=start)
    shop._decision_floor = floor
    shop.system, shop.second_system_select = ("charge", "tremor") if noir else ("bleed", "charge")
    shop.second_system_setting = 1
    shop.expert_advisor.owned_gifts = []
    shop.expert_advisor.dual_farm = shop.farm_hard = not noir
    shop.endless_rich_shop = noir
    shop.max_keyword_refresh, shop.max_normal_refresh = 0, 2
    shop.skill_replacement = True
    first = _make_shelf_img(draw_arrow=False, fill=200)
    later = first.copy()
    later.paste((95, 65, 40), (470, 172, 580, 284))
    if case != "hover":
        later.paste((88, 90, 50), (690, 180, 850, 270))
    if case == "info_before":
        first.paste(100, (150, 256, 250, 348))
    auto.screenshot = first
    button = (1912, 243)
    auto.find_map["mirror/shop/refresh_assets.png"] = [button]
    price = {"over_budget": 501, "paid": 42, "paid_reverted": 42, "unchanged": 42, "short": 42, "unpriced": None, "missing": 42}.get(case, 0)
    if case in ("info_first", "info_final", "new_connection"):
        price = 42
    amounts = [start]
    clicks, replacements, samples = [], [], []
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: amounts[-1])
    monkeypatch.setattr(shop, "replacement_skill", lambda: replacements.append(len(clicks)))
    now = [0.]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def quote(*args):
        if case == "deadline":
            now[0] = 149. if noir else 89.
        return price if not clicks else 52

    monkeypatch.setattr(mod, "_refresh_quote", quote)

    def click(x, y):
        assert (x, y) == button
        clicks.append((x, y))
        if case == "press_refused":
            return False
        if case in ("popup", "panel"):
            name = "refresh_keyword_confirm" if case == "popup" else "purchase"
            auto.find_map[f"mirror/shop/{name}_assets.png"] = [(600, 200)]
        if len(clicks) > 1:
            amounts.append(amounts[-1] - 52)
            auto.screenshot = first.copy()
            return True
        amounts.append(start - {"short": 41, "paid": 42, "paid_reverted": 42, "free_not_free": 42}.get(case, 0))
        if case in ("info_first", "info_final", "new_connection"):
            amounts[-1] = start - 42
        if case in ("info_first", "info_free"):
            later.paste(100, (150, 256, 250, 348))
        if case == "new_connection":
            auto.find_map["base/connecting_assets.png"] = [(0, 0)]
        if case in ("hidden", "missing", "modal"):
            auto.find_map["mirror/shop/shop_coins_assets.png"] = []
        if case in ("delayed", "static", "modal", "hidden_late"):
            auto.screenshot = first.copy()
        elif case == "faded":
            auto.screenshot = first.point(lambda channel: channel // 2)
        elif case == "wrong_size":
            auto.screenshot = later.resize((500, 250))
        else:
            auto.screenshot = later
        return True

    def take(**kwargs):
        if len(clicks) == 1:
            samples.append(1)
            if case == "missing_after" or case == "lost" and len(samples) > 1:
                auto.screenshot = None
                return None
            if case in ("delayed", "hidden_late") and len(samples) == 2:
                if case == "hidden_late":
                    later.paste(100, (150, 256, 250, 348))
                auto.screenshot = later
        return auto.screenshot

    def retry():
        if len(clicks) == 1 and case == "info_final":
            auto.screenshot = later.copy()
            auto.screenshot.paste(100, (150, 256, 250, 348))
        if len(clicks) == 1 and case in ("reverted", "paid_reverted"):
            auto.screenshot = first.copy()
        if len(clicks) == 1 and case == "lost":
            auto.screenshot = None
        return True

    monkeypatch.setattr(auto, "mouse_click", click)
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(mod, "retry", retry)
    shop.buy_gifts()
    visit = book.floors[floor]["shops"][0]
    ok = case in ("free", "delayed", "paid")
    skipped = case in ("deadline", "over_budget", "unpriced", "info_before")
    assert len(clicks) == (2 if ok else 0 if skipped else 1)
    assert replacements == ([1, 2] if ok else [])
    assert visit.get("free_refreshes", 0) == int(case in ("free", "delayed"))
    assert [d["cost"] for d in visit["debits"]] == ([42, 52] if case == "paid" else [52] if ok else [])
    assert visit["unconfirmed"] == int(not ok and not skipped)
    if case == "static":
        assert len(samples) == 2
    elif case == "delayed":
        assert len(samples) >= 2
    elif case == "press_refused":
        assert not samples
    elif case in ("modal", "missing_after", "wrong_size", "unchanged"):
        assert len(samples) == 1


@pytest.mark.parametrize("case", [
    "farm_price", "noir_price", "farm_balance", "noir_balance", "conflict", "conflict_no_price",
    "paid", "wrong_panel", "lingering", "missed_debit", "reused", "after_skip", "different_capture",
])
def test_second_quote_retains_evidence_but_never_creates_a_second_debit(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    floor = 5
    noir = case.startswith("noir")
    start, cost = (659, 84) if noir else (308, 100)
    balance = start - cost
    book = _track_shop(shop, auto, tmp_path, start)
    book.record(1, "shop_close", amount=start)
    book.record(floor, "shop_open", amount=start)
    shop._decision_floor = floor
    shop.system, shop.second_system_select = ("charge", "tremor") if noir else ("bleed", "charge")
    shop.second_system_setting = 1
    shop.expert_advisor.dual_farm = shop.farm_hard = not noir
    shop.endless_rich_shop = noir
    shop._upgrade_context = dict(system="charge", tier=2 if noir else 1, special=None)
    if case == "after_skip":
        book.record(floor, "upgrade_skip", reason="balance", selection=None, samples=[])
    ref = Image.new("L", (2560, 1440), 210)
    first, current = ref.copy(), ref.copy()
    if case == "reused":
        current = first
    if case == "different_capture":
        current.paste(9, (1800,130,1810,150))
    auto.screenshot = ref
    auto.screenshots_queue = [ref.copy(), ref.copy(), ref.copy(), ref.copy(), first, current]
    power, approve = (1609, 1171), (700, 840)
    auto.find_map["mirror/shop/power_up_assets.png"] = [power]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(640, 512), None if case == "wrong_panel" else (640, 512)]
    normal_find = auto.find_element

    def find(name, **kwargs):
        if name == "mirror/shop/power_up_confirm_assets.png":
            if kwargs.get("take_screenshot"):
                auto.take_screenshot()
            if len(clicks) == 2 and case == "lingering" and auto.screenshot is current:
                return approve
            return approve if len(clicks) % 2 else None
        return normal_find(name, **kwargs)

    def header(frame, **kwargs):
        if not clicks:
            return start, cost
        if case.endswith("balance"):
            return -1, None
        if case.startswith("conflict"):
            return balance + 10, 70 if case == "conflict" else None
        return balance, 70 if case in ("paid", "lingering") else None

    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(mod, "_upgrade_header", header)
    monkeypatch.setattr(shop, "_upgrade_balance_after", lambda: (
        start if case == "missed_debit" else balance if len(clicks) == 2 else balance - 70, "read"))
    assert shop.ego_gift_to_power_up() is (case == "paid")
    assert clicks == [power, approve] * (2 if case == "paid" else 1)
    end = start if case == "missed_debit" else balance - (70 if case == "paid" else 0)
    book.record(floor, "shop_close", amount=end)
    entries = compact_decisions(tmp_path)
    visit = entries[-1]["shops"][0]
    assert visit["unconfirmed"] == int(case == "missed_debit")
    assert visit["enhance"]["spent"] == start-end
    if case in ("paid", "wrong_panel", "missed_debit", "lingering"):
        assert not visit.get("upgrade_followup")
        return
    skip = visit["upgrade_followup"]
    assert skip["stage"] == "same_gift" and skip["selection"] == shop._upgrade_context
    assert skip["confirmed_balance"] == balance
    reason = "balance" if case.endswith("balance") else "conflict" if case.startswith("conflict") else "quote"
    assert skip["reason"] == reason
    assert skip["read_balance"] == (None if reason == "balance" else balance+10 if reason == "conflict" else balance)
    assert skip["quote"] == (70 if case == "conflict" else None)
    assert len(skip["headers"]) == (1 if case == "reused" else 2)
    for row in skip["headers"]:
        assert (tmp_path / row["header"]).name.startswith("upgrade_followup_f5_visit1_")
        with Image.open(tmp_path / row["header"]) as image:
            assert image.size == (460, 150)
            assert image.getpixel((0, 0)) == (9 if case == "different_capture" and row["state"] == "button" else 210)
    if case == "after_skip":
        assert visit["upgrade_skip"]["reason"] == "balance"
    report = analyze(dict(mode="endless_15f" if noir else "farm_hard", battle_events=[]), entries)
    assert report["unconfirmed_debits"] == 0 and not report["shop_discrepancies"]
    assert any("第二次强化未提交" in n and str(balance) in n for n in report["review"])


@pytest.mark.parametrize("case", [
    "missing", "purchase", "mismatch", "another", "closed", "no_amount", "no_stage",
    "valid_offer", "previous_shop", "duplicate",
])
def test_upgrade_followup_requires_the_last_same_visit_payment(tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger

    book = DecisionLedger(tmp_path)
    book.record(5, "shop_open", amount=308)
    selection = dict(tier=1, system="charge")
    if case != "missing":
        book.record(5, "purchase" if case == "purchase" else "enhance",
                    before=308, after=208, selection=selection)
    if case in ("closed", "previous_shop"):
        book.record(5, "shop_close", amount=208)
    if case == "previous_shop":
        book.record(5, "shop_open", amount=208)
    fields = dict(verified=209 if case == "mismatch" else None if case == "no_amount" else 208,
                  read=208, quote=70 if case == "valid_offer" else None, same_gift=None if case == "no_stage" else True,
                  selection={} if case == "another" else selection)
    book.record(5, "upgrade_followup", **fields)
    visit = book.floors[5]["shops"][-1]
    if case == "duplicate":
        book.record(5, "upgrade_followup", **dict(fields, read=108))
        assert visit["upgrade_followup"]["reason"] == "quote"
    else:
        assert "upgrade_followup" not in visit
    assert visit["unconfirmed"] == 0


@pytest.mark.parametrize("floor, start, price", [(3, 309, 45), (13, 1140, 84)])
@pytest.mark.parametrize("case", [
    "late", "early_debit", "stationary", "faded", "hover", "first_conflict", "reverted", "hidden",
    "wrong_size", "button_moved", "missing", "same_capture", "stale", "pending", "misread",
    "wrong_quote", "timeout", "after_timeout", "connecting", "previous", "gap", "one_sided",
    "unchanged", "panel", "late_panel", "retired", "mid_change", "anchor_lost", "dark_overlay", "invalid_size", "reopened",
])
def test_delayed_paid_roll_keeps_one_request_and_rechecks_both_frames(monkeypatch, tmp_path, floor, start, price, case):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    mod, shop, auto, *_ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, start + 100)
    book.record(1, "shop_close", amount=start + 100)
    book.record(floor, "shop_open", amount=start + 100 + int(case == "gap"))
    book.record(floor, "party_heal", before=start+100, after=start, quote=100)
    if case == "previous":
        book.record(floor, "purchase", before=start, after=None)
    shop._decision_floor = floor
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system_setting = 1
    shop.expert_advisor.owned_gifts = []
    shop.expert_advisor.dual_farm = shop.farm_hard = floor == 3
    shop.endless_rich_shop = floor == 13
    shop.max_keyword_refresh, shop.max_normal_refresh = 0, 1
    shop.skill_replacement = True
    button = (1912, 243)
    auto.find_map["mirror/shop/refresh_assets.png"] = [button]
    auto.screenshot = base = Image.new("L", (2560, 1440), 200)
    stock = base.copy()
    stock.paste(75, (1192, 500, 1470, 812))
    if case != "hover":
        stock.paste(90, (1814, 495, 2188, 804))
    if case == "faded":
        stock = base.point(lambda v: v // 2)
    tick = [0.]
    amount = [start]
    clicks, samples, skills = [], [], []

    def click(x, y):
        clicks.append((x, y))
        assert len(clicks) == 1 and clicks[0] == button
        if case == "timeout":
            tick[0] = 149.9 if floor == 13 else 89.9
        return True

    def capture(**kw):
        if not clicks or skills:
            return auto.screenshot
        n = len(samples)
        image = base.copy() if n == 0 or case == "stationary" else stock.copy()
        if n == 0:
            if case == "early_debit":
                amount[0] = start - price
            elif case == "first_conflict":
                amount[0] = start - price + 1
            if case == "pending":
                auto.find_map["mirror/shop/purchase_assets.png"] = [(610, 360)]
            if case == "anchor_lost":
                auto.find_map["mirror/shop/shop_coins_assets.png"] = []
        if n > 0 and case == "dark_overlay":
            image.paste(50, (1780, 172, 2060, 277))
        if n == 1:
            if case == "wrong_size":
                image = image.resize((500, 250))
            if case == "stale":
                image = samples[0]
            if case == "button_moved":
                auto.find_map["mirror/shop/refresh_assets.png"] = [(2212, 243)]
            if case == "hidden":
                auto.find_map["mirror/shop/shop_coins_assets.png"] = []
            if case == "connecting":
                auto.find_map["base/connecting_assets.png"] = [(500, 250)]
            if case == "panel":
                auto.find_map["mirror/shop/refresh_keyword_confirm_assets.png"] = [(700, 200)]
            amount[0] = start if case == "unchanged" else start - price + int(case == "wrong_quote")
        if n == 2:
            if case == "late_panel":
                auto.find_map["mirror/shop/purchase_assets.png"] = [(610, 360)]
            if case == "same_capture":
                image = samples[1]
            if case == "reverted":
                image = base.copy()
            if case == "mid_change":
                image.paste(230, (1170, 470, 2220, 834))
            if case == "one_sided":
                image.paste(230, (1200, 500, 1460, 790))
            if case == "missing":
                image = None
            if case == "misread":
                amount[0] -= 1
            if case in ("retired", "reopened"):
                book.record(floor, "shop_close", amount=amount[0])
                if case == "reopened":
                    book.record(floor, "shop_open", amount=start)
            if case == "invalid_size":
                image = image.resize((2559, 1440))
            if case == "after_timeout":
                tick[0] = 160.
        samples.append(image)
        auto.screenshot = image
        return image

    def retry():
        assert not clicks or skills, "the delayed check must never dismiss an overlay or send input"
        return True

    monkeypatch.setattr(shop, "_get_cost", lambda **kw: amount[0])
    monkeypatch.setattr(shop, "replacement_skill", lambda: skills.append(len(samples)))
    monkeypatch.setattr(mod, "_refresh_quote", lambda *args: price)
    monkeypatch.setattr(mod, "retry", retry)
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: tick[0]))
    monkeypatch.setattr(auto, "mouse_click", click)
    monkeypatch.setattr(auto, "take_screenshot", capture)
    shop.buy_gifts()
    ok = case in ("late", "early_debit")
    assert clicks == [button]
    assert skills == ([3] if ok else [])
    assert 1 <= len(samples) <= 3
    if case in ("first_conflict", "timeout", "anchor_lost", "gap", "previous", "pending"):
        assert len(samples) == 1
    visit = book.floors[floor]["shops"][0]
    assert sum(d["cost"] for d in visit["debits"]) == 100 + int(ok)*price
    if case in ("retired", "reopened"):
        assert visit["returned"]
        if case == "reopened":
            new = book.floors[floor]["shops"][-1]
            assert not new["unconfirmed"] and not new["debits"]
        return
    assert visit["unconfirmed"] == int(not ok) + int(case == "previous")
    book.record(floor, "shop_close", amount=start-price)
    entries = compact_decisions(tmp_path)
    compact = entries[-1]["shops"][0]
    report = analyze(dict(mode="farm_hard" if floor == 3 else "endless_15f", battle_events=[]), entries)
    if ok:
        assert compact["normal_refresh"] == dict(count=1, spent=price, delayed=1)
        assert compact["unattributed_delta"] == 0
        assert visit["debits"][-1]["selection"]["balances"][-2:] == [start-price] * 2
        assert any("补读确认" in item for item in report["review"])
    else:
        assert "normal_refresh" not in compact
        assert compact["unattributed_delta"] == -price - int(case == "gap")
        assert not any("补读确认" in item for item in report["review"])
        if case != "pending":
            evidence = compact["unconfirmed_actions"][-1]["refresh_check"]
            assert evidence["state"] != "confirmed" and len(evidence["balances"]) <= 3


@pytest.mark.parametrize("push", [True, False])
@pytest.mark.parametrize("state", ["button_refused", "confirm_missing", "confirm_refused", "still_open", "interrupted",
                                   "late_ok", "ordinary"])
def test_upgrade_attempt_always_stops_after_lost_confirmation(monkeypatch, tmp_path, state, push):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    mod, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 1, [])
    book = _track_shop(shop, auto, tmp_path, 359)
    book.record(1, "purchase", before=359, after=204, gift="简历")
    shop.expert_advisor.dual_farm = shop.farm_hard = not push
    shop.endless_rich_shop = push
    shop._upgrade_context = dict(system="charge", tier=1, special=None)
    auto.screenshot = Image.new("L", (2560,1440), 210)
    auto.screenshots_queue = [auto.screenshot, auto.screenshot.copy()]
    btn, confirm = (1609,1171), (1410,923)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(610,115)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [btn]
    modal = [None, confirm, None] if state == "late_ok" else [confirm, None]
    if state == "still_open":
        modal = [confirm]
    if state == "confirm_missing":
        modal = [None]
    auto.find_map["mirror/shop/power_up_confirm_assets.png"] = [None] + modal
    headers = iter([(204,60), (144,120)])
    done = iter([False, True])
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: next(done))
    monkeypatch.setattr(mod, "_upgrade_header", lambda *a, **kw: next(headers))
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: False)
    monkeypatch.setattr(mod, "retry", lambda: state != "interrupted")
    def press(*xy):
        clicks.append(xy)
        return xy != {"button_refused":btn, "confirm_refused":confirm}.get(state)
    monkeypatch.setattr(auto,"mouse_click",press)
    if state == "interrupted":
        with pytest.raises(shop.RestartGame):
            shop.ego_gift_to_power_up()
    else:
        assert shop.ego_gift_to_power_up() is (state in ("ordinary","late_ok"))
    assert clicks == ([btn] if state in ("button_refused","confirm_missing") else [btn,confirm])
    book.record(1, "shop_close", amount=144)
    rows = compact_decisions(tmp_path)
    visit, = rows[0]["shops"]
    summary = analyze(dict(mode="farm_hard",outcome="completed"),rows)
    if state in ("ordinary","late_ok"):
        assert visit["enhance"] == {"count":1, "spent":60}
        assert visit["unconfirmed"] == 0 and visit["unattributed_delta"] == 0
        assert not list(tmp_path.glob("*.png"))
    else:
        assert visit["enhance"] == {"count":0, "spent":0}
        assert visit["unattributed_delta"] == -60
        if state in ("still_open", "interrupted"):
            assert visit["unconfirmed"] == 1
            a, = visit["unconfirmed_actions"]
            assert a["before"] == 204 and a["after"] is None and a["quote"] == 60
            assert [v["state"] for v in a["upgrade_readings"]] == ["quote", state]
            assert any("未核实强化扣款" in n for n in summary["review"])
        else:
            assert visit["unconfirmed"] == 0 and visit["upgrade_blocked"]["reason"] == state
            assert visit["upgrade_blocked"]["quote"] == 60
            assert any("强化确认未提交" in n for n in summary["review"])
    book.record(1,"shop_open",amount=144)
    assert "upgrade_blocked" not in compact_decisions(tmp_path)[0]["shops"][-1]


@pytest.mark.parametrize("case", ["after", "before", "mixed", "balanced", "sale", "stale", "missing",
                                  "unconfirmed", "broken", "old_file", "new_visit", "invalid"])
def test_unexplained_shelf_drop_keeps_amount_crops_but_never_infers_a_purchase(tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze
    book = DecisionLedger(tmp_path)
    floor = 2
    book.record(floor,"shop_open",amount=549)
    book.record(floor,"party_heal",before=549, after=449, quote=100)
    book.record(floor,"keyword_refresh",before=449,after=359,quote=90,shelf_changed=True)
    book.record(floor,"purchase",before=358 if case=="broken" else 359,after=204,gift="简历")
    visit = book.floors[floor]["shops"][-1]
    if case == "unconfirmed":
        book.record(floor,"normal_refresh",before=204,after=None,quote=60)
    opening = 144 if case=="before" else 177 if case=="mixed" else 204
    final = {"balanced":204, "sale":209}.get(case,144)
    first = Image.new("L",(2560,1440),153)
    after = first if case=="stale" else Image.new("L",(2560,1440),190)
    if case=="old_file":
        old=tmp_path/"balance_f2_visit1_exit.png"
        old.write_bytes(b"earlier")
    if case=="new_visit":
        book.record(2,"shop_close",amount=204)
        book.record(2,"shop_open",amount=204)
    if case=="invalid":
        opening = True
    note = None if case=="missing" else (visit, opening, first)
    book.record(2,"shop_close",amount=final,upgrade_entry=note,exit_frame=after)
    rows=compact_decisions(tmp_path)
    v=rows[0]["shops"][-1]
    assert v["enhance"] == {"count":0,"spent":0}
    assert v["exit"]==final
    if case not in ("after","before","mixed","old_file"):
        assert "balance_gap" not in v and not list(tmp_path.glob("balance*.png"))
        return
    assert v["unattributed_delta"]==-60 and v["unconfirmed"]==0
    gap=v["balance_gap"]
    assert gap["posted"]==204 and gap["upgrade_entry"]==opening
    assert gap["exit"]==144
    assert gap["stage"]==("after" if case=="old_file" else case)
    if case=="old_file":
        assert old.read_bytes()==b"earlier" and "exit" not in gap["images"]
    else:
        assert set(gap["images"])=={"entry","exit"}
        for key,level in (("entry",153),("exit",190)):
            with Image.open(tmp_path/gap["images"][key]) as image:
                assert image.size == (173,94) and image.getextrema()==(level,level)
    summary=analyze(dict(mode="farm_hard",outcome="completed"),rows)
    assert any("强化前" in n and "204" in n and "144" in n for n in summary["review"])


@pytest.mark.parametrize("floor", [2, 15])
@pytest.mark.parametrize("case", ["short", "entry_dim", "exit_dim", "balanced", "ocr_changed"])
def test_in_shop_carries_only_matching_visible_upgrade_shelves_to_close(monkeypatch, tmp_path, floor, case):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    _, shop, auto, clicks, elem_clicks, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, floor, [])
    book = DecisionLedger(tmp_path)
    shop.expert_advisor = SimpleNamespace(decision_ledger=book, hard_mode=True, dual_farm=floor == 2)
    shop.endless_rich_shop, shop.farm_hard = floor == 15, floor == 2
    shop.do_not_heal = shop.do_not_sell = shop.do_not_fuse = True
    shop.fuse_aggressive_switch = shop.skill_replacement = shop.do_not_buy = shop.do_not_enhance = False
    shop.ignore_shop = [False] * 5
    monkeypatch.setattr(shop, "heal_sinner", lambda **kwargs: None)
    monkeypatch.setattr(shop, "buy_gifts", lambda: shop._record_debit("purchase", 219, 64, gift="简历"))
    amounts = iter([219, 64 if case == "balanced" else 4])
    monkeypatch.setattr(shop, "_observed_shop_balance", lambda: next(amounts))

    def read_shelf():
        if case == "ocr_changed":
            auto.screenshot = auto.screenshot.copy()
        return 64

    monkeypatch.setattr(shop, "_get_cost", read_shelf)
    auto.find_map["mirror/shop/shop_coins_assets.png"] = [(200, 300)]
    auto.find_map["mirror/shop/leave_assets.png"] = [(45, 80)]
    auto.find_map["mirror/road_in_mir/legend_assets.png"] = [None, (300, 150)]
    auto.click_map["mirror/shop/leave_assets.png"] = [True]
    levels = [202, 95 if case == "entry_dim" else 182, 200, 95 if case == "exit_dim" else 193, 209]
    if floor == 15:
        levels.insert(0, 215)  # Mandatory revive check before purchase.
    auto.screenshots_queue = [Image.new("L", (1280, 720), v) for v in levels]
    shop.in_shop(floor)
    assert not auto.screenshots_queue and not clicks and elem_clicks.count("mirror/shop/leave_assets.png") == 1
    assert shop._decision_floor is None and shop._upgrade_entry is None
    visit, = compact_decisions(tmp_path)[0]["shops"]
    assert visit["enhance"]["count"] == 0 and visit["unconfirmed"] == 0
    if case != "short":
        assert "balance_gap" not in visit and not list(tmp_path.glob("balance*.png"))
        return
    gap = visit["balance_gap"]
    assert (gap["posted"], gap["upgrade_entry"], gap["exit"]) == (64, 64, 4)
    for label, value in (("entry", 182), ("exit", 193)):
        with Image.open(tmp_path / gap["images"][label]) as crop:
            assert crop.getextrema() == (value, value)

@pytest.mark.parametrize("push", [False, True])
@pytest.mark.parametrize("case", [
    "paid", "delayed", "no_quote", "no_result", "no_input", "lost_input", "stale", "shadow",
    "shelf_dim", "wrong_price", "paid_wrong", "old_file", "moved", "changed", "missing_anchor",
    "delayed_shelf", "repeated_shelf", "shelf_reused_result", "missing_balance",
])
def test_recovery_receipt_never_repeats_heal_on_an_unchanged_menu(monkeypatch, tmp_path, push, case):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze

    _, shop, auto, clicks, _, *_ = _load_in_shop(monkeypatch)
    floor = 12 if push else 4
    _managed_farm(shop, floor, [])
    book = DecisionLedger(tmp_path)
    shop.expert_advisor = SimpleNamespace(decision_ledger=book, hard_mode=True, dual_farm=not push, noir_push=push)
    shop.endless_rich_shop, shop.farm_hard = push, not push
    if push:
        shop.system, shop.second_system_select = "charge", "tremor"
    start = 3661 if push else 731
    book.record(floor, "shop_open", amount=start)
    menu = "mirror/shop/heal_sinner/heal_sinner_return_assets.png"
    heal = "mirror/shop/heal_sinner/heal_all_sinner_assets.png"
    coins = "mirror/shop/shop_coins_assets.png"
    no_quote = case in ("no_quote", "old_file", "shadow", "shelf_dim", "missing_anchor")
    refused = case in ("no_input", "lost_input", "moved", "changed")
    paid = case in ("paid", "delayed", "delayed_shelf")
    show = paid or case in ("wrong_price", "paid_wrong", "no_result", "shelf_reused_result", "missing_balance")
    scenes = ["menu", *(["menu"] if case in ("delayed", "stale") else []),
              *(["result"] if show else ["menu"] if not refused else []), "shelf"]
    if not show and not refused:
        scenes.insert(-1, "menu")
    stages, buttons = [], []
    original = Image.new("L", (2560, 1440), 174)
    after = start - (100 if show else 0) - (1 if case == "paid_wrong" else 0)
    old = tmp_path / f"recovery_f{floor}_visit1_offer.png"
    if case == "old_file":
        old.write_bytes(b"prior")

    def take(**kwargs):
        assert len(stages) < 8
        stages.append(scenes[min(len(stages), len(scenes)-1)])
        level = 90 if case == "shelf_dim" and stages[-1] == "shelf" else 195
        if case == "shelf_reused_result" and stages[-1] == "shelf":
            return auto.screenshot
        auto.screenshot = original if len(stages) == 1 or case == "stale" else Image.new("L", original.size, level)
        return auto.screenshot

    def find(target, **kwargs):
        if kwargs.get("take_screenshot"):
            take()
        scene = stages[-1]
        if scene == "menu" and target == menu:
            return (2264, 1294)
        if scene == "menu" and target == heal:
            return (400, 691) if case == "moved" else (2301, 691)
        if scene == "result" and target == "额外恢复":
            return (2152, 601)
        if scene == "shelf" and target == coins:
            return (1160, 273)
        if scene == "shelf" and target == "mirror/shop/leave_assets.png" and case != "missing_anchor":
            return (2200, 1300)
        return None

    def click(target, **kw):
        buttons.append(target)
        if target == heal:
            return True
        if target == menu or target == "离开":
            # The next capture is the shelf, without another contact on the menu.
            del scenes[len(stages):-1]
            if case in ("delayed_shelf", "repeated_shelf"):
                scenes.insert(-1, "waiting")
            return True
        return False

    def price():
        if case == "changed":
            auto.screenshot = auto.screenshot.copy()
        return (None if case == "missing_balance" else start), None if no_quote else 110 if case == "wrong_price" else 100

    def send(*args):
        clicks.append(args)
        return {"no_input": False, "lost_input": None}.get(case, True)

    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(auto, "click_element", click)
    monkeypatch.setattr(auto, "mouse_click", send)
    monkeypatch.setattr(shop, "_recovery_offer", price)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: start if stages[-1] != "shelf" else after)
    monkeypatch.setattr(shop, "_party_heal_result", lambda:
                        stages[-1] == "result" and case != "no_result")
    shop.heal_sinner()
    book.record(floor, "shop_close", amount=after)
    rows = compact_decisions(tmp_path)
    visit, = rows[0]["shops"]
    assert buttons.count(heal) == 0
    assert clicks == ([] if case in ("moved", "changed") else [(2301, 691)])
    assert buttons.count(menu) + buttons.count("离开") <= 1
    assert visit["unconfirmed"] == int(not paid and not refused)
    assert len(stages) <= 5
    if paid:
        assert visit["party_heal"] == dict(count=1, spent=100)
        assert "party_check" not in visit and not list(tmp_path.glob("*.png"))
        assert len(stages) == (4 if case in ("delayed", "delayed_shelf") else 3)
        return
    assert "party_heal" not in visit
    detail = visit["party_check"]
    if refused:
        assert detail["state"] == "not_sent" and "unconfirmed_actions" not in visit
    else:
        attempt, = visit["unconfirmed_actions"]
        assert attempt["kind"] == "party_heal" and attempt["before"] == (None if case == "missing_balance" else start)
        if no_quote:
            assert attempt == dict(kind="party_heal", before=start, after=None)
        if case in ("shelf_dim", "missing_anchor", "stale", "shelf_reused_result"):
            assert detail.get("shelf") is None
        elif case not in ("paid_wrong", "wrong_price"):
            assert detail["shelf"] == after
        if case == "old_file":
            assert old.read_bytes() == b"prior" and "offer" not in detail["images"]
        elif case == "no_quote":
            assert detail["state"] == "no_quote" and detail["shelf"] == start
            assert detail["result"] is False
            with Image.open(tmp_path / detail["images"]["offer"]) as crop:
                assert crop.width < 400 and crop.height < 300 and crop.getextrema() == (174, 174)
        if case in ("wrong_price", "paid_wrong"):
            assert detail["state"] == "mismatch" and detail["result"] is True
    notes = analyze(dict(mode="farm_hard", outcome="completed"), rows)["review"]
    assert any("全队恢复" in line and "未计" in line for line in notes)
    book.record(floor, "shop_open", amount=after)
    assert "party_check" not in compact_decisions(tmp_path)[0]["shops"][-1]

@pytest.mark.parametrize("issue", ["lost", "reused", "dim", "delayed", "changed", "normal", "missing"])
def test_returned_recovery_uses_a_bounded_visible_shelf(monkeypatch, issue):
    _, shop, auto, *_ = _load_in_shop(monkeypatch)
    offer = Image.new("L", (2560, 1440), 174)
    result = offer.copy()
    current = {"reused": result, "lost": None, "dim": Image.new("L", offer.size, 74),
               "changed": offer.resize((1280, 720))}.get(issue, offer.copy())
    frames = iter([current, current if issue != "delayed" else offer.copy()])
    checks = []

    def capture():
        checks.append(1)
        auto.screenshot = next(frames)
        return auto.screenshot

    def find(key, **kwargs):
        assert not kwargs.get("take_screenshot"), "a passive read must not run an open-ended recapture loop"
        if key.endswith("shop_coins_assets.png"):
            return (1160, 273)
        if key.endswith("leave_assets.png") and (issue != "missing" and (issue != "delayed" or len(checks) == 2)):
            return (2090, 1188)
        return None

    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(auto, "find_element", find)
    assert shop._recovery_shelf(offer, result) is (issue in ("normal", "delayed"))
    assert len(checks) == (1 if issue == "normal" else 2)


@pytest.mark.parametrize("mode", ["noir15", "red5"])
@pytest.mark.parametrize("source", ["primary", "secondary", "special", "first", "inventory"])
def test_refused_gift_selection_never_upgrades_previous_card(monkeypatch, mode, source):
    _, shop, auto, clicks, *_ = _load_in_shop(monkeypatch)
    _managed_farm(shop, 15 if mode == "noir15" else 5, [])
    if mode == "noir15":
        shop.system, shop.second_system_select = "charge", "tremor"
        shop.endless_rich_shop, shop.farm_hard = True, False
    shop.first_gift_enhance = source != "first"
    shop.shop_sell_list = []
    auto.screenshot = Image.new("L", (2560, 1440), 195)
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(2220, 311)]
    paths = {
        "primary": f"level_IV_gifts/{shop.system}_level_IV.png",
        "secondary": f"level_IV_gifts/{shop.second_system_select}_level_IV.png",
        "first": f"enhance_gifts/big_{shop.system}.png",
        "special": "must_purchase/piece_of_relationship.png",
        "inventory": f"enhance_gifts/{shop.system}.png",
    }
    target = (1732, 695)
    auto.find_map["mirror/shop/"+paths[source]] = [[(1790, 753)]] if source == "inventory" else [target]
    calls = []
    send = auto.mouse_click
    monkeypatch.setattr(auto, "mouse_click", lambda x, y: send(x, y) and (x, y) != target)
    monkeypatch.setattr(shop, "_get_cost", lambda *a, **kw: 570)
    monkeypatch.setattr(shop, "ego_gift_to_power_up", lambda: calls.append(1) or False)
    shop.enhance_gifts()
    assert clicks[2:] == [target] and not calls
    assert shop.enhance_gifts_list == []


@pytest.mark.parametrize("case", [
    "red", "noir", "other_floor", "unpaid", "same_capture", "same_post", "different_strip", "two_fields",
    "uncertain", "gap", "prior_skip", "unknown_tier", "wrong_cost", "old_badge", "old_conflict", "stale_modal",
    "no_card", "moved", "new_card", "dimmed", "overlap", "retired", "refused", "old_panel", "conflict",
    "wrong_position", "bad_sort", "missing_price", "changed_quote", "wrong_balance", "same_preview",
    "modal", "expired", "expired_after_click", "expired_after_price", "unconfirmed_next", "debit_shift",
    "new_badge_gone", "maxed", "art_change", "double_badge", "prior_followup", "secondary_off", "old_price",
    "changed_header", "overpriced", "weak_capture",
])
def test_single_balance_rechecks_only_one_distinct_visible_system_card(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, _, scrolls = _load_in_shop(monkeypatch)
    floor = 4 if case == "other_floor" else 5
    book = _track_shop(shop, auto, tmp_path, 850)
    book.record(1, "shop_close", amount=850)
    _managed_farm(shop, floor, [])
    shop.expert_advisor.decision_ledger = book
    shop.first_gift_enhance = True
    if case == "noir":
        shop.system, shop.second_system_select = "charge", "tremor"
    start = 580 if case == "wrong_cost" else 570
    book.record(floor, "shop_open", amount=850)
    book.record(floor, "party_heal", before=850, after=750, quote=100)
    book.record(floor, "enhance", before=750, after=start, quote=750-start)
    visit = book.floors[floor]["shops"][-1]
    if case == "prior_followup":
        visit["upgrade_followup"] = {"stage": "same_gift"}
    if case == "secondary_off":
        shop.second_system_action[3] = False
    if case == "gap":
        visit["entry"] += 1
    if case == "prior_skip":
        visit["upgrade_skip"] = {"reason": "quote"}
    if case == "uncertain":
        book.record(floor, "keyword_refresh", before=start, after=None, quote=50)

    first, other, third = (1549, 695), (1732, 695), (1915, 695)

    def tag(xy):
        return xy[0]+58, xy[1]+58

    power, confirm = (1609, 1171), (700, 840)
    shelf, old, posted, still, button, new, offer = [Image.new("L", (2560, 1440), 190) for _ in range(7)]
    for im in (posted, still, button):
        # 1440p, 570 -> 520. A centred currency ring and a single three-digit field.
        im.paste(18, (1800, 130, 2260, 280))
        ImageDraw.Draw(im).ellipse((1954, 170, 2022, 238), outline=208, width=4)
        for x in (2042, 2072, 2102):
            im.paste(211, (x, 180, x+22, 232))
        if case == "two_fields":
            im.paste(203, (2163, 181, 2176, 231))
    if case == "art_change":
        button.paste(15, (1698, 666, 1760, 720))
    if case == "weak_capture":
        button = button.resize((1920, 1080))
    if case == "changed_header":
        for img in (still, button):
            img.paste(15, (1950, 163, 2026, 246))
    if case == "different_strip":
        still.putpixel((2048, 216), 8)
    if case == "same_post":
        still = posted
    if case == "same_capture":
        button = still
    if case == "same_preview":
        offer = new
    if case == "dimmed":
        button.paste(4, (1656, 619, 1808, 771))
    auto.screenshot = shelf
    auto.screenshots_queue = [shelf.copy(), shelf, old.copy(), old, old.copy(), posted,
                              still, button, new, offer, new.copy(), offer.copy()]
    auto.find_map["mirror/shop/sort_button_assets.png"] = [(2200, 313)]
    auto.find_map["mirror/shop/power_up_assets.png"] = [power]
    prim, sec = shop.system, shop.second_system_select
    auto.find_map[f"mirror/shop/enhance_gifts/{prim}.png"] = [[tag(first)]]
    if case == "double_badge":
        auto.find_map[f"mirror/shop/enhance_gifts/{prim}.png"] = [[tag(first), tag(other), tag(third)]]
    visible = [tag(other), tag(third)]
    if case in ("no_card", "moved", "new_card", "dimmed", "overlap"):
        visible = [] if case == "no_card" else [tag((first[0]+18, 695) if case == "overlap" else other)]
    auto.find_map[f"mirror/shop/enhance_gifts/{sec}.png"] = [
        [] if case == "new_card" else visible, [tag(third)] if case == "moved" else visible]
    now = [1.]
    original_find, send = auto.find_element, auto.mouse_click

    def find(name, **kwargs):
        if name == "mirror/shop/power_up_confirm_assets.png":
            if kwargs.get("take_screenshot"):
                auto.take_screenshot()
            if (case == "stale_modal" and auto.screenshot is button) or (case == "modal" and auto.screenshot is new):
                return confirm
            return confirm if clicks.count(power) > clicks.count(confirm) else None
        if other in clicks and case == "bad_sort" and name.endswith("sort_button_assets.png"):
            return None
        if "/big_" in name:
            selected = other in clicks
            active = sec if selected and case != "old_panel" else prim
            if (selected and case == "conflict") or (not selected and case == "old_conflict"):
                return 545, 582
            if not selected and case == "old_badge" or case == "new_badge_gone" and auto.screenshot is offer:
                return None
            if name.endswith("big_"+active+".png"):
                return (1765, 738) if selected and case == "wrong_position" else (545, 582)
            return None
        return original_find(name, **kwargs)

    def press(x, y):
        send(x, y)
        if (x, y) == other:
            if case == "expired_after_click":
                now[0] += 100.
            if case == "retired":
                book.record(floor, "shop_close", amount=520)
                book.record(floor, "shop_open", amount=520)
            if case == "debit_shift":
                book.record(floor, "purchase", before=520, after=420)
            return case != "refused"
        return True

    def header(im, **kw):
        if other in clicks:
            if case == "expired_after_price" and im is offer:
                now[0] += 100.
            if case == "overpriced":
                return 520, 530
            if case == "old_price":
                return 570, 50
            if case == "missing_price":
                return 520, None
            return (519 if case == "wrong_balance" else 520, 60 if case == "changed_quote" and im is new else 50)
        if confirm in clicks:
            if case == "expired":
                now[0] += 100.
            return 520, None
        return start, start-520

    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(auto, "find_element", find)
    monkeypatch.setattr(auto, "mouse_click", press)
    monkeypatch.setattr(shop, "_get_cost", lambda *a, **kw: 520 if confirm in clicks else start)
    monkeypatch.setattr(mod, "_upgrade_header", header)
    monkeypatch.setattr(mod, "_is_selected_gift_maxed", lambda: case == "maxed" and other in clicks)
    monkeypatch.setattr(mod, "_upgrade_tier", lambda *a: None if case == "unknown_tier" else 1)
    monkeypatch.setattr(mod, "_is_button_unaffordable", lambda *a, **kw: False)
    monkeypatch.setattr(shop, "_upgrade_balance_after", lambda: (
        (520 if case == "unconfirmed_next" else 470) if other in clicks else start if case == "unpaid" else 520, "read"))
    shop.enhance_gifts()
    inspect = case in ("red", "noir", "retired", "refused", "old_panel", "conflict", "wrong_position", "bad_sort",
                       "missing_price", "changed_quote", "wrong_balance", "same_preview", "modal", "unconfirmed_next",
                       "debit_shift", "new_badge_gone", "maxed", "expired_after_click", "expired_after_price",
                       "overpriced", "old_price")
    assert clicks[2:] == [first, power, confirm] + ([other] if inspect else []) + (
        [power, confirm] if case in ("red", "noir", "unconfirmed_next") else [])
    assert not scrolls and shop._upgrade_context is None
    assert visit["unconfirmed"] == int(case in ("unpaid", "uncertain", "unconfirmed_next"))
    if case in ("red", "noir"):
        assert [d["after"] for d in visit["debits"]] == [750, 570, 520, 470]
        assert visit["debits"][-1]["selection"] == dict(system=sec, tier=1, special=None)
        assert visit["upgrade_followup"]["stage"] == "same_gift"


@pytest.mark.parametrize("case", [
    "tier", "keyword", "boundary", "over", "wrong_slot", "unreadable", "extra", "bad_before",
    "different_title", "mismatch", "different_item", "no_arrow", "button", "disabled", "stale",
    "shifted", "wrong_amount", "zero", "unknown", "low_confidence", "other_size", "bad_price",
])
def test_shop_reserve_requires_price_and_both_balances(monkeypatch, case):
    from module.perception.shop_shelf import reserve_price

    before = {"over": 1671, "boundary": 1672}.get(case, 2427)
    panel = Image.new("L", (2560, 1440))
    if case != "no_arrow":
        ImageDraw.Draw(panel).polygon([(1716, 327), (1735, 337), (1716, 346)], fill=204)
    name = "蓝星碎片"
    shelf = panel if case == "stale" else Image.new("L", (1280, 720) if case == "other_size" else panel.size)
    point = (2216, 580) if case == "keyword" else (2132, 500)
    source = "keyword" if case == "keyword" else "tier"
    price = {"zero": "000", "bad_price": "17?", "mismatch": "173"}.get(case, "172")
    reads = {
        (82, 58): price,
        (280, 73): "手术用刀" if case == "different_item" else name,
        (396, 106): "交换E.G.O饰品" if case == "different_title" else "购买E.G.O饰品",
        (116, 102): str(before + int(case == "bad_before")),
        (109, 102): str(before - 172 + int(case == "wrong_amount")),
        (280, 120): "无法购买" if case == "disabled" else "购买",
    }

    def read(crop):
        if crop.size == (210, 111):
            return SimpleNamespace(txts=None, scores=None)
        text = reads[crop.size]
        if text == price:
            if case == "extra":
                return SimpleNamespace(txts=[text, "92"], scores=[.99, .99])
            if case == "unreadable":
                return SimpleNamespace(txts=None, scores=None)
        return SimpleNamespace(txts=[text], scores=[.96 if case == "low_confidence" and text == price else .998])

    quote = reserve_price(SimpleNamespace(run=read), shelf, panel, (80, 500) if case == "wrong_slot" else point,
                          "priority" if case == "shifted" else source, (1300, 920) if case == "button" else (1507, 968),
                          before, 1500, "" if case == "unknown" else name)
    assert quote == (172 if case in ("tier", "keyword", "boundary") else None)


@pytest.mark.parametrize("case", ["ok", "price_changed", "missing", "wrong_item", "stale", "short",
                                  "red", "unknown", "disabled", "refused", "fallback", "partial_debit"])
def test_protected_item_rechecks_preview_before_single_purchase(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 2600)
    shop._decision_floor = 13
    book.record(13, "shop_open", amount=2600)
    shop.endless_rich_shop = True
    shop.system, shop.second_system_select, shop.second_system_setting = "charge", "tremor", 1
    shop.expert_advisor.noir_push = case != "fallback"
    shop.expert_advisor.owned_gifts = []
    shop.max_keyword_refresh = shop.max_normal_refresh = 0
    purchase = "mirror/shop/purchase_assets.png"
    auto.find_map["mirror/shop/must_buy_1.png"] = [(610, 300)]
    auto.find_map["mirror/shop/level_III_to_buy.png"] = [[(2132, 500)]]
    auto.find_map[purchase] = [(1507, 968)]
    auto.click_map[purchase] = [True]
    auto.ocr_texts = ["购买"]
    shelf = Image.new("L", (2560, 1440))
    first, second = shelf.copy(), shelf.copy()
    reads, quotes = [], []

    def take(**kw):
        if len(clicks) == 2:
            auto.screenshot = first if not reads or case == "stale" else second
            reads.append(auto.screenshot)
        else:
            auto.screenshot = shelf
        return auto.screenshot

    def price(_, original, panel, candidate, source, button, before, reserve, name):
        assert original is shelf and name == "蓝星碎片" and reserve == 1500 and source == "tier"
        quotes.append(panel)
        if case == "unknown" or (panel is second and case == "missing"):
            return None
        return 173 if panel is second and case == "price_changed" else 172

    def balance(**kw):
        if len(clicks) >= 3:
            return 2256 if case == "partial_debit" else 2255
        if purchase in buttons:
            return 1671 if case == "short" else 2427
        return 2600

    def title(shot, button, **kw):
        return "狐雨" if shot is second and case == "wrong_item" else "蓝星碎片"

    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(mod, "reserve_price", price)
    monkeypatch.setattr(mod, "_purchase_title", title)
    monkeypatch.setattr(mod, "_blocked_purchase", lambda *a, **kw: len(clicks) == 2 and case == "refused")
    monkeypatch.setattr(shop, "_get_cost", balance)
    monkeypatch.setattr(mod, "_has_red_cost_text", lambda shot, region: case == "red" and shot is second)
    if case == "disabled":
        monkeypatch.setattr(auto, "get_text_from_screenshot", lambda roi: ["无法购买" if auto.screenshot is second else "购买"])
    shop.buy_gifts()
    assert clicks[:2] == [(610, 300), (2132, 500)]
    assert buttons.count(purchase) == 1
    assert clicks[2:] == ([(1507, 968)] if case in ("ok", "partial_debit") else [])
    visit = book.floors[13]["shops"][0]
    original = 929 if case == "short" else 173
    assert [d["cost"] for d in visit["debits"]] == ([original, 172] if case == "ok" else [original])
    if case == "ok":
        assert quotes[0] is first and quotes[1] is second
    if case == "partial_debit":
        assert visit["unconfirmed"] == 1


@pytest.mark.parametrize("case", ["price", "wrong", "unreadable", "dup", "late", "clipped", "weak", "moved",
                                  "sale", "disabled", "different", "small", "protected"])
def test_final_blood_pack_needs_complete_matching_plate_and_totals(case):
    from module.perception.shop_shelf import reserve_price

    shelf = Image.new("L", (2560, 1440))
    panel = shelf.copy()
    dx = 5 if case == "late" else 0
    ImageDraw.Draw(panel).polygon([(1716+dx, 327), (1735+dx, 337), (1716+dx, 346)], fill=204)
    readings = {(71, 60): "99", (284, 69): "采血包", (396, 106): "购买E.G.O饰品",
                (116, 102): "3139", (109, 102): "3040", (280, 120): "购买"}
    if case == "wrong":
        readings[71, 60] = "89"
    if case == "different":
        readings[284, 69] = "履历"
    if case == "sale":
        readings[109, 102] = "3041"
    if case == "disabled":
        readings[280, 120] = "无法购买"

    def read(patch):
        t = readings[patch.size]
        if t == "99" and case == "dup":
            return SimpleNamespace(txts=["99", "9"], scores=[.999, .999])
        return SimpleNamespace(txts=[t], scores=[.965 if t == "99" and case == "weak" else .995])

    result = reserve_price(SimpleNamespace(run=read), shelf, panel, (1602 if case == "moved" else 1560,
                           934 if case == "clipped" else 834), "priority", (1507, 968),
                           3139 if case != "small" else 139, 3041 if case == "protected" else 0,
                           "标准负载电池" if case == "unreadable" else "采血包")
    assert result == (99 if case in ("price", "late") else None)


@pytest.mark.parametrize("case", ["ok", "second", "changed", "not_target", "no_quote", "unknown", "moved", "stale"])
def test_final_first_aid_with_button_only_buys_once(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 3139)
    book.record(15, "shop_open", amount=3139)
    shop._decision_floor = 15
    shop.system, shop.second_system_select, shop.second_system_setting = "charge", "tremor", 1
    shop.endless_rich_shop = True
    shop.expert_advisor.noir_push = True
    shop.expert_advisor.owned_gifts = []
    payment = "mirror/shop/purchase_assets.png"
    auto.find_map[payment] = [(1507, 968), (1470, 902) if case == "moved" else (1507, 968)]
    auto.find_map["mirror/shop/must_buy_1.png"] = [(1560, 834)]
    auto.ocr_texts = ["购买"]
    shelf = Image.new("L", (2560, 1440))
    first, last = shelf.copy(), shelf.copy()
    read = []
    def take(**kw):
        if len(clicks) == 1:
            auto.screenshot = first if not read or case == "stale" else last
            read.append(1)
        else:
            auto.screenshot = shelf
        return auto.screenshot

    def name(shot, *args, **kw):
        if case == "changed" and shot is last:
            return "神谕"
        return {"not_target": "剧毒外皮", "unknown": ""}.get(case, "采血包")

    def cost(reader, original, panel, candidate, source, button, before, reserve, title):
        assert original is shelf and title == "采血包" and source == "priority" and before == 3139
        if case == "no_quote" or (case == "second" and panel is last):
            return None
        return 99

    monkeypatch.setattr(mod, "_purchase_title", name)
    monkeypatch.setattr(mod, "reserve_price", cost)
    monkeypatch.setattr(auto, "take_screenshot", take)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 3139 if len(clicks) < 2 else 3040)
    shop.buy_gifts()
    assert clicks == [(1560, 834)] + ([(1507, 968)] if case == "ok" else [])
    assert payment not in buttons
    visit = book.floors[15]["shops"][0]
    assert [p["cost"] for p in visit["debits"]] == ([99] if case == "ok" else [])


@pytest.mark.parametrize("read_back,count", [("标准负载电池", 1), ("", 2), ("紧握的雕像", 2)])
def test_final_reject_skips_only_the_same_named_tier_after_scroll(monkeypatch, tmp_path, read_back, count):
    mod, shop, auto, clicks, buttons, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 3139)
    book.record(15, "shop_open", amount=3139)
    shop._decision_floor = 15
    shop.system, shop.second_system_select, shop.second_system_setting = "charge", "tremor", 1
    shop.endless_rich_shop = True
    shop.expert_advisor.noir_push = True
    shop.expert_advisor.owned_gifts = []
    auto.screenshot = Image.new("RGB", (2560, 1440))
    auto.find_map["mirror/shop/level_III_to_buy.png"] = [[(1518, 802)], [(1518, 596)]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [(1507, 968)]
    arrows = iter([True, False])
    monkeypatch.setattr(mod, "_shop_shelf_has_more_below", lambda s: next(arrows, False))
    monkeypatch.setattr(mod, "_scroll_shop_shelf_down", lambda *a: True)
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "标准负载电池")
    monkeypatch.setattr(mod, "_shelf_recipe_name",
                        lambda s, point, scale, wanted: read_back if read_back in wanted else "")
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: 3139)
    shop.buy_gifts()
    assert clicks == [(1518, 802), (1518, 596)][:count]
    assert "mirror/shop/purchase_assets.png" not in buttons


@pytest.mark.parametrize("fault", ["ok", "extra", "price", "percent", "reverse", "missing", "confirm", "weak"])
def test_rebate_receipt_needs_the_exact_two_line_effect(monkeypatch, fault):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    effect = ("在商店进行强化时，以20%的概率返还消耗的经", "费。")

    def read(crop):
        words = {560: ("获得E.G.O饰品！",), 372: ("返利礼券",), 440: ("确认",), 877: effect}[crop.shape[1]]
        if words == effect:
            words = {"extra": words + ("购买",), "price": ("是否消耗100经", "费。"),
                     "percent": (words[0].replace("20%", "2%"), "费。"),
                     "reverse": words[::-1], "missing": words[:1]}.get(fault, words)
        if fault == "confirm" and words == ("确认",):
            words = ("购买",)
        return SimpleNamespace(txts=words, scores=(.91 if fault == "weak" else .99,)*len(words))

    monkeypatch.setattr(mod.ocr, "run", read)
    assert mod._verified_bonus_card(Image.new("L", (2560, 1440)), "返利礼券") == (fault == "ok")
    assert not clicks and not actions


@pytest.mark.parametrize("case", ["good", "changed", "balance", "false_name", "reserve", "unknown", "tier", "low"])
def test_wristband_preview_uses_named_shelf_and_both_balances(case):
    from module.perception.shop_shelf import reserve_price
    shell = Image.new("L", (2560, 1440))
    panel = shell.copy()
    ImageDraw.Draw(panel).polygon([(1716, 327), (1735, 337), (1716, 346)], fill=204)
    reads = {(82, 58): "84", (280, 73): "宝石振子" if case == "false_name" else "护腕",
             (396, 106): "购买E.G.O饰品", (116, 102): "1995" if case == "balance" else "1996",
             (109, 102): "1902" if case == "changed" else "1912", (280, 120): "购买"}
    def read(crop):
        return SimpleNamespace(txts=[reads.get(crop.size, "")], scores=[.958 if case == "low" else .998])
    value = reserve_price(SimpleNamespace(run=read), shell, panel, (1295, 585),
                          "tier" if case == "tier" else "keyword", (1507, 968), 1996,
                          1913 if case == "reserve" else 0, "蓝星碎片" if case == "unknown" else "护腕")
    assert value == (84 if case == "good" else None)


@pytest.mark.parametrize("case", ["paid", "mismatch", "wrong", "unreadable", "changed", "stale"])
def test_noir_wristband_no_numeric_button_requires_independent_quote(monkeypatch, tmp_path, case):
    mod, shop, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    book = _track_shop(shop, auto, tmp_path, 1996)
    book.record(15, "shop_open", amount=1996)
    _managed_farm(shop, 15, ["暴雨", "第五类永动机", "1B型八角螺栓", "物理屏蔽力场"])
    shop.farm_hard, shop.endless_rich_shop = False, True
    advisor = shop.expert_advisor
    advisor.decision_ledger = book
    advisor.noir_push = True
    received = []
    advisor.record_acquired_gift = lambda name, **kw: received.append(name)
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.skill_replacement = False
    shop.max_normal_refresh = shop.max_keyword_refresh = int(case in ("unreadable", "wrong"))
    if shop.max_keyword_refresh:
        auto.find_map["mirror/shop/refresh_keyword_assets.png"] = [(800, 100)]
        monkeypatch.setattr(mod, "_refresh_quote", lambda *args: pytest.fail("unverified part was refreshed"))
    shelf = Image.new("L", (2560, 1440), 150)
    first, second = shelf.copy(), shelf.copy()
    badge, button = (1295, 880), (1507, 968)
    auto.screenshot = shelf
    auto.find_map["mirror/shop/enhance_gifts/shop_charge.png"] = [[badge]]
    auto.find_map["mirror/shop/purchase_assets.png"] = [button, button]
    monkeypatch.setattr(mod, "_shelf_recipe_name", lambda *a: "护腕" if "护腕" in a[-1] else "")
    monkeypatch.setattr(mod, "_purchase_title", lambda *a, **kw: "宝石振子" if case == "wrong" else "护腕")
    monkeypatch.setattr(mod, "_recipe_price", lambda *a: None)
    def take(**kw):
        if clicks == [badge]:
            auto.screenshot = first if auto.screenshot is shelf or case == "stale" else second
        else:
            auto.screenshot = shelf
        return auto.screenshot
    monkeypatch.setattr(auto, "take_screenshot", take)
    def quote(reader, original, panel, point, source, pos, balance, reserve, name):
        assert original is shelf and name == "护腕" and tuple(point) == badge
        if case == "unreadable":
            return None
        return 85 if case == "changed" and panel is second else 84
    monkeypatch.setattr(mod, "reserve_price", quote)
    monkeypatch.setattr(shop, "_get_cost", lambda **kw: (1913 if case == "mismatch" else 1912)
                        if button in clicks else 1996)
    shop.buy_gifts()
    assert clicks.count(button) == int(case in ("paid", "mismatch"))
    assert received == (["护腕"] if case == "paid" else [])
    assert len(book.floors[15]["shops"][0]["debits"]) == int(case == "paid")


def test_six_person_battle_order_keeps_dyehouse_skills_without_changing_roster(monkeypatch):
    _, shop, *_ = _load_in_shop(monkeypatch)
    shop.sinner_team = [3, 0, 1, 4, 0, 5, 0, 2, 6, 0, 0, 0]
    shop.skill_replacement_select = 2
    shop.skill_replacement_mode = 0
    shop.noir_dyehouse = shop.endless_rich_shop = True
    shop.system, shop.second_system_select = "charge", "tremor"
    shop.second_system, shop.second_system_setting = True, 1
    assert shop._skill_sinner_indices() == [2, 7, 0, 3, 5]
    shop.sinner_team[7] = 0
    assert 7 not in shop._skill_sinner_indices()


@pytest.mark.parametrize("fault", [
    "clean", "weak_current", "weak_preview", "mismatch", "missing", "shift", "alias", "no_ledger",
    "wrong_balance", "wrong_cost", "negative", "extra", "partial", "arrow", "narrow", "clipped", "weak_last",
])
def test_fifty_cost_upgrade_needs_stable_unpadded_fields(monkeypatch, fault):
    """F1 115 → 65. The separator joined the balance. Black padding depressed both OCR scores."""
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)
    first = Image.new("L", (2560, 1440), 15)
    last = first if fault == "alias" else first.copy()
    if fault == "shift":
        last.putpixel((2040, 196), 85)
    fields = ([(196, 49, 15, 53), (217, 49, 14, 53), (239, 49, 23, 53)],
              [(314, 49, 25, 53), (345, 49, 24, 53)])
    if fault == "narrow":
        fields[0][0] = (202, 49, 15, 53)
    if fault == "clipped":
        fields[1][1] = (345, 49, 15, 53)
    monkeypatch.setattr(mod, "_positive_upgrade_fields", lambda *args: None if fault == "partial" else fields)
    monkeypatch.setattr(mod, "_token_over_upgrade_arrow", lambda *args: True)
    tokens = {"negative": ["?", "115-", "-65"], "extra": ["?", "115-", "65", "1"],
              "wrong_cost": ["?", "115-", "66"], "arrow": ["?", "115", "65", "1"]}.get(fault, ["?", "115-", "65"])
    balance = {"wrong_balance": 116, "no_ledger": None}.get(fault, 115)
    reads = []

    def read(crop):
        index = len(reads)
        reads.append(crop.size)
        if fault == "missing":
            return SimpleNamespace(txts=None, scores=None)
        expected = ("115", "65", "115", "65")[index]
        if fault == "mismatch" and index == 2:
            expected = "116"
        weak = {"weak_current": 0, "weak_preview": 1, "weak_last": 3}.get(fault) == index
        return SimpleNamespace(txts=[expected], scores=[.979 if weak else .999])

    monkeypatch.setattr(mod.ocr, "run", read)
    result = mod._compact_first_quote(first, last, balance, tokens, 2079, 2098)
    assert result == ((115, 50) if fault == "clean" else (-1, None))
    if fault == "clean":
        assert reads == [(86, 90), (91, 114), (90, 94), (99, 118)]
    assert not clicks and not actions


@pytest.mark.parametrize("owned,after", [(246, 96), (221, 71)])
@pytest.mark.parametrize("fault", [
    None, "no_ledger", "alias", "movement", "ledger", "negative", "wrong_cost", "left_mismatch",
    "extra", "missing_coin", "weak", "conflict", "right_mismatch", "unknown_mark", "shift_mark", "masked_mismatch",
])
def test_upgrade_coin_token_repeated_after_masking(monkeypatch, owned, after, fault):
    """F3/F4 Noir: the coin remains a question mark after masking the arrow."""
    mod, _, auto, clicks, actions, _ = _load_in_shop(monkeypatch)
    image = Image.new("L", (2560, 1440), 16)
    draw = ImageDraw.Draw(image)
    coin, arrow = (99, 289) if owned == 246 else (109, 291)
    if fault != "missing_coin":
        draw.ellipse((1800+coin, 169, 1800+coin+71, 240), outline=210, width=5)
    for y in range(-9, 11):
        draw.line((1800+arrow-1, 205+y, 1800+arrow+18-2*abs(y), 205+y), fill=180)
    positions = [[(188, 23), (218, 23), (249, 23), (325, 23), (355, 24)],
                 [(200, 23), (230, 23), (259, 14), (325, 24), (351, 16)]][owned == 221]
    for i, (x, width) in enumerate(positions):
        draw.rectangle((1800+x, 179, 1799+x+width, 231), fill=110 if i < 3 else 185)
    first = image if fault == "alias" else image.copy()
    if fault == "movement":
        first.putpixel((2010, 186), 50)
    preview = str(after-1 if fault == "wrong_cost" else after)
    tokens = ["?", str(owned), preview]
    if fault == "negative":
        tokens[-1] = "-" + preview
    if fault == "extra":
        tokens += ["2"]
    if fault == "unknown_mark":
        tokens[0] = "#"

    def header(box):
        if box[0] == 1830:
            return tokens
        if box[0] < 2000:
            return ["211" if fault == "left_mismatch" else str(owned)]
        return ["14" if fault == "right_mismatch" else preview]

    readings = []

    def ocr(crop):
        if crop.width == 322:
            rect = [[0, 8], [54, 8], [54, 82], [0, 82]]
            boxes = np.array([rect, rect, rect])
            if fault == "shift_mark":
                boxes[0, :, 0] += 42
            return SimpleNamespace(txts=tokens if fault != "masked_mismatch" else ["?", "210", preview], boxes=boxes)
        val = str(owned) if len(readings) % 2 == 0 else preview
        readings.append(val)
        if fault == "conflict" and len(readings) == 3:
            val = "220"
        return SimpleNamespace(txts=[val], scores=[.97 if fault == "weak" and len(readings) == 4 else .999])

    monkeypatch.setattr(auto, "get_text_from_screenshot", header)
    monkeypatch.setattr(mod.ocr, "run", ocr)
    initial = None if fault == "no_ledger" else (first, owned + int(fault == "ledger"))
    assert mod._upgrade_header(image, initial=initial) == ((owned, 150) if fault is None else (-1, None))
    if fault is None:
        assert readings == [str(owned), str(after)] * 2
    assert not clicks and not actions


@pytest.mark.parametrize("fault", [
    "ok", "stale", "different", "old", "amount", "new", "negative", "missing_sign", "bad_ring",
    "weak", "weak_second", "extra", "arrow", "confirm", "price", "moved",
])
def test_single_digit_posted_balance_is_a_receipt_only(monkeypatch, fault):
    mod, _, _, clicks, actions, _ = _load_in_shop(monkeypatch)

    def panel(posted):
        frame = np.full((1440, 2560), 19, np.uint8)
        strip = frame[130:280, 1800:2260]
        coin, arrow = (111, 232) if posted else (136, 291)
        if fault != "bad_ring" or not posted:
            strip[39:111, coin:coin+72] = 193
            strip[45:105, coin+6:coin+66] = 19
        if fault != "arrow" or not posted:
            for i in range(21):
                strip[65+i, arrow:arrow+21-2*abs(i-10)] = 197
        if posted:
            strip[49:102, 200:215] = 116
            if fault != "missing_sign":
                strip[76:84, 269:283] = 45
            for x, width in ((289, 14), (311, 23), (342, 22)):
                strip[50:102, x:x+width] = 45
            if fault == "extra":
                strip[50:102, 377:395] = 45
            if fault == "moved":
                strip[:] = np.roll(strip, 12, axis=1)
        else:
            strip[49:102, 223:247] = strip[49:102, 251:274] = 116
            strip[49:102, 326:341] = 187
        return Image.fromarray(frame)

    quote, one, two = panel(False), panel(True), panel(True)
    if fault == "different":
        two.putpixel((2012, 202), 18)
    samples = [("quote", quote), ("unreadable", one),
               ("confirm" if fault == "confirm" else "unreadable", one if fault == "stale" else two)]
    reads = []
    def read(roi):
        i = len(reads)
        expected = [76, 111, 111, 149, 111, 149][i]
        changed = {"old": 0, "amount": 1, "new": 4, "negative": 5}.get(fault) == i
        reads.append(roi.size)
        weak = (fault == "weak" and i == 1) or (fault == "weak_second" and i == 4)
        return SimpleNamespace(txts=(str(expected + int(changed)),), scores=(.96 if weak else .999,))
    monkeypatch.setattr(mod.ocr, "run", read)
    result = mod._delayed_upgrade_receipt(samples, 76, 74 if fault == "price" else 75)
    assert result == (1 if fault == "ok" else None)
    if fault == "ok":
        assert len(reads) == 6 and reads[2] != reads[4]
    assert clicks == actions == []
