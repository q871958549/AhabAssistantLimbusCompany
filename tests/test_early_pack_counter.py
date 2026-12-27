from types import SimpleNamespace

import pytest
from PIL import Image

from tasks.mirror import select_theme_pack as packs


@pytest.mark.parametrize("labels,confidence,expected", [
    (("刷新", "5/5"), .999, 5), (("刷新", "2/5"), .99, 2), (("刷新", "0/5"), .99, 0),
    (("刷新", "1/3"), .99, 1), (("刷新", "5/5"), .90, None), (("刷新", "6/5"), .999, None),
    (("刷新", "5/3"), .999, None), (("刷新", "4/4"), .999, None),
    (("刷新", "支付", "5/5"), .99, None), (("费用", "5/5"), .99, None),
    (("刷新", "5/5"), float("nan"), None),
])
def test_early_pack_header(monkeypatch, labels, confidence, expected):
    from module.ocr import ocr

    def read(frame):
        assert frame.size == (244, 100)
        return SimpleNamespace(txts=labels, scores=(.99, confidence))

    monkeypatch.setattr(ocr, "run", read)
    shot = Image.new("L", (2560, 1440), color=240)
    assert packs._early_refresh_count(shot, (2048, 94)) == expected
    assert packs._early_refresh_count(shot, (1700, 94)) is None
    assert packs._early_refresh_count(shot, None) is None


@pytest.mark.parametrize("fraction,expected", [("3/3", 3), ("3/5", None), ("2/3", None), ("5/5", None)])
def test_first_farm_roll_requires_full_three_budget(monkeypatch, fraction, expected):
    from module.ocr import ocr

    monkeypatch.setattr(ocr, "run", lambda _: SimpleNamespace(txts=("刷新", fraction), scores=(.99, .99)))
    shot = Image.new("L", (2560, 1440))
    assert packs._early_refresh_count(shot, (2048, 94), full_farm=True) == expected


def _play(monkeypatch, counts, *, managed=True, floor=5, route=("charge", "tremor"), farm=False,
          pick_at=0, active=True, partial=False, expert=True):
    observed, clicked, picked = [], [], []
    row = [(543 + i * 421, 450) for i in range(5)]
    frames = iter(counts)
    arrivals = iter([3, 0] if partial else [])

    def detect(name, **kw):
        if name.endswith("/theme_pack_features.png"):
            return row[:next(arrivals, 5)]
        if name.endswith("/refresh_assets.png"):
            return (2048, 94)
        return False

    def choose(refreshes_left, pack_names, **kw):
        assert len(pack_names) == 5
        observed.append(refreshes_left)
        return 2, refreshes_left > pick_at

    def read(*args):
        return next(frames, "unexpected")

    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.cfg, "select_event_pack", False)
    monkeypatch.setattr(packs.cfg, "skip_event_pack", False)
    monkeypatch.setattr(packs.theme_list, "get_effective_theme_pack_list", lambda *a: {})
    monkeypatch.setattr(packs, "read_pack_rewards", lambda *a: [])
    monkeypatch.setattr(packs, "_early_refresh_count", read)
    monkeypatch.setattr(packs, "_read_zh_farm_pack", lambda *a: ("黄昏", -5))
    monkeypatch.setattr(packs, "_read_infinity_pack", lambda *a: ("黄昏", -5))
    monkeypatch.setattr(packs, "back_init_menu", lambda: pytest.fail("unexpected fallback"))
    monkeypatch.setattr(packs, "auto", SimpleNamespace(
        check_stop=lambda: None, sleep=lambda _: None, take_screenshot=lambda: True,
        screenshot=Image.new("L", (2560, 1440), color=235 if active else 30),
        find_element=detect, mouse_drag_down=lambda *a: picked.append(a),
        mouse_to_blank=lambda **kw: None, click_element=lambda *a: clicked.append(a) or True,
        find_text_element=lambda *a, **kw: ["刷新", "4/5"],
    ))
    advisor = SimpleNamespace(is_enabled=expert, archetype=route[0], secondary_archetype=route[1],
                              choose_theme_pack=choose, dual_farm=farm, hollow_farm=False)
    packs.select_theme_pack(True, floor, 2 if route[0] == "bleed" else 3,
                            expert_advisor=advisor, secondary_reward_system=route[1], managed_endless=managed)
    assert len(clicked) == len(observed) - 1
    assert picked == [row[2]]
    return observed


@pytest.mark.parametrize("route", [("bleed", "charge"), ("charge", "tremor")])
def test_full_budget_for_bad_offers_only(monkeypatch, route):
    assert _play(monkeypatch, [5, 4, 3, 2, 1, 0], route=route, partial=True) == [5, 4, 3, 2, 1, 0]
    assert _play(monkeypatch, [5, 4], floor=1, route=route, pick_at=4) == [5, 4]


@pytest.mark.parametrize("counts,expected", [
    ([2, 1, 0], [2, 1, 0]), ([0], [0]), ([5, 2, 0], [5, 2, 0]),
    ([5, 5, 4, 0], [5, 4, 0]), ([5, 5, 5], [5, 0]), ([2, 5, 5], [2, 0]),
    ([5, None, None], [5, 0]), ([None, None], [0]),
])
def test_recheck_without_replenishment(monkeypatch, counts, expected):
    assert _play(monkeypatch, counts) == expected


def test_disabled_button_and_other_modes(monkeypatch):
    assert _play(monkeypatch, [5], active=False) == [0]
    assert _play(monkeypatch, [], managed=False) == [3, 2, 1, 0]
    assert _play(monkeypatch, [], farm=True) == [3, 2, 1, 0]
    assert _play(monkeypatch, [], route=("bleed", "tremor")) == [3, 2, 1, 0]
    assert _play(monkeypatch, [], floor=6) == [4, 3, 2, 1, 0]
