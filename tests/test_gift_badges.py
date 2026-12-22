"""Only already-owned cards survive a screen transition without being picked."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from module.expert.mirror_advisor import MirrorExpertAdvisor
from tasks.mirror import mirror


def _header(name):
    boxes = np.asarray([
        [[39, 19], [131, 19], [131, 50], [39, 50]],
        [[288, 24], [454, 24], [454, 62], [288, 62]],
        [[160, 76], [330, 76], [330, 114], [160, 114]],
    ])
    return SimpleNamespace(txts=("已持有", "获得E.G.O饰品", name), scores=(.996, .991, .997), boxes=boxes)


@pytest.mark.parametrize("case", [
    "noir", "red", "farm", "pure", "resume", "unknown", "wrong_title", "badge_in_body", "duplicate",
    "known", "enhanced", "no_badge", "no_exit", "no_submit", "wrong_count", "no_count", "partial",
    "preselected", "low_badge", "low_title", "nan", "text_only", "shift", "no_boxes", "missing_header",
    "moved_title", "extra_text", "bad_box", "bad_score", "unchanged_frame", "wrong_scale", "wrong_card",
    "other_team", "solo", "no_engine", "not_hard", "failed_read", "unknown_layout", "plus", "recipe", "healing",
])
def test_owned_badge_after_confirmed_selection(monkeypatch, tmp_path, case):
    class Engine:
        @staticmethod
        def parse_trial_effects(text):
            if "绝不能计入苦难" in text:
                return [dict(kind="coin_power", value=9)]
            return [dict(kind="offense_level", value=1)] if "追加的苦难" in text else []

    run = mirror.Mirror.__new__(mirror.Mirror)
    run.floor = 2
    advisor = run.expert_advisor = MirrorExpertAdvisor(
        "bleed" if case == "red" else "charge", hard_mode=case != "not_hard",
        engine=Engine(), memory_path=tmp_path / "memory.json",
    )
    advisor.secondary_archetype = "charge" if case == "red" else "tremor" if case != "other_team" else None
    advisor.dual_farm = case == "farm"
    advisor.hollow_farm = case == "solo"
    name = "高弹性钢鞋" if case != "unknown" else "未知测试物品"
    if case == "recipe":
        name = "不间断电源装置"
    if case == "healing":
        name = "便携式急救包"
    if case == "plus":
        name = "便携式电源插座+"
    if case in ("known", "enhanced"):
        advisor.owned_gifts = [name + ("+" if case == "enhanced" else "")]
    old = list(advisor.owned_gifts)
    pure = case == "pure"
    anchors = [(553, 720), (1082, 720), (1611, 720)] if pure else [
        (286, 591), (815, 591), (1344, 591), (1873, 591)]
    if case == "wrong_card":
        anchors[2] = (anchors[2][0] + 53, 591)
    if case == "unknown_layout":
        anchors.pop()
    selected = [0] if pure else [0, 1]
    monkeypatch.setattr(mirror.cfg, "experimental_rust_expert", True)
    monkeypatch.setattr(mirror.cfg, "not_skip_whitegossypium", True)
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(advisor, "choose_trial_gift_order", lambda **kw: None if case == "no_engine" else selected)
    monkeypatch.setattr(mirror.ImageUtils, "load_image", lambda *_: object())
    monkeypatch.setattr(mirror.ImageUtils, "get_bbox", lambda *_: (2220, 1100, 2350, 1200))
    ratio = ["0/1", "1/1"] if pure else ["0/2", "1/2", "2/2"]
    if case == "partial":
        ratio[1] = ""
    if case == "wrong_count":
        ratio[-1] = "2/3"
    if case == "no_count":
        ratio[0] = ""
    if case == "preselected":
        ratio = ["1/2", "2/2"]
    names = ["护腕", "简历", name, name if case == "duplicate" else "谷底之星"]

    def read_card(text, *, my_crop, only_text):
        if my_crop[0] > 2000:
            return [ratio.pop(0)]
        idx = [x - 50 for x, _ in anchors].index(my_crop[0])
        header = ["获得E.G.O饰品", names[idx]]
        if idx == 2 and case not in ("badge_in_body", "no_badge"):
            header.insert(0, "已持有")
        body = ["绝不能计入苦难"] if idx == 2 else ["普通效果"]
        if case == "badge_in_body":
            body.append("已持有")
        return header + body + ([] if pure else ["追加的苦难", "敌方等级增加", "+1"])

    result = _header(name)
    if case == "wrong_title":
        result.txts = (*result.txts[:2], "简历")
    if case == "missing_header":
        result.txts = ("已持有", name)
    if case == "extra_text":
        result.txts += ("选择",)
    if case == "low_title":
        result.scores = (.99, .99, .979)
    if case == "low_badge":
        result.scores = (.96, .99, .99)
    if case == "nan":
        result.scores = (float("nan"), .99, .99)
    if case == "bad_score":
        result.scores = (.998, .999, None)
    if case == "text_only":
        result.scores = None
    if case == "shift":
        result.boxes[0, :, 0] += 120
    if case == "moved_title":
        result.boxes[2, :, 1] -= 43
    if case == "no_boxes":
        result.boxes = None
    if case == "bad_box":
        result.boxes[2] = 0

    frame = Image.new("L", (2560, 1440), 17)
    captures, reads, clicks = [], [], []

    def capture():
        captures.append(1)
        if case != "unchanged_frame":
            mirror.auto.screenshot = Image.new("L", (1280, 720) if case == "wrong_scale" else frame.size, 51)
        return mirror.auto.screenshot

    def read_header(image):
        reads.append(image.size)
        if case == "failed_read":
            raise RuntimeError("lost header")
        return result

    def submit(target, **kw):
        return case != "no_exit" if "ego_gift_get_confirm" in target else case != "no_submit"

    monkeypatch.setattr(mirror.auto, "screenshot", frame)
    monkeypatch.setattr(mirror.auto, "take_screenshot", capture)
    monkeypatch.setattr(mirror.auto, "find_text_element", read_card)
    monkeypatch.setattr(mirror.auto, "click_element", submit)
    monkeypatch.setattr(mirror.auto, "mouse_click", lambda *args: clicks.append(args))
    monkeypatch.setattr(mirror.auto, "find_element", lambda *a, **kw: case == "no_exit")
    monkeypatch.setattr(mirror.auto, "sleep", lambda *_: None)
    monkeypatch.setattr(mirror.ocr, "run", read_header)
    run._try_expert_trial_pick(anchors, 1.)
    expected = case in ("noir", "red", "farm", "pure", "resume", "recipe", "healing")
    assert (name in advisor.owned_gifts[len(old):]) is expected
    assert advisor.trial_ledger["coin_power"] == 0
    assert "谷底之星" not in advisor.owned_gifts
    assert len(captures) == len(clicks) + int(case != "no_engine")
    assert len(clicks) <= len(selected)
    if expected:
        assert reads == [(497, 138)]
        assert advisor.trial_ledger["offense_level"] == (0 if pure else 2)
        assert clicks == anchors[:len(selected)]
        assert advisor.owned_gifts == names[:len(selected)] + [name]
    if case in ("known", "enhanced", "no_exit", "no_submit", "other_team", "not_hard", "no_badge"):
        assert not reads
    if case == "recipe":
        from module.expert.gift_routes import core_progress
        from tasks.mirror.fusion_preview import eligible_charge_shapes

        progress = core_progress(advisor.owned_gifts, noir=True, include_alternative=True)
        assert progress["第五类永动机"] == {"seen": False, "unseen": ["避雷针", "微型电线杆"]}
        assert not eligible_charge_shapes(advisor.owned_gifts)
    if case == "resume":
        from scripts.ops.mirror_recovery import _restore_history

        resumed = MirrorExpertAdvisor("charge", hard_mode=True, engine=Engine(), memory_path=tmp_path / "m2.json")
        assert _restore_history(resumed, dict(trial_ledger=advisor.trial_ledger, owned_gifts=advisor.owned_gifts))
        assert resumed.owned_gifts == advisor.owned_gifts
        resumed.reset()
        assert not resumed.owned_gifts


@pytest.mark.parametrize("case", ["rerun", "same", "no_match", "different", "bare_title", "story"])
def test_event_badge_needs_exact_name_in_local_gifts_and_second_frame(monkeypatch, case):
    from module.expert.game_kb import GameKB
    from tasks.mirror import in_shop
    from tasks.mirror.gift_badges import observed_badges

    name = "夹杂着噪音的对讲机"
    monkeypatch.setattr(in_shop, "_gift_names", lambda: frozenset())

    class DB:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, kind, text):
            return None if case == "no_match" else dict(kind=kind, name=name, id="1011" if case == "story" else "9233")

    monkeypatch.setattr(GameKB, "load", lambda: DB())
    first = Image.new("L", (2560, 1440), 0)
    selected = first if case == "same" else Image.new("L", first.size, 40)
    cards = [
        dict(gift_name=n, button=(286 + 529 * i, 591), trial_text=f"已持有\n获得E.G.O饰品\n{n}\n描述")
        for i, n in enumerate(("护腕", "简历", name, "谷底之星"))
    ]
    if case == "bare_title":
        cards[2]["trial_text"] = name
    seen = observed_badges(
        cards, [0, 1], ["谷底之星"], first, selected, lambda im: _header("员工证" if case == "different" else name)
    )
    assert seen == ([name] if case == "rerun" else [])
