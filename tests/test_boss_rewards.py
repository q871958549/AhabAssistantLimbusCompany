"""A pack target, the paid shop and a displayed boss reward are independent evidence."""
from types import SimpleNamespace

import pytest
from PIL import Image


@pytest.mark.parametrize("issue", [
    "ok", "low", "other", "title", "empty", "dialog", "effect", "no_ocr", "shape", "duplicate", "wrong_pack", "backend",
])
def test_middle_requires_the_acquisition_caption_name_and_effect(issue):
    from module.expert.boss_rewards import identify_drop

    shot = Image.new("L", (2560, 1440) if issue != "shape" else (1920, 1080))
    words = {(147, 560): ("获得E.G.O饰品！",), (111, 381): ("中指规矩",), (107, 353): ("中指规矩",),
             (127, 441): ("确认",),
             (265, 888): ("打击基础技能的硬币威力+1，属于中指的人格改", "为硬币威力+2",
                          "友方单位受到攻击时，下回合使全体友方单位获", "得2层攻击等级提升（每回合最多3次）")}
    if issue == "title":
        words[147,560] = ("是否购买E.G.O饰品？",)
    if issue == "other":
        words[107,353] = ("中指",)
    if issue == "effect":
        words[265,888] = ("打击基础技能的硬币威力+1",)
    if issue == "duplicate":
        words[111,381] = ("中指规矩", "中指规矩")
    if issue == "dialog":
        words[127,441] = ("取消",)

    def read(crop):
        if issue == "backend":
            raise ArithmeticError("model")
        if issue == "no_ocr":
            raise RuntimeError("unavailable")
        if issue == "empty":
            return SimpleNamespace(txts=None, scores=None)
        lines = words[crop.shape]
        scores = [.99 for _ in lines]
        if issue == "low" and crop.shape == (111,381):
            scores[0] = .90
        return SimpleNamespace(txts=lines, scores=scores)

    name = identify_drop(shot, "其他" if issue == "wrong_pack" else "即刻处刑时间", read)
    assert name == ("中指规矩" if issue == "ok" else None)


@pytest.mark.parametrize("fault", [
    "ok", "delayed", "wrong_floor", "no_road", "no_entry", "missing", "stale", "repeated", "loss", "other",
    "exit", "missing_pick", "conflicting_pick", "reset", "not_managed", "record_error", "other_pack", "frame", "wrong_result", "no_source",
])
def test_boss_gift_does_not_follow_from_pack_or_click_alone(monkeypatch, tmp_path, fault):
    from module.expert import boss_rewards
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze

    advisor = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path/"memo")
    advisor.secondary_archetype = "tremor"
    advisor.dual_farm = fault == "not_managed"
    title = "即刻处刑时间"
    advisor.current_pack_name = title
    advisor.confirmed_pack = (12, title)
    ledger = DecisionLedger(tmp_path)
    advisor.decision_ledger = ledger
    if fault != "missing_pick":
        ledger.record(12, "pack", refresh=False, candidate=("其他" if fault == "conflicting_pick" else title),
                      noir_goal="中指规矩")
    ledger.record(12, "pack_exit", left_screen=fault != "exit", title=title)
    if fault != "no_road":
        ledger.record(12, "route", direction="M", path=["event" if fault == "other" else "boss"],
                      enter_clicked=fault != "no_entry", map_alive=12)
    shot = Image.new("L", (2560,1440))
    stages = []
    def record(stage, meta, screenshot=None):
        if stage == "mirror_boss_reward_f12":
            if fault == "record_error":
                raise OSError("full")
            stages.append((stage, meta))

    monkeypatch.setattr(advisor, "record_stage", record)
    def identify(frame, pack, *args):
        if fault == "frame" or frame is not shot or pack != title:
            return None
        return "其他" if fault == "wrong_result" else "中指规矩"

    monkeypatch.setattr(boss_rewards, "identify_drop", identify)
    status = "defeat" if fault == "loss" else "victory"
    if fault != "no_source":
        advisor.on_extreme_battle_finished(floor=12, summary=dict(outcome=status, turns=11, turn_logs=[]))
    advisor.on_battle_finished(floor=12, pre_alive=12, post_alive=None, elapsed_sec=255, async_coach=False,
                               used_extreme_battle=True, screenshot=shot if fault in ("ok", "record_error") else None)
    if fault == "other_pack":
        advisor.confirmed_pack = (12, "其他")
    if fault == "reset":
        advisor.reset()
    if fault == "stale":
        ledger.record(12, "route", direction="U", path=["shop"], enter_clicked=True, map_alive=12)
    if fault != "missing":
        advisor.observe_boss_reward(13 if fault == "wrong_floor" else 12, shot, final=True)
        if fault in ("wrong_floor", "repeated", "ok"):
            advisor.observe_boss_reward(12, shot, final=True)
    expected = fault in ("ok", "delayed", "repeated", "record_error")
    assert advisor.owned_gifts == (["中指规矩"] if expected else [])
    assert len(stages) == int(expected and fault != "record_error")
    rows = compact_decisions(tmp_path)
    report = analyze(dict(mode="endless_15f",team=3,formation_number=3,gift_systems=["charge","tremor"],
                          owned_gifts=advisor.owned_gifts), rows)
    assert report.get("boss_rewards", []) == ([dict(floor=12,pack=title,gift="中指规矩")] if expected else [])
    assert report["unconfirmed_debits"] is None and not rows[0]["shops"]


@pytest.mark.parametrize("fault", ["ok", "conflict", "route", "not_boss", "retired", "mismatch", "gift", "changed"])
def test_boss_reward_attribution_survives_once_in_linked_review(tmp_path, fault):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import _linked_evidence, analyze
    from scripts.ops.mirror_state import read_json, write_json

    book = DecisionLedger(tmp_path)
    pack = "即刻处刑时间"
    book.record(12, "pack", candidate=pack, refresh=False)
    book.record(12, "pack_exit", title="其他" if fault=="mismatch" else pack, left_screen=True)
    book.record(12, "route", direction="M", path=["event" if fault=="not_boss" else "boss"],
                enter_clicked=fault!="route")
    book.record(12, "boss_reward", pack=pack, gift="未知" if fault=="gift" else "中指规矩")
    if fault == "changed":
        data = read_json(book.path)
        data["floors"][0]["boss_reward"]["gift"] = "其他"
        write_json(book.path, data)
    rows = compact_decisions(tmp_path)
    params = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge","tremor"])
    prior = dict(analyze(params, rows), run="first")
    if fault == "retired":
        prior.pop("boss_rewards", None)
    current = dict(analyze(dict(params, owned_gifts=["中指规矩"]), rows if fault=="conflict" else []), run="last")
    linked = _linked_evidence([prior, current])
    assert linked.get("boss_rewards", []) == ([dict(run="first", floor=12, pack=pack, gift="中指规矩")]
                                              if fault in ("ok", "retired") else [])
    assert not linked["confirmed_debits"] and not any(linked["core_receipts"].values())


@pytest.mark.parametrize("issue", ["ok", "low", "unclear", "unrelated", "other_pack"])
def test_tiger_grant_is_not_proof_of_ammo_consumption(issue):
    from module.expert.boss_rewards import identify_drop

    shot = Image.new("RGB", (2560, 1440))
    name = "为了指挥官"
    words = {(147, 560): "获得E.G.O饰品！", (111, 381): name, (107, 353): name, (127, 441): "确认",
             (53, 524): "弹药的技能时，触发以下效果", (51, 536): "拼点胜利后命中时，若目标带有"}
    if issue == "unrelated":
        words[53, 524] = "充能的技能时，触发以下效果"
    if issue == "unclear":
        words[51, 536] = "拼点胜利"

    def read(crop):
        score = .90 if issue == "low" and crop.shape == (53, 524) else .99
        return SimpleNamespace(txts=(words[crop.shape],), scores=[score])

    value = identify_drop(shot, "即刻处刑时间" if issue == "other_pack" else "插翅虎", read)
    assert value == (name if issue == "ok" else None)
