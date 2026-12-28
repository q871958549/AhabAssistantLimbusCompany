from types import SimpleNamespace

import pytest


def push():
    return dict(mode="endless_15f", team=3, starlight_preset="full_3",
                formation_number=3, gift_systems=["charge", "tremor"])


def test_noir_managed_rotation():
    from scripts.ops import watchdog_mirror as wd
    from scripts.ops.mirror_teams import farm_after, push_matches
    from scripts.ops.run_mirror_cycle import _configure_mirror_team
    assert wd.RUNNER_ARGS[wd.RUNNER_ARGS.index('--team') + 1] == '3'
    assert [farm_after(n) for n in (1, 2, 3)] == [2, 1, 2]
    assert push_matches(push())
    for diff in (dict(team=2), dict(gift_systems=['bleed', 'charge']), dict(formation_number=2),
                 dict(mode='farm_hard'), dict(gift_systems=None)):
        assert not push_matches(push() | diff)
    base = SimpleNamespace(model_copy=lambda deep: SimpleNamespace())
    for num, mode in ((1, "farm_hard"), (3, "endless_15f")):
        plan = _configure_mirror_team(base, num, mode)
        assert plan.team_number == 3
        assert [plan.sinner_order.index(i)+1 for i in range(1, 8)] == [3, 1, 4, 6, 9, 7, 2]
        assert plan.skill_replacement_mode == 0


def test_dyehouse_noir_uses_verified_row_without_migrating_any_loadout(tmp_path, monkeypatch):
    from module.expert import team_data as td
    from scripts.ops import mirror_teams as teams
    from scripts.ops import run_mirror_cycle as cycle

    line = [3, 1, 4, 6, 9, 8, 2, 7, 10, 5, 11, 12]
    ids = "10117 10216 10315 10416 10501 10617 10717 10817 10917 11001 11101 11201".split()
    egos = [[None] * 5 for _ in ids]
    egos[1][2] = "20202"
    code = td.construct_team_code(ids, egos, line)
    selected = td.parse_team_code(code)
    monkeypatch.setattr(td, "load_roster", lambda *_: {"teams": {"team3": selected}})
    assert teams.use_dyehouse(None)
    assert not teams.use_dyehouse({"mode": "farm_hard"})
    assert teams.use_dyehouse({"noir_dyehouse": True})
    assert not teams.use_dyehouse({"noir_dyehouse": 1})
    base = SimpleNamespace(model_copy=lambda deep: SimpleNamespace())
    for n, mode in ((1, "farm_hard"), (3, "endless_15f")):
        plan = cycle._configure_mirror_team(base, n, mode, dyehouse=True)
        assert plan.team_number == 3
        assert [plan.sinner_order.index(i)+1 for i in range(1, 13)] == line
    assert cycle._configure_mirror_team(base, 2, "farm_hard", dyehouse=True).team_number == 2

    def reject_write(_):
        pytest.fail("never rewrite any Dyehouse loadout")

    assert teams.reorder_noir(code, selected, reject_write) == code
    assert teams.noir_frontline(selected, line)
    assert not teams.noir_frontline(selected, list(teams.NOIR_LINE))
    other = [*ids]
    other[7] = "10816"
    missing = [[None] * 5 for _ in ids]
    for raw in (td.construct_team_code(other, egos, line), td.construct_team_code(ids, missing, line),
                td.construct_team_code(ids, egos, teams.NOIR_PREVIOUS),
                td.construct_team_code(ids, egos, teams.NOIR_LINE)):
        assert teams.reorder_noir(raw, selected, reject_write) is None
        assert not cycle._try_capture_and_audit_team_code(
            3, display=":2", out_dir=tmp_path, required_order=line, migrate_noir=True,
            capturer=lambda **_: raw,
        )
    assert not list(tmp_path.iterdir())
    selected["identities"] = other
    assert not teams.use_dyehouse(None)


def test_noir_policy():
    from module.expert.gift_routes import core_progress, keyword_order
    assert keyword_order(["震荡手环"], noir=True) == ("tremor", "charge")
    assert keyword_order(["震荡手环", "暴雨"], noir=True) == ("charge", "tremor")
    assert core_progress(["震荡手环"], noir=True)["暴雨"]["unseen"] == ["黏性淤浆"]


def test_mao_faust_is_specific_to_the_verified_dyehouse_line(tmp_path, monkeypatch):
    from module.expert import team_data as td
    from scripts.ops import mirror_teams as teams
    from scripts.ops import run_mirror_cycle as cycle
    from scripts.ops.mirror_report import analyze

    ids = "10117 10212 10315 10416 10501 10617 10717 10817 10917 11001 11101 11201".split()
    egos = [[None]*5 for _ in ids]
    egos[1][2] = "20202"
    line = list(teams.NOIR_DYEHOUSE)
    code = td.construct_team_code(ids, egos, line)
    saved = td.parse_team_code(code)
    monkeypatch.setattr(td, "load_roster", lambda *_: {"teams": {"team3": saved}})
    assert teams.dyehouse_faust(None) == "10212"
    assert teams.dyehouse_faust({"noir_dyehouse": True}) == "10216"
    assert teams.dyehouse_faust({}) is None
    current = push() | {"noir_dyehouse": True, "noir_faust": "10212"}
    assert teams.dyehouse_faust(current) == "10212"
    assert analyze(current, [])["noir_faust"] == "10212"
    assert "noir_faust" not in analyze(push(), [])
    with pytest.raises(ValueError):
        teams.dyehouse_faust(current | {"noir_faust": "10215"})
    assert teams.noir_frontline(saved, line)
    assert teams.reorder_noir(code, saved, None) == code
    assert not cycle._try_capture_and_audit_team_code(
        3, display=":2", out_dir=tmp_path, required_order=line, required_faust="10216",
        migrate_noir=True, capturer=lambda **_: code)
    assert not list(tmp_path.iterdir())
    for patch in ({1: "10216"}, {1: "10215"}, {7: "10816"}, {6: "10701"}, {4: "10502"}):
        test_ids = [patch.get(i, x) for i, x in enumerate(ids)]
        other = td.construct_team_code(test_ids, egos, line)
        assert teams.reorder_noir(other, saved, lambda _: pytest.fail("must not write")) is None
    for index, changes in ((1, "10215"), (7, "10816")):
        changed = list(ids)
        changed[index] = changes
        assert not teams.noir_frontline(saved | {"identities": changed}, line)
    assert not teams.noir_frontline(saved | {"egos": [[None]*5 for _ in ids]}, line)
    assert not teams.noir_frontline(saved | {"deployment_order": list(teams.NOIR_LINE)}, list(teams.NOIR_LINE))


@pytest.mark.parametrize("case", [
    "farm", "full", "peer", "retry", "danger", "unread", "duplicate", "material", "mismatch",
    "preferred", "mixed", "old", "later", "threshold", "empty", "spent", "unknown",
])
def test_dyehouse_opening_avoids_pierce_only_when_verified(tmp_path, monkeypatch, case):
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops.mirror_decisions import DecisionLedger

    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    a = MirrorExpertAdvisor("charge", True, memory_path=tmp_path/"memo")
    a.noir_dyehouse = case != "old"
    a.secondary_archetype = "tremor"
    a.noir_push = case in ("peer", "retry", "danger", "full")
    a.dual_farm = not a.noir_push
    a.decision_ledger = DecisionLedger(tmp_path)
    names, weights = ["当贯", "当碎", "无法去爱", "自动", "无归属"], [0, -1, -5, -2, -1]
    left = 5 if a.noir_push else 3
    rewards = [[dict(slot=0, system="pierce", confidence=.945, owned=False)], [], [], [], []]
    if case in ("peer", "retry", "danger"):
        names, weights = ["当贯", "无归属", "无法去爱", "信仰", "自动"], [0, -1, -5, 0, -2]
    if case == "retry":
        a.pack_retries[1, "信仰"] = 1
    if case == "danger":
        a.watchdog.memory["pack_danger_overrides"] = {"信仰": 5}
    if case == "duplicate":
        names[1] = "当贯"
    if case == "material":
        rewards[0][0]["ingredient"] = "黏性淤浆"
    if case == "mixed":
        rewards[0].append(dict(slot=1, system="charge", confidence=.99, owned=False))
    if case == "preferred":
        weights[0] = 1
    if case == "empty":
        rewards = []
    if case == "spent":
        left = 2
    if case == "unknown":
        names[-1] = "unknown"

    def choose():
        return a.choose_theme_pack(
            2 if case == "later" else 1, True, names, weights, left,
            preferred_threshold=-1 if case == "threshold" else 0, pack_rewards=rewards,
            secondary_reward_system="burn" if case == "mismatch" else "tremor", opening_roll=case != "unread",
        )

    if case == "peer":
        assert choose() == (3, False)
    elif case in ("farm", "full"):
        assert choose() == (0, True)
        assert not a.current_pack_name and not a.confirmed_pack
        assert choose() == (0, False)
    else:
        assert choose() == (0, False)


def test_noir_receipts_and_refresh():
    from module.expert.gift_routes import refresh_order
    from scripts.ops.mirror_report import analyze
    assert refresh_order([], 3, "charge", noir=True) == ("tremor", "charge")
    shop = dict(entry=400, exit=400, returned=True, unconfirmed=0, fusion_prompts=[
        dict(method="system", recipe="暴雨"), dict(method="system", gift="第一类永动机")])
    data = analyze(push(), [dict(floor=9, shops=[shop], fallbacks=0)])
    assert data["core_gifts"]["暴雨"]["receipts"] == 0
    assert data["core_gifts"]["第一类永动机"]["receipts"] == 1
    assert "血雾" not in data["core_gifts"]


def test_noir_healing_requires_positive_hp_and_pressure():
    from module.expert.battle_receipts import rescue_threshold
    for floor, hp, bad, expected in [(7, [40], 3, 70), (8, [40], 0, 115), (10, [0, None], 4, 70),
                                    (11, [110, 113], 0, 115), (11, [109], 2, 115), (15, [110], 1, 70)]:
        assert rescue_threshold(floor, 70, hp, bad, noir=True) == expected
    assert rescue_threshold(12, 70, [110, 110], 2) == 70


def test_noir_power_preempts_missing_material(tmp_path):
    from module.expert.mirror_advisor import MirrorExpertAdvisor, noir_trial_penalty
    advisor = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path / "memo")
    advisor.secondary_archetype = "tremor"
    advisor.owned_gifts = ["震荡手环"]
    advisor.record_stage = lambda *a, **kw: None
    cards = [dict(gift_name="黏性淤浆", trial_text="追加的苦难\n硬币威力+1，攻击等级+3"),
             dict(gift_name="木工用长钉", trial_text="追加的苦难\n体力上限+10%")]
    assert advisor.choose_trial_gift_order(12, cards) == [1]
    effect = [dict(kind="offense_level", value=3)]
    assert noir_trial_penalty(effect, dict(coin_power=3)) > noir_trial_penalty(effect, {})
    assert noir_trial_penalty([dict(kind="coin_power", value=-1)], {}) == 0


def test_top_rows_require_consistent_anchor():
    from tasks.teams.team_formation import _verified_top_rows
    assert _verified_top_rows(["a", "b", "编队 #4", "编队 #5", "编队 #6"])[2] == "编队#4"
    for rows in ([], ["a", "a", "编队#4", "编队#5", "编队#6"], [f"编队#{i}" for i in range(7, 13)]):
        assert _verified_top_rows(rows) is None


def test_noir_order_changes_only_the_known_lineup():
    from module.expert.team_data import construct_team_code, parse_team_code
    from scripts.ops.mirror_teams import NOIR_LINE, NOIR_PREVIOUS, reorder_noir
    ids = "10117 10216 10315 10416 10514 10617 10717 10816 10917 11016 11115 11215".split()
    egos = [[None] * 5 for _ in ids]
    egos[1][2] = "20202"
    def team(line):
        return parse_team_code(construct_team_code(ids, egos, line))
    old, new = team(NOIR_PREVIOUS), team(NOIR_LINE)
    assert old != new and old["deployment_order"][7:] == new["deployment_order"][7:]
    for src, ref, allowed, expected_writes, success in [
        (old, old, True, 1, True), (old, old, False, 0, False),
        (new, new, True, 0, True), (new, old, True, 0, True),
        (old, new, True, 0, False), (team(range(1, 13)), old, True, 0, False),
        (old, old | {"identities": ids[::-1]}, True, 0, False),
        (old, old | {"egos": egos[::-1]}, True, 0, False),
    ]:
        seen = []
        def change(code):
            seen.append(code)
            return code
        got = reorder_noir(construct_team_code(ids, egos, src["deployment_order"]), ref, change if allowed else None)
        assert bool(got) == success
        if success:
            assert parse_team_code(got) == new
        assert len(seen) == expected_writes
    assert not reorder_noir(construct_team_code(ids, egos, NOIR_PREVIOUS), old, lambda _: construct_team_code(ids, egos, NOIR_PREVIOUS))
    assert not reorder_noir(construct_team_code(ids, egos, NOIR_PREVIOUS), old, lambda _: construct_team_code(ids[::-1], egos, NOIR_LINE))
    assert not reorder_noir(construct_team_code(ids, egos, NOIR_PREVIOUS), old, lambda _: None)


def test_managed_load_is_isolated_to_confirmed_noir_header(monkeypatch):
    from tasks.teams import team_formation as tf
    ready = []
    monkeypatch.setattr(tf, "_noir_header", lambda display: ready.pop(0))
    monkeypatch.setattr(tf, "sleep", lambda *_: None)
    called = []
    def write(code, *, isolated_display):
        called.append((code, isolated_display))
        return True
    monkeypatch.setattr(tf, "load_team_code_in_game", write)
    monkeypatch.setattr(tf, "capture_team_code_in_game", lambda **kwargs: "readback")
    for checks, result, count in [([False], None, 0), ([True, False], None, 0),
                                  ([True, True, False], None, 1), ([True] * 4, "readback", 1)]:
        ready[:] = checks
        called.clear()
        assert tf.change_noir_order("plan", display=":2") == result
        assert len(called) == count


def _noir_map(tmp_path, monkeypatch, previous, funds=1273, alive=12):
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops.mirror_decisions import DecisionLedger
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    adv = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path / "memo")
    adv.secondary_archetype = "tremor"
    adv.owned_gifts = ["第一类永动机", "第五类永动机", "暴雨"]
    adv.decision_ledger = DecisionLedger(tmp_path)
    adv.decision_ledger.record(previous, "route", path=["boss"], pack_funds=funds, map_alive=alive, enter_clicked=True)
    return adv


def test_noir_preserves_rerun_value_with_verified_budget(tmp_path, monkeypatch):
    # F9 had both reruns and three remaining rolls, but the base planner priced both rewards at zero.
    names = ["暴食重临", "时间杀人时间复刻", "破竹之势", "经验记忆", "WARP快车谋杀案复刻"]
    adv = _noir_map(tmp_path, monkeypatch, 8)
    adv.watchdog.memory["pack_danger_overrides"] = {names[1]: 24, names[4]: 8}
    def pick():
        return adv.choose_theme_pack(9, True, names, [-3, -5, -5, -5, -5], 3)
    assert pick() == (1, False)
    assert adv.decision_ledger.floors[9]["packs"][-1]["noir_goal"] == "怀表：Type E"
    assert adv.watchdog.memory["pack_danger_overrides"][names[1]] == 24
    adv.mass_revives[9, names[1]] = 300
    assert pick() != (1, False)
    adv.mass_revives.clear()
    adv.owned_gifts.append("怀表：Type E")
    assert pick() != (1, False)
    adv.owned_gifts.pop()
    adv.decision_ledger.floors[8]["routes"][-1]["enter_clicked"] = False
    assert pick() != (1, False)


def test_noir_high_floor_survival_and_priority_guards(tmp_path, monkeypatch):
    adv = _noir_map(tmp_path, monkeypatch, 13)
    assert adv._lookup_pack_base_danger("未收录测试包甲") is None
    names = ["仲春夜之梦2", "6号线！染污", "未收录测试包甲", "4号线-第3区段", "号线：疯狂"]
    def pick(weights=None):
        return adv.choose_theme_pack(14, True, names, weights or [-5]*5, 5)
    assert pick() == (0, False)
    assert pick([-99, -5, -5, -5, -5]) != (0, False)
    adv.watchdog.memory["extreme_battles"] = [dict(archetype="charge", floor=14, pack_name=names[0], outcome="defeat")]
    assert pick() != (0, False)
    adv.watchdog.memory["extreme_battles"] = []
    adv.secondary_archetype = "bleed"
    assert pick()[1]
    adv.secondary_archetype = "tremor"
    names[0] = "仲春夜之梦"
    assert pick()[1]
    names[:] = ["6号线！染污", "未收录测试包甲", "6号线！爱憎", "刁蛮的顾客", "6号线！回想"]
    assert adv.choose_theme_pack(14, True, names, [-5]*5, 0) == (1, False)


def test_noir_recipe_pair_planner():
    from module.expert.gift_routes import special_keyword, special_pairs
    servo = ["心脏反应模块", "义体关节伺服电机"]
    assert special_pairs(servo[:1]) == ()
    assert special_pairs(servo + ["永动伺服电机"]) == ()
    assert special_pairs(servo + ["血液结晶", "生物发电电池"]) == ("永动伺服电机", "过度充能电池")
    assert special_pairs(["蚀刻的指针", "银色的表壳", "锈蚀的指针", "褪色的表壳"]) == ("怀表：Type E", "怀表：Type Y")
    assert special_pairs(["银色的表壳", "蚀刻的指针"]) == ("怀表：Type L",)
    assert special_keyword("时间杀人时间复刻", []) == "tremor"
    assert special_keyword("时间杀人时间", []) is None
    assert special_keyword("WARP快车谋杀案复刻", servo + ["永动伺服电机"]) is None
    assert special_keyword("WARP快车谋杀案复刻", []) == "charge"


def test_noir_live_budget_and_price_basis(monkeypatch, tmp_path):
    from module.expert.noir_route import preboss_funds, route_reserve, special_materials

    a = _noir_map(tmp_path, monkeypatch, 9, funds=614)
    ledger = a.decision_ledger
    names = ["暴食重临", "时间杀人时间复刻", "破竹之势", "经验记忆", "WARP快车谋杀案复刻"]
    a.watchdog.memory["pack_danger_overrides"] = {names[1]: 24}
    assert a.choose_theme_pack(10, True, names, [-5]*5, 1) == (1, False)
    ledger.record(9, "boss_balance", balance=490, alive=12)
    assert preboss_funds(ledger, 10) == 490
    assert a.choose_theme_pack(10, True, names, [-5]*5, 1) != (1, False)
    ledger.record(9, "boss_balance", balance=1488, alive=12)
    assert preboss_funds(ledger, 10) == 1488
    assert a.choose_theme_pack(10, True, names, [-5]*5, 1) == (1, False)
    assert special_materials(9, (9, names[1]), ["银色的表壳"]) == {"tremor": {"锈蚀的指针"}}
    assert not special_materials(9, (8, names[1]), [])
    assert not special_materials(9, (9, names[1]), ["怀表：Type E"])
    assert route_reserve(8, (8, "教材"), a.owned_gifts) == 600
    assert not route_reserve(8, (8, names[1]), a.owned_gifts)
    assert not route_reserve(8, (8, "教材"), ["第一类永动机"])
    assert not route_reserve(10, (10, "教材"), a.owned_gifts)
    ledger.record(9, "boss_balance", balance=1488, alive=10)
    assert preboss_funds(ledger, 10) is None


def test_only_confirmed_boss_routes_train_package_risk(tmp_path, monkeypatch):
    a = _noir_map(tmp_path, monkeypatch, 12)
    ledger = a.decision_ledger
    a.current_pack_name = "N公司新九人会"
    a.confirmed_pack = 13, a.current_pack_name
    ledger.record(13, "route", direction=None, map_alive=12)
    report = dict(outcome="defeat", turns=4, turn_logs=[dict(unmitigated_bad_clashes=[1])])
    a.on_extreme_battle_finished(floor=13, summary=report)
    a.on_battle_finished(floor=13, pre_alive=12, post_alive=None, elapsed_sec=920,
                         async_coach=False, used_extreme_battle=True, unmitigated_bad_clashes=1)
    assert not a.watchdog.extra_pack_danger(a.current_pack_name)
    assert "pack_name" not in a.watchdog.memory["extreme_battles"][-1]
    ledger.record(13, "route", direction="M", path=["boss"], enter_clicked=True, map_alive=12)
    a.on_extreme_battle_finished(floor=13, summary=dict(report, outcome="victory"))
    a.on_battle_finished(floor=13, pre_alive=12, post_alive=None, elapsed_sec=398,
                         async_coach=False, used_extreme_battle=True, unmitigated_bad_clashes=1)
    assert a.watchdog.extra_pack_danger(a.current_pack_name) == 6
    assert a.watchdog.memory["extreme_battles"][-1]["pack_name"] == a.current_pack_name


def test_noir_deep_priorities_and_veto_reasons(tmp_path, monkeypatch):
    a = _noir_map(tmp_path, monkeypatch, 12)
    names = ["精灵童话", "即刻处刑时间", "身负重担者们", "3号线", "紫色编码"]
    assert a.choose_theme_pack(13, True, names, [-5]*5, 5) == (1, False)
    assert a.decision_ledger.floors[13]["packs"][-1].get("noir_goal") == "中指规矩"
    a.watchdog.memory["needs_shop_revive"] = True
    # 即刻处刑时间 has KB base_danger=13.0 so it stays safe without refreshing even when Noir vetoes its gift goal on revive.
    assert a.choose_theme_pack(13, True, names, [-5]*5, 5) == (1, False)
    last_pack = a.decision_ledger.floors[13]["packs"][-1]
    assert last_pack["noir_checks"]["即刻处刑时间"] == "revive"
    assert "noir_goal" not in last_pack
    names[1] = "血腥味"
    assert a.choose_theme_pack(13, True, names, [-5]*5, 5)[1]
    assert a.choose_theme_pack(15, True, names, [-5]*5, 5) == (0, False)


def test_noir_customer_ties_keep_verbatim_titles_and_do_not_override_a_score_lead(tmp_path, monkeypatch):
    from module.expert.noir_route import costly_final_pack
    from scripts.ops.mirror_decisions import compact_decisions

    a = _noir_map(tmp_path, monkeypatch, 14)
    names = ["寸蛮的顾客", "3号线", "RO号线", "3号线！终点站", "精灵童话"]
    penalties = {"习蛮的顾客": 12, "精灵童话": 15}
    a.watchdog.memory["pack_danger_overrides"] = penalties
    assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (0, False)
    # The ledger retains the last 12 pages. Save the first before the alias cases evict it.
    first = a.decision_ledger.floors[15]["packs"][0]["noir_scores"]
    penalties["寸蛮的顾客"] = 15
    for spelling in ("寸蛮的顾客", "习蛮的顾客", "刁蛮的顾客", "可蛮的顾客"):
        names[0] = spelling
        assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (4, False)
        page = compact_decisions(tmp_path)[-1]["last_pack"]
        scores = page["noir_scores"]
        assert page["alternatives"][0] == spelling
        assert scores[0]["history"] == scores[4]["history"] == 15
        assert scores[0]["total"] == scores[4]["total"] == scores[0]["base"] - 15
        assert scores[0]["costly"] and not scores[4]["costly"]
        assert a.choose_theme_pack(15, True, names[::-1], [-5]*5, 0) == (0, False)
        assert a.choose_theme_pack(15, True, names, [10, -5, -5, -5, -5], 0) == (0, False)
        assert not costly_final_pack(13, spelling)
    assert not costly_final_pack(15, "蛮的顾客")
    assert not costly_final_pack(15, "其他的顾客")
    assert penalties == {"习蛮的顾客": 12, "精灵童话": 15, "寸蛮的顾客": 15}
    assert first[0]["history"] == 12 and first[4]["history"] == 15


def test_noir_trial_pressure_is_bounded():
    from module.expert.mirror_advisor import noir_trial_penalty
    effects = [dict(kind="max_hp_pct", value=40), dict(kind="damage_dealt_pct", value=15)]
    baseline = noir_trial_penalty(effects, {})
    assert baseline < noir_trial_penalty(effects, dict(max_hp_pct=350, damage_dealt_pct=115)) <= baseline + 12
    assert noir_trial_penalty([dict(kind="damage_dealt_pct", value=-10)], {"max_hp_pct": 400}) == 0


def test_review_separates_route_attempts_from_gifts_and_hidden_fights(tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze
    book = DecisionLedger(tmp_path)
    book.record(10, "pack", candidate="时间杀人时间复刻", refresh=False, noir_goal="怀表：Type E",
                noir_checks={"时间杀人时间复刻": "keep"}, pack_funds=614)
    book.record(10, "pack_exit", title="时间杀人时间复刻", left_screen=True)
    book.record(10, "shop_open", amount=1400)
    book.record(10, "fusion_prompt", method="system", recipe="怀表：Type E", gift="摩擦残片")
    book.record(13, "node_guard", status="avoided")
    book.record(13, "node_guard", status="warning")
    rows = compact_decisions(tmp_path, all_floors=True)
    rpt = analyze(push(), rows)
    assert rpt["core_gifts"]["怀表：Type E"]["receipts"] == 0
    assert rpt["entry_checks"] == {"avoided": 1, "warning": 1}
    assert rpt["noir_offers"][0]["pack_funds"] == 614
    assert not rpt["core_gifts"]["怀表：Type E"]["seen"]


def test_balance_requires_named_boss_and_two_equal_ocr_reads(monkeypatch, tmp_path):
    from PIL import Image

    from module.expert.noir_route import preboss_funds
    from tasks.mirror import search_road
    a = _noir_map(tmp_path, monkeypatch, 9, funds=614)
    frame = Image.new("L", (2560, 1440))
    reads = iter([["1488"], ["488"], ["1488"], ["1488"]])
    monkeypatch.setattr(search_road.auto, "find_text_element", lambda *a, **kw: next(reads), raising=False)
    for expect in (614, 1488):
        search_road.record_settled_funds(a, 9, frame, 12)
        assert preboss_funds(a.decision_ledger, 10) == expect


def test_high_floor_resume_is_flagged_if_history_lost():
    from scripts.ops.mirror_report import analyze
    row = dict(push(), start_floor=11, trial_sources=[], recovery=None, advisor_source=None)
    assert analyze(row, [])["history_incomplete"] is True
    assert "history_incomplete" not in analyze(dict(row, advisor_source="run_20261221_135635"), [])
    assert "history_incomplete" not in analyze(dict(row, start_floor=1), [])


def test_f15_same_team_repeat_cost_beats_cross_floor_memory(tmp_path, monkeypatch):
    a = _noir_map(tmp_path, monkeypatch, 14)
    names = ["精灵童话", "3号线", "RO号线", "3号线！终点站", "寸蛮的顾客"]
    a.watchdog.memory["pack_danger_overrides"] = {"习蛮的顾客": 12, "精灵童话": 15}
    a.pack_retries[(15, "刁蛮的顾客")] = 1
    a.long_pack_floors.add((15, "刁蛮的顾客"))
    assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (0, False)
    assert a.choose_theme_pack(15, True, names, [-99, -5, -5, -5, -5], 0) == (4, False)
    a.pack_retries.clear()
    a.long_pack_floors.clear()
    a.pack_retries[(14, "刁蛮的顾客")] = 3
    assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (4, False)


def test_customer_misread_carries_only_the_same_final_floor_cost(tmp_path, monkeypatch):
    from module.expert.noir_route import final_cost

    adv = _noir_map(tmp_path, monkeypatch, 14)
    names = ["N公司新九人会", "可蛮的顾客", "绽放的绿林", "4号线-第3区段", "4号线-第4区段"]
    adv.watchdog.memory["pack_danger_overrides"] = {names[0]: 15, "寸蛮的顾客": 15}
    adv.pack_retries[15, "寸蛮的顾客"] = 1
    adv.long_pack_floors.add((15, "寸蛮的顾客"))
    assert adv.choose_theme_pack(15, True, names, [-5]*5, 0) == (2, False)
    page = adv.decision_ledger.floors[15]["packs"][-1]
    assert page["alternatives"] == names
    scores = page["noir_scores"]
    assert [s["timeout_cost"] for s in scores] == [0, 15.75, 0, 0, 0]
    assert scores[1]["costly"] and scores[1]["history"] == 15
    assert final_cost("可蛮的顾客", {(14, "寸蛮的顾客"): 1}, adv.long_pack_floors, 15, -71) == 0
    assert final_cost("可蛮的顾客", adv.pack_retries, set(), 15, -71) == 0
    assert final_cost("可蛮的顾客复刻", adv.pack_retries, adv.long_pack_floors, 15, -71) == 0
    assert final_cost("可蛮的顾客", adv.pack_retries, adv.long_pack_floors, 15, -110) == 0


def test_funded_rerun_with_two_charge_gifts_but_no_servo_proof(tmp_path, monkeypatch):
    a = _noir_map(tmp_path, monkeypatch, 5, funds=1024)
    a.owned_gifts = ["第一类永动机", "第五类永动机"]
    offers = ["异常地震带", "时间杀人时间复刻", "保存的信念", "WARP快车谋杀案复刻", "四大家族与欲念"]
    assert a.choose_theme_pack(6, True, offers, [-5]*5, 2) == (1, False)
    page = a.decision_ledger.floors[6]["packs"][-1]
    assert page["noir_goal"] == "怀表：Type E"
    a.decision_ledger.floors[5]["routes"][-1]["pack_funds"] = 300
    assert a.choose_theme_pack(6, True, offers, [-5]*5, 2) != (1, False)


def test_rerun_separates_unsafe_floor_budget_and_history(tmp_path, monkeypatch):
    from module.expert.noir_route import assess_offer
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    a = _noir_map(tmp_path, monkeypatch, 9, funds=71)
    warp, time = "WARP快车谋杀案复刻", "时间杀人时间复刻"
    names = ["时间杀人时间", warp, "经验记忆", "盛火时节", "号线"]
    a.choose_theme_pack(10, True, names, [-5]*5, 5)
    a.choose_theme_pack(10, True, names, [-5]*5, 4)
    report = analyze(push(), compact_decisions(tmp_path, all_floors=True))
    assert all(offer["noir_checks"][warp] == "unsafe_floor" for offer in report["noir_offers"])
    assert len([note for note in report["review"] if warp in note and "安全楼层" in note and "2 次" in note]) == 1
    assert not any("预算不足" in note for note in report["review"])
    a.decision_ledger.floors[9]["routes"][-1]["pack_funds"] = 3000
    a.proven_reruns.add((10, warp))
    a.choose_theme_pack(10, True, names, [-5]*5, 3)
    assert a.decision_ledger.floors[10]["packs"][-1]["noir_checks"][warp] == "unsafe_floor"

    for title, floor, owned, funds, risk, won, expected in (
        (warp, 9, [], 1200, 0, False, "no_clear"),
        (warp, 9, [], 1200, 0, True, "no_shield"),
        (warp, 9, ["第一类永动机"], 1200, 0, True, "eligible"),
        (time, 7, [], None, 0, False, "funds_unknown"),
        (time, 7, [], 48, 0, False, "funds_low"),
        (time, 7, ["第一类永动机","暴雨"], 600, 0, False, "eligible"),
        (time, 7, ["第一类永动机","暴雨"], 599, 0, False, "funds_low"),
        (time, 7, ["银色的表壳","锈蚀的指针"], 1234, 0, False, "pair_seen"),
        (time, 7, ["怀表：Type E"], 1234, 0, False, "core_seen"),
        (time, 7, [], 1234, 25, False, "history_risk"),
        ("仲春夜之梦2", 11, [], None, 3, False, "history_risk"),
        ("精灵童话", 11, [], None, 0, True, "final_only"),
        ("精灵童话", 15, [], None, 0, False, "eligible"),
        ("即刻处刑时间", 15, [], None, 0, False, "no_clear"),
        ("即刻处刑时间", 15, ["中指规矩"], None, 0, True, "core_seen"),
    ):
        goal, reason = assess_offer(floor, title, owned, funds, a._lookup_pack_rule(title), risk, proven=won)
        assert reason == expected and bool(goal) == (expected == "eligible")


def test_rerun_check_never_claims_that_a_vetoed_pack_was_skipped_or_a_gift_was_won(tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze

    name = "时间杀人时间复刻"
    book = DecisionLedger(tmp_path)
    book.record(7, "pack", candidate=name, refresh=False, noir_checks={name: "funds_low"}, pack_funds=48)
    book.record(7, "pack_exit", title=name, left_screen=True)
    book.record(7, "shop_open", amount=1653)
    book.record(7, "shop_close", amount=94)
    report = analyze(push(), compact_decisions(tmp_path))
    notes = [s for s in report["review"] if name in s]
    assert len(notes) == 1 and "专属加分" in notes[0] and "预算不足" in notes[0]
    assert "跳过" not in notes[0] and "获得" not in notes[0]
    assert report["core_gifts"]["怀表：Type E"]["receipts"] == 0


@pytest.mark.parametrize("funds,allowed", [(168, False), (599, False), (600, True), (609, True)])
def test_seventh_floor_watch_still_needs_the_actual_post_shop_balance(tmp_path, monkeypatch, funds, allowed):
    # F6 Electric Thunder ended at 168 after twelve charges. The sixth debit alone
    # crossed the budget (609 -> 525). The next F7 page had the watch rerun in lane 2.
    a = _noir_map(tmp_path, monkeypatch, 6, funds=funds)
    a.owned_gifts = ["第一类永动机", "暴雨"]
    cards = ["2号线", "时间杀人时间复刻", "肉斩骨断复刻", "无尽的游行", "梦之终焉"]
    a.watchdog.memory["pack_danger_overrides"] = {cards[1]: 24}
    choice = a.choose_theme_pack(7, True, cards, [-5, -5, -5, -2, -5], 5)
    page = a.decision_ledger.floors[7]["packs"][-1]
    assert page["noir_checks"][cards[1]] == ("keep" if allowed else "funds_low")
    if allowed:
        assert choice == (1, False) and page["noir_goal"] == "怀表：Type E"
    assert "怀表：Type E" not in a.owned_gifts


def _last_noir_win():
    return dict(coin_power=2, clash_power=2, final_power=1, base_power=1, offense_level=90,
                defense_level=94, max_hp_pct=887.5, damage_dealt_pct=197.5, damage_taken_pct=-25.,
                revive_count=0, unbreakable_count=0, boss_hp_pct=360)


@pytest.mark.parametrize("case", [
    "ok", "stronger", "first", "missing_gift", "weak", "reduction", "missing_key", "empty", "unknown",
    "not_paid", "other", "defeat", "no_victory", "mass", "retry", "timeout", "override", "revive", "bad_health",
    "not_push", "farm", "preferred", "different", "lost_count", "same_page", "duplicate", "fragment", "leader",
    "more_levels", "no_levels", "old_levels_missing", "bad_levels", "previous_low", "less_levels",
    "special", "not_tied", "item", "not_boss", "missing_route", "previous_revive", "better_power_worse_coin",
])
def test_noir_last_pack_preserves_a_comparable_paid_tie_only(tmp_path, monkeypatch, case):
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import analyze

    title = "绽放的绿林"
    a = _noir_map(tmp_path, monkeypatch, 14, alive=10 if case == "bad_health" else 12)
    a.noir_push = case != "not_push"
    a.dual_farm = case == "farm"
    a.trial_ledger = _last_noir_win()
    a.owned_gifts += ["震颤耦合", "中指规矩"]
    a.watchdog.memory["extreme_battles"] = [dict(floor=14 if case == "no_victory" else 15, pack_name=title,
                                                  archetype="charge", outcome="defeat" if case=="defeat" else "victory")]
    a.watchdog.memory["needs_shop_revive"] = case=="revive"
    a.watchdog.memory["pack_danger_overrides"] = {"精灵童话": 15}
    if case == "override":
        a.watchdog.memory["pack_danger_overrides"][title] = 15
    names = ["6号线！回想", "血腥味", "精灵童话", title, "3号线！终点站"]
    weights = [-5]*5
    if case == "stronger":
        a.trial_ledger.update(base_power=0, damage_taken_pct=-10)
    if case == "missing_gift":
        a.owned_gifts.remove("中指规矩")
    if case == "weak":
        a.trial_ledger["base_power"] += 1
    if case == "reduction":
        a.trial_ledger["damage_taken_pct"] = -30
    if case == "missing_key":
        a.trial_ledger.pop("offense_level")
    if case == "empty":
        a.trial_ledger.update({k:0 for k in a.trial_ledger})
    if case == "unknown":
        a.trial_ledger["final_power"] = float('nan')
    if case == "mass":
        a.mass_revives[15,title] = 900
    if case == "retry":
        a.pack_retries[15,title] = 1
    if case == "timeout":
        a.long_pack_floors.add((15,title))
    if case == "preferred":
        weights[1] = 6
    if case == "duplicate":
        names[1] = title
    if case == "fragment":
        names[3] = "绽放的绿"
    if case == "leader":
        names[1] = "地狱鸡"
    if case == "different":
        a.secondary_archetype = "bleed"
    if case == "special":
        a.watchdog.memory["pack_danger_overrides"].clear()
    if case == "not_tied":
        a.watchdog.memory["pack_danger_overrides"]["血腥味"] = 15
    if case == "not_boss":
        a.decision_ledger.floors[14]["routes"][-1]["path"] = ["shop"]
    if case == "missing_route":
        a.decision_ledger.floors.clear()
    if case == "previous_revive":
        a.decision_ledger.floors[14]["routes"][-1]["post_alive"] = 8
    if case == "better_power_worse_coin":
        a.trial_ledger.update(base_power=0, coin_power=3)
    left = 5 if case == "first" else 4
    if case != "first":
        a.decision_ledger.record(15, "pack", candidate="紫色编码", refresh=True, left=4 if case=="lost_count" else 5,
                                 alternatives=names if case=="same_page" else ["紫色编码", "5号线", "1号线", "2号线", "3号线"])
    for f in range(1, 15):
        if case == "no_levels" and f == 7:
            continue
        level = 2 if f <= 6 else 1
        if f == 7 and case == "more_levels":
            level = 2
        if f == 7 and case == "bad_levels":
            level = True
        if f == 6 and case == "less_levels":
            level = 1
        a.decision_ledger.record(f, "trial_levels", levels=[level, 2])
    source = "run_20261223_030049"
    ref = None if case=="not_paid" else (source, _last_noir_win(), 47 if case=="previous_low" else 48)
    if case=="old_levels_missing":
        ref = (source, _last_noir_win())
    monkeypatch.setattr(a.decision_ledger, "prior_noir_final", lambda name: ref if case != "other" else None, raising=False)
    rewards = [[], [dict(system="charge", owned=False)], [], [], []] if case == "item" else None
    choice = a.choose_theme_pack(15, True, names, weights, left, pack_rewards=rewards, secondary_reward_system="tremor")
    detail = a.decision_ledger.floors[15]["packs"][-1]
    if case in ("ok", "stronger", "less_levels"):
        assert choice == (3, False)
        assert detail["final_reference"] == source and detail["noir_scores"][3]["total"] == -71.
        assert detail["final_levels"] == [47 if case == "less_levels" else 48, 48]
        assert "duration_tiebreak" not in detail and "noir_goal" not in detail
        assert "绿林" in " ".join(analyze(push(), compact_decisions(tmp_path, all_floors=True))["review"])
    else:
        assert "final_reference" not in detail


@pytest.mark.parametrize("case", [
    "ok","stopped","failed","different","clock","debit","not_exit","retry","injured","earlier","incomplete",
    "broken_link","stale","unknown","other_team","no_boss","no_proof","bad_title","map_replay","changed",
])
def test_prior_noir_final_never_uses_only_a_memory_victory(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_credit as credit
    from scripts.ops import mirror_recovery as rc
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_state import write_json

    parent = tmp_path/"mirror_loop"
    source, target = parent/"run_20261223_030049", parent/"run_20261223_071501"
    ledger = DecisionLedger(source)
    for f in range(1,15):
        ledger.record(f, "trial_levels", levels=[2 if f<=6 else 1, 2])
    name = "绽放的绿林"
    ledger.record(15, "pack", candidate=name, refresh=False, left=0, alternatives=[name])
    ledger.record(15, "pack_exit", title=name if case!="bad_title" else "绿林", left_screen=case!="not_exit")
    ledger.record(15, "route", path=["boss" if case!="no_boss" else "shop"], map_alive=12, enter_clicked=True, direction="M")
    rosters = [dict(attempt=1,wave=i,first_turn=4*i-3,last_turn=4*i,first_visible=7,
                    last_visible=3 if i==3 and case=="injured" else 7) for i in (1,2,3)]
    fight = dict(floor=15,last_wave_turn=[3,3,12], verified_advances=11, attempt_advances=11,
                 battle_restarts=int(case=="retry"),last_restart_from=None, deadline_reached=False,
                 stalled=False,deadline_kind=None,last_advance_age_sec=12,elapsed_sec=900.,
                 hard_limit_remaining_sec=-1 if case=="clock" else 900.,wave_rosters=rosters)
    if case=="unknown":
        fight.pop("wave_rosters")
    if case=="stopped":
        fight["interrupted_by"]="cycle_timeout"
    if case=="map_replay":
        fight["map_replay"] = True
    summary = dict(push(),max_floor=15, outcome="completed",modules_before=50,modules_after=45,
                   entry_starlight=1116,trial_ledger=_last_noir_win(),battle_events=[fight],
                   owned_gifts=["第一类永动机","第五类永动机","暴雨","震颤耦合","中指规矩"],
                   floor_decisions=compact_decisions(source, all_floors=True))
    if case=="debit":
        summary["modules_after"]=50
    if case=="other_team":
        summary["formation_number"]=2
    if case=="different":
        summary["gift_systems"]=["charge","bleed"]
    if case=="failed":
        summary["outcome"]="timeout"
    if case=="broken_link":
        summary["battle_events"]=[fight,fight]
    if case=="incomplete":
        summary["owned_gifts"].pop()
    write_json(source/"cycle_summary.json",summary)
    if case=="earlier":
        write_json(parent/"run_20261223_050100"/"cycle_summary.json",dict(summary,outcome="hopeless_settled"))
    starts = iter([10., 20. if case == "changed" else 10., 10.])
    monkeypatch.setattr(rc, "current_game_start",lambda: None if case=="stale" else next(starts))
    monkeypatch.setattr(credit, "archived_push_clear", lambda *a: case!="no_proof")
    result = DecisionLedger(target).prior_noir_final(name)
    assert result == ((source.name, _last_noir_win(), 48) if case=="ok" else None)


@pytest.mark.parametrize("case", [
    "ok", "stale", "skipped", "first_seen", "reordered", "false_title", "missing", "retry", "risk",
    "timeout", "death", "bad_route", "revive", "weak", "preference", "farm", "other_team", "exit",
    "defeat", "incomplete", "bonus", "different_score", "invalid", "no_rewards", "unreadable",
])
def test_final_noir_last_roll_only_keeps_a_verified_repeat(tmp_path, monkeypatch, case):
    from module.expert import policy_gate

    a = _noir_map(tmp_path, monkeypatch, 14, alive=11 if case == "death" else 12)
    a.noir_push = case != "other_team"
    a.dual_farm = case == "farm"
    a.owned_gifts += ["震颤耦合", "中指规矩"]
    title = "紫色编码"
    monkeypatch.setattr(policy_gate, "_load_known_pack_names",
                        lambda: (set() if case == "false_title" else {title}, set()))
    a.watchdog.memory["pack_danger_overrides"] = {"精灵童话": 15, "可蛮的顾客": 15, "习蛮的顾客": 15}
    if case == "weak":
        a.owned_gifts.remove("第一类永动机")
    if case == "revive":
        a.watchdog.memory["needs_shop_revive"] = True
    if case == "retry":
        a.pack_retries[15, title] = 1
    if case == "timeout":
        a.final_event_timeouts.add(title)
    if case == "defeat":
        a.watchdog.memory["extreme_battles"] = [
            dict(floor=15, pack_name=title, archetype="charge", outcome="defeat")
        ]
    pages = [["身负重担者们", "3号线", "4号线", "5号线", "6号线"],
             ["永劫的咖锁", "4号线", "身负重担者们", "5号线", "6号线"],
             ["身负重担者们", "4号线", "2号线", "3号线", "6号线"],
             ["3号线！终点站", "6号线！染污", "精灵童话", title, "可蛮的顾客"]]
    for left, names in zip(range(5, 1, -1), pages):
        assert a.choose_theme_pack(15, True, names, [-5]*5, left, secondary_reward_system="tremor")[1]
    row = a.decision_ledger.floors[15]
    history = row["packs"]
    assert history[-1]["candidate"] == title
    names = [title, '6号线"回想', "Spiders The of The Ring Spiders:", "1号线：疯狂", "习蛮的顾客"]
    if case == "stale":
        history[-1]["left"] = 1
    if case == "skipped":
        history[1]["refresh"] = False
    if case == "first_seen":
        history[-1]["candidate"] = "精灵童话"
    if case == "reordered":
        names = list(reversed(pages[-1]))
    if case == "missing":
        history[0].pop("noir_scores")
    if case == "different_score":
        history[0]["noir_scores"][0]["total"] = -35.
    if case == "invalid":
        history[1]["noir_scores"] = [None]*5
    if case == "incomplete":
        history.pop(1)
    if case == "risk":
        a.watchdog.memory["pack_danger_overrides"][title] = 15
    if case == "exit":
        row["pack_exit"] = dict(left_screen=True)
    if case == "bad_route":
        a.decision_ledger.floors[14]["routes"][-1]["enter_clicked"] = False
    if case == "unreadable":
        names[0] = "长线战斗"
    weights = [-5]*5
    if case == "preference":
        weights[-1] = -8
    offers = [[] for _ in names]
    if case == "bonus":
        offers[2] = [dict(system="charge", owned=False)]
    choice = a.choose_theme_pack(15, True, names, weights, 1, secondary_reward_system="tremor",
                                 pack_rewards=None if case == "no_rewards" else offers)
    assert choice[1] is (case != "ok")
    assert bool(row["packs"][-1].get("held_repeat")) == (case == "ok")
    if case == "ok":
        assert choice[0] == 0 and a.current_pack_name == title


@pytest.mark.parametrize("title,avoid", [
    ("aasu Spiders Spiders: The lndex", True), ("The House of Spiders: The Index", True),
    ("Spiders The House of7 Spiders: The Index", True), ("Spiders The House of Spiders: The Ring", False),
    ("Spiders: The Middle", False), ("The Index", False), ("Spiders: The Index 2", False),
    ("Spiders: The Thumb Spiders: The Index", False),
])
def test_index_wipe_cost_is_bounded_and_preserves_raw_evidence(tmp_path, monkeypatch, title, avoid):
    a = _noir_map(tmp_path, monkeypatch, 14)
    a.noir_push = True
    a.watchdog.memory["pack_danger_overrides"] = {"精灵童话": 15}
    names = ["精灵童话", title, "拉曼却领之主", "无法成为血魔的人们", "5号线"]
    assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (0 if avoid else 1, False)
    last = a.decision_ledger.floors[15]["packs"][-1]
    assert last["alternatives"][1] == title
    score = last["noir_scores"][1]
    assert score.get("wipe_cost", 0) == (24 if avoid else 0)
    assert score["timeout_cost"] == 0 and score["history"] == 0
    assert a.choose_theme_pack(14, True, names, [-5]*5, 0) == (1, False)
    assert a.choose_theme_pack(15, True, names, [-5, 10, -5, -5, -5], 0) == (1, False)
    a.watchdog.memory["pack_danger_overrides"][title] = 32
    a.choose_theme_pack(15, True, names, [-5]*5, 0)
    assert a.decision_ledger.floors[15]["packs"][-1]["noir_scores"][1]["total"] == -103
    a.watchdog.memory["pack_danger_overrides"].pop(title)
    a.watchdog.memory["extreme_battles"] = [dict(floor=15, pack_name=title, archetype="charge", outcome="victory")]
    assert a.choose_theme_pack(15, True, names, [-5]*5, 0) == (1, False)


@pytest.mark.parametrize("case", ["ready", "farm", "revive", "defeat", "repeat", "unsafe", "missing"])
def test_dyehouse_midgame_fairy_checks_actual_gifts_and_recent_failures(tmp_path, monkeypatch, case):
    a = _noir_map(tmp_path, monkeypatch, 11)
    a.noir_push = a.noir_dyehouse = True
    a.dual_farm = case == "farm"
    a.owned_gifts = ["第五类永动机", "震颤耦合", "暴雨", "中指规矩"]
    cards = ["精灵童话", "可蛮的顾客", "插翅虎", "6号线！回想", "充满祝福的嘉年华"]
    a.watchdog.memory.update(pack_danger_overrides={cards[0]: 16 if case == "unsafe" else 15},
                             needs_shop_revive=case == "revive")
    if case == "defeat":
        a.watchdog.memory["extreme_battles"] = [dict(archetype="charge", floor=12, pack_name=cards[0], outcome="defeat")]
    if case == "repeat":
        a.owned_gifts.append("再来一杯！")
    if case == "missing":
        a.owned_gifts.remove("暴雨")
    pick = a.choose_theme_pack(12, True, cards, [-5]*5, 3, secondary_reward_system="tremor")
    page = a.decision_ledger.floors[12]["packs"][-1]
    assert (page.get("noir_goal") == "再来一杯！") == (case == "ready")
    if case == "ready":
        assert pick == (0, False)


@pytest.mark.parametrize("case", ["ready", "risk", "loss", "farm", "revive", "duplicate", "typo", "timeout"])
def test_stop_spending_rolls_on_verified_final_candidate(tmp_path, monkeypatch, case):
    a = _noir_map(tmp_path, monkeypatch, 14)
    a.noir_push = a.noir_dyehouse = True
    a.dual_farm = case == "farm"
    a.owned_gifts = ["第五类永动机", "震颤耦合", "暴雨", "中指规矩"]
    cards = ["号线-第4区段", "身负重担者们", "仲春夜之梦2", "充满祝福的嘉年华", "3号线！终点站"]
    a.watchdog.memory.update(pack_danger_overrides={cards[2]: 15, cards[1]: int(case == "risk")},
                             needs_shop_revive=case == "revive")
    if case == "loss":
        a.watchdog.memory["extreme_battles"] = [dict(archetype="charge", floor=15, pack_name=cards[1], outcome="defeat")]
    if case == "timeout":
        a.long_pack_floors.add((15, cards[1]))
    if case == "duplicate":
        cards[0] = cards[1]
    if case == "typo":
        cards[1] = "·血味"
    pick = a.choose_theme_pack(15, True, cards, [-5]*5, 3, secondary_reward_system="tremor")
    page = a.decision_ledger.floors[15]["packs"][-1]
    assert (page.get("held_safe") == cards[1]) == (case == "ready")
    if case == "ready":
        assert pick == (1, False)


def test_watch_budget_keeps_a_missing_charge_part_separate():
    from module.expert.noir_route import assess_offer, route_reserve
    gifts = ["暴雨", "震颤耦合", "第五类永动机", "物理屏蔽力场", "1B型八角螺栓"]
    rule = dict(min_safe_floor=1, max_safe_floor=11, lethal_unbreakable=False)
    def goal(v):
        return assess_offer(9, "时间杀人时间复刻", gifts, v, rule, 0, proven=False)
    assert route_reserve(8, (8, "异常地震带"), gifts) == 780
    assert goal(None)[1] == "funds_unknown" and goal(779)[1] == "funds_low"
    assert goal(780) == ("怀表：Type E", "eligible")
    gifts.remove("震颤耦合")
    assert goal(875)[1] == "funds_low"


@pytest.mark.parametrize("issue", ["ready", "missing_health", "unsafe", "short", "loss", "reserves", "held"])
def test_noir_watch_opportunity_before_fifth_engine(tmp_path, monkeypatch, issue):
    cards = ["自以为是的傲慢", "时间杀人时间复刻", "重新开园的拉·曼却领", "解放的暴怒", "漫溢的暴食"]
    a = _noir_map(tmp_path, monkeypatch, 5, funds=779 if issue == "short" else 875,
                  alive=11 if issue == "reserves" else 12)
    a.noir_push = a.noir_dyehouse = True
    a.owned_gifts = ["暴雨", "震颤耦合", "物理屏蔽力场", "1B型八角螺栓"]
    if issue != "missing_health":
        a.owned_gifts.append("解除限制的除颤仪")
    if issue == "held":
        a.owned_gifts.append("怀表：Type E")
    a.watchdog.memory["pack_danger_overrides"] = {cards[1]: 25 if issue == "unsafe" else 24}
    if issue == "loss":
        a.watchdog.memory["extreme_battles"] = [dict(archetype="charge", floor=6, pack_name=cards[1], outcome="defeat")]
    result = a.choose_theme_pack(6, True, cards, [-5]*5, 5, secondary_reward_system="tremor")
    page = a.decision_ledger.floors[6]["packs"][-1]
    assert (page.get("noir_goal") == "怀表：Type E") == (issue == "ready")
    if issue == "ready":
        assert result == (1, False)
