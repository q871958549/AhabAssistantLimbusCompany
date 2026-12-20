from types import SimpleNamespace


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


def test_noir_policy():
    from module.expert.gift_routes import core_progress, keyword_order
    assert keyword_order(["震荡手环"], noir=True) == ("tremor", "charge")
    assert keyword_order(["震荡手环", "暴雨"], noir=True) == ("charge", "tremor")
    assert core_progress(["震荡手环"], noir=True)["暴雨"]["unseen"] == ["黏性淤浆"]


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
    names = ["仲春夜之梦2", "6号线！染污", "N公司新九人会", "4号线-第3区段", "号线：疯狂"]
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
    names[:] = ["6号线！染污", "N公司新九人会", "6号线！爱憎", "刁蛮的顾客", "6号线！回想"]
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
