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
        assert [plan.sinner_order.index(i)+1 for i in range(1, 8)] == [4, 3, 6, 1, 9, 7, 2]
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
