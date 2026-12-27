"""A timed-out three-wave battle is evidence of time cost only, not a loss."""

from copy import deepcopy

import pytest

from module.expert.mirror_advisor import MirrorExpertAdvisor
from scripts.ops.mirror_decisions import DecisionLedger, recent_pack_history
from scripts.ops.mirror_endurance import continues_after_event
from scripts.ops.mirror_state import write_json


def _parts():
    def part(turn, seconds, remaining, before=None):
        expired = remaining == 0
        return dict(
            floor=15,
            last_wave_turn=turn,
            verified_advances=1,
            battle_restarts=0,
            attempt_advances=1,
            last_restart_from=None,
            last_advance_age_sec=15,
            elapsed_sec=seconds,
            hard_limit_remaining_sec=remaining,
            deadline_kind="hard_limit" if expired else None,
            deadline_reached=expired,
            stalled=expired,
            recent_wave_turns=[[1, 3, before[2] + 1], turn] if before else [turn],
            **(dict(after_battle_event=before, event_first_turn=[1, 3, before[2] + 1]) if before else {}),
        )

    return [
        part([1, 3, 5], 333.96, 1462.28),
        part([1, 3, 7], 195.37, 1263.17, [1, 3, 5]),
        part([3, 3, 23], 1263.98, 0, [1, 3, 7]),
    ]


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "short",
        "gap",
        "different",
        "retry",
        "running",
        "not_boss",
        "not_clicked",
        "unverified",
        "other_team",
        "not_absolute",
        "overrun",
        "partial",
        "changed",
        "cleared",
    ],
)
def test_multisegment_final_history_is_not_a_retry(tmp_path, case):
    root = tmp_path / "mirror_loop"
    current = root / "run_20261227_180000"
    prior = root / "run_20261223_125233"
    parts = _parts()
    if case == "short":
        parts[-1]["elapsed_sec"] = 400
    if case == "gap":
        parts[-1]["event_first_turn"] = [1, 3, 10]
    if case == "different":
        parts[0]["floor"] = 14
    if case == "retry":
        parts[-1].update(battle_restarts=1, last_restart_from=[1, 3, 10])
    if case == "unverified":
        parts[1]["verified_advances"] = 0
    if case == "not_absolute":
        parts[-1]["deadline_kind"] = "stage_timeout"
    if case == "overrun":
        parts[-1]["elapsed_sec"] = 1270
    if case == "partial":
        parts = parts[1:]
    if case == "changed":
        parts[0]["interrupted_by"] = "cycle_timeout"
    s = dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        gift_systems=["charge", "tremor"],
        max_floor=15,
        starlight_preset="full_3",
        battle_events=parts,
        outcome="running" if case == "running" else "stuck_battle_timeout",
    )
    title = "永劫的锁"

    def save(run, data):
        book = DecisionLedger(run)
        book.record(15, "pack", candidate=title, refresh=False)
        book.record(15, "pack_exit", title=title, left_screen=True)
        book.record(
            15,
            "route",
            direction="M",
            path=["shop"] if case == "not_boss" else ["boss"],
            enter_clicked=case != "not_clicked",
        )
        write_json(run / "cycle_summary.json", data)

    save(prior, s)
    if case == "cleared":
        save(root / "run_20261225_001000", dict(s, outcome="completed"))
    slow, limits = set(), set()
    _, retries = recent_pack_history(
        current, 2 if case == "other_team" else 3, long_pack_floors=limits, final_event_timeouts=slow
    )
    assert not limits
    assert retries == ({(15, title): 1} if case == "retry" else {})
    assert slow == ({"永劫的枷锁"} if case == "ok" else set())
    if case == "ok":
        assert continues_after_event(parts[1], parts[2])
        invalid = deepcopy(parts[2])
        invalid["deadline_reached"] = False
        assert not continues_after_event(parts[1], invalid)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "typo",
        "normal",
        "preferred",
        "red",
        "no_win",
        "lost",
        "better",
        "earlier",
        "different",
        "retry",
        "fresh_win",
        "empty",
        "farming",
        "duplicate",
        "unreadable",
    ],
)
def test_noir_forced_tie_uses_recent_same_team_victory_only(tmp_path, monkeypatch, case):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False)
    adv = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path / "memo")
    adv.secondary_archetype = "tremor"
    adv.noir_push = case != "farming"
    adv.final_event_timeouts = set() if case == "empty" else {"永劫的枷锁"}
    adv.decision_ledger = DecisionLedger(tmp_path)
    title = {"typo": "永劫的咖锁", "normal": "永劫的枷锁", "different": "永劫的锁复刻"}.get(case, "永劫的锁")
    other = "长线战斗" if case == "unreadable" else "绽放的绿林"
    names = [title, other, other if case == "duplicate" else "3号线", "4号线-第3区段", "5号线"]
    weights = [-5] * 5
    if case == "preferred":
        weights[0] = 10
    if case == "better":
        adv.watchdog.memory["pack_danger_overrides"] = {other: 15}
    if case == "retry":
        adv.pack_retries[15, other] = 1
    past = dict(
        pack_name=other,
        archetype="bleed" if case == "red" else "charge",
        floor=15,
        outcome="defeat" if case == "lost" else "victory",
    )
    adv.watchdog.memory["extreme_battles"] = [] if case == "no_win" else [past]
    if case == "fresh_win":
        adv.watchdog.memory["extreme_battles"].append(dict(past, pack_name=title))
    choice = adv.choose_theme_pack(15, True, names, weights, int(case == "earlier"))
    assert choice == (int(case in ("ok", "typo", "normal")), case == "earlier")
    page = adv.decision_ledger.floors[15]["packs"][-1]
    assert page.get("duration_tiebreak") == (title if case in ("ok", "typo", "normal") else None)
    assert page["alternatives"] == names
