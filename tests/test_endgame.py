"""F15 two-wave customer pack. Never infer a death, a heal or a target from a click."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_last_wave_has_earlier_care_and_limited_preemption():
    from module.expert.endgame import wave_care

    # F15 T14 was down to 114 HP without a red clash, T15 already down to 53.
    assert wave_care(15, "1/2", "14", [303, 114, 208, 291], 70, 0) == (145, False)
    assert wave_care(15, "2/2", "16", [51, 53, 290, 311], 190, 3) == (190, True)
    for wave, turn in (("1/2", "4"), ("", "14"), ("2/2", ""), ("0/2", "14")):
        assert wave_care(15, wave, turn, [114, 300], 70, 1) == (70, False)
    assert wave_care(14, "2/2", "16", [36, 170], 70, 2) == (70, False)
    assert wave_care(15, "2/2", "16", [None, 0], 70, 2) == (70, False)


def test_only_same_owner_and_two_distinct_confirmed_red_turns_suppress():
    from module.expert.endgame import ClashMemory

    mem = ClashMemory()
    card = dict(loaded=True, title="障眼把戏", recheck="绝对劣势", badge_gone=True)
    mem.move("1/2", {})
    for t in ("1", "1", "2"):
        mem.observe(10., t, card if t != "2" else dict(card, recheck="unknown"))
    assert not mem.avoid(10.)
    mem.move("1/2", {10.: 20.})
    mem.observe(20., "3", card)
    assert mem.avoid(20.) == ("障眼把戏",)
    assert not mem.avoid(10.)
    mem.move("2/2", {20.: 30.})
    assert not mem.avoid(30.)
    for t in ("4", "5"):
        mem.observe(30., t, dict(card, alternative_loaded=True))
    assert not mem.avoid(30.)


def test_verified_losing_card_is_not_probed_as_an_alternative(monkeypatch):
    from module.expert import extreme_battle as eb

    wheel = np.zeros((1440, 2560, 3), np.uint8)
    raw = SimpleNamespace(txts=["障眼把戏", "迫近之日"], scores=[.99, .99],
                          boxes=[[(x-42, 130), (x+42, 130), (x+42, 160), (x-42, 160)] for x in (1017, 1567)])
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda c: raw))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a, **kw: (True, "更多信息"))
    monkeypatch.setattr(eb.receipts, "lit_title", lambda *a: True)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: "侵蚀概率 0%")
    diag = {"avoid_titles": ("障眼把戏",)}
    result = eb._inspect_ego_wheel_once(wheel, preferred_keywords=eb._CLASH_BREAK_EGO_KEYWORDS,
                                        require_preferred_match=True, diag_out=diag)
    assert result[0] == (1807, 420) and not diag["clash_alternative"]


@pytest.mark.parametrize("case", ["good", "moved", "changed", "bad", "stale"])
def test_read_unknown_once_more_without_authorizing_from_an_unstable_label(monkeypatch, case):
    from module.expert import extreme_battle as eb

    initial = np.zeros((720, 1280, 3), np.uint8)
    frames = iter([initial if case == "stale" else initial.copy(), initial.copy()])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s: ("2/2", "16" if f is initial or case!="moved" else "17"))
    monkeypatch.setattr(eb, "_selection_buttons", lambda *a: True)
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda *a: True)
    monkeypatch.setattr(eb.receipts, "different_skill", lambda *a: case=="changed")
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    labels = iter(["绝对劣势", "绝对劣势" if case != "bad" else "unknown"])
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: next(labels))
    result = eb._recover_unreadable_clash(initial, .5, ("2/2", "16"), 1044.4, 1080.)
    assert result == ("绝对劣势" if case == "good" else None)


def test_same_fight_retry_needs_a_new_wave_or_verified_progress():
    from module.expert.endgame import retry_progress

    assert retry_progress([], None)
    assert not retry_progress([[1, 2, 12]], (1, 2, 10))
    assert not retry_progress([[1, 2, 12]], (1, 2, 12))
    assert not retry_progress([[1, 2, 12]], (2, 3, 16))
    assert not retry_progress([[1, 2, 12]], None)
    assert not retry_progress([[1, 2, 12]], (1, 2, 15))  # time alone cannot justify an extra retry
    assert not retry_progress([[1, 2, 12], [1, 2, 15]], (1, 2, 16))
    assert retry_progress([[1, 2, 12], [1, 2, 15]], (2, 2, 14))
    assert not retry_progress([[1, 2, 12], [1, 2, 15], [2, 2, 14]], (2, 2, 18))


@pytest.mark.parametrize("fault", ["ok", "different", "old", "credited", "missing", "altered", "new-run"])
def test_same_battle_joins_only_observed_progress(tmp_path, fault):
    from scripts.ops.mirror_endurance import previous_segment
    from scripts.ops.mirror_state import write_json

    one, two = [tmp_path / "mirror_loop" / ("run_20261222_" + stamp) for stamp in ("061041", "065951")]
    common = dict(entry_starlight=1277, mode="endless_15f", team=3, formation_number=3,
                  starlight_preset="full_3", gift_systems=["charge", "tremor"], modules_before=81)
    saved = dict(common, outcome="stuck_battle_timeout", max_floor=15, interrupted_at=200.,
                 modules_after=76 if fault=="credited" else None)
    write_json(one/"cycle_summary.json", saved)
    write_json(one/"last_progress.json", dict(started_at=100., last_progress_at=185., floor=15))
    receipt = dict(source=one.name, mode="endless_15f", team=3, preset="full_3", entry_starlight=1277,
                   started_at=100., last_progress_at=185., floor=15, modules_before=81, resumed_scene="battle",
                   interrupted_at=199. if fault=="old" else 200., confirmed_at=210.)
    summary = dict(common, start_floor=15, recovery=receipt, advisor_source=one.name, opening_cost=0)
    if fault == "different":
        summary.update(entry_starlight=1278)
    if fault == "new-run":
        write_json(two.parent/"run_20261222_065739"/"cycle_summary.json", dict(common, outcome="completed"))
    if fault != "missing":
        write_json(two/"recovery.json", dict(receipt, confirmed_at=211. if fault=="altered" else 210.))
    assert previous_segment(two, summary) == (one if fault == "ok" else None)


def test_wave_stats_distinguish_retries_and_ignore_unlabelled_or_repeated_rows():
    from scripts.ops.mirror_endurance import wave_review

    first = dict(marker=[1,2,13], attempt=0, slots=7, hopeless=1, switched=0, fielded=6)
    next_turn = dict(first, marker=[2,2,14], slots=6, hopeless=3, min_hp=53,
                     clash_cards=[dict(loaded=True, recheck="unknown")])
    events = [dict(floor=14, clash_observations=[first]),
              dict(floor=15, battle_restarts=1, clash_observations=[first, dict(first, marker=None), first,
                                                                   dict(first, attempt=1)]),
              dict(floor=15, battle_restarts=0, clash_observations=[first, next_turn])]
    waves = wave_review(events)
    assert waves["1/2"]["slots"] == 14
    assert waves["2/2"]["unknown"] == 1
    assert waves["2/2"]["hopeless"] == 3
    assert waves["2/2"]["min_hp"] == 53


@pytest.mark.parametrize("owner", ["group", "self", "unknown", "moved"])
def test_group_lantern_precedes_other_wheels_only_if_owner_is_known(owner):
    from module.expert import extreme_battle as eb

    face = np.random.default_rng(1).integers(0, 255, (69, 68), dtype=np.uint8)
    ref = {720.: face}
    live = {1530.: face.copy() if owner != "moved" else 255-face}
    titles = {"group": ["迫近之日", "提灯"], "self": ["障眼把戏", "提灯"], "unknown": ["提灯"]}
    hint = {}
    eb._remember_group_lantern(hint, ref, 720., titles.get(owner, titles["group"]))
    ordered = eb._support_wheel_order({}, live, eb._HEAL_EGO_KEYWORDS, [882., 1530.], lantern=hint)
    assert (ordered[0] == 1530.) == (owner == "group")
    assert eb._support_wheel_order({}, live, eb._SP_EGO_KEYWORDS, [882., 1530.], lantern=hint)[0] == 882.


@pytest.mark.parametrize("issue", ["ok", "same_foe", "bad_wave", "bad_source", "unsafe", "stale", "defense", "no_offer"])
def test_cover_requires_native_preview_for_same_attack_and_an_unopposed_ally(issue):
    from module.expert.cover import cover_candidate, try_cover

    cols = [dict(is_portrait=True, col_idx=i, cx=x, owner_portrait_cx=x,
                 verdict="绝对劣势" if i==0 else "favorable") for i,x in enumerate([720.,882.,1044.])]
    states = [dict(hp=n, sp=35, active_row=1) for n in (51, 298, 40)]
    if issue == "bad_source":
        states[1]["hp"] = 119
    offer = cover_candidate(cols, states, {882.} if issue == "defense" else set())
    if issue in ("bad_source", "defense"):
        assert not offer
        return
    before = object()
    targets = [(1600, 400),(1790,400)]
    moves, calls = [], []
    def scan():
        return before if issue=="stale" else object()

    def probe(frame, point):
        if point == offer.source:
            return "均势" if issue == "no_offer" else "单方面攻击"
        if point == targets[1] and issue != "same_foe":
            return "other"
        return "patient-and-foe"

    def drag(start, target, check, verify):
        if not check() or not verify():
            return False
        calls.append(target)
        return True
    result = try_cover(offer, before, targets, capture=scan, same_board=lambda x: issue != "bad_wave",
                       move=moves.append, identify=probe, drag=drag,
                       dominant=lambda frame, foe: issue!="unsafe" and foe=="patient-and-foe")
    assert (result == "released") == (issue == "ok")
    assert calls == ([targets[0]] if issue=="ok" else [])


@pytest.mark.parametrize("bug", ["ok", "wrong", "partial", "modal", "short"])
def test_native_cover_panel_rejects_unreadable_prediction_or_enemy(bug):
    from module.expert.cover import preview_id

    lines = iter(["均势" if bug=="wrong" else "绝对劣势",
                  "技能效果 绝对劣势" + ("" if bug=="partial" else " 技能效果") + (" 确认" if bug=="modal" else ""),
                  "技能效果" + ("" if bug=="short" else " 远方袭来的斩击")])
    out = preview_id(np.zeros((1440, 2560, 3)), lambda _: next(lines), required="绝对劣势")
    assert bool(out) == (bug=="ok")


def _board(turn, count, *, wave=1, attempt=0):
    return dict(marker=[wave, 2, turn], slots=7, fielded=count, front_hp=[120] * count, attempt=attempt,
                departed=True)


@pytest.mark.parametrize("fault", ["ok", "turns", "bad_hp", "partial", "wrong_wave", "other_attempt", "header",
                                   "duplicate", "not_later", "multiple", "old", "gap", "mixed", "wrong_attempt"])
def test_same_wave_progress_needs_two_matching_boards(fault):
    from module.expert.endgame import retry_progress

    losses = [[1, 2, 12]]
    past = [_board(10, 4), _board(11, 3)]
    rows = [_board(10, 6), _board(11, 5)]
    mark = (1, 2, 15)
    if fault == "turns":
        rows = [_board(10, 4), _board(11, 3)]
    if fault == "bad_hp":
        rows[0]["front_hp"] = [None] * 6
    if fault == "partial":
        rows[1]["front_hp"].pop()
    if fault == "wrong_wave":
        past[0]["marker"] = [2, 2, 10]
    if fault == "other_attempt":
        rows[1]["attempt"] = 1
    if fault == "header":
        rows[0]["marker"] = None
    if fault == "duplicate":
        rows.append(_board(10, 1))
    if fault == "not_later":
        mark = (1, 2, 12)
    if fault == "multiple":
        losses.append([1, 2, 12])
    if fault == "old":
        past[0].pop("front_hp")
    if fault == "gap":
        rows[0]["marker"] = past[0]["marker"] = [1, 2, 8]
    if fault == "mixed":
        past[1]["fielded"] = 8
    if fault == "wrong_attempt":
        past[0]["attempt"] = True
    assert retry_progress(losses, mark, past, rows) == (fault == "ok")


def test_frontline_health_ignores_bonus_actions_and_rejects_unclear_bars():
    from module.expert.endgame import front_health

    cols = [dict(is_portrait=v) for v in (True, False, True, True)]
    states = [dict(hp=n) for n in (40, 310, 0, 256)]
    assert front_health(cols, states, 3) == [40, None, 256]
    assert front_health(cols, states, 4) is None
    assert front_health(cols, states, None) is None
    assert front_health(cols, states[:-1], 3) is None


def test_final_wave_tracks_hp_at_entry_and_two_turns_later_across_handoffs():
    from scripts.ops.mirror_endurance import wave_review

    entry = dict(_board(15, 7, wave=2), front_hp=[270, 50, 170, None, 61, 236, 98])
    later = _board(17, 3, wave=2)
    a = dict(floor=15, battle_restarts=1,
             clash_observations=[_board(14, 7), entry, dict(entry, attempt=1)])
    b = dict(floor=15, battle_restarts=0, clash_observations=[entry, later])
    data = wave_review([a,b])["2/2"]["frontline"]
    assert len(data) == 2 and data[0]["attempt"] == 1 and data[1]["attempt"] == 2
    assert data[0]["first_turn"] == 15 and data[0]["entry_hp"] == entry["front_hp"]
    assert "after_two_hp" not in data[0] and data[1]["after_two_hp"] == [120]*3
    assert "after_two_hp" not in wave_review([dict(b, clash_observations=[entry, _board(18, 3, wave=2)])])["2/2"]["frontline"][0]


@pytest.mark.parametrize("case", ["ok","low","one_digit","read_error","wrong_wave","other_turn","no_badge",
                                  "other_owner","adjusted","bad_mask","scaled","extra","unknown","stale","weak"])
def test_verify_critical_teens_requires_two_independent_reads(monkeypatch, case):
    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    fresh = frame.view() if case=="stale" else frame.copy()
    col = dict(col_idx=0, cx=720.1, is_portrait=True, bar_adjusted=case=="adjusted")
    marker = ("1/3" if case=="wrong_wave" else "3/3", "23")
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: fresh)
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (7,8) if case=="extra" else (7,7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1858, 1130))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f,s: ("3/3", "24") if f is fresh and case=="other_turn" else marker)
    monkeypatch.setattr(eb, "_portrait_samples", lambda *_: {720.1: frame})
    monkeypatch.setattr(eb, "_portrait_moves", lambda *_: {} if case=="other_owner" else {720.1:720.1})
    mask = np.zeros((52,63), np.uint8)
    monkeypatch.setattr(eb, "_paired_hp_digits", lambda *_: None if case=="no_badge" else mask)
    hp = 14 if case=="low" else 9 if case=="one_digit" else 10
    monkeypatch.setattr(eb, "_default_ocr_text", lambda f: "18" if case=="bad_mask" else str(hp))

    def raw(crop):
        if case=="read_error":
            raise RuntimeError("OCR unavailable")
        return SimpleNamespace(txts=("1O" if case=="unknown" else str(hp),), scores=(.85 if case=="weak" else .99,))

    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=raw))
    assert eb._confirm_hp_drop(frame, col, hp, .5 if case=="scaled" else 1., marker) == (case in ("ok","low"))


def test_middle_wave_needs_actual_front_bar_and_matched_plus_two_turn():
    from scripts.ops.mirror_endurance import wave_review

    def row(turn, n, attempt=0):
        return dict(_board(turn, n, attempt=attempt), marker=[2, 3, turn])

    first = row(6, 7)
    first.pop("front_hp")
    start = row(7, 7)
    end = row(9, 6)
    rows = [first, start, row(8, 6), end, dict(end, attempt=1)]
    data = wave_review([dict(floor=15, battle_restarts=1, clash_observations=rows)])["2/3"]["frontline"]
    assert data[0] == dict(first_turn=7, attempt=1, entry_hp=[120]*7, after_two_hp=[120]*6)
    assert data[1] == dict(first_turn=9, attempt=2, entry_hp=[120]*6)
    assert "frontline" not in wave_review([dict(floor=15, clash_observations=[first])])["2/3"]
    assert "frontline" not in wave_review([dict(floor=15, clash_observations=[_board(1, 7)])])["1/2"]


@pytest.mark.parametrize("state", ["refused", "retained", "unclear", "removed", None])
def test_guard_receipt_does_not_suppress_unconfirmed_ego(state):
    from module.expert.endgame import ClashMemory

    mem = ClashMemory()
    mem.move("1/3", {})
    action = dict(title="覆水难收", loaded=True, recheck="绝对劣势", badge_gone=True, guard_result=state,
                  defense_requested=state != "refused")
    for n in ("1", "2"):
        mem.observe(720.1, n, action)
    assert mem.avoid(720.1) == (("覆水难收",) if state == "removed" else ())
