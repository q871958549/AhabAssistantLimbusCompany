"""A failed count on the Noir roster must not clear a verified team."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from module.perception import noir_selection as select
from scripts.ops import mirror_noir_deployment as deployment
from scripts.ops import mirror_noir_opening as opening
from scripts.ops import mirror_recovery as r
from tasks.mirror.noir_lineup import NoirLineup


def test_held_verified_deployment_never_needs_lobby_navigation():
    profile = dict(noir_six=dict(state="verified"))
    assert deployment.hold(profile, "exception:RuntimeError", opening.ERROR)
    assert not deployment.hold(profile, "completed", "")
    assert not deployment.hold(profile, "exception:RuntimeError", "other")
    assert not deployment.hold({}, "exception:RuntimeError", opening.ERROR)


def labels():
    boxes = [(594, 501), (1122, 501), (1386, 501), (1916, 501), (857, 898), (1122, 898)]
    return [dict(text="SELECTED", score=0.99, cx=x, cy=y) for x, y in boxes] + [
        dict(text=text, score=0.96, cx=x, cy=y)
        for text, x, y in [
            ("参战人数", 2207, 1047),
            ("6/12", 2357, 1047),
            ("连续", 2295, 1129),
            ("开始战斗", 2290, 1177),
            ("重置选择", 2330, 959),
        ]
    ]


def glyph():
    a = np.zeros((1440, 2560), np.uint8)
    k = a[1025:1070, 2292:2311]
    k[:] = 190
    k[6:22, 6:] = 0
    k[28:39, 6:13] = 0
    return Image.fromarray(a)


@pytest.mark.parametrize(
    "case",
    [
        None,
        "missing",
        "literal_zero",
        "low",
        "moved",
        "wrong",
        "duplicate",
        "ready",
        "dialog",
        "link",
        "missing_count",
        "double",
    ],
)
def test_only_a_readable_six_with_matching_labels_can_resolve_an_empty_fraction(case):
    rows = labels()
    if case == "missing":
        rows.pop(0)
    if case == "literal_zero":
        rows[7]["text"] = "0/12"
    if case == "low":
        rows[7]["score"] = 0.73
    if case == "moved":
        rows[5]["cx"] += 42
    if case == "wrong":
        rows[1]["cx"] = 854
    if case == "duplicate":
        rows.append(rows[0])
    if case == "ready":
        rows[9]["text"] = "返回"
    if case == "dialog":
        rows.append(dict(text="确认", score=0.99, cx=1234, cy=876))
    if case == "link":
        rows.append(dict(text="CONNECTING", score=0.99, cx=1234, cy=876))
    if case == "missing_count":
        rows[7]["text"] = "/12"
    if case == "double":
        rows.append(rows[7])
    assert select.matches(rows) == (case is None)


def test_digit_six_needs_a_single_counter_in_lower_half():
    image = glyph()
    assert select.has_six(image)
    assert not select.has_six(image.resize((1280, 720)))
    assert not select.has_six(Image.new("L", image.size))
    zero = np.array(image)
    zero[1025:1070, 2292:2311] = 190
    zero[1031:1064, 2298:2305] = 0
    assert not select.has_six(Image.fromarray(zero))
    assert not select.has_six(image.transpose(Image.Transpose.FLIP_TOP_BOTTOM))


@pytest.mark.parametrize("case", [None, "not_six", "contradiction", "stale", "extra_slot", "zero"])
def test_noir_read_rereads_the_same_image_without_input(monkeypatch, case):
    from module import automation
    from tasks.teams import team_formation as teams

    frame = glyph() if case != "zero" else Image.new("L", (2560, 1440))
    fake = SimpleNamespace(check_stop=lambda: None, take_screenshot=lambda: frame, find_element=lambda p: (2400, 355))
    monkeypatch.setattr(automation, "auto", fake)
    slots = {0, 2, 3, 5, 7, 8}
    if case == "extra_slot":
        slots.add(1)
    monkeypatch.setattr(teams, "_find_selected_badges", lambda *_: list(slots))
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *args: slots)
    monkeypatch.setattr(teams, "read_battle_sinner_counts", lambda *_: (5 if case == "contradiction" else 0, 12))
    monkeypatch.setattr(select, "read_labels", lambda *_: labels() if case != "not_six" else [])
    m = SimpleNamespace(expert_advisor=None, sinner_team=list(range(12)))
    trial = NoirLineup(m, dict(state="verified"))
    if case == "stale":
        trial._last_frame = frame
    assert trial._read_frame() == ((slots, 6) if case is None else None)


@pytest.mark.parametrize("issue", [None, "wrong_order", "missing", "partial", "shift", "stale"])
def test_resume_never_reorders_a_verified_six(issue):
    m = SimpleNamespace(first_battle=True, shop=SimpleNamespace(), sinner_team=list(range(1, 13)))
    trial = NoirLineup(m, dict(state="verified", floor=6, selected=[1, 3, 4, 6, 8, 9]))
    m.noir_lineup = trial
    m.floor = 6
    m.expert_advisor = SimpleNamespace(confirmed_pack=(6, "电闪雷鸣"))
    info = dict(floor=6, confirmed_pack="电闪雷鸣", noir_deployment=dict(selected=[1, 3, 4, 6, 8, 9]))
    if issue == "wrong_order":
        trial.evidence["selected"] = [1, 2, 3, 4, 6, 8]
    ok = ({0, 2, 3, 5, 7, 8}, 6)
    frames = iter(
        [
            None if issue == "missing" else ok,
            (ok[0], None)
            if issue == "partial"
            else ({0, 1, 2, 3, 5, 7}, 6)
            if issue == "shift"
            else None
            if issue == "stale"
            else ok,
        ]
    )
    trial.read = lambda: next(frames)
    trial.select = lambda *_: pytest.fail("must never reselect")

    def resume():
        deployment.retain(m, info)
        trial.prepare(6, None)

    if issue:
        with pytest.raises((r.RecoveryDenied, RuntimeError)):
            resume()
    else:
        resume()
        assert not m.first_battle and m.shop.sinner_team == [3, 0, 1, 4, 0, 5, 0, 2, 6, 0, 0, 0]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "others",
        "timer",
        "different_game",
        "intervening",
        "files",
        "modal",
        "archive",
        "positions",
        "stale",
        "moved",
        "screen",
    ],
)
def test_check_landing_twice_without_issuing_inputs(tmp_path, monkeypatch, fault):
    src, out = tmp_path / "prior", tmp_path / "target"
    src.mkdir()
    out.mkdir()
    screen = dict(
        source="live_display",
        display_alive=True,
        display=":2",
        scene="unknown",
        image_size=[2560, 1440],
        danger_flags=[],
        ocr_items=labels(),
        processes=dict(ops_runners=[], limbus=[35]),
    )
    info = dict(
        mode="endless_15f",
        team=3,
        preset="full_3",
        interrupted_at=80.0,
        last_progress_at=76.0,
        noir_deployment=dict(files=[1], game=3.0),
    )
    monkeypatch.setattr(opening, "signature", lambda *_: [2] if fault == "files" else [1])
    monkeypatch.setattr(r, "checkpoint", lambda *_: {} if fault == "archive" else info)
    monkeypatch.setattr(deployment.time, "time", lambda: 1890 if fault == "timer" else 100.0)
    monkeypatch.setattr(deployment.managed_display, "matches", lambda d: d == ":2")
    monkeypatch.setattr(
        deployment.mirror_repair, "_files", lambda *_: [src, out] if fault != "intervening" else [src, tmp_path, out]
    )
    monkeypatch.setattr(r, "current_game_start", lambda: 5.0 if fault == "different_game" else 3.0)
    monkeypatch.setattr(deployment, "same_board", lambda *_: fault != "moved")
    captured = []

    def read(display, save_path, quiet):
        captured.append(save_path)
        glyph().save(save_path)
        sc = dict(screen, saved_path=str(save_path), ocr_items=labels())
        if len(captured) == 2:
            if fault == "others":
                sc["processes"] = dict(ops_runners=[89], limbus=[35])
            if fault == "modal":
                sc["danger_flags"] = ["has_abandon_button"]
            if fault == "positions":
                sc["ocr_items"][0]["cx"] += 75
            if fault == "screen":
                sc["scene"] = "lobby"
        return sc, 0

    monkeypatch.setattr(r, "inspect_screen", read)
    if fault == "stale":
        (out / "recover_deployment_2.png").touch()

    def attempt():
        return deployment.verify(src, info, screen, out, ":2", auto=SimpleNamespace(check_stop=lambda: None))

    if fault:
        with pytest.raises(r.RecoveryDenied):
            attempt()
        assert not (out / "recovery.json").exists()
    else:
        assert attempt() and len(captured) == 2
        assert r.read_json(out / "recovery.json")["resumed_scene"] == "deployment"
        glyph().save(out / "resume_before.png")
        monkeypatch.setattr(select, "read_labels", lambda *_: labels())
        deployment.recheck(src, out, info, ":2")
        with pytest.raises(r.RecoveryDenied):
            attempt()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "spent",
        "floor",
        "replay",
        "roster",
        "reversed",
        "unconfirmed",
        "battle",
        "map",
        "gifts",
        "ages",
        "wrong_team",
        "wrong_error",
    ],
)
def test_recorded_door_can_only_link_to_a_later_verified_deployment(tmp_path, monkeypatch, bad):
    from scripts.ops.mirror_state import write_json

    src = tmp_path / "run_20261230_084838"
    src.mkdir()
    h = dict(
        floor=6,
        scene="search_road",
        modules_before=62,
        started_at=101,
        last_progress_at=201,
        recent_transitions=[dict(scene="search_road")],
    )
    route = dict(
        direction="M", available={"M": "normal_battle"}, path=["normal_battle"], map_alive=12, enter_clicked=True
    )
    selected = [1, 3, 4, 6, 8, 9]
    row = dict(floor=6, last_route=route, shops=[])
    s = dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        starlight_preset="full_3",
        noir_dyehouse=True,
        noir_faust="10212",
        noir_six=dict(state="verified", floor=6, selected=selected),
        opening_cost=0,
        max_floor=6,
        start_floor=1,
        opening_bonus=[3] * 10,
        entry_starlight=1171,
        modules_before=62,
        modules_after=None,
        starlight_after=None,
        owned_gifts=["月之记忆"],
        trial_ledger=dict(offense_level=10),
        telemetry=dict(casualties=0, defeats=0),
        outcome="exception:RuntimeError",
        error_detail=opening.ERROR,
        gift_systems=["charge", "tremor"],
        floor_decisions=[row],
        battle_events=[
            dict(floor=6, exit_scene="mirror_map", battle_restarts=0, stalled=False, deadline_reached=False)
        ],
    )
    if bad == "spent":
        s["modules_after"] = 57
    if bad == "floor":
        s["max_floor"] = 7
    if bad == "roster":
        route["map_alive"] = 11
    if bad == "reversed":
        selected.reverse()
    if bad == "unconfirmed":
        route["enter_clicked"] = False
    if bad == "battle":
        s["battle_events"][-1]["stalled"] = True
    if bad == "map":
        h["scene"] = "battle"
    if bad == "gifts":
        s["owned_gifts"] = []
    if bad == "wrong_team":
        s["team"] = 2
    if bad == "wrong_error":
        s["error_detail"] = "other"
    write_json(src / "cycle_summary.json", s)
    write_json(src / "last_progress.json", h)
    write_json(src / "floor_decisions.json", dict(run=src.name))
    glyph().save(src / "unverified_after.png")
    monkeypatch.setattr(select, "read_labels", lambda *_: labels())
    monkeypatch.setattr(opening.mirror_decisions, "compact_decisions", lambda *_: [row])
    monkeypatch.setattr(r, "_selected_pack", lambda *_: "电闪雷鸣")
    monkeypatch.setattr(
        opening,
        "signature",
        lambda *_: [[i * 10**9, "hash"] for i in (100, 200, 202, 405 if bad == "ages" else 298, 299)],
    )
    if bad != "replay":
        monkeypatch.setattr(deployment, "_origin", lambda *_: 30.0)
    if bad:
        with pytest.raises(r.RecoveryDenied):
            r.checkpoint(src, "endless_15f", 3, "full_3")
    else:
        info = r.checkpoint(src, "endless_15f", 3, "full_3")
        assert info["attempt"] == 1 and info["floor"] == 6 and info["confirmed_pack"] == "电闪雷鸣"
        assert "repair" not in info and "noir_opening" not in info
