import pytest
from PIL import Image

from scripts.ops import inspect_screen as scan


@pytest.mark.parametrize("issue", ["ok", "enemy", "unknown", "fraction", "weak", "extra", "turn", "conflict"])
def test_wave_crop_requires_agreement_with_live_header(monkeypatch, issue):
    frame = Image.new("RGB", (2560, 1440))
    def token(text, x, y):
        return dict(text=text, cx=x, cy=y, score=.99)
    header = [token("WAVE", 58, 75), token("TURN", 58, 144), token("2", 143, 145)]
    crop = [token("WAVE", 31, 32), token("1/1", 113, 32)]
    if issue == "enemy":
        header[0]["text"] = "ENEMY"
    if issue == "unknown":
        crop.clear()
    if issue == "fraction":
        crop[1]["text"] = "3/2"
    if issue == "weak":
        crop[1]["score"] = .89
    if issue == "extra":
        crop.append(token("1/2", 90, 44))
    if issue == "turn":
        header[2]["text"] = "?"
    if issue == "conflict":
        header.append(token("1/3", 130, 72))
    monkeypatch.setattr(scan, "_run_ocr_on_image", lambda *a, **kw: crop)
    assert scan._battle_wave(frame, header) == ("WAVE 1/1" if issue == "ok" else None)


@pytest.mark.parametrize("issue", [
    "ok", "enemy_first", "no_log", "wrong_log", "ambiguous", "stale", "not_final", "not_departed",
    "restart", "other_stage", "wrong_wave", "different_turn", "further", "enemy_only", "weak", "extra",
    "moved", "conflict", "process", "initial_conflict", "initial_label", "later", "slide", "slide_only",
    "slide_changed", "initial_turn", "wrong_time", "initial_wave", "missing_turn", "sixth", "sixth_changed",
])
def test_last_wave_recovery_requires_a_submitted_middle_turn_and_two_complete_headers(tmp_path, monkeypatch, issue):
    import time

    from scripts.ops import mirror_recovery as r
    from scripts.ops.mirror_state import write_json

    source = tmp_path / "run_20261222_052655"
    source.mkdir()
    marker = [2 if issue == "not_final" else 3, 3, 17]
    event = dict(floor=14, last_wave_turn=marker, deadline_kind="hard_limit", deadline_reached=True, stalled=True,
                 hard_limit_remaining_sec=0, battle_restarts=int(issue == "restart"), attempt_advances=6,
                 clash_observations=[dict(marker=marker, departed=True), dict(marker=None, departed=issue != "not_departed")])
    stop = time.time() - (2000 if issue == "later" else 120)
    progress = stop - (181 if issue == "stale" else 65)
    summary = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                   starlight_preset="full_3", outcome="stuck_battle_timeout", max_floor=14, modules_before=81,
                   interrupted_at=stop, entry_starlight=1277, battle_events=[event])
    heartbeat = dict(floor=14, scene="extreme_battle", started_at=stop - 1900, last_progress_at=progress,
                     detail="floor 14 turn_submit #20", battle=dict(last_wave_turn=marker, battle_restarts=0))
    write_json(source / "cycle_summary.json", summary)
    write_json(source / "last_progress.json", heartbeat)
    stamp = time.strftime("%H:%M:%S", time.localtime(progress - 4))
    line = f"[{stamp}][INFO] [ExtremeBattle F14 T20] cols=11 min_hp=290 bad=1 ego=0 def=0 dt=122.0s tier=extreme (wave=? game_turn=18)\n"
    if issue != "no_log":
        source.with_suffix(".log").write_text({"wrong_log": line.replace("turn=18", "turn=16"), "ambiguous": line * 2,
                                              "wrong_time": line.replace(stamp, "99:99:99"),
                                              "other_stage": line.replace("F14", "F13")}.get(issue, line))
    info = r.checkpoint(source, "endless_15f", 3, "full_3")
    start = stop - 2000
    starts = iter([start, start + (issue == "process")])
    monkeypatch.setattr(r, "current_game_start", lambda: next(starts))
    monkeypatch.setattr(r.time, "sleep", lambda _: None)
    screen = dict(source="live_display", display_alive=True, scene="battle", processes={"ops_runners": [], "limbus": [1]},
                  ocr_items=[], wave_hint=None, floor_hint=None)
    seen = []

    def capture(save_path, **kw):
        seen.append(save_path)
        sixth = issue.startswith("sixth")
        fraction = "2/3" if issue in ("wrong_wave", "conflict") else "3/3"
        turn = 20 if issue == "further" or (issue == "different_turn" and len(seen) == 2) else 19
        if issue == "sixth_changed" and len(seen) == 7:
            turn = 20
        label = "ENEMY" if issue == "enemy_only" or (issue == "enemy_first" and len(seen) == 1) else "WAVE"
        if sixth and 2 <= len(seen) <= 4:
            label = "ENEMY"
        tokens = [dict(text=text, cx=x, cy=y, score=.99) for text, x, y in (
            (label, 59, 74), ("2/12" if label == "ENEMY" else fraction, 143, 73), ("TURN", 57, 147), (str(turn), 143, 147))]
        if issue == "weak":
            tokens[1]["score"] = .89
        if issue == "moved":
            tokens[1]["cy"] = 144
        if issue == "extra":
            tokens.append(dict(tokens[1], text="2/3"))
        hud = ("ENEMY" if label == "ENEMY" else "WAVE " + ("3/3" if issue == "conflict" else fraction), turn)
        if ((issue.startswith("slide") and (len(seen) == 1 or issue == "slide_only"))
                or (sixth and len(seen) in (1, 5))):
            tokens = tokens[2:]
            if issue == "slide_changed":
                tokens[-1]["text"] = "20"
            hud = None
            monkeypatch.setattr(r, "_battle_hud", lambda _, **kw: ("SLIDE", turn) if kw else None)
        else:
            monkeypatch.setattr(r, "_battle_hud", lambda _, **kw: hud)
        return dict(screen, ocr_items=tokens, saved_path=str(save_path), image_size=[2560, 1440]), 0

    monkeypatch.setattr(r, "inspect_screen", capture)
    initial = dict(screen, wave_hint={"initial_conflict": "WAVE 2/3", "initial_label": "WAVE 3/3"}.get(issue))
    if issue != "missing_turn":
        initial["ocr_items"] = [dict(text="TURN", cx=59, cy=147, score=.99),
                                dict(text="20" if issue == "initial_turn" else "19", cx=141, cy=147, score=.99)]
    if issue == "initial_wave":
        initial["ocr_items"][:0] = [dict(text="WAVE", cx=59, cy=73), dict(text="2/3", cx=143, cy=74)]
    ok = issue in {"ok", "enemy_first", "initial_label", "slide", "sixth"}
    assert r.verify_surviving_battle(info, initial, tmp_path, ":2") is ok
    assert info["last_wave_turn"] == marker
    assert info.get("verified_hud") == (["WAVE 3/3", 19] if ok else None)
    if issue.startswith("sixth"):
        assert len(set(seen)) == 7
    elif issue in {"enemy_only", "slide_only"}:
        assert len(set(seen)) == 6
    elif ok:
        assert len(set(seen)) == (3 if issue in {"enemy_first", "slide"} else 2)


@pytest.mark.parametrize("weak", [False, True])
def test_bar_with_only_turn_is_never_a_wave(monkeypatch, tmp_path, weak):
    from scripts.ops import mirror_recovery as r

    path = tmp_path / "sliding.png"
    Image.new("RGB", (2560, 1440), "white").save(path)
    row = [dict(text="TURN", score=.99), dict(text="19", score=.89 if weak else .99)]
    monkeypatch.setattr(scan, "_run_ocr_on_image", lambda *a, **kw: row)
    assert r._battle_hud(path) is None
    assert r._battle_hud(path, allow_slide=True) == (None if weak else ("SLIDE", 19))
