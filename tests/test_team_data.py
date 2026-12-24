"""Offline unit tests for 560-bit team code codec, stats compilation, GameKB merge, and roster audit."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

from module.expert.game_kb import GameKB, build_game_kb
from module.expert.team_data import (
    add_owned_to_roster,
    analyze_team,
    construct_team_code,
    format_ego_stats_text,
    format_identity_stats_text,
    get_identity_notes,
    import_team_code_to_roster,
    load_roster,
    parse_team_code,
    save_roster,
    set_identity_notes,
    summarize_ego_stats,
    summarize_identity_stats,
)
from scripts.kb.roster import main as roster_cli_main
from tests.test_game_kb import _create_synthetic_lang_dir, _write_json


def _sample_identities() -> list[str]:
    return [f"1{i:02d}02" for i in range(1, 13)]


def _write_synthetic_stats(stats_dir: Path) -> Path:
    stats_dir.mkdir(parents=True, exist_ok=True)
    details_dir = stats_dir / "identities"
    details_dir.mkdir(parents=True, exist_ok=True)

    identities = {}
    for s in range(1, 13):
        iid = f"1{s:02d}02"
        # First 6 sinners form a Pride/Slash Poise frontline; bench #7 needs missing Wrath.
        identities[iid] = {
            "sinnerId": s,
            "name": f"Test Identity {s}",
            "rank": 3,
            "season": 6,
            "hp": {"base": 80, "level": 3.0},
            "defCorrection": 2,
            "breakSection": [50, 25],
            "speedList": [[2, 5], [3, 6], [3, 7], [4, 7]],
            "resists": {"slash": 0.5, "pierce": 1.0, "blunt": 2.0},
            "skillKeywordList": ["Poise"] if s <= 6 else ["Bleed"],
            "tags": ["Sword"],
            "mechTags": ["Crit"],
            "skillTypes": [
                {"id": f"{iid}01", "num": 3, "type": {"affinity": "pride", "tier": 1, "type": "slash"}},
                {"id": f"{iid}02", "num": 2, "type": {"affinity": "gloom", "tier": 2, "type": "slash"}},
                {"id": f"{iid}03", "num": 1, "type": {"affinity": "envy", "tier": 3, "type": "pierce"}},
            ],
            "defenseSkillTypes": [
                {"id": f"{iid}04", "type": {"affinity": "pride", "clashable": True, "type": "evade"}}
            ],
        }
        detail = {
            "skills": {
                f"{iid}01": {
                    "data": [
                        {
                            "uptie": 1,
                            "affinity": "pride",
                            "atkType": "slash",
                            "atkWeight": 1,
                            "baseValue": 3,
                            "coinValue": 2,
                            "coins": [{"type": "normal"}, {"type": "normal"}],
                            "levelCorrection": 2,
                        },
                        {"uptie": 3, "coinValue": 4},
                        {"uptie": 4, "desc": "Uptie 4 bonus"},
                    ]
                }
            },
            "combatPassives": [{"uptie": 2, "passives": [f"{iid}01"]}],
            "supportPassives": [{"uptie": 3, "passives": [f"{iid}21"]}],
            "passiveData": {
                f"{iid}01": {
                    "name": "Sharp Eye",
                    "condition": {"type": "res", "requirement": [{"type": "pride", "value": 3}]},
                },
                f"{iid}21": {
                    "name": "Bench Spark",
                    "condition": {
                        "type": "owned",
                        "requirement": [{"type": "wrath" if s == 7 else "pride", "value": 4}],
                    },
                },
            },
        }
        _write_json(details_dir / f"{iid}.json", detail)

    # Also add LCB Yi Sang 10101 for GameKB merge verification against synthetic lang_dir.
    identities["10101"] = {
        "sinnerId": 1,
        "name": "LCB Sinner",
        "rank": 1,
        "season": 0,
        "hp": {"base": 72, "level": 2.48},
        "defCorrection": -2,
        "breakSection": [65, 35, 15],
        "speedList": [[2, 5], [3, 6], [3, 7], [4, 8]],
        "resists": {"slash": 2.0, "pierce": 0.5, "blunt": 1.0},
        "skillKeywordList": ["Sinking"],
        "skillTypes": [
            {"id": "1010101", "num": 3, "type": {"affinity": "gloom", "tier": 1, "type": "slash"}},
            {"id": "1010102", "num": 2, "type": {"affinity": "sloth", "tier": 2, "type": "pierce"}},
            {"id": "1010103", "num": 1, "type": {"affinity": "envy", "tier": 3, "type": "blunt"}},
        ],
        "defenseSkillTypes": [{"id": "1010104", "type": {"affinity": "gloom", "type": "guard"}}],
    }

    egos = {
        "20101": {
            "sinnerId": 1,
            "name": "Crow's Eye View",
            "rank": "ZAYIN",
            "season": 0,
            "awakeningType": {"affinity": "sloth", "type": "pierce"},
            "cost": {"sloth": 3, "wrath": 1},
            "resists": {"wrath": 1.0, "sloth": 0.75},
            "statuses": ["Agility"],
        }
    }
    _write_json(stats_dir / "identities.json", identities)
    _write_json(stats_dir / "egos.json", egos)
    return stats_dir


def test_team_code_codec_round_trip_and_invalid() -> None:
    ids = _sample_identities()
    egos = [[f"2{i:02d}01", f"2{i:02d}03" if i % 2 else None, None, None, f"2{i:02d}05" if i == 1 else None] for i in range(1, 13)]
    order_12 = [2, 4, 7, 1, 6, 8, 9, 10, 3, 5, 11, 12]
    code_12 = construct_team_code(ids, egos, order_12)
    decoded = parse_team_code(code_12)
    assert decoded is not None
    assert decoded["identities"] == ids
    assert decoded["deployment_order"] == order_12
    assert decoded["egos"][0] == ["20101", "20103", None, None, "20105"]
    assert decoded["egos"][1] == ["20201", None, None, None, None]

    # Partial 8-sinner deployment order + default ZAYIN fill when ego_ids is omitted.
    order_8 = [2, 4, 7, 1, 3, 6, 5, 8]
    code_8 = construct_team_code(ids, None, order_8)
    decoded_8 = parse_team_code(code_8)
    assert decoded_8 is not None
    assert decoded_8["deployment_order"] == order_8
    assert all(slot[0] == f"2{i:02d}01" for i, slot in enumerate(decoded_8["egos"], start=1))

    assert parse_team_code("") is None
    assert parse_team_code("not-a-valid-team-code") is None


def test_summarize_identity_and_ego_stats(tmp_path: Path) -> None:
    stats_dir = _write_synthetic_stats(tmp_path / "stats")
    ident_raw = json.loads((stats_dir / "identities.json").read_text(encoding="utf-8"))["10102"]
    detail_raw = json.loads((stats_dir / "identities" / "10102.json").read_text(encoding="utf-8"))

    compiled = summarize_identity_stats("10102", ident_raw, detail_raw)
    assert compiled["sin_deck"] == {"pride": 3, "gloom": 2, "envy": 1}
    assert compiled["dmg_deck"] == {"slash": 5, "pierce": 1}
    assert compiled["skills"][0]["base_power"] == 3
    assert compiled["skills"][0]["coin_power"] == 4  # uptie 3 override merged with uptie 1 baseValue
    assert compiled["skills"][0]["coins"] == 2
    assert compiled["combat_passive_conditions"][0]["requirement"] == [{"sin": "pride", "value": 3}]

    text = format_identity_stats_text(compiled)
    assert "速度4-7" in text
    assert "傲慢×3" in text
    assert "S1×3(傲慢斩击 3+4×2)" in text

    ego_raw = json.loads((stats_dir / "egos.json").read_text(encoding="utf-8"))["20101"]
    ego_compiled = summarize_ego_stats("20101", ego_raw)
    assert ego_compiled["cost"] == {"sloth": 3, "wrath": 1}
    assert "消耗[怠惰×3 暴怒×1]" in format_ego_stats_text(ego_compiled)


def test_game_kb_combat_stats_enrichment_is_opt_in(tmp_path: Path) -> None:
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    stats_dir = _write_synthetic_stats(tmp_path / "stats")

    plain_db = tmp_path / "plain.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=plain_db)
    plain_kb = GameKB.load(plain_db)
    assert plain_kb is not None
    with plain_kb:
        assert plain_kb.get_stats("identity", "10101") is None

    rich_db = tmp_path / "rich.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=rich_db, stats_dir=stats_dir)
    rich_kb = GameKB.load(rich_db)
    assert rich_kb is not None
    with rich_kb:
        st = rich_kb.get_stats("identity", "10101")
        assert st is not None and st["speed_uptie4"] == [4, 8]
        ego_st = rich_kb.get_stats("ego", "20101")
        assert ego_st is not None and ego_st["rank"] == "ZAYIN"

        rec = rich_kb.get("identity", "10101")
        assert rec is not None
        assert "速度4-8" in rec["text"]
        assert "忧郁" in rec["keywords"]

        ego_rec = rich_kb.get("ego", "20101")
        assert ego_rec is not None and "ZAYIN" in ego_rec["text"]


def test_roster_import_and_team_audit_cli(tmp_path: Path, capsys) -> None:
    stats_dir = _write_synthetic_stats(tmp_path / "stats")
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    kb_path = tmp_path / "kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=kb_path, stats_dir=stats_dir)

    ids = _sample_identities()
    egos = [["20101", None, None, None, None] if i == 1 else [None, None, None, None, None] for i in range(1, 13)]
    # 8 sinners deployed (leaving 4 bench slots empty), frontline has 6 Poise/Blunt-weak units + EGO needing missing Wrath/Sloth.
    code = construct_team_code(ids, egos, [1, 2, 3, 4, 5, 6, 7, 8])
    roster_path = tmp_path / "roster.json"

    saved = import_team_code_to_roster("team1", code, roster_path=roster_path, notes="呼吸斩")
    assert len(saved["identities"]) == 12
    assert len(load_roster(roster_path)["owned_identities"]) == 12

    audit = analyze_team(ids, deployment_order=[1, 2, 3, 4, 5, 6, 7, 8], egos=egos, stats_dir=stats_dir)
    assert "Poise" in audit["tier4_gift_ready"]
    assert set(audit["ego_sin_deficits"]) == {"sloth", "wrath"}
    assert audit["weakness_overlaps"] == {"blunt": 6}
    assert len(audit["unassigned_sinners"]) == 4
    assert any(p["sinner"] == "希斯克利夫" and p["missing_sins"] == ["wrath"] for p in audit["unmet_support_passives"])

    rc = roster_cli_main(["--roster", str(roster_path), "--stats-dir", str(stats_dir), "--kb", str(kb_path), "analyze", "--team", "team1"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["deployed_count"] == 8

    assert roster_cli_main(["--roster", str(roster_path), "--kb", str(kb_path), "add-owned", "--ids", "10105,10210"]) == 0
    capsys.readouterr()
    assert roster_cli_main(["--roster", str(roster_path), "--kb", str(kb_path), "status"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["owned_identities"] == 14
    assert "team1" in status_out["teams"]


def test_find_copy_team_code_button_filters_modal_labels(monkeypatch) -> None:
    from types import SimpleNamespace

    import numpy as np

    import module.ocr as ocr_mod
    from tasks.teams import team_formation as tf

    fake_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    boxes_arr = np.array(
        [
            [[100, 100], [200, 100], [200, 140], [100, 140]],  # out-of-modal top-left edge
            [[900, 700], [1100, 700], [1100, 760], [900, 760]],  # forbidden Load button
            [[1200, 640], [1360, 640], [1360, 688], [1200, 688]],  # valid preferred Copy button
            [[1180, 790], [1380, 790], [1380, 840], [1180, 840]],  # forbidden Load (Chinese)
            [[1220, 960], [1346, 960], [1346, 1012], [1220, 1012]],  # Close button (× 关闭)
            [[1300, 900], [1500, 900], [1500, 960], [1300, 960]],  # forbidden Abandon
        ],
        dtype=np.float32,
    )
    fake_res = SimpleNamespace(
        txts=["复制", "加载编队码", "复制编队码", "载入编队码", "× 关闭", "放弃"],
        boxes=boxes_arr,
    )
    monkeypatch.setattr(ocr_mod.ocr, "run", lambda _img: fake_res)
    assert tf._find_copy_team_code_button(fake_frame) == (1280, 664)
    assert tf._find_close_team_code_button(fake_frame) == (1283, 986)

    bad_res = SimpleNamespace(
        txts=["加载编队码", "复制编队码", "放弃"],
        boxes=np.array(
            [
                [[900, 700], [1100, 700], [1100, 760], [900, 760]],
                [[1200, 640], [1360, 640], [1360, 688], [1200, 688]],
                [[1300, 900], [1500, 900], [1500, 960], [1300, 960]],
            ],
            dtype=np.float32,
        ),
    )
    monkeypatch.setattr(ocr_mod.ocr, "run", lambda _img: bad_res)
    assert tf._find_close_team_code_button(fake_frame) is None

    empty_copy_res = SimpleNamespace(
        txts=["加载编队码", "取消", "放弃"],
        boxes=np.array([[[900, 700], [1100, 700], [1100, 760], [900, 760]]] * 3, dtype=np.float32),
    )
    monkeypatch.setattr(ocr_mod.ocr, "run", lambda _img: empty_copy_res)
    assert tf._find_copy_team_code_button(fake_frame) is None


def test_capture_team_code_in_game_valid_stale_and_guarded(monkeypatch) -> None:
    from tasks.teams import team_formation as tf

    valid_code = construct_team_code(_sample_identities(), None, [1, 2, 3, 4, 5, 6])
    monkeypatch.setattr(tf, "sleep", lambda _s: None)

    # 1. Not on team screen -> zero clicks, returns None.
    clicks: list[str] = []
    monkeypatch.setattr(tf.auto, "find_element", lambda *a, **k: None)
    monkeypatch.setattr(tf.auto, "click_element", lambda n, **k: clicks.append(n) or True)
    assert tf.capture_team_code_in_game(display=":2", clipboard_reader=lambda _d: valid_code) is None
    assert clicks == []

    # 2. Valid capture flow: open modal -> click Copy -> validate 560-bit code -> close modal.
    modal_open = False
    mouse_clicks: list[tuple[int, int]] = []
    clip_val = ["stale-text"]

    def fake_find(name, **kw):
        if name == "teams/team_code_assets.png":
            return None if modal_open else (500, 500)
        return None

    def fake_click(name, **kw):
        nonlocal modal_open
        clicks.append(name)
        if name == "teams/team_code_assets.png":
            modal_open = True
            return True
        if name == "teams/team_code_cancel_button_assets.png":
            modal_open = False
            return True
        return False

    def fake_mouse(x, y, **kw):
        mouse_clicks.append((x, y))
        clip_val[0] = valid_code

    monkeypatch.setattr(tf.auto, "find_element", fake_find)
    monkeypatch.setattr(tf.auto, "click_element", fake_click)
    monkeypatch.setattr(tf.auto, "take_screenshot", lambda *a, **k: object())
    monkeypatch.setattr(tf.auto, "mouse_click", fake_mouse)

    got = tf.capture_team_code_in_game(
        display=":2",
        clipboard_reader=lambda _d: clip_val[0],
        copy_button_finder=lambda _shot: (1300, 730),
    )
    assert got == valid_code
    assert mouse_clicks == [(1300, 730)]
    assert modal_open is False
    assert "teams/team_code_cancel_button_assets.png" in clicks

    # 3. Stale clipboard (unchanged valid code) is rejected and modal closes via OCR Close button when cancel template misses.
    modal_open = False
    clicks.clear()
    mouse_clicks.clear()
    monkeypatch.setattr(tf, "_find_close_team_code_button", lambda _shot: (1283, 986))

    def fake_click_no_cancel(name, **kw):
        nonlocal modal_open
        clicks.append(name)
        if name == "teams/team_code_assets.png":
            modal_open = True
            return True
        return False

    def fake_mouse_close(x, y, **kw):
        nonlocal modal_open
        mouse_clicks.append((x, y))
        if (x, y) == (1283, 986):
            modal_open = False

    monkeypatch.setattr(tf.auto, "click_element", fake_click_no_cancel)
    monkeypatch.setattr(tf.auto, "mouse_click", fake_mouse_close)
    got_stale = tf.capture_team_code_in_game(
        display=":2",
        clipboard_reader=lambda _d: valid_code,
        copy_button_finder=lambda _shot: (1300, 730),
    )
    assert got_stale is None
    assert modal_open is False
    assert (1283, 986) in mouse_clicks


def test_run_mirror_cycle_auto_capture_writes_audit_and_survives_errors(tmp_path: Path, monkeypatch) -> None:
    from scripts.ops import run_mirror_cycle

    stats_dir = _write_synthetic_stats(tmp_path / "stats")
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    kb_path = tmp_path / "kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=kb_path, stats_dir=stats_dir)

    out_dir = tmp_path / "run_1"
    out_dir.mkdir()
    roster_path = tmp_path / "roster.json"
    monkeypatch.setattr(run_mirror_cycle, "ROOT", tmp_path)
    valid_code = construct_team_code(_sample_identities(), None, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])

    ok = run_mirror_cycle._try_capture_and_audit_team_code(
        1,
        display=":2",
        out_dir=out_dir,
        roster_path=roster_path,
        stats_dir=stats_dir,
        kb_path=kb_path,
        capturer=lambda display=":2": valid_code,
    )
    assert ok is True
    assert (out_dir / "team1_audit.json").is_file()
    assert (tmp_path / "logs" / "ops" / "team1_audit_latest.json").is_file()
    assert len(load_roster(roster_path)["teams"]["team1"]["identities"]) == 12

    # Failing capturer never raises and returns False.
    def boom(**_kw):
        raise RuntimeError("x11 error")

    assert run_mirror_cycle._try_capture_and_audit_team_code(1, display=":2", out_dir=out_dir, capturer=boom) is False


def test_capture_team_codes_helpers_and_flow(tmp_path: Path, monkeypatch) -> None:
    from module.automation import auto
    from module.config import cfg
    from module.expert import game_kb, team_data
    from module.game_and_screen import screen
    from scripts.ops import capture_team_codes as collector
    from tasks.base import back_init_menu as back_mod
    from tasks.daily import luxcavation as lux_mod
    from tasks.teams import team_formation as tf
    from utils.path_manager import path_manager

    assert collector._parse_team_specs("1-3,2,5") == [1, 2, 3, 5]
    assert collector._parse_team_specs("1-2, 40") == [1, 2, 40]
    for bad in ("", "abc", "0", "41", "5-2", "1,abc", "1-2-3"):
        assert collector._parse_team_specs(bad) == []

    starter_ids = [f"1{s:02d}01" for s in range(1, 13)]
    empty_code = construct_team_code(starter_ids, None, [])
    populated_code = construct_team_code(_sample_identities(), None, [1, 2, 3, 4, 5, 6])
    assert collector._is_default_empty_team(parse_team_code(empty_code)) is True
    assert collector._is_default_empty_team(parse_team_code(populated_code)) is False

    stats_dir = _write_synthetic_stats(tmp_path / "stats")
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    kb_path = tmp_path / "kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=kb_path, stats_dir=stats_dir)
    roster_path = tmp_path / "account_roster.json"

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(team_data, "DEFAULT_ROSTER_PATH", roster_path)
    monkeypatch.setattr(team_data, "DEFAULT_COMMUNITY_STATS_DIR", stats_dir)
    monkeypatch.setattr(game_kb, "DEFAULT_KB_PATH", kb_path)
    monkeypatch.setattr(
        collector,
        "inspect_screen",
        lambda **_kw: ({"display_alive": True, "scene": "lobby", "danger_flags": []}, 0),
    )

    events: list[str] = []
    team_screen = [False]
    orig_save_cfg = cfg._save_config
    monkeypatch.setattr(
        path_manager,
        "initialize_paths",
        lambda reset_eliminations=False: events.append(f"init_paths:{reset_eliminations}"),
    )
    monkeypatch.setattr(screen, "init_handle", lambda: events.append("init_handle") or 0)
    monkeypatch.setattr(
        auto,
        "input_handler",
        SimpleNamespace(prepare=lambda: events.append("prepare_input")),
    )
    monkeypatch.setattr(auto, "take_screenshot", lambda *a, **k: object())
    monkeypatch.setattr(
        auto,
        "find_element",
        lambda name, **_kw: (500, 500) if team_screen[0] and name == "teams/team_code_assets.png" else None,
    )

    def fake_exp(*, combat_count: int = 1):
        events.append(f"exp:{combat_count}")
        team_screen[0] = True
        return None

    monkeypatch.setattr(lux_mod, "EXP_luxcavation", fake_exp)
    monkeypatch.setattr(
        tf,
        "select_battle_team",
        lambda num: events.append(f"select:{num}") or True,
    )
    monkeypatch.setattr(
        tf,
        "capture_team_code_in_game",
        lambda display=":2": populated_code if events[-1] == "select:1" else empty_code,
    )
    monkeypatch.setattr(
        back_mod,
        "back_init_menu",
        lambda allow_restart=False: events.append(f"back:{allow_restart}") or True,
    )

    try:
        rc = collector.main(["--teams", "1-2", "--display", ":2"])
        assert cfg._save_config() is None
    finally:
        cfg._save_config = orig_save_cfg

    assert rc == 0
    assert events == [
        "init_paths:False",
        "init_handle",
        "prepare_input",
        "exp:1",
        "select:1",
        "select:2",
        "back:False",
    ]
    roster = load_roster(roster_path)
    assert list(roster["teams"].keys()) == ["team1"]
    assert (tmp_path / "logs" / "ops" / "team1_audit_latest.json").is_file()
    assert not (tmp_path / "logs" / "ops" / "team2_audit_latest.json").is_file()
    audit_all = json.loads((tmp_path / "logs" / "ops" / "team_audit_latest.json").read_text(encoding="utf-8"))
    assert audit_all["team1"]["ok"] is True
    assert audit_all["team2"] == {"ok": True, "empty": True, "team_number": 2, "in_game_name": ""}


def test_isolated_input_text_and_apply_slot_round_trip(tmp_path: Path, monkeypatch, capsys) -> None:
    import numpy as np

    import module.ocr as ocr_mod
    from module.automation import auto
    from module.automation.input_handlers import isolated_x11, linux_input
    from module.expert import game_kb, team_data
    from module.game_and_screen import screen
    from scripts.ops import capture_team_codes as collector
    from tasks.base import back_init_menu as back_mod
    from tasks.daily import luxcavation as lux_mod
    from tasks.teams import team_formation as tf
    from utils.path_manager import path_manager

    # 1. LinuxInput.input_text writes directly to isolated X11 clipboard and triggers Ctrl+V.
    handler = object.__new__(linux_input.LinuxInput)
    monkeypatch.setattr(handler, "_window_is_ready", lambda: True)
    hotkeys: list[tuple[str, ...]] = []
    fake_backend = SimpleNamespace(
        hotkey=lambda *k: hotkeys.append(k),
        typewrite=lambda _t: (_ for _ in ()).throw(AssertionError("should not typewrite on xclip ok")),
    )
    sub_calls: list[tuple[list[str], bytes, str]] = []
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: ":2")
    monkeypatch.setattr(isolated_x11, "get_isolated_x11_backend", lambda _d: fake_backend)
    monkeypatch.setattr(linux_input.shutil, "which", lambda cmd: "/usr/bin/xclip" if cmd == "xclip" else None)
    monkeypatch.setattr(linux_input.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        linux_input.subprocess,
        "run",
        lambda cmd, **kw: sub_calls.append((cmd, kw["input"], kw["env"]["DISPLAY"])) or SimpleNamespace(returncode=0),
    )
    handler.input_text("ABC_CODE")
    assert sub_calls == [(["xclip", "-i", "-selection", "clipboard"], b"ABC_CODE", ":2")]
    assert hotkeys == [("ctrl", "v")]

    # 2. OCR modal finders locate Load and Confirm buttons cleanly on ndarray OCR results.
    fake_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    load_res = SimpleNamespace(
        txts=["复制编队码", "载入编队码", "× 关闭"],
        boxes=np.array(
            [
                [[1200, 640], [1360, 640], [1360, 688], [1200, 688]],
                [[1200, 790], [1360, 790], [1360, 840], [1200, 840]],
                [[1220, 960], [1346, 960], [1346, 1012], [1220, 1012]],
            ],
            dtype=np.float32,
        ),
    )
    monkeypatch.setattr(ocr_mod.ocr, "run", lambda _img: load_res)
    assert tf._find_load_team_code_button(fake_frame) == (1280, 815)

    confirm_res = SimpleNamespace(
        txts=["取消", "确认", "放弃"],
        boxes=np.array(
            [
                [[950, 900], [1150, 900], [1150, 960], [950, 960]],
                [[1350, 900], [1550, 900], [1550, 960], [1350, 960]],
                [[1650, 900], [1850, 900], [1850, 960], [1650, 960]],
            ],
            dtype=np.float32,
        ),
    )
    monkeypatch.setattr(ocr_mod.ocr, "run", lambda _img: confirm_res)
    assert tf._find_confirm_team_code_button(fake_frame) == (1450, 930)

    # 3. Hard guard: --apply-slot 1 must be rejected immediately without touching game.
    code = construct_team_code(_sample_identities(), None, [7, 6, 2, 12, 10, 3])
    rc_guard = collector.main(["--apply-slot", "1", "--code", code])
    assert rc_guard == 1
    assert "拒绝写入 1 号编队" in capsys.readouterr().err

    # 4. --apply-slot 2 succeeds on matching round-trip capture and fails (rc=5) on mismatch.
    stats_dir = _write_synthetic_stats(tmp_path / "stats")
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    kb_path = tmp_path / "kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=kb_path, stats_dir=stats_dir)
    roster_path = tmp_path / "account_roster.json"

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(team_data, "DEFAULT_ROSTER_PATH", roster_path)
    monkeypatch.setattr(team_data, "DEFAULT_COMMUNITY_STATS_DIR", stats_dir)
    monkeypatch.setattr(game_kb, "DEFAULT_KB_PATH", kb_path)
    monkeypatch.setattr(
        collector,
        "inspect_screen",
        lambda **_kw: ({"display_alive": True, "scene": "lobby", "danger_flags": []}, 0),
    )
    monkeypatch.setattr(path_manager, "initialize_paths", lambda reset_eliminations=False: None)
    monkeypatch.setattr(screen, "init_handle", lambda: 0)
    monkeypatch.setattr(auto, "input_handler", SimpleNamespace(prepare=lambda: None))
    monkeypatch.setattr(auto, "take_screenshot", lambda *a, **k: object())
    team_screen = [False]
    monkeypatch.setattr(
        auto,
        "find_element",
        lambda name, **_kw: (500, 500) if team_screen[0] and name == "teams/team_code_assets.png" else None,
    )
    monkeypatch.setattr(lux_mod, "EXP_luxcavation", lambda *, combat_count=1: team_screen.__setitem__(0, True))
    monkeypatch.setattr(tf, "select_battle_team", lambda slot: slot == 2)
    monkeypatch.setattr(tf, "load_team_code_in_game", lambda c: c == code)
    monkeypatch.setattr(tf, "capture_team_code_in_game", lambda display=":2": code)
    monkeypatch.setattr(back_mod, "back_init_menu", lambda allow_restart=False: True)

    assert collector.main(["--apply-slot", "2", "--code", code, "--display", ":2"]) == 0
    assert (tmp_path / "logs" / "ops" / "team2_audit_latest.json").is_file()
    assert load_roster(roster_path)["teams"]["team2"]["team_code"] == code

    bad_code = construct_team_code(_sample_identities(), None, [1, 2, 3, 4, 5, 6])
    monkeypatch.setattr(tf, "capture_team_code_in_game", lambda display=":2": bad_code)
    assert collector.main(["--apply-slot", "2", "--code", code, "--display", ":2"]) == 5


def test_import_team_code_preserves_identity_notes_and_unknown_keys(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    seed = {
        "owned_identities": ["10212"],
        "owned_egos": [],
        "teams": {},
        "identity_notes": {"10212": {"uptie": 4, "note": "x"}},
        "custom_meta": {"a": 1},
    }
    roster_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    code = construct_team_code(_sample_identities(), None, [1, 2, 3, 4, 5, 6])
    import_team_code_to_roster("team1", code, roster_path=roster_path)

    saved = json.loads(roster_path.read_text(encoding="utf-8"))
    assert saved["identity_notes"] == {"10212": {"uptie": 4, "note": "x"}}
    assert saved["custom_meta"] == {"a": 1}
    assert "team1" in saved["teams"]


def test_add_owned_preserves_identity_notes(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    seed = {
        "owned_identities": ["10212"],
        "owned_egos": [],
        "teams": {},
        "identity_notes": {"10212": {"uptie": 4, "note": "x"}},
        "custom_meta": {"a": 1},
    }
    roster_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    add_owned_to_roster(["10999"], roster_path=roster_path)

    saved = json.loads(roster_path.read_text(encoding="utf-8"))
    assert "10999" in saved["owned_identities"]
    assert saved["identity_notes"] == {"10212": {"uptie": 4, "note": "x"}}
    assert saved["custom_meta"] == {"a": 1}


def test_load_save_roundtrip_is_lossless(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    original = {
        "owned_identities": ["10101", "10212"],
        "owned_egos": ["20101", "20202"],
        "teams": {"team1": {"team_code": "ABC", "notes": "n"}},
        "identity_notes": {"10212": {"level": 65, "uptie": 4, "note": "核实"}},
        "custom_meta": {"schema": 2, "flags": ["keep"]},
    }
    roster_path.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")

    save_roster(load_roster(roster_path), roster_path)

    assert json.loads(roster_path.read_text(encoding="utf-8")) == original


def test_save_roster_guards_dropped_keys(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    seed = {
        "owned_identities": ["10212"],
        "owned_egos": [],
        "teams": {},
        "identity_notes": {"10212": {"level": 65, "uptie": 4, "note": "keep"}},
        "extra_flag": True,
    }
    roster_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    save_roster({"owned_identities": [], "owned_egos": [], "teams": {}}, roster_path)

    saved = json.loads(roster_path.read_text(encoding="utf-8"))
    assert saved["identity_notes"] == {"10212": {"level": 65, "uptie": 4, "note": "keep"}}
    assert saved["extra_flag"] is True


def test_save_roster_rotates_backups(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    roster_path.write_text(json.dumps({"owned_identities": [], "owned_egos": [], "teams": {}}), encoding="utf-8")

    for i in range(5):
        save_roster(
            {"owned_identities": [f"10{i:03d}"], "owned_egos": [], "teams": {}, "identity_notes": {}},
            roster_path,
            keep_backups=3,
        )

    backup_dir = tmp_path / "roster_backups"
    backups = sorted(backup_dir.glob("account_roster.*.json"))
    assert len(backups) == 3


def test_set_identity_notes_merges_fields(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    seed = {
        "owned_identities": ["10212"],
        "owned_egos": [],
        "teams": {},
        "identity_notes": {"10212": {"uptie": 4, "note": "原有备注"}},
    }
    roster_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    updated = set_identity_notes(
        {"10212": {"level": 65, "uptie": 4}},
        roster_path=roster_path,
        verified_at="2026-12-24T22:00+08:00",
    )

    assert updated["10212"] == {
        "uptie": 4,
        "note": "原有备注",
        "level": 65,
        "verified_at": "2026-12-24T22:00+08:00",
    }
    assert get_identity_notes(roster_path)["10212"] == updated["10212"]


def test_concurrent_add_owned_no_lost_update(tmp_path: Path) -> None:
    roster_path = tmp_path / "account_roster.json"
    seed = {
        "owned_identities": [],
        "owned_egos": [],
        "teams": {},
        "identity_notes": {"10212": {"uptie": 4, "note": "stay"}},
    }
    roster_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def worker(prefix: str) -> None:
        try:
            barrier.wait(timeout=10)
            for i in range(10):
                add_owned_to_roster([f"{prefix}{i:02d}"], roster_path=roster_path)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion below
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("101",))
    t2 = threading.Thread(target=worker, args=("102",))
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)

    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    roster = load_roster(roster_path)
    expected = {f"101{i:02d}" for i in range(10)} | {f"102{i:02d}" for i in range(10)}
    assert expected.issubset(set(roster["owned_identities"]))
    assert roster["identity_notes"] == {"10212": {"uptie": 4, "note": "stay"}}
