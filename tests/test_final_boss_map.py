"""A cycle cutoff can leave the squad on the final route rather than in the entrance."""
import os
import time

import numpy as np
import pytest
from PIL import Image

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_endurance import final_fights, previous_segment
from scripts.ops.mirror_state import read_json, write_json


def test_final_map_is_not_an_entrance(monkeypatch, tmp_path):
    from scripts.ops import mirror_boss_map

    calls = []
    monkeypatch.setattr(mirror_boss_map, "verify", lambda *args: calls.append(args))
    monkeypatch.setattr(recovery, "check_save", lambda *a, **kw: pytest.fail("tried to enter the save twice"))
    screen = dict(scene="mirror_map", floor_hint=15, ocr_items=[dict(text="正在探索第15层")])
    assert recovery.verify_in_place_menu(tmp_path, tmp_path, {}, screen, read_resources=None, display=":2")
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["ok", "no_denial", "changed_game", "another", "paid", "no_map", "active", "late",
                                    "wrong_team", "different_pack", "shop", "floor", "currency", "modal", "portrait",
                                    "node", "same_frame", "replaced", "unrelated", "receipt", "other_display", "menu"])
def test_final_map_requires_original_run_and_matching_live_frames(monkeypatch, tmp_path, fault):
    from scripts.ops import mirror_boss_map as m

    loop = tmp_path / "mirror_loop"
    src, deny, out = [loop / ("run_20261228_" + s) for s in ("153941", "191218", "195500")]
    src.mkdir(parents=True)
    out.mkdir()
    now = time.time()
    stamp = now - (8000 if fault == "late" else 2400)
    marker = [1, 1, 3]
    info = dict(mode="endless_15f", preset="full_3", team=3, floor=15, modules_before=66,
                entry_starlight=1146, attempt=1, last_scene="extreme_battle", last_wave_turn=marker,
                cycle_playback=True, confirmed_pack="去海边激蟹", source=src.name,
                started_at=stamp-12600, last_progress_at=stamp-44, interrupted_at=stamp)
    beat = dict(floor=15, scene="extreme_battle", started_at=info["started_at"], last_progress_at=stamp-44,
                modules_before=66, progress_seq=394, battle=dict(last_wave_turn=marker))
    row = dict(floor=15, shops=[dict(exit=1861, returned=fault != "shop", unattributed_delta=0)],
               last_route=dict(path=["boss"], enter_clicked=True, map_alive=12))
    saved = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                 starlight_preset="full_3", start_floor=0, max_floor=15, entry_starlight=1146, opening_cost=930,
                 noir_faust="10216" if fault == "wrong_team" else "10212", noir_dyehouse=True,
                 modules_before=66, modules_after=61 if fault == "paid" else None, outcome="timeout",
                 interrupted_at=stamp, last_map_starlight=316, floor_decisions=[row],
                 battle_events=[dict(floor=15, last_wave_turn=marker, interrupted_by="cycle_timeout")])
    write_json(src / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat)
    write_json(src / "cycle_summary.json", saved)
    before = src / "unverified_after.png"
    pixels = np.random.default_rng(6).integers(0, 255, (1440, 2560), dtype=np.uint8)
    Image.fromarray(pixels).save(before, compress_level=0)
    os.utime(before, (stamp+12,)*2)
    if fault == "no_map":
        before.unlink()
    if fault == "receipt":
        (src / "verified_reward.png").touch()
    if fault != "no_denial":
        write_json(deny / "cycle_summary.json", dict(mode="endless_15f", team=3, outcome="recovery_denied",
                   error_detail="无法核实同一困难镜牢存档" if fault != "unrelated" else "other", timestamp="stamp"))
        if fault == "another":
            (deny / "last_progress.json").touch()
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: dict(info))
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: stamp - (1 if fault == "changed_game" else 12800))
    monkeypatch.setattr(recovery.managed_display, "matches", lambda display: display == ":2")
    monkeypatch.setattr(m, "compact_decisions", lambda p: [row])
    monkeypatch.setattr(m, "_counters", lambda *args: None)
    def page():
        fields = [("正在探索第15层", 293, 211), ("去·海·边·激·蟹", 172, 269),
                  ("316", 2066, 94), ("1861", 2248, 94)]
        return dict(source="live_display", display_alive=True, display=":2", scene="mirror_map", floor_hint=15,
                    image_size=[2560, 1440], danger_flags=[], processes=dict(ops_runners=[], limbus=[dict(pid=7)]),
                    ocr_items=[dict(text=t, cx=x, cy=y, score=.99) for t,x,y in fields])
    shots = []
    def capture(*, save_path=None, image_path=None, **kwargs):
        data = page()
        data["ocr_items"][2]["score"] = .8842
        if image_path:
            return dict(data, source="offline_image"), 0
        shots.append(save_path)
        b = pixels.copy()
        if len(shots) == 2:
            if fault != "same_frame":
                b[450, 2200] ^= 255
            if fault == "portrait":
                b[1270:1360, 380:471] = 0
            if fault == "node":
                b[610:720, 790:1080] = 0
            if fault == "floor":
                data["floor_hint"] = 14
            if fault == "active":
                data["processes"]["ops_runners"] = [dict(pid=1)]
            if fault == "currency":
                data["ocr_items"][3]["text"] = "1862"
            if fault == "different_pack":
                data["ocr_items"][1]["text"] = "其他"
            if fault == "menu":
                data["ocr_items"].append(dict(text="探索状态", cx=1860, cy=310, score=1))
            if fault == "modal":
                data["danger_flags"] = ["unknown"]
            if fault == "replaced":
                write_json(tmp_path / "latest_progress.json", dict(beat, floor=1))
            if fault == "other_display":
                data["display"] = ":3"
        Image.fromarray(b).save(save_path, compress_level=0)
        return dict(data, saved_path=str(save_path)), 0

    monkeypatch.setattr(recovery, "inspect_screen", capture)
    test = dict(info)
    if fault not in ("ok", "no_denial"):
        with pytest.raises(recovery.RecoveryDenied):
            m.verify(src, out, test, page(), ":2")
        assert not (out / "recovery.json").exists()
        return
    m.verify(src, out, test, page(), ":2")
    assert test == read_json(out / "recovery.json")
    assert test["resumed_scene"] == "mirror_map" and test["boss_map"] and test["landing_modules"] == 66
    assert len(set(shots)) == 2 and not test.get("infinity_menu")
    after = dict(saved, recovery=test, advisor_source=src.name, start_floor=15, opening_cost=0,
                 battle_events=[dict(floor=15, clash_observations=[dict(marker=[1,1,1], attempt=0)])])
    assert previous_segment(out, after) == src
    assert final_fights([saved, after])[-1]["map_replay"] is True


@pytest.mark.parametrize("case", ["ok", "low", "different", "extra", "blank"])
def test_final_map_counters_need_independent_upscaled_reads(tmp_path, monkeypatch, case):
    from scripts.ops import inspect_screen
    from scripts.ops import mirror_boss_map as m

    path = tmp_path / "map.png"
    Image.new("L", (2560, 1440)).save(path)

    def read(image, quiet):
        if image.size == (330, 231):
            return [dict(text="1861", score=.998)]
        assert image.size == (336, 228)
        return [dict(text="318" if case == "different" else "316", score=.91 if case == "low" else .999)] * (
            0 if case == "blank" else 2 if case == "extra" else 1)

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    if case == "ok":
        m._counters(path, 316, 1861)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            m._counters(path, 316, 1861)
