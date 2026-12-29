"""Cross-run reward checks never control the game or change its original report."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.ops import farm_chain as farm
from scripts.ops import mirror_credit as credit
from scripts.ops import mirror_validation as validation
from scripts.ops.mirror_state import read_json, write_json


def _screen(rows):
    return ([dict(text=t, cx=x, cy=y, score=.99) for t, x, y in rows], (2560, 1440))


def _start(amount):
    return _screen([("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95), (str(amount), 1670, 98),
                    ("可用", 1885, 96), ("65", 2019, 93)])


@pytest.mark.parametrize("issue", [
    "ok", "game", "no_restart", "symlink", "victory", "missing", "weak", "prompt", "heading", "receipt",
    "conflict", "stale", "floor", "expired", "changed", "spend", "active", "changed_after", "wrong_team",
    "spend_prompt", "moved_tip", "other_tip",
])
def test_first_boss_defeat_only_allows_unchanged_empty_entrance(tmp_path, monkeypatch, issue):
    import time

    from scripts.ops import mirror_recovery as r
    from scripts.ops import mirror_review

    run = tmp_path / "farm_20261216_090545"
    run.mkdir()
    receipt = dict(hollow_restart=True, floor=1, team=1, landing_game=10, landing_modules=113,
                   entry_starlight=784, resumed_scene="mirror_map", confirmed_pack="当斩之物", confirmed_at=29.)
    fight = dict(floor=1, stalled=True, deadline_reached=issue == "expired", exit_scene=None,
                 battle_restarts=0 if issue == "no_restart" else 4, verified_advances=16, attempt_advances=3)
    summary = dict(mode="farm_hard", team=2 if issue == "wrong_team" else 1, starlight_preset="value",
                   outcome="hopeless_forfeit_failed", error_detail="", farm_profile="hollow", formation_number=9,
                   recovery=receipt, modules_before=113, modules_after=112 if issue == "spend" else 113,
                   modules_consumed=None, entry_starlight=784, starlight_after=None, battle_events=[fight],
                   max_floor=2 if issue == "floor" else 1, start_floor=1, elapsed_sec=80.,
                   timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(110)))
    write_json(run / "recovery.json", receipt)
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "last_progress.json", dict(floor=1, scene="battle", modules_before=113, started_at=30.,
                                                last_progress_at=85.))
    for i, (name, at) in enumerate([("recover_menu.png", 20), ("recover_dialog.png", 25), ("recovery.json", 29),
                                    ("last_progress.json", 85), ("unverified_receipt.png", 100),
                                    ("lobby_after.png", 109), ("cycle_summary.json", 110)]):
        path = run / name
        path.touch()
        os.utime(path, (at, at))
    if issue == "stale":
        os.utime(run / "unverified_receipt.png", (83, 83))
    if issue == "symlink":
        (run / "lobby_after.png").unlink()
        (run / "lobby_after.png").symlink_to(run / "recover_menu.png")
    if issue == "receipt":
        (run / "reward_offer.png").touch()
    menu = _screen([("784", 2315, 229), ("当斩之物[HARD]", 2105, 402), ("西西弗之镜第1层", 2215, 316)])
    tip = "当敌人的理智值被消耗至陷入恐慌时，他们将会受到各种"
    result = _screen([("战斗胜利" if issue == "victory" else "战斗失败", 2130, 331),
                      (tip + "消耗" if issue == "other_tip" else tip, 1926, 815 if issue == "moved_tip" else 749),
                      ("确认", 2295, 1141)])
    if issue == "spend_prompt":
        result[0].extend(_screen([("消耗狂气", 1000, 700)])[0])
    if issue == "weak":
        result[0][0]["score"] = .78
    if issue == "missing":
        result[0].pop()
    if issue == "prompt":
        result[0].extend(_screen([("购买", 10, 10)])[0])
    if issue == "heading":
        menu[0][1]["text"] = "当斩[HARD]"
    if issue == "conflict":
        result[0].extend(_screen([("战斗胜利", 1210, 420)])[0])
    home = _screen([("114" if issue == "changed" else "113", 922, 1282),
                    ("驾驶席", 1963, 1311), ("玻璃窗", 1648, 1322)])
    screens = dict(zip(("recover_menu.png", "recover_dialog.png", "unverified_receipt.png", "lobby_after.png"),
                       (menu, menu, result, home)))
    monkeypatch.setattr(credit, "_ocr", lambda p: screens[p.name])
    monkeypatch.setattr(mirror_review, "_valid_battle_budget", lambda e: True)
    monkeypatch.setattr(r, "current_game_start", lambda: 11 if issue == "game" else 10)
    if issue == "active":
        summary["outcome"] = "running"
    assert not r.loss_candidate(summary)
    checked = r.recheck_exit_balance(run, summary)
    if issue == "changed_after":
        checked["entry_starlight"] = 776
    if issue != "ok":
        assert not r.loss_candidate(checked)
        return
    assert r.loss_candidate(checked) and not r.loss_candidate(dict(checked))
    entry = dict(scene="mirror_map", floor_hint=None, image_size=(2560, 1440), source="live_display",
                 processes=dict(ops_runners=[], limbus=[1]), display_alive=True, ocr_items=_screen([
                     ("西西弗之镜", 1320, 270), ("探索状态", 2200, 221), ("探索前", 2216, 312),
                     ("进入", 2270, 1170), ("784", 2317, 230)])[0])
    assert r.check_empty_entrance(checked, entry) == 784
    for wrong in (dict(floor_hint=1), dict(ocr_items=entry["ocr_items"] + [dict(text="继续")]),
                  dict(ocr_items=entry["ocr_items"][:-1] + [dict(text="864", cx=2317, cy=230, score=.99)])):
        with pytest.raises(r.RecoveryDenied):
            r.check_empty_entrance(checked, entry | wrong)
    monkeypatch.setattr(r, "current_game_start", lambda: 20)
    assert not r.loss_candidate(checked)


@pytest.mark.parametrize("case", [
    "ok", "strong", "conflict", "numeric", "low_numeric", "wrong_title", "wrong_anchor", "duplicate",
    "other_size", "symlink", "unreadable", "modal", "bad_prediction", "unrelated", "different",
])
def test_archived_balance_can_recheck_only_a_single_weak_mixed_token(tmp_path, monkeypatch, case):
    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    path = tmp_path / "starlight_entry.png"
    Image.new("RGB", (1280 if case == "other_size" else 2560, 1440)).save(path)
    if case == "symlink":
        path.rename(tmp_path / "another.png")
        path.symlink_to(tmp_path / "another.png")
    screen = _start(784)
    items = screen[0]
    text = {"numeric": "782", "low_numeric": "784", "unrelated": "abc"}.get(case, "h82")
    items[2].update(text=text, score=.95 if case == "strong" else .71)
    if case == "wrong_title":
        items.pop(0)
    elif case == "wrong_anchor":
        items[2]["cx"] = 1738
    elif case == "duplicate":
        items.append(dict(items[2]))
    elif case == "modal":
        items.append(dict(text="是否购买", cx=1280, cy=690, score=.99))
    readings, widths = iter({"conflict": ["784", "782"], "unreadable": [None, "784"],
                             "different": ["782", "782"]}.get(case, ["784", "784"])), []
    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=object()))
    monkeypatch.setattr(recovery, "upright_digits", lambda engine, frame: widths.append(frame.shape[1]) or next(readings))
    assert not credit._opening(screen, 784)
    assert credit._archived_opening(path, screen, 785 if case == "bad_prediction" else 784) is (case == "ok")
    if case == "ok":
        assert len(set(widths)) == 2
    elif case in {"numeric", "low_numeric", "other_size", "wrong_title", "modal", "symlink", "strong"}:
        assert not widths


@pytest.mark.parametrize("balance,raw_text,bad,expected", [
    (959, "6SG", False, True),
    (1095, "109S", False, True),
    (1095, "1095", False, False),
    (1095, "abcd", False, False),
    (959, "959A", False, False),
    (1095, "109S", True, False),
])
def test_archived_balance_rechecks_weak_3_to_4_digit_mixed_tokens(tmp_path, monkeypatch, balance, raw_text, bad, expected):
    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    path = tmp_path / "starlight_entry.png"
    Image.new("RGB", (2560, 1440)).save(path)
    screen = _start(raw_text)
    screen[0][2]["score"] = .661
    reads = iter([str(balance + 1 if bad else balance), str(balance)])
    widths = []
    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=object()))
    monkeypatch.setattr(recovery, "upright_digits", lambda engine, frame: widths.append(frame.shape[1]) or next(reads))
    assert credit._archived_opening(path, screen, balance) is expected
    assert (len(set(widths)) == 2) if (raw_text in ("6SG", "109S") and expected) else True


@pytest.mark.parametrize("issue", [
    "ok", "running", "different_game", "lost_game", "wrong_floor", "active", "timeout", "reward",
    "wrong_side", "spent", "wrong_price", "zero", "second_claim", "missing", "stale", "changed", "old_entry",
    "changed_after", "uncertain", "busy", "old_summary", "ambiguous", "prompt", "next", "weak", "wrong_open",
    "failed_budget", "stale_menu", "recovered", "second_debit", "low", "save", "symlink",
])
def test_fresh_hollow_f2_requires_same_game_loss_unchanged_lobbies_and_empty_menu(tmp_path, monkeypatch, issue):
    import time

    from scripts.ops import mirror_recovery as r
    from scripts.ops import mirror_review

    run = tmp_path / "ops" / "farm_20261216_111251"
    run.mkdir(parents=True)
    loss = dict(floor=2, stalled=True, exit_scene=None, deadline_reached=False, interrupted_by=None,
                fallback_recovered=False, battle_restarts=0, verified_advances=0, attempt_advances=0,
                farm_opening=dict(ego="空洞", floor=2, actions=["wheel_probe", "target_unverified", "submitted"]))
    if issue == "timeout":
        loss["deadline_reached"] = True
    if issue == "active":
        loss["stalled"] = False
    if issue == "wrong_side":
        loss["farm_opening"]["ego"] = "凶弹"
    s = dict(mode="farm_hard", farm_profile="hollow", formation_number=9, team=1, starlight_preset="value",
             start_floor=0, max_floor=2, modules_before=110, modules_after=110, modules_consumed=None,
             outcome="hopeless_forfeit_failed", error_detail="", starlight_after=None, entry_starlight=884,
             gift_systems=["poise", "sinking"], opening_cost=30, lineup_actions=[dict(action="roster_verified",
             floor=0, ego=None)], battle_events=[dict(floor=1, exit_scene="reward_card"), loss],
             timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(223)))
    s.update({"running": dict(outcome="running"), "spent": dict(modules_after=105),
              "zero": dict(modules_consumed=0), "wrong_floor": dict(max_floor=3),
              "recovered": dict(recovery={"floor": 1}), "reward": dict(starlight_after=964),
              "wrong_price": dict(opening_cost=0), "low": dict(modules_after=9, modules_before=9)}.get(issue, {}))
    progress = dict(floor=2, scene="battle", started_at=50., last_progress_at=128., modules_before=110)
    write_json(run / "cycle_summary.json", s)
    write_json(run / "last_progress.json", progress)
    files = ["lobby_before.png", "recover_menu.png", "recover_empty.png", "hollow_roster_verified.png",
             "starlight_entry.png", "last_progress.json", "unverified_receipt.png", "lobby_after.png",
             "cycle_summary.json"]
    for f, at in zip(files, (42, 45, 47, 53, 60, 128, 210, 222, 223), strict=True):
        (run / f).touch()
        os.utime(run / f, (at, at))
    if issue == "missing":
        (run / "unverified_receipt.png").unlink()
    if issue == "symlink":
        (run / "recover_empty.png").unlink()
        (run / "recover_empty.png").symlink_to(run / "recover_menu.png")
    if issue == "stale":
        os.utime(run / "unverified_receipt.png", (90, 90))
    if issue == "stale_menu":
        os.utime(run / "recover_empty.png", (100, 100))
    if issue in ("second_claim", "save"):
        (run / ("reward_offer.png" if issue == "second_claim" else "resume_before.png")).touch()
    if issue == "next":
        later = run.parent / "farm_20261216_115151"
        write_json(later / "cycle_summary.json", dict(outcome="running"))
    menu = _screen([("西西弗之镜", 1348, 271), ("探索状态", 2243, 220), ("探索前", 2214, 315),
                    ("进入", 2200, 990), ("星芒", 1800, 326), ("884", 2317, 230)])
    result = _screen([("战斗失败", 2130, 331), ("确认", 2295, 1141)])
    if issue in ("prompt", "ambiguous"):
        result[0].append(dict(result[0][1], text="购买" if issue == "prompt" else "确认"))
    if issue == "weak":
        result[0][0]["score"] = .72
    home = _screen([("111" if issue == "uncertain" else "110", 922, 1282),
                    ("驾驶席", 1963, 1311), ("玻璃窗", 1648, 1322)])
    images = {"lobby_before.png": home, "lobby_after.png": home, "unverified_receipt.png": result,
              "recover_menu.png": menu, "recover_empty.png": menu,
              "starlight_entry.png": _start(889 if issue == "wrong_open" else 884)}
    if issue == "old_entry":
        menu[0][-1]["text"] = "885"
    if issue == "busy":
        menu[0].append(dict(text="继续", cx=1200, cy=630, score=.99))

    def read(path):
        if issue == "changed" and path.name == "unverified_receipt.png":
            path.write_bytes(b"new")
        return images[path.name]

    monkeypatch.setattr(credit, "_ocr", read)
    monkeypatch.setattr(credit, "_offer_region", lambda p, box: ["111" if issue == "second_debit" else "110"])
    monkeypatch.setattr(mirror_review, "_valid_battle_budget", lambda event: issue != "failed_budget")
    monkeypatch.setattr(r, "current_game_start", lambda: 44 if issue == "different_game" else 10)
    if issue == "old_summary":
        s["timestamp"] = "old"
    assert farm.next_launch(s, run_dir=run) is None and not r.loss_candidate(s)
    checked = r.recheck_exit_balance(run, s)
    if issue == "changed_after":
        checked["entry_starlight"] = 770
    if issue == "lost_game":
        monkeypatch.setattr(r, "current_game_start", lambda: 30)
    assert r.loss_candidate(checked) is (issue == "ok")
    if issue == "ok":
        assert not r.loss_candidate(dict(checked))
        screen = dict(scene="mirror_map", image_size=menu[1], source="live_display", display_alive=True,
                      processes=dict(ops_runners=[], limbus=[1]), ocr_items=menu[0])
        assert r.check_empty_entrance(checked, screen) == 884
        menu[0][-1]["text"] = "964"
        with pytest.raises(r.RecoveryDenied):
            r.check_empty_entrance(checked, screen)


@pytest.fixture
def failed_receipt(tmp_path, monkeypatch):
    paid, nxt = tmp_path / "farm_01", tmp_path / "farm_02"
    summary = dict(mode="farm_hard", team=2, max_floor=5, starlight_preset="value", opening_cost=30,
                   modules_before=101, modules_after=96, entry_starlight=875, start_floor=0, elapsed_sec=505,
                   outcome="exception:cannotOperateGameError", error_detail="无法核实奖励回执，保留当前画面")
    write_json(paid / "cycle_summary.json", summary)
    write_json(nxt / "cycle_summary.json", dict(mode="farm_hard", team=1, start_floor=0, starlight_preset="value",
                                                entry_starlight=995, modules_before=108, outcome="running"))
    write_json(paid / "last_progress.json", dict(floor=5, started_at=100, last_progress_at=580, modules_before=101))
    write_json(nxt / "last_progress.json", dict(floor=1, started_at=1100, last_progress_at=1150))
    os.utime(paid / "cycle_summary.json", (605, 605))
    os.utime(paid / "last_progress.json", (581, 581))
    menu = [("西西弗之镜", 1348, 271), ("探索状态", 2243, 220), ("探索前", 2214, 315),
            ("进入", 2200, 990), ("星芒", 1800, 326), ("995", 2317, 230)]
    images = {
        paid / "lobby_before.png": _screen([("101", 922, 1282), ("驾驶席", 1963, 1311)]),
        paid / "starlight_entry.png": _start(875),
        paid / "reward_offer.png": _screen([("探索结束奖励", 1280, 244), ("星芒", 995, 874),
                                            ("120", 994, 940), ("领取", 1723, 1090)]),
        paid / "lobby_after.png": _screen([("96", 922, 1282), ("驾驶席", 1963, 1311)]),
        nxt / "recover_menu.png": _screen(menu), nxt / "recover_empty.png": _screen(menu),
        nxt / "starlight_entry.png": _start(995),
    }
    for n, (p, t) in enumerate(zip(images, (99, 105, 585, 604, 1090, 1093, 1111), strict=True)):
        Image.new("L", (32, 18), n).save(p)
        os.utime(p, (t, t))
    monkeypatch.setattr(credit, "_ocr", images.__getitem__)
    monkeypatch.setattr(credit, "_offer_region", lambda p, b: (
        ["-5", "领取"] if b[0] > 1000 else ["CLEAR", "5层", "[HARD]", "4/4"]))
    return paid, nxt, images, dict(start=80, end=1200, renderer="Direct3D 11")


@pytest.mark.parametrize("case", [
    "ok", "other_error", "wrong_debit", "missing_frame", "bad_lobby", "stale", "offer", "charge", "floor",
    "overlap", "lost_menu", "saved", "wrong_menu", "other_team", "wrong_opening", "repeated", "symlink",
])
def test_paid_exit_is_credited_only_after_two_empty_menus_and_next_opening(failed_receipt, monkeypatch, case):
    paid, nxt, images, window = failed_receipt
    prior = paid / "cycle_summary.json"
    if case in {"other_error", "wrong_debit"}:
        change = {"other_error": dict(error_detail="unknown"), "wrong_debit": dict(modules_before=100)}[case]
        write_json(prior, read_json(prior) | change)
        os.utime(prior, (605, 605))
    if case == "missing_frame":
        (paid / "reward_offer.png").unlink()
    if case == "bad_lobby":
        images[paid / "lobby_after.png"][0][0]["text"] = "97"
    if case == "stale":
        window["start"] = 100
    if case == "offer":
        images[paid / "reward_offer.png"][0][2]["text"] = "119"
    if case in {"charge", "floor"}:
        original = credit._offer_region
        monkeypatch.setattr(credit, "_offer_region", lambda p, b: [] if (b[0] > 1000) == (case == "charge")
                            else original(p, b))
    if case == "overlap":
        os.utime(nxt / "recover_menu.png", (602, 602))
    if case == "lost_menu":
        (nxt / "recover_empty.png").unlink()
    if case == "saved":
        images[nxt / "recover_empty.png"][0][2]["text"] = "继续"
    if case == "wrong_menu":
        images[nxt / "recover_menu.png"][0][-1]["text"] = "996"
    if case == "wrong_opening":
        images[nxt / "starlight_entry.png"] = _start(994)
    if case == "other_team":
        target = nxt / "cycle_summary.json"
        write_json(target, read_json(target) | dict(team=2))
    if case == "symlink":
        menu = nxt / "recover_menu.png"
        menu.symlink_to(menu.rename(nxt / "borrowed.png"))
    if case == "repeated":
        (paid / "verified_reward.png").touch()
    state = paid.parent / "runtime"
    raw = prior.read_bytes()
    result = credit.verified_debit_interval(paid, nxt, window, state, save=True)
    assert bool(result) == (case == "ok")
    if result:
        assert result["delta"] == 120 and result["cost"] == 5
        monkeypatch.setattr(validation, "STATE", state)
        monkeypatch.setattr(credit, "_ocr", lambda p: pytest.fail(f"Repeated OCR on {p.name}"))
        rows = validation.compare(paid.parent, [window])
        assert rows[0]["settlements"] == 1 and rows[0]["reconciled_debits"] == [paid.name]
        assert window["verified_farm_sequences"][0]["elapsed_sec"] == 1006
        os.utime(nxt / "recover_menu.png", (590, 590))
        assert credit.verified_debit_interval(paid, nxt, window, state) is None
    assert prior.read_bytes() == raw


@pytest.mark.parametrize("case", [
    "ok", "other_error", "old_error", "missing", "verified", "late", "early", "weak", "double",
    "wrong_floor", "modal", "incomplete", "different", "other_offer", "symlink", "wrong_debit",
    "conflict", "new_session", "wrong_start", "edited", "wrong_menu", "old_lobby", "partial",
])
def test_lingering_reward_requires_full_matching_receipt_then_two_empty_menus(
    failed_receipt, tmp_path, monkeypatch, case,
):
    paid, nxt, images, window = failed_receipt
    report, receipt = paid / "cycle_summary.json", paid / "reward_pending_total.png"
    prior = read_json(report)
    prior.update(error_detail="奖励确认后回执仍在，停止重复提交")
    if case == "old_error":
        prior["error_detail"] = "无法核实奖励回执，保留当前画面"
    if case == "other_error":
        prior["error_detail"] = "奖励确认位置发生变化，保留当前画面"
    if case == "wrong_debit":
        prior["modules_after"] = 95
    write_json(report, prior)
    os.utime(report, (605, 605))
    Image.new("L", (32, 18), 21).save(receipt)
    at = {"early": 585, "late": 604}.get(case, 595)
    os.utime(receipt, (at, at))
    images[receipt] = _screen([
        ("探索完成", 474, 257), ("获得奖励", 1280, 503), ("确认", 1311, 944),
        ("4层[HARD]" if case == "wrong_floor" else "5层[HARD]", 471, 843),
        ("总进度", 474, 974), ("90%" if case == "incomplete" else "100%", 470, 1075),
        ("星芒奖励", 2175, 357), ("119" if case == "different" else "120", 2175, 659),
    ])
    items = images[receipt][0]
    if case == "weak":
        items[-1]["score"] = .7
    if case == "partial":
        items.pop()
    if case in ("double", "modal", "conflict"):
        items.extend(_screen([{"double": ("120", 2175, 659), "modal": ("取消", 1500, 650),
                               "conflict": ("=1111", 2035, 970)}[case]])[0])
    if case == "other_offer":
        images[paid / "reward_offer.png"][0][2]["text"] = "121"
    if case == "missing":
        receipt.unlink()
    if case == "verified":
        (paid / "verified_reward.png").touch()
    if case == "symlink":
        receipt.rename(paid / "different.png")
        receipt.symlink_to(paid / "different.png")
    if case == "new_session":
        window["start"] = 104
    if case == "wrong_start":
        images[paid / "starlight_entry.png"] = _start(777)
    if case == "old_lobby":
        images[paid / "lobby_after.png"][0][0]["text"] = "101"
    if case == "edited":
        def change(path):
            if path == receipt:
                receipt.write_bytes(b"edited")
            return images[path]

        monkeypatch.setattr(credit, "_ocr", change)
    expected = case in ("ok", "wrong_menu")
    assert credit.farm_debit_balance(paid, prior, window["start"]) == (995 if expected else None)
    assert farm.next_launch(prior, run_dir=paid) is None
    if case == "wrong_menu":
        images[nxt / "recover_empty.png"][0][-1]["text"] = "994"
    if expected:
        state = tmp_path / "state"
        result = credit.verified_debit_interval(paid, nxt, window, state, save=True)
        assert bool(result) == (case == "ok")
        if result:
            assert result["delta"] == 120
            images[receipt][0][-1]["text"] = "121"
            Image.new("L", (32, 18), 24).save(receipt)
            os.utime(receipt, (at, at))
            assert credit.verified_debit_interval(paid, nxt, window, state) is None
    assert read_json(report) == prior


@pytest.mark.parametrize("case", [
    "ok", "strong", "missing", "symlink", "stale", "late", "changed", "wrong_level", "wrong_item", "item_crop",
    "no_zero", "partial_zero", "extra_digit", "conflict", "double", "wrong_title", "wrong_stars", "wrong_start",
    "wrong_total", "no_equal", "no_crop", "two_totals", "weak", "danger", "no_debit", "wrong_menu",
])
def test_zero_animation_can_only_use_this_claims_verified_pass_total(failed_receipt, tmp_path, monkeypatch, case):
    paid, nxt, images, window = failed_receipt
    report, receipt, late = (paid / name for name in (
        "cycle_summary.json", "reward_pending_total.png", "reward_after_receipt.png"))
    summary = read_json(report) | dict(error_detail="奖励确认后回执仍在，停止重复提交")
    if case == "no_debit":
        summary["modules_after"] = 101
    write_json(report, summary)
    os.utime(report, (605, 605))
    offer = paid / "reward_offer.png"
    images[offer][0].extend(_screen([("120", 1936, 729)])[0])
    common = [("探索完成", 474, 257), ("5层[HARD]", 471, 843), ("总进度", 474, 974),
              ("100%", 470, 1075), ("确认", 1310, 944), ("星芒奖励", 2175, 357)]
    images[receipt] = _screen([*common, ("获得奖励", 1280, 503), ("119" if case == "wrong_item" else "120", 1311, 750)])
    if case in ("conflict", "double"):
        images[receipt][0].extend(_screen([("119", 2175, 659)] if case == "conflict"
                                         else [("0", 2175, 659), ("0", 2174, 658)])[0])
    mask = Image.new("L", (2560, 1440), 20)
    if case != "no_zero":
        mask.paste(100, (2159, 623, 2189, 693))
        mask.paste(20, (2170, 635, 2178, 681))
    if case == "partial_zero":
        mask.paste(100, (2170, 653, 2178, 664))
    if case == "extra_digit":
        mask.paste(100, (2119, 623, 2149, 693))
    mask.save(receipt)
    os.utime(receipt, (595, 595))
    images[late] = _screen([
        *common, ("通行证等级提升", 1279, 512), ("通行证经验", 1175, 658), ("总拥有量", 2141, 886),
        ("已拥有量", 1019, 886), ("875", 1030, 971), ("120", 2175, 659), ("=995", 2056, 975),
    ])
    rows = images[late][0]
    rows[-1]["score"] = {"strong": .99, "weak": .62}.get(case, .84)
    for issue, index, text in (("wrong_level", 1, "4层[HARD]"), ("wrong_title", 6, "获得奖励"),
                               ("wrong_stars", -2, "121"), ("wrong_start", -3, "876"), ("wrong_total", -1, "=996")):
        if case == issue:
            rows[index]["text"] = text
    if case == "danger":
        rows.extend(_screen([("是否购买", 1500, 700)])[0])
    if case == "two_totals":
        rows.append(dict(rows[-1]))
    shot = Image.new("L", (2560, 1440), 20)
    if case != "no_equal":
        for y in (953, 976):
            shot.paste(65, (1889, y, 1952, y + 15))
    shot.save(late)
    stamp = {"stale": 594, "late": 601}.get(case, 595.45)
    os.utime(late, (stamp, stamp))
    if case == "missing":
        late.unlink()
    if case == "symlink":
        late.symlink_to(late.rename(tmp_path / "old.png"))

    original = credit._offer_region

    def crop(path, box, *, strict=False):
        if path == late:
            if case == "changed":
                late.write_bytes(b"changed")
            return [] if case == "no_crop" else ["995"]
        if path == receipt or box[1] == 683:
            return [] if case == "item_crop" else ["120"]
        return original(path, box)

    monkeypatch.setattr(credit, "_offer_region", crop)
    ok = case in ("ok", "strong", "wrong_menu")
    assert credit.farm_debit_balance(paid, summary, window["start"]) == (995 if ok else None)
    if ok:
        if case == "wrong_menu":
            images[nxt / "recover_empty.png"][0][-1]["text"] = "996"
        state = tmp_path / "state"
        result = credit.verified_debit_interval(paid, nxt, window, state, save=True)
        assert bool(result) == (case != "wrong_menu")
        if result:
            assert result["delta"] == 120
            late.unlink()
            assert credit.verified_debit_interval(paid, nxt, window, state) is None
    assert read_json(report) == summary


@pytest.mark.parametrize("case", ["ok", "different", "entered", "wrong_team", "wrong_error", "late", "two"])
def test_only_an_empty_rejected_preflight_can_bridge_a_debit(failed_receipt, monkeypatch, case):
    paid, nxt, images, window = failed_receipt
    stopped = paid.parent / "farm_015"
    state = paid.parent / "runtime"
    monkeypatch.setattr(validation, "STATE", state)
    diagnostic = stopped / "cycle_summary.json"
    write_json(diagnostic, dict(mode="farm_hard", team=2 if case == "wrong_team" else 1,
                                outcome="recovery_denied", error_detail="unrelated" if case == "wrong_error" else
                                "五层入口余额与扣款前报价不符，停止换队"))
    os.utime(diagnostic, (860, 860))
    check = stopped / "recover_menu.png"
    check.write_bytes(b"stopped")
    os.utime(check, (1105, 1105) if case == "late" else (830, 830))
    images[check] = images[nxt / "recover_menu.png"]
    if case == "different":
        images[check] = _screen([("星芒", 1800, 326), ("777", 2317, 230)])
    if case == "entered":
        (stopped / "starlight_entry.png").touch()
    if case == "two":
        write_json(paid.parent / "farm_016/cycle_summary.json", read_json(diagnostic))
    rows = validation.compare(paid.parent, [window], save_credit=True)
    assert rows[0]["settlements"] == int(case == "ok")
    assert rows[0].get("reconciled_debits", []) == ([paid.name] if case == "ok" else [])


@pytest.mark.parametrize("issue", [
    "ok", "paid", "total_conflict", "old_game", "prior_award", "prior_lobby", "partial", "wrong_floor",
    "low_score", "modal", "wrong_debit", "wrong_lobby", "low_modules", "wrong_team", "failed", "changed",
    "missing", "symlink", "wrong_beat", "wrong_report", "no_session",
])
def test_push_clear_requires_own_full_receipt_and_debit(tmp_path, monkeypatch, issue):
    paid = issue in {"paid", "total_conflict"}
    summary = dict(mode="endless_15f", team=2, max_floor=15, outcome="completed", starlight_preset="full_3",
                   modules_before=109, modules_after=104, entry_starlight=1233, starlight_after=500 if paid else None)
    summary.update({
        "wrong_debit": dict(modules_before=108), "low_modules": dict(modules_before=14, modules_after=9),
        "wrong_team": dict(team=1), "failed": dict(outcome="stuck_repeated_battle"),
    }.get(issue, {}))
    progress, report = tmp_path / "last_progress.json", tmp_path / "cycle_summary.json"
    award = tmp_path / ("verified_reward.png" if paid else "reward_pending_total.png")
    lobby = tmp_path / "lobby_after.png"
    write_json(progress, dict(started_at=100, last_progress_at=550, floor=14 if issue == "wrong_beat" else 15,
                              modules_before=summary["modules_before"]))
    write_json(report, summary if issue != "wrong_report" else dict(summary, team=1))
    images = {
        award: _screen([("探索完成", 474, 257), ("获得奖励", 1281, 503), ("确认", 1311, 944),
                        ("总进度", 474, 974), ("99%" if issue == "partial" else "100%", 470, 1076),
                        ("14层[EXTREME]" if issue == "wrong_floor" else "15层[EXTREME]", 471, 843)]),
        lobby: _screen([("103" if issue == "wrong_lobby" else str(summary["modules_after"]), 922, 1282),
                        ("驾驶席", 1963, 1311)]),
    }
    if paid:
        images[award][0].extend(_screen([("-733", 2175, 659),
                                         ("=499" if issue == "total_conflict" else "=500", 2040, 967)])[0])
    if issue == "modal":
        images[award][0].append(dict(text="取消", cx=1280, cy=920))
    if issue == "low_score":
        images[award][0][-1]["score"] = .5
    for p in images:
        p.write_bytes(p.name.encode())
    for p, t in ((progress, 551), (award, 540 if issue == "prior_award" else 560),
                 (lobby, 555 if issue == "prior_lobby" else 570), (report, 580)):
        os.utime(p, (t, t))
    if issue in ("missing", "symlink"):
        saved = award.rename(tmp_path / "outside.png")
        if issue == "symlink":
            award.symlink_to(saved)

    def recognize(path):
        if issue == "changed" and path == lobby:
            award.write_bytes(b"changed")
        return images[path]

    monkeypatch.setattr(credit, "_ocr", recognize)
    session = {"old_game": 101, "no_session": None}.get(issue, 80)
    assert credit.confirmed_push_clear(tmp_path, summary, session) == (issue in {"ok", "paid"})


@pytest.fixture
def pair(tmp_path, monkeypatch):
    previous, current = (tmp_path / name for name in ("farm_01", "farm_02"))
    state = tmp_path / "runtime"
    monkeypatch.setattr(validation, "STATE", state)
    window = dict(start=50, end=900, renderer="Direct3D 11")
    write_json(previous / "cycle_summary.json", dict(
        team=2, mode="farm_hard", outcome="completed", max_floor=5, elapsed_sec=520,
        entry_starlight=500, modules_before=113, modules_after=108, last_map_starlight=535))
    write_json(current / "cycle_summary.json", dict(
        team=1, mode="farm_hard", outcome="running", entry_starlight=600, modules_before=109))
    write_json(previous / "last_progress.json", dict(started_at=100, last_progress_at=600))
    write_json(current / "last_progress.json", dict(started_at=640, last_progress_at=800))
    os.utime(previous / "cycle_summary.json", (620, 620))
    images = {
        previous / "starlight_entry.png": _start(500),
        previous / "reward_offer.png": _screen([("星芒", 994, 873), ("100", 993, 940),
                                                ("领取", 1723, 1090), ("-5", 1938, 1090)]),
        previous / "reward_pending_total.png": _screen([
            ("探索完成", 474, 257), ("获得奖励", 1281, 503), ("确认", 1311, 944),
            ("总进度", 474, 974), ("100%", 470, 1076)]),
        current / "starlight_entry.png": _start(600),
    }
    for i, (path, at) in enumerate(zip(images, (115, 607, 614, 677), strict=True)):
        Image.new("L", (32, 18), i).save(path)
        os.utime(path, (at, at))
    monkeypatch.setattr(credit, "_ocr", images.__getitem__)
    return previous, current, images, window, state


@pytest.fixture
def full_handoff(pair):
    previous, current, images, window, state = pair
    ops = previous.parent
    run = previous.rename(ops / "farm_20261213_230000")
    (ops / "mirror_loop").mkdir()
    following = current.rename(ops / "mirror_loop" / "run_20261214_000001")
    for src in list(images):
        dest = run if src.parent == previous else following
        images[dest / src.name] = images.pop(src)
    path = run / "cycle_summary.json"
    write_json(path, dict(read_json(path), starlight_preset="value", entry_starlight=1000))
    os.utime(path, (620, 620))
    path = following / "cycle_summary.json"
    write_json(path, dict(read_json(path), mode="endless_15f", team=2, entry_starlight=1100,
                          starlight_preset="full_3", start_floor=0))
    images[run / "starlight_entry.png"] = _start(1000)
    images[following / "starlight_entry.png"] = _start(1100)
    confirmation = following / "verified_opening.png"
    Image.new("L", (32, 18), 12).save(confirmation)
    os.utime(confirmation, (681, 681))
    images[confirmation] = _start(1100)
    # A different parent must not make yesterday's or tomorrow's run the next one.
    write_json(ops / "mirror_loop" / "run_20261212_120000" / "cycle_summary.json", dict(outcome="timeout"))
    write_json(ops / "farm_20261214_060000" / "cycle_summary.json", dict(outcome="running"))
    return run, following, images, window, state


@pytest.mark.parametrize("team", [1, 2])
def test_full_boost_handoff_credits_only_the_farm_with_both_openings(full_handoff, team, monkeypatch):
    run, following, images, window, state = full_handoff
    source = run / "cycle_summary.json"
    write_json(source, dict(read_json(source), team=team))
    os.utime(source, (620, 620))
    group, = validation.compare(run.parent, [window], save_credit=True)
    assert group["team"] == team and group["mode"] == "farm_hard"
    assert group["confirmed_net_starlight"] == [100] and group["settlements"] == 1
    proof = read_json(state / run.name / "verified_credit.json")
    assert proof["following"] == following.name and len(proof["hashes"]) == 5
    monkeypatch.setattr(credit, "_ocr", lambda path: pytest.fail("cached handoff should not repeat recognition"))
    assert credit.farm_credit(run, following, window, state) == 100
    (following / "verified_opening.png").unlink()
    assert credit.farm_credit(run, following, window, state) is None


@pytest.mark.parametrize("issue", [
    "conflicting", "missing", "early", "late", "interrupted", "wrong_team", "wrong_preset",
    "wrong_mode", "below_threshold", "modules_spent", "duplicate_run", "same_stamp", "overlap",
])
def test_reject_incomplete_or_unrelated_full_boost_handoff(full_handoff, issue):
    run, following, images, window, state = full_handoff
    confirmation = following / "verified_opening.png"
    change = {}
    if issue == "conflicting":
        images[confirmation] = _start(1101)
    elif issue == "missing":
        confirmation.unlink()
    elif issue == "early":
        os.utime(confirmation, (675, 675))
    elif issue == "late":
        os.utime(confirmation, (910, 910))
    elif issue == "interrupted":
        change["recovery"] = {"source": run.name}
    elif issue == "wrong_team":
        change["team"] = 1
    elif issue == "wrong_preset":
        change["starlight_preset"] = "value"
    elif issue == "wrong_mode":
        change["mode"] = "farm_hard"
    elif issue == "below_threshold":
        change["entry_starlight"] = 1099
        images[confirmation] = images[following / "starlight_entry.png"] = _start(1099)
        images[run / "reward_offer.png"][0][1]["text"] = "99"
    elif issue == "modules_spent":
        change["modules_before"] = 103
    elif issue == "duplicate_run":
        write_json(run.parent / "farm_20261214_000000" / "cycle_summary.json", dict(outcome="running"))
    elif issue == "same_stamp":
        write_json(run.parent / "farm_20261214_000001" / "cycle_summary.json", dict(outcome="running"))
    elif issue == "overlap":
        write_json(following / "last_progress.json", dict(started_at=610))
    path = following / "cycle_summary.json"
    write_json(path, dict(read_json(path), **change))
    group, = validation.compare(run.parent, [window], save_credit=True)
    assert not group["confirmed_net_starlight"] and not state.exists()


def test_shared_rotation_keeps_formations_and_dual_systems_separate(tmp_path):
    base = dict(mode="farm_hard", team=1, max_floor=5, outcome="completed", modules_before=40,
                modules_after=35, starlight_preset="value", entry_starlight=500, elapsed_sec=3600,
                starlight_after=600)
    trial = dict(farm_profile="hollow", formation_number=9, gift_systems=["poise", "sinking"])
    push = dict(mode="endless_15f", team=2, max_floor=12, starlight_preset="full_3",
                outcome="timeout", modules_after=None, starlight_after=None)
    for n, extras in enumerate([
        {}, dict(trial, elapsed_sec=1800, starlight_after=620),
        dict(trial, elapsed_sec=900, outcome="timeout", modules_after=None, starlight_after=None),
        dict(trial, formation_number=8), dict(gift_systems=trial["gift_systems"]),
        push, dict(push, gift_systems=["bleed", "slash"]), dict(push, gift_systems=["bleed", "charge"]),
        dict(push, gift_systems=[["bleed"], "charge"]),
    ]):
        run = tmp_path / f"farm_{n}"
        write_json(run / "cycle_summary.json", base | extras)
        write_json(run / "last_progress.json", dict(started_at=100 + n * 4000))
    groups = validation.compare(tmp_path, [dict(start=1, end=50000, renderer="Direct3D 11")])
    assert len(groups) == 8
    assert groups[0]["net_starlight_per_hour"] == 100
    row, = [b for b in groups if b.get("formation_number") == 9]
    assert row["team"] == 1 and row["farm_profile"] == "hollow"
    assert row["segments"] == 2 and row["full_clear_sec"] == [1800] and row["timeouts"] == 1
    assert row["net_starlight_per_hour"] == 160
    assert all("entry_to_entry" not in b for b in groups)
    dual, = [b for b in groups if b.get("gift_systems") == ["bleed", "charge"]]
    assert dual["segments"] == 1


def test_full_credit_requires_four_frames_and_keeps_original_report(pair, monkeypatch):
    previous, current, images, window, state = pair
    source = (previous / "cycle_summary.json").read_bytes()
    group, = validation.compare(previous.parent, [window])
    assert group["confirmed_net_starlight"] == [100] and group["reconciled_runs"] == [previous.name]
    assert group["net_starlight_per_hour"] == round(3600 * 100 / 520, 2)
    interval, = window["verified_farm_sequences"]
    assert interval["elapsed_sec"] == 562 and interval["resumed_settlements"] == 0
    assert interval["net_starlight_per_hour"] == round(3600 * 100 / 562, 2)
    whole = group["entry_to_entry"]
    assert whole["net_starlight_per_hour"] == interval["net_starlight_per_hour"]
    assert whole["elapsed_sec"] == 562 and whole["net_starlight"] == 100
    assert whole["settlements"] == 1 and not whole["resumed_settlements"]
    assert whole["runs"] == interval["runs"]
    assert not state.exists()
    assert credit.farm_credit(previous, current, window, state, save=True) == 100
    monkeypatch.setattr(credit, "_ocr", lambda path: pytest.fail("stable evidence should not repeat OCR"))
    assert credit.farm_credit(previous, current, window, state) == 100
    assert (previous / "cycle_summary.json").read_bytes() == source
    assert "starlight_after" not in read_json(previous / "cycle_summary.json")
    assert len(images) == 4


@pytest.mark.parametrize("issue", [
    "offer_missing", "unclaimed", "partial", "wrong_value", "wrong_cost", "wrong_entry", "wrong_next",
    "ambiguous", "wrong_session", "stale", "late", "resumed", "repeat_team", "unpaid", "competing",
])
def test_no_cross_credit_on_incomplete_or_conflicting_evidence(pair, issue):
    previous, current, images, window, state = pair
    entry, offer, award, following = images
    if issue == "offer_missing":
        offer.unlink()
    elif issue == "unclaimed":
        images[award] = images[offer]
    elif issue == "partial":
        images[award][0][-1]["text"] = "85%"
    elif issue == "wrong_value":
        images[offer][0][1]["text"] = "35"
    elif issue == "wrong_cost":
        images[offer][0][-1]["text"] = "-6"
    elif issue == "wrong_entry":
        images[entry] = _start(535)
    elif issue == "wrong_next":
        images[following] = _start(660)
    elif issue == "ambiguous":
        images[following][0].append(dict(text="600", cx=1660, cy=96, score=.75))
    elif issue == "wrong_session":
        window["end"] = 622
    elif issue == "stale":
        os.utime(award, (99, 99))
    elif issue == "late":
        write_json(current / "last_progress.json", dict(started_at=715))
        os.utime(following, (730, 730))
    elif issue == "resumed":
        (current / "resume_before.png").touch()
    elif issue == "repeat_team":
        path = current / "cycle_summary.json"
        write_json(path, dict(read_json(path), team=2))
    elif issue == "unpaid":
        path = previous / "cycle_summary.json"
        write_json(path, dict(read_json(path), modules_after=113))
        os.utime(path, (620, 620))
    elif issue == "competing":
        write_json(previous.parent / "farm_015" / "cycle_summary.json", dict(outcome="running"))
    group, = validation.compare(previous.parent, [window])
    assert group["net_starlight_per_hour"] is None and not group["confirmed_net_starlight"]
    assert "verified_farm_sequences" not in window
    assert not state.exists()


def test_observer_files_must_be_bound_to_the_run_and_unchanged(pair):
    previous, current, images, window, state = pair
    folder = state / previous.name
    folder.mkdir(parents=True)
    rows = []
    for name, kind, stamp in (("reward_offer.png", "offer", 607), ("reward_pending_total.png", "award", 614)):
        path = (previous / name).rename(folder / f"{kind}-1.png")
        images[path] = images.pop(previous / name)
        rows.append(dict(path=path.name, at=stamp, sha256=credit._digest(path), kind=kind))
    write_json(folder / "observation.json", dict(run=previous.name, observations=rows))
    assert credit.farm_credit(previous, current, window, state, save=True) == 100
    (folder / "award-1.png").write_bytes(b"changed")
    assert credit.farm_credit(previous, current, window, state) is None


@pytest.fixture
def shop_resume(pair):
    from scripts.ops import mirror_recovery as recovery

    run, following, images, window, state = pair
    source = run.parent / "farm_00"
    first = source / "cycle_summary.json"
    write_json(first, dict(mode="farm_hard", team=2, starlight_preset="value", max_floor=3, elapsed_sec=160,
                           entry_starlight=500, modules_before=112, modules_after=112,
                           outcome="exception:SkillQuoteRejected", interrupted_at=255,
                           floor_decisions=[dict(floor=3, shops=[dict(entry=1091, returned=False, unconfirmed=1)])]))
    os.utime(first, (260, 260))
    write_json(source / "last_progress.json", dict(started_at=100, last_progress_at=250, floor=3, scene="shop"))
    opening = (run / "starlight_entry.png").rename(source / "starlight_entry.png")
    images[opening] = images.pop(run / "starlight_entry.png")
    info = recovery.checkpoint(source, "farm_hard", 2, "value")
    info.update(confirmed_at=299, resumed_scene="shop")
    write_json(run / "recovery.json", info)
    final = run / "cycle_summary.json"
    write_json(final, dict(read_json(final), recovery=info, start_floor=3, opening_cost=0,
                           starlight_preset="value", elapsed_sec=320))
    os.utime(final, (620, 620))
    write_json(run / "last_progress.json", dict(started_at=300, last_progress_at=600))
    return source, run, following, images, window, state


@pytest.mark.parametrize("change", ["profile", "formation", "systems", "malformed", "resolution"])
def test_recovery_with_changed_strategy_keeps_payout_out_of_lineup_comparison(shop_resume, change):
    source, run, following, images, window, state = shop_resume
    if change == "resolution":
        Image.new("L", (160, 90)).save(source / "lobby_before.png")
    else:
        extra = {"profile": dict(farm_profile="hollow"), "formation": dict(formation_number=9),
                 "systems": dict(gift_systems=["poise", "sinking"]), "malformed": dict(formation_number=True)}
        path = run / "cycle_summary.json"
        stamp = path.stat().st_mtime_ns
        write_json(path, read_json(path) | extra[change])
        os.utime(path, ns=(stamp, stamp))
    groups = validation.compare(source.parent, [window])
    assert not any("entry_to_entry" in g for g in groups)
    assert window["verified_farm_sequences"][0]["net_starlight"] == 100


def test_per_strategy_rate_weights_complete_intervals_by_wall_time():
    first = dict(source="a", run="a", team=1, opened=10, reopened=610, delta=123)
    second = dict(source="b", run="b2", team=1, opened=2200, reopened=4000, delta=-10)
    rate = validation._entry_to_entry([second, first])
    assert rate["settlements"] == 2 and rate["resumed_settlements"] == 1
    assert rate["net_starlight_per_hour"] == round(3600 * 113 / 2400, 2)
    assert [r["run"] for r in rate["runs"]] == ["a", "b2"]


def test_shop_recovery_credits_verified_reward_once_and_excludes_tail_from_rates(shop_resume):
    source, run, following, images, window, state = shop_resume
    a, b = validation.compare(source.parent, [window], save_credit=True)
    assert not a["settlements"] and not a["confirmed_net_starlight"]
    assert b["settlements"] == b["resumed_settlements"] == 1
    assert b["confirmed_net_starlight"] == b["resumed_net_starlight"] == [100]
    assert b["full_clear_sec"] == [] and b["rate_seconds"] == 0
    assert b["net_starlight_per_hour"] is None and b["settlements_per_hour"] is None
    assert window["recoveries"][0]["recovery_sec"] == 44
    interval, = window["verified_farm_sequences"]
    assert interval["resumed_settlements"] == 1 and interval["elapsed_sec"] == 562
    assert interval["runs"] == [dict(source=source.name, run=run.name, team=2, elapsed_sec=562, net_starlight=100,
                                      net_starlight_per_hour=round(3600 * 100 / 562, 2))]
    assert "entry_to_entry" not in a
    assert b["entry_to_entry"]["resumed_settlements"] == 1
    assert b["entry_to_entry"]["elapsed_sec"] == 562
    assert b["entry_to_entry"]["net_starlight_per_hour"] == round(3600 * 100 / 562, 2)
    assert read_json(state / run.name / "verified_credit.json")["source"] == source.name
    assert credit.farm_credit(run, following, window, state) is None
    (run / "recovery.json").unlink()
    assert credit.farm_credit(run, following, window, state, earlier=[source]) is None
    validation.compare(source.parent, [window])
    assert "verified_farm_sequences" not in window


def test_chain_counts_verified_recovery_and_next_clear_once_without_extra_ocr(shop_resume, monkeypatch):
    source, run, second, images, window, state = shop_resume
    final = second.parent / "farm_03"
    report = second / "cycle_summary.json"
    write_json(report, dict(read_json(report), outcome="completed", max_floor=5, modules_after=104, elapsed_sec=180))
    os.utime(report, (820, 820))
    write_json(final / "cycle_summary.json", dict(
        mode="farm_hard", team=2, outcome="running", modules_before=104, entry_starlight=700))
    write_json(final / "last_progress.json", dict(started_at=830, last_progress_at=870))
    for i, (name, stamp) in enumerate([("reward_offer.png", 805), ("reward_pending_total.png", 810)]):
        file = second / name
        Image.new("L", (32, 18), 13 + i).save(file)
        os.utime(file, (stamp, stamp))
        images[file] = images[run / name]
    boundary = final / "starlight_entry.png"
    Image.new("L", (32, 18), 30).save(boundary)
    os.utime(boundary, (865, 865))
    images[boundary] = _start(700)
    old = validation.compare(source.parent, [window], save_credit=True)
    monkeypatch.setattr(credit, "_ocr", lambda *_: pytest.fail("unchanged evidence"))
    assert validation.compare(source.parent, [window]) == old
    seq, = window["verified_farm_sequences"]
    assert seq["start"] == 115 and seq["end"] == 865 and seq["elapsed_sec"] == 750
    assert seq["settlements"] == 2 and seq["resumed_settlements"] == 1
    assert seq["opening"] == 500 and seq["closing"] == 700 and seq["following"] == final.name
    assert seq["modules_spent"] == 10 and seq["net_starlight"] == 200
    assert seq["net_starlight_per_hour"] == 960 and seq["settlements_per_hour"] == 9.6
    assert [r["elapsed_sec"] for r in seq["runs"]] == [562, 188]
    assert [r["team"] for r in seq["runs"]] == [2, 1]
    # Invalidating one proof must not retain the chain or lose the separate next payout.
    (run / "reward_offer.png").unlink()
    validation.compare(source.parent, [window])
    seq, = window["verified_farm_sequences"]
    assert seq["start"] == 677 and seq["settlements"] == 1 and seq["net_starlight"] == 100


@pytest.mark.parametrize("change", [
    dict(first_hash="other"), dict(opened=21), dict(source="unrelated"), dict(opening=210, delta=90),
])
def test_different_time_balance_run_or_image_never_bridges_missing_evidence(change):
    a = dict(source="a", run="a", following="b", team=1, opened=10, reopened=20, opening=100, closing=200,
             cost=5, delta=100, first_hash="first", next_hash="second")
    b = dict(a, source="b", run="b", following="c", team=2, opened=20, reopened=30, opening=200,
             closing=300, first_hash="second", next_hash="third")
    one, two = validation._farm_sequences([dict(b, **change), a])
    assert one["following"] == "b" and two["following"] == "c"
    assert one["settlements"] == two["settlements"] == 1
    assert not validation._farm_sequences([dict(a, cost=4), dict(b, reopened=20)])


def _threshold_receipts(run, opening, images, *, start=1010, delta=117):
    path = run / "cycle_summary.json"
    summary = dict(read_json(path), starlight_preset="value", last_map_starlight=1059, entry_starlight=start)
    if opening != run:
        first = opening / "cycle_summary.json"
        write_json(first, dict(read_json(first), entry_starlight=start))
        os.utime(first, (260, 260))
        summary["recovery"]["entry_starlight"] = start
        write_json(run / "recovery.json", summary["recovery"])
    write_json(path, summary)
    os.utime(path, (620, 620))
    images[opening / "starlight_entry.png"] = _start(start)
    images[run / "reward_offer.png"][0][1]["text"] = str(delta)
    images[run / "reward_pending_total.png"][0].extend(_screen([
        ("星芒奖励", 2175, 357), (str(delta), 2175, 659),
    ])[0])
    return summary


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize("delta,endless", [(89, False), (90, True), (117, True)])
def test_threshold_crossing_can_only_request_live_opening_checks(request, monkeypatch, resume, delta, endless):
    if resume:
        opening, run, following, images, _, state = request.getfixturevalue("shop_resume")
    else:
        run, following, images, _, state = request.getfixturevalue("pair")
        opening = run
    summary = _threshold_receipts(run, opening, images, delta=delta)
    monkeypatch.setattr(farm.recovery, "current_game_start", lambda: 50)
    path = run / "cycle_summary.json"
    before = path.read_bytes()
    assert farm.next_launch(summary) == ("farm_hard", 1)
    assert farm.next_launch(summary, run_dir=run) == (("endless_15f", 3) if endless else ("farm_hard", 1))
    assert not state.exists() and before == path.read_bytes() and summary == read_json(path)
    assert summary.get("starlight_after") is None
    assert not (following / "verified_opening.png").exists()
    if endless:
        with pytest.raises(farm.recovery.RecoveryDenied):
            farm.recovery.record_opening(dict(starlight_preset="full_3"), 1099, following, ":2", resuming=False)


@pytest.mark.parametrize("case", [
    "missing", "different", "weak", "duplicate", "other_cost", "weak_crop", "extra",
    "no_button", "changed", "symlink", "small", "incomplete",
])
def test_missing_price_needs_two_unambiguous_offer_crops(pair, monkeypatch, case):
    from scripts.ops import inspect_screen

    run, following, images, window, state = pair
    summary = _threshold_receipts(run, run, images, start=1025, delta=136)
    offer = run / "reward_offer.png"
    items = images[offer][0]
    price = items.pop()
    if case == "different":
        items.append(dict(price, text="-4"))
    if case == "weak":
        items.append(dict(price, score=.4, text="-6"))
    if case == "duplicate":
        items.extend([price, price])
    if case != "small":
        Image.new("L", (2560, 1440)).save(offer)
    if case == "symlink":
        offer.symlink_to(offer.rename(run / "elsewhere.png"))
    os.utime(offer, (607, 607))
    if case == "incomplete":
        images[run / "reward_pending_total.png"][0][4]["text"] = "97%"

    def recognize(image, *, quiet):
        if image.width > 200:
            return ([dict(text="领取", score=.99)] if case != "no_button" else []) + [price]
        if case == "changed":
            offer.write_bytes(b"other")
        if case == "extra":
            return [price, dict(price, text="-4", score=.55)]
        return [dict(price, text="-3" if case == "other_cost" else "-5", score=.89 if case == "weak_crop" else .96)]

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", recognize)
    monkeypatch.setattr(farm.recovery, "current_game_start", lambda: 50)
    assert farm.next_launch(summary, run_dir=run) == (("endless_15f", 3) if case == "missing" else ("farm_hard", 1))
    assert summary == read_json(run / "cycle_summary.json") and not state.exists()
    if case == "missing":
        assert credit.farm_credit(run, following, window, state) is None
        images[following / "starlight_entry.png"] = _start(1161)
        write_json(following / "cycle_summary.json", dict(read_json(following / "cycle_summary.json"),
                                                          entry_starlight=1161))
        assert credit.farm_credit(run, following, window, state) == 136


@pytest.mark.parametrize("case", [
    "ok", "zero", "plain", "wrong_total", "partial", "different_offer", "conflict", "weak_delta",
    "wrong_floor", "modal", "duplicate", "comma", "old", "late", "weak", "missing", "changed", "unpaid",
])
def test_level_up_can_corroborate_only_a_matching_completed_farm(pair, case, monkeypatch):
    run, _, images, _, state = pair
    summary = _threshold_receipts(run, run, images, start=995, delta=106)
    original = images[run / "reward_pending_total.png"][0]
    original.pop()
    if case in {"zero", "conflict", "weak_delta"}:
        original.append(dict(text="0" if case == "zero" else "105", cx=2175, cy=659,
                             score=.7 if case == "weak_delta" else .99))
    if case == "unpaid":
        summary["modules_after"] = summary["modules_before"]
    if case == "different_offer":
        images[run / "reward_offer.png"][0][1]["text"] = "105"
    late = run / "reward_after_receipt.png"
    late.write_bytes(b"second frame")
    t = {"old": 613, "late": 620}.get(case, 615)
    os.utime(late, (t, t))
    total = {"plain": "=1101", "wrong_total": "=1,102", "comma": "=11,01"}.get(case, "=1,101")
    images[late] = _screen([
        ("探索完成", 474, 257), ("通行证等级提升", 1280, 503), ("通行证经验", 1171, 654),
        ("确认", 1311, 944), ("4层[HARD]" if case == "wrong_floor" else "5层[HARD]", 471, 843),
        ("总进度", 474, 974), ("98%" if case == "partial" else "100%", 470, 1075),
        ("星芒奖励", 2175, 357), ("总拥有量", 2141, 886), ("106", 2176, 659), (total, 2059, 971),
    ])
    if case == "weak":
        images[late][0][-1]["score"] = .70
    if case == "modal":
        images[late][0].append(dict(text="取消", cx=650, cy=600, score=.99))
    if case == "missing":
        late.unlink()
    if case == "duplicate":
        images[late][0].append(dict(images[late][0][-1]))
    if case == "changed":
        def read(path):
            if path == late:
                late.write_bytes(b"different")
            return images[path]
        monkeypatch.setattr(credit, "_ocr", read)
    assert credit.check_full_boost_candidate(run, summary, 50) == (case in {"ok", "zero", "plain"})
    assert not state.exists() and summary.get("starlight_after") is None


@pytest.mark.parametrize("case", [
    "ok", "no_sign", "minus", "extra_stroke", "moved", "dim", "wrong_total", "weak", "conflict",
    "bad_comma", "no_crop", "extra_crop", "wrong_crop", "different_offer", "other_size", "below", "changed",
])
def test_level_up_omitted_equals_needs_both_bars_and_an_independent_total(pair, monkeypatch, case):
    run, _, images, _, state = pair
    start = 973 if case == "below" else 1021
    summary = _threshold_receipts(run, run, images, start=start, delta=126)
    images[run / "reward_pending_total.png"][0].pop()
    if case == "different_offer":
        images[run / "reward_offer.png"][0][1]["text"] = "128"
    late = run / "reward_after_receipt.png"
    total = f"{start + 126:,}"
    screen = Image.new("L", (2560, 1440), 11)
    for y in (953, 976):
        if case == "no_sign" or (case == "minus" and y == 976):
            continue
        x = 1900 if case == "moved" else 1888
        screen.paste(21 if case == "dim" else 62, (x, y, x+65, y+15))
    if case == "extra_stroke":
        screen.paste(62, (1917, 945, 1925, 1000))
    if case == "other_size":
        screen = screen.resize((1280, 720))
    screen.save(late)
    os.utime(late, (615, 615))
    raw = {"wrong_total": "1,148", "bad_comma": "11,47"}.get(case, total)
    images[late] = _screen([
        ("探索完成", 473, 257), ("通行证等级提升", 1279, 503), ("通行证经验", 1171, 654),
        ("确认", 1311, 944), ("5层[HARD]", 472, 843), ("总进度", 474, 974), ("100%", 470, 1075),
        ("星芒奖励", 2175, 357), ("总拥有量", 2140, 886), ("126", 2176, 659), (raw, 2059, 971),
    ])
    images[late][0][-1]["score"] = .88 if case == "weak" else .924
    if case == "conflict":
        images[late][0].append(dict(text="1,143", cx=2230, cy=971, score=.99))

    def region(path, box, *, strict=False):
        assert path == late and box == (2056, 900, 2284, 1040) and strict
        if case == "changed":
            late.write_bytes(b"replaced")
        return {"no_crop": [], "extra_crop": [total, "7"], "wrong_crop": ["1,148"]}.get(case, [total])

    monkeypatch.setattr(credit, "_offer_region", region)
    monkeypatch.setattr(farm.recovery, "current_game_start", lambda: 50)
    assert farm.next_launch(summary, run_dir=run) == (("endless_15f", 3) if case == "ok" else ("farm_hard", 1))
    assert not state.exists() and summary == read_json(run / "cycle_summary.json")
    assert summary.get("starlight_after") is None


@pytest.mark.parametrize("start,raw_text,match_crop", [
    (959, "6SG", True),
    (959, "6SG", False),
    (1005, "100S", True),
])
def test_farm_debit_accepts_weak_mixed_opening_with_matching_crops(
    failed_receipt, monkeypatch, start, raw_text, match_crop,
):
    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=object()))
    monkeypatch.setattr(recovery, "upright_digits", lambda engine, frame: str(start if match_crop else start - 1))

    paid, _, images, window = failed_receipt
    report = paid / "cycle_summary.json"
    prior = read_json(report) | dict(entry_starlight=start)
    write_json(report, prior)
    os.utime(report, (605, 605))
    Image.new("RGB", (2560, 1440)).save(paid / "starlight_entry.png")
    os.utime(paid / "starlight_entry.png", (105, 105))
    opening_screen = _start(raw_text)
    opening_screen[0][2]["score"] = .661
    images[paid / "starlight_entry.png"] = opening_screen
    expected_debit = (start + 120) if match_crop else None
    assert credit.farm_debit_balance(paid, prior, window["start"]) == expected_debit


@pytest.mark.parametrize("start,raw_text,match_crop", [
    (959, "6SG", True),
    (959, "6SG", False),
    (1005, "100S", True),
])
def test_full_boost_candidate_accepts_weak_mixed_opening_with_matching_crops(
    pair, monkeypatch, start, raw_text, match_crop,
):
    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=object()))
    monkeypatch.setattr(recovery, "upright_digits", lambda engine, frame: str(start if match_crop else start - 1))

    run, _, p_images, _, _ = pair
    summary = _threshold_receipts(run, run, p_images, start=start, delta=145)
    Image.new("RGB", (2560, 1440)).save(run / "starlight_entry.png")
    os.utime(run / "starlight_entry.png", (280, 280))
    p_opening = _start(raw_text)
    p_opening[0][2]["score"] = .661
    p_images[run / "starlight_entry.png"] = p_opening
    assert credit.check_full_boost_candidate(run, summary, 50) is match_crop


@pytest.mark.parametrize("floor,expected", [(5, True), (15, False)])
def test_low_entry_animated_farm_award_keeps_next_frame_without_booking_credit(tmp_path, monkeypatch, floor, expected):
    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_delayed_total, capture_receipt

    items, size = _screen([
        ("探索完成", 474, 257), ("获得奖励", 1280, 503), ("确认", 1311, 944),
        ("总进度", 474, 974), ("100%", 470, 1075), ("星芒奖励", 2175, 357), ("113", 2175, 659),
    ])
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: items)
    mirror = SimpleNamespace(entry_starlight=654, floor=floor, observe_offer=lambda _: pytest.fail("no new claim"))
    assert capture_receipt(mirror, tmp_path, Image.new("L", size, 10))
    capture_delayed_total(mirror, tmp_path, Image.new("L", size, 20))
    assert (tmp_path / "reward_after_receipt.png").exists() is expected
    assert not hasattr(mirror, "confirmed_starlight")
    assert not (tmp_path / "verified_reward.png").exists()


def test_followup_saves_only_one_existing_frame_after_an_eligible_receipt(pair, monkeypatch):
    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_delayed_total, capture_receipt, receipt_balance

    run, _, images, _, _ = pair
    items, size = images[run / "reward_pending_total.png"]
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: items)
    mirror = SimpleNamespace(entry_starlight=995, observe_offer=lambda _: None)
    assert capture_receipt(mirror, run, Image.new("L", size))
    assert mirror._awaiting_farm_total
    capture_delayed_total(mirror, run, None)
    capture_delayed_total(mirror, run, Image.new("L", size, 67))
    capture_delayed_total(mirror, run, Image.new("L", size, 92))
    with Image.open(run / "reward_after_receipt.png") as image:
        assert image.getpixel((0, 0)) == 67
    assert not mirror._awaiting_farm_total and not hasattr(mirror, "confirmed_starlight")
    for total, expected in (("=1,101", 1101), ("=11,01", None), ("=1,102", None)):
        extra = _screen([("106", 2176, 659), (total, 2059, 971)])[0]
        assert receipt_balance(items + extra, size, 995) == expected


@pytest.mark.parametrize("problem", [
    "earlier_game", "menu_only", "price", "wrong_amount", "uncertain", "duplicate", "late_offer", "different_day",
    "missing", "unpaid", "partial", "different_team", "changed_image", "conflict", "wrong_entry", "too_large",
])
def test_reward_handoff_rejects_conflicting_or_old_receipts(shop_resume, problem, monkeypatch):
    opening, run, _, images, _, state = shop_resume
    summary = _threshold_receipts(run, opening, images)
    award = run / "reward_pending_total.png"
    offer = run / "reward_offer.png"
    if problem == "menu_only":
        images[award][0].pop()
    elif problem == "price":
        images[offer][0][-1]["text"] = "-4"
    elif problem == "wrong_amount":
        images[offer][0][1]["text"] = "119"
    elif problem == "uncertain":
        images[award][0][-1]["score"] = .3
    elif problem == "duplicate":
        images[award][0].append(images[award][0][-1])
    elif problem == "late_offer":
        os.utime(offer, (615, 615))
    elif problem == "different_day":
        os.utime(award, (20, 20))
    elif problem == "missing":
        (run / "recovery.json").unlink()
    elif problem == "unpaid":
        summary["modules_after"] = summary["modules_before"]
    elif problem == "partial":
        images[award][0][4]["text"] = "85%"
    elif problem == "different_team":
        summary["team"] = 1
    elif problem == "changed_image":
        def read(path):
            if path == offer:
                award.write_bytes(b"changed")
            return images[path]
        monkeypatch.setattr(credit, "_ocr", read)
    elif problem == "conflict":
        images[award][0].append(dict(text="=1080", cx=2130, cy=965, score=.97))
    elif problem == "wrong_entry":
        images[opening / "starlight_entry.png"] = _start(1064)
    elif problem == "too_large":
        images[award][0][-1]["text"] = images[offer][0][1]["text"] = "251"
    write_json(run / "cycle_summary.json", summary)
    os.utime(run / "cycle_summary.json", (620, 620))
    start = 200 if problem == "earlier_game" else 50
    assert not credit.check_full_boost_candidate(run, summary, start)
    assert not state.exists()


@pytest.mark.parametrize("issue", [
    "other_team", "other_balance", "other_session", "other_floor", "missing_link", "another_run",
    "double_bonus", "stale_opening", "unverified_landing", "post_submit", "overlap", "missing_receipt",
])
def test_no_credit_for_a_disconnected_or_conflicting_resume(shop_resume, issue):
    source, run, following, images, window, state = shop_resume
    first, final = (p / "cycle_summary.json" for p in (source, run))
    old, new = read_json(first), read_json(final)
    if issue == "other_team":
        old["team"] = 1
    elif issue == "other_balance":
        old["entry_starlight"] = 490
    elif issue == "other_session":
        window["start"] = 101
    elif issue == "other_floor":
        new["start_floor"] = 2
    elif issue == "missing_link":
        new["recovery"]["source"] = "../farm_00"
    elif issue == "another_run":
        write_json(run.parent / "farm_005" / "cycle_summary.json", dict(outcome="running"))
    elif issue == "double_bonus":
        new["opening_cost"] = 30
    elif issue == "stale_opening":
        os.utime(source / "starlight_entry.png", (275, 275))
    elif issue == "unverified_landing":
        new["recovery"].pop("resumed_scene")
    elif issue == "post_submit":
        old.update(outcome="exception:RuntimeError", error_detail="技能购买窗口仍在，停止重复提交")
    elif issue == "overlap":
        new["recovery"]["confirmed_at"] = 251
    elif issue == "missing_receipt":
        (run / "reward_pending_total.png").unlink()
    write_json(first, old)
    write_json(final, new)
    write_json(run / "recovery.json", new["recovery"])
    os.utime(first, (260, 260))
    os.utime(final, (620, 620))
    result = validation.compare(run.parent, [window])[-1]
    assert not result["confirmed_net_starlight"] and result["net_starlight_per_hour"] is None


def test_observer_offer_can_complement_but_never_replace_the_native_receipt(shop_resume):
    source, run, following, images, window, state = shop_resume
    folder = state / run.name
    folder.mkdir(parents=True)
    offer = (run / "reward_offer.png").rename(folder / "offer-1.png")
    images[offer] = images.pop(run / "reward_offer.png")
    award = folder / "award-1.png"
    award.write_bytes(b"observer")
    rows = [dict(path=p.name, at=ts, kind=kind, sha256=credit._digest(p))
            for p, ts, kind in [(offer, 607, "offer"), (award, 615, "award")]]
    write_json(folder / "observation.json", dict(run=run.name, observations=rows))
    assert credit.farm_credit(run, following, window, state, earlier=[source]) == 100
    images[run / "reward_pending_total.png"] = images[offer]
    assert credit.farm_credit(run, following, window, state, earlier=[source]) is None


def test_offer_observer_uses_the_same_frame_and_no_extra_input(monkeypatch, tmp_path):
    from tasks.mirror import mirror

    shot = Image.new("L", (32, 18), 151)
    actions = []

    def click(path, **kw):
        actions.append((path, kw))
        return len(actions) == 2

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(screenshot=shot, click_element=click))
    task = SimpleNamespace(observe_offer=lambda image: credit.capture_offer(tmp_path, image))
    dest = tmp_path / "reward_offer.png"
    assert not mirror.Mirror._claim_with_modules(task, take_screenshot=True)
    assert not dest.exists()
    assert mirror.Mirror._claim_with_modules(task, threshold=.75)
    with Image.open(dest) as saved:
        assert saved.getpixel((0, 0)) == 151
    assert actions == [("mirror/claim_reward/use_enkephalin_assets.png", arg)
                       for arg in ({"take_screenshot": True}, {"threshold": .75})]


def _shop_reload(run: Path, summary: dict, end: int, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The controller times the shop OCR too. Heartbeats only start after the reload."""
    import json
    import time

    from scripts.ops import mirror_recovery as rec

    def stamp(path: Path, offset: float) -> None:
        os.utime(path, (end + offset, end + offset))

    prior = run.with_name(time.strftime("run_%Y%m%d_%H%M%S", time.localtime(end - 2700)))
    prior.mkdir()
    summary.update(team=3, formation_number=3, gift_systems=["charge", "tremor"])
    write_json(prior / "cycle_summary.json", summary)
    write_json(prior / "last_progress.json", dict(started_at=end-2699, last_progress_at=end-2500, modules_before=108))
    prior.with_suffix(".log").write_text("[CYCLE_START] mode=endless_15f team=3 preset=full_3 opening_cost=930 "
                                        "gift_systems=charge+tremor observe_gift=False modules_before=108 max_minutes=210.0")
    for name, offset in (("lobby_before.png", -2700), ("starlight_entry.png", -2697), ("cycle_summary.json", -2490)):
        (prior / name).touch()
        stamp(prior / name, offset)
    old = prior / "unverified_after.png"
    new = run / "resume_before.png"
    Image.new("RGB", (2560, 1440)).save(old)
    stamp(old, -2491)
    new.write_bytes(old.read_bytes() if fault != "frame" else b"changed")
    stamp(new, -2396 if fault == "early_frame" else -2395)
    expected = dict(source=prior.name, floor=2, fusion_stop=True, poise_bonus=fault != "other",
                    entry_starlight=1221, modules_before=108, pause_at=end-2491)
    monkeypatch.setattr(rec, "checkpoint", lambda *_: expected)
    receipt = dict(expected, confirmed_at=end-2395.5, resumed_scene="shop")
    write_json(run / "recovery.json", receipt)
    stamp(run / "recovery.json", -2393 if fault == "stale" else -2395.5)
    summary.update(recovery=receipt, advisor_source=prior.name, start_floor=2, opening_cost=0,
                   elapsed_sec=2410 if fault == "elapsed" else 2399)
    report = run / "cycle_summary.json"
    write_json(report, summary)
    stamp(report, 0)
    beat = run / "last_progress.json"
    write_json(beat, dict(read_json(beat), started_at=end-(2385 if fault == "late" else 2393.6)))
    stamp(beat, -89)
    log = run.with_suffix(".log")
    tail = log.read_text().split("\n", 1)[1].split("[CYCLE_SUMMARY]")[0]
    source = "other" if fault == "source" else prior.name
    log.write_text(f"[RECOVERY] restored advisor history from {source}\n"
                   "[CYCLE_START] mode=endless_15f team=3 preset=full_3 opening_cost=0 "
                   "gift_systems=charge+tremor observe_gift=False modules_before=108 max_minutes=210.0\n"
                   f"{tail}[CYCLE_SUMMARY] {json.dumps(summary)}\n")
    stamp(log, 0)
    if fault == "link":
        new.unlink()
        new.symlink_to(old)


@pytest.mark.parametrize("fault", [
    "reload_ok", "reload_other", "reload_frame", "reload_link", "reload_elapsed", "reload_early_frame",
    "reload_late", "reload_stale", "reload_source", "fresh_slow",
    "ok", "unbound", "no_retry", "invalid_clock", "clear", "other_party", "timeout", "no_loss",
    "no_debit", "low", "amount_known", "no_offer_read", "altered_summary", "other_session",
    "no_return", "replayed", "receipt", "modal", "no_mvp", "no_retry_log", "other_floor",
    "pending_total", "live_change", "wrong_first_balance", "wrong_opening", "edited", "new_runner",
])
@pytest.mark.parametrize("explicit", [False, True])
def test_paid_defeat_only_grants_empty_menu_check(tmp_path, monkeypatch, fault, explicit):
    import json
    import time

    from scripts.ops import mirror_recovery as rec
    from scripts.ops import mirror_review as review

    end = int(time.time())
    stamp = time.strftime("run_%Y%m%d_%H%M%S", time.localtime(end-2400))
    run = tmp_path / "mirror_loop" / (stamp if fault.startswith("reload_") else "run_20261216_054733")
    run.mkdir(parents=True)
    event = dict(floor=14, stalled=True, exit_scene=None, fallback_recovered=False,
                 battle_restarts=0 if fault == "no_retry" else 1, last_restart_from=[1, 1, 4],
                 attempt_advances=4, verified_advances=7, last_wave_turn=[1, 1, 5],
                 last_advance_age_sec=31, deadline_reached=fault == "timeout",
                 hard_limit_remaining_sec=-1 if fault == "invalid_clock" else 953, deadline_kind=None)
    if explicit:
        event.update(stalled=False, outcome="defeat")
    summary = dict(mode="endless_15f", team=1 if fault == "other_party" else 2, starlight_preset="full_3",
                   max_floor=15 if fault == "clear" else 14, gift_systems=["bleed", "charge"], opening_cost=930,
                   start_floor=0, modules_before=108, modules_after=108 if fault == "no_debit" else 103,
                   entry_starlight=1221, last_map_starlight=415, starlight_after=777 if fault == "amount_known" else None,
                   outcome="exception:cannotOperateGameError", error_detail="无法核实奖励回执，保留当前画面",
                   telemetry=dict(defeats=0 if fault == "no_loss" else 1, hopeless_aborts=0), pass_coins=30,
                   elapsed_sec=2400, timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)),
                   battle_events=[event])
    if fault == "low":
        summary.update(modules_before=14, modules_after=9)
    beat = dict(started_at=end-2400, last_progress_at=end-89, floor=14, modules_before=summary["modules_before"],
                scene="extreme_battle")
    write_json(run/"cycle_summary.json", summary)
    write_json(run/"last_progress.json", beat)
    log = run.with_suffix(".log")
    offer = "" if fault == "no_offer_read" else "镜牢奖励页显示通行证经验 30"
    name = 13 if fault == "other_floor" else 14
    retry = "" if fault == "no_retry_log" else "[ExtremeBattle F14] 已申请重试，等待原时限内的新战局"
    log.write_text(f"[CYCLE_START] mode=endless_15f team=2 preset=full_3 opening_cost=930 gift_systems=bleed+charge observe_gift=False modules_before=108 max_minutes=210.0\n"
                   f"{retry}\n第 {name} 层极难战斗检测到 DEFEAT（不放弃镜牢，交由外层重试判定）\n"
                   "[HopelessSettle] 极难战斗 outcome=defeat，触发放弃镜牢直接结算\n"
                   f"开始进行镜牢奖励领取\n{offer}\n结束执行 返回主界面\n"
                   f"[CYCLE_SUMMARY] {json.dumps({} if fault == 'altered_summary' else summary)}\n")
    for name, age in (("lobby_before.png", 2401), ("starlight_entry.png", 2390),
                      ("last_progress.json", 89), ("unverified_receipt.png", 24),
                      ("lobby_after.png", 1), ("cycle_summary.json", 0)):
        f = run / name
        f.touch()
        os.utime(f, (end-age, end-age))
    os.utime(log, (end, end))
    if fault == "receipt":
        (run/"verified_reward.png").touch()
    if fault == "pending_total":
        (run/"reward_pending_total.png").touch()
    if fault == "no_mvp":
        (run/"unverified_receipt.png").unlink()
    if fault == "no_return":
        (run/"lobby_after.png").unlink()
    if fault == "unbound":
        (run/"lobby_before.png").unlink()
    if fault == "new_runner":
        run.with_name("run_20261216_080000").mkdir()
    if fault == "replayed":
        os.utime(run/"unverified_receipt.png", (end-100, end-100))

    if fault.startswith("reload_"):
        for name in ("lobby_before.png", "starlight_entry.png"):
            (run / name).unlink()
        _shop_reload(run, summary, end, fault.removeprefix("reload_"), monkeypatch)
    if fault == "fresh_slow":
        write_json(run / "last_progress.json", dict(beat, started_at=end-2394))
        os.utime(run / "last_progress.json", (end-89, end-89))

    def ocr(f):
        if f.name == "starlight_entry.png":
            return _start(1111 if fault == "wrong_opening" else 1221)
        if f.name == "unverified_receipt.png":
            return _screen([("优秀员工", 195, 258), ("累计造成伤害", 188, 330), ("战斗胜利", 2126, 267),
                            ("确认", 2295, 1141)] + ([("是否退出", 880, 1150)] if fault == "modal" else []))
        amount = ("87" if fault == "wrong_first_balance" else "108") if f.name == "lobby_before.png" else "103"
        return _screen([(amount, 922, 1282), ("驾驶席", 1963, 1311), ("玻璃窗", 1648, 1322)])

    monkeypatch.setattr(credit, "_ocr", ocr)
    monkeypatch.setattr(rec, "current_game_start", lambda: end - (100 if fault == "other_session" else 3000))
    checked = rec.recheck_exit_balance(run, summary)
    assert checked == summary == read_json(run/"cycle_summary.json")
    assert not rec.loss_candidate(dict(checked)) and not credit.push_clear_candidate(checked)
    if fault == "live_change":
        monkeypatch.setattr(rec, "current_game_start", lambda: end)
    if fault == "edited":
        checked["entry_starlight"] = 1500
    if fault != "ok" and not (fault == "reload_ok" and explicit):
        assert not rec.loss_candidate(checked)
        return
    assert review.recovery_action(summary, None) == "HANDOFF"
    assert rec.loss_candidate(checked)
    monkeypatch.setattr(rec, "check_screen", lambda screen: None)
    menu = dict(scene="mirror_map", image_size=(2560, 1440), floor_hint=None,
                ocr_items=_screen([("西西弗之镜", 1350, 270), ("探索状态", 2200, 221), ("探索前", 2216, 312),
                                   ("进入", 2270, 1170), ("534", 2317, 230)])[0])
    assert rec.check_empty_entrance(checked, menu) == 534
    for blocked in ("继续", "终止探索", "迷宫进度", "探索中", "取消"):
        with pytest.raises(rec.RecoveryDenied):
            rec.check_empty_entrance(checked, dict(menu, ocr_items=menu["ocr_items"] + [dict(text=blocked)]))
    menu["ocr_items"][-1]["text"] = "20"
    with pytest.raises(rec.RecoveryDenied):
        rec.check_empty_entrance(checked, menu)


@pytest.mark.parametrize("issue", ["ok", "after_stall", "missing", "budget", "exit", "debit", "deadline",
                                   "wrong_floor", "running", "aborted", "other", "no_turn", "wrong_team", "later"])
def test_explicit_loss_is_only_evidence_for_checking_the_entrance(issue):
    from scripts.ops import mirror_recovery as rec

    event = dict(floor=12, outcome="defeat", stalled=False, battle_restarts=0, last_restart_from=None,
                 deadline_reached=False, fallback_recovered=False, exit_scene=None, verified_advances=3,
                 attempt_advances=3, last_wave_turn=[1, 1, 4], last_advance_age_sec=32.5,
                 hard_limit_remaining_sec=338, deadline_kind=None)
    summary = dict(mode="endless_15f", team=2, starlight_preset="full_3", max_floor=12, modules_before=94,
                   modules_after=94, entry_starlight=1311, starlight_after=None, error_detail="",
                   telemetry=dict(defeats=1, hopeless_aborts=0), outcome="hopeless_forfeit_failed",
                   battle_events=[event])
    if issue in ("after_stall", "budget", "deadline", "wrong_floor"):
        summary["battle_events"].insert(0, dict(floor=12, stalled=True))
    if issue == "missing":
        del event["outcome"]
    if issue == "budget":
        event["attempt_advances"] = 8
    if issue == "exit":
        event["exit_scene"] = "mirror_map"
    if issue == "debit":
        summary["modules_after"] = 89
    if issue == "deadline":
        event.update(deadline_kind="hard_limit", deadline_reached=True, hard_limit_remaining_sec=0)
    if issue == "wrong_floor":
        event["floor"] = 11
    if issue == "running":
        summary["outcome"] = "running"
    if issue == "aborted":
        summary["telemetry"]["hopeless_aborts"] = 1
    if issue == "other":
        event["outcome"] = "victory"
    if issue == "no_turn":
        event.update(last_wave_turn=None, verified_advances=0, attempt_advances=0, last_advance_age_sec=None)
    if issue == "wrong_team":
        summary["team"] = 1
    if issue == "later":
        summary["battle_events"].append(dict(floor=12, stalled=False))
    assert rec.loss_candidate(summary) is (issue in ("ok", "after_stall"))


@pytest.mark.parametrize("case", [
    "ok", "wrong_number", "duplicate", "wrong_symbol", "modal", "wrong_size", "symbol_missing", "lost_digit",
    "read_conflict", "read_empty", "strong", "no_anchor", "other_position", "four_digits", "extra_digit",
])
def test_farm_report_separates_only_a_verified_badge_from_three_digits(tmp_path, monkeypatch, case):
    from PIL import ImageDraw

    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    amount = 1809 if case == "four_digits" else 809
    path = tmp_path / "starlight_entry.png"
    screen = _start({"wrong_number": "本803", "wrong_symbol": "余809"}.get(case, f"本{amount}"))
    items = screen[0]
    items[2]["score"] = .92 if case == "strong" else .766
    if case == "duplicate":
        items.append(dict(items[2]))
    if case == "no_anchor":
        items.pop(1)
    if case == "other_position":
        items[2]["cx"] += 65
    if case == "modal":
        items.append(dict(text="取消", cx=800, cy=1000, score=.99))
    frame = Image.new("L", (2560, 1440))
    draw = ImageDraw.Draw(frame)
    if case != "symbol_missing":
        draw.rectangle((1618, 78, 1652, 113), outline=154, width=2)
    for x in [1664, 1684, 1704]:
        if x != 1684 or case != "lost_digit":
            draw.rectangle((x, 79, x+13, 112), fill=171)
    if case == "extra_digit":
        draw.rectangle((1725, 79, 1737, 112), fill=180)
    if case == "wrong_size":
        frame = frame.resize((1280, 720))
    frame.save(path)
    readings = iter(["809", {"read_conflict": "309", "read_empty": None}.get(case, "809")])
    widths = []
    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=object()))
    monkeypatch.setattr(recovery, "upright_digits", lambda _, crop: widths.append(crop.shape[1]) or next(readings))
    assert not credit._archived_opening(path, screen, amount)
    assert not widths
    assert credit._report_opening(path, screen, amount) is (case == "ok")
    if case == "ok":
        assert len(set(widths)) == 2


@pytest.mark.parametrize("issue", [
    "ok", "tail", "low", "too_low", "missing", "late", "crash", "debit", "wrong_team", "foreign",
    "manual", "early", "partial", "moved", "interrupted", "changed", "duplicate", "corrupt", "no_lobby",
])
def test_push_validation_does_not_infer_a_clear_from_a_module_drop(tmp_path, monkeypatch, issue):
    run = tmp_path / "mirror_loop" / "run_20261222_120000"
    before = 14 if issue == "low" else 9 if issue == "too_low" else 67
    after = before - (4 if issue == "debit" else 5)
    summary = dict(mode="endless_15f", team=3, formation_number=2 if issue == "wrong_team" else 3,
                   gift_systems=["charge", "tremor"], starlight_preset="full_3", max_floor=15, elapsed_sec=300,
                   start_floor=15 if issue == "tail" else 0, modules_before=before, modules_after=after,
                   entry_starlight=1159, outcome="completed", battle_events=[dict(floor=15, elapsed_sec=200)])
    if issue == "manual":
        summary["manual_settlement"] = True
    if issue == "early":
        summary["early_settlement"] = True
    if issue == "interrupted":
        summary["outcome"] = "stuck_battle_timeout"
    report, heartbeat = run / "cycle_summary.json", run / "last_progress.json"
    receipt, lobby = run / "reward_pending_total.png", run / "lobby_after.png"
    write_json(report, summary)
    write_json(heartbeat, dict(started_at=100, last_progress_at=380, modules_before=before, floor=15))
    receipt.write_bytes(b"reward")
    lobby.write_bytes(b"home")
    for path, instant in ((heartbeat,381), (receipt,385), (lobby,399), (report,400)):
        os.utime(path,(instant,instant))
    if issue == "duplicate":
        write_json(tmp_path / "farm_20261222_120000" / "cycle_summary.json", dict(outcome="running"))
    if issue == "missing":
        receipt.unlink()
    if issue == "no_lobby":
        lobby.unlink()
    window = dict(start=50, end=395 if issue == "late" else 500, renderer="Direct3D 11")
    if issue == "crash":
        window["crash_at"] = 397

    def read(path):
        if issue == "corrupt":
            raise OSError("no readable pixels")
        if path == receipt:
            return _screen([("探索完成",474,257), ("获得奖励",1281,503), ("确认",1311,944),
                            ("总进度",474,974), ("98%" if issue == "partial" else "100%",470,1075),
                            ("14层[EXTREME]" if issue == "foreign" else "15层[EXTREME]",471,843)])
        assert path == lobby
        if issue == "changed":
            receipt.write_bytes(b"stale")
        return _screen([(str(after + int(issue=="moved")),922,1282), ("驾驶席",1963,1311)])

    monkeypatch.setattr(credit, "_ocr", read)
    group, = validation.compare(tmp_path, [window])
    verified = issue in {"ok", "tail", "low"}
    assert group["full_clears"] == group["settlements"] == int(verified)
    assert group["full_clear_sec"] == ([300] if issue in {"ok", "low"} else [])
    assert group["resumed_settlements"] == int(issue == "tail")
    assert group.get("unverified_pushes", []) == ([] if verified or issue=="interrupted" else [run.name])
    assert group.get("verified_push_receipts", []) == ([run.name] if verified else [])
    if issue == "low":
        # A legitimate last payment does not permit another farming run.
        assert not credit.push_clear_candidate(summary)
        assert not credit.confirmed_push_clear(run,summary,50)
    if issue == "ok":
        assert credit.confirmed_push_clear(run,summary,50)
    assert read_json(report) == summary


@pytest.mark.parametrize("issue", [
    "ok", "single", "mismatch", "conflict", "unreadable", "overlay", "foreign", "multiple", "no_header",
    "low", "not_full", "changed", "shifted", "stale", "same", "symlink", "page", "wrong_source", "noise",
    "bad_one", "resumed", "short", "wrong_team", "excess", "server", "no_modules", "paid", "hidden",
])
def test_push_opening_weak_four_digits_need_two_real_readings(tmp_path, monkeypatch, issue):
    from PIL import ImageDraw

    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    source = tmp_path / "starlight_entry.png"
    verified = tmp_path / "verified_opening.png"
    frame = Image.new("L",(2560,1440))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((1618,78,1652,113), outline=198, width=2)
    for i,left in enumerate((1662,1676,1689,1704)):
        draw.rectangle((left,79,left+(13 if i==3 or (i==2 and issue=="bad_one") else 8),112),fill=198)
    if issue=="noise":
        draw.rectangle((1722,79,1731,112),fill=177)
    if issue!="single":
        frame.save(source)
    if issue=="changed":
        frame.putpixel((1709,91),0)
    if issue=="same":
        verified.hardlink_to(source)
    elif issue=="symlink":
        verified.symlink_to(source)
    else:
        frame.save(verified)
    if issue!="single":
        import os

        os.utime(source,(100,100))
        os.utime(verified,(118 if issue=="stale" else 101,)*2)
    items=[dict(cx=x,cy=y,text=t,score=.99) for x,y,t in (
        (495,89,"西西弗的星之恩惠"),(1488,94,"拥有"),(1885,96,"可用"),(2392,1340,"完成"))]
    if issue=="no_header":
        items.pop()
    if issue=="overlay":
        items.append(dict(text="是否",cx=1050,cy=320,score=.99))
    items.append(dict(cx=1701 if issue=="shifted" else 1670,cy=97,text="1110" if issue=="conflict" else "1116",
                      score=.28 if issue=="unreadable" else .8095))
    if issue=="multiple":
        items.append(dict(items[-1]))
    if issue=="hidden":
        items.append(dict(text="本",cx=1603,cy=91,score=.43))
    screen=dict(source="file" if issue=="wrong_source" else "live_display",display_alive=True,
                processes=dict(ops_runners=[],limbus=[123]),image_size=[2560,1440],ocr_items=items,
                saved_path=str(source if issue=="foreign" else verified),display=":2")
    def inspect(**kw):
        return screen, int(issue=="server")
    monkeypatch.setattr(recovery,"inspect_screen",inspect)
    monkeypatch.setattr(credit,"_ocr",lambda p:(items[:-1] if issue=="page" else items,(2560,1440)))
    calls=[]
    def engine(pixels,*,use_cls):
        assert use_cls is False
        calls.append(pixels.shape[:2])
        weak = issue=="low" and len(calls)==4
        text="1110" if issue=="mismatch" and len(calls)==2 else "1116"
        return SimpleNamespace(txts=[text], scores=[.979 if weak else .99])
    monkeypatch.setattr(ocr_module,"ocr",SimpleNamespace(engine=engine))
    summary=dict(mode="endless_15f",team=2 if issue=="wrong_team" else 3,formation_number=3,
                 starlight_preset="full_3",opening_cost=0 if issue=="not_full" else 930,
                 start_floor=0,entry_starlight=1116 if issue=="paid" else None,
                 modules_before=9 if issue=="no_modules" else 50,outcome="running",gift_systems=["charge","tremor"])
    def check():
        amount={"short":1099,"excess":11160}.get(issue,1116)
        return recovery.record_opening(summary,amount,tmp_path,":2",resuming=issue=="resumed")
    if issue=="ok":
        check()
        assert summary["entry_starlight"]==1116 and len(calls)==4 and len(set(calls))==2
        assert credit._report_opening(verified,(items,(2560,1440)),1116)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            check()
        assert not (tmp_path/"cycle_summary.json").exists()
    with pytest.raises(recovery.RecoveryDenied):
        recovery.owned_starlight(screen)


@pytest.mark.parametrize("split", [False, True], ids=["final_G", "split_G6"])
@pytest.mark.parametrize("issue", [
    "ok", "zero", "low_crop", "last_digit", "different", "masked", "weak", "changed", "duplicate",
    "other_label", "conflict", "first_conflict", "normal", "unavailable", "low_balance", "weak_header", "missing_done",
    "wrong_layout", "extra_digit",
])
def test_final_six_in_star_balance_requires_two_matching_fields_and_four_reads(tmp_path, monkeypatch, issue, split):
    from PIL import ImageDraw

    from module import ocr as ocr_module
    from scripts.ops import mirror_recovery as recovery

    first, second = tmp_path/"starlight_entry.png", tmp_path/"verified_opening.png"
    image = Image.new("L", (2560, 1440))
    pen = ImageDraw.Draw(image)
    amount = 1146 if split else 1206
    star = (1611, 78, 1645, 113) if split != (issue == "wrong_layout") else (1604, 80, 1639, 114)
    pen.rectangle(star, outline=200, width=3)
    if issue == "extra_digit":
        pen.rectangle((1721, 79, 1734, 112), fill=200)
    digits = ((1655, 9), (1669, 9)) if split else ((1649, 9), (1663, 15))
    for x, width in (*digits, (1684, 14), (1704, 14)):
        pen.rectangle((x, 79, x+width-1, 112), fill=200)
    pen.rectangle((1709, 87, 1717 if issue != "zero" else 1713, 94), fill=0)
    pen.rectangle((1709, 100, 1712, 107), fill=0)
    image.save(first)
    if issue == "changed":
        image.putpixel((1650, 85), 100)
    image.save(second)
    os.utime(first, (100, 100))
    os.utime(second, (101, 101))
    text = {"different": "12GG", "conflict": "121G", "other_label": "120C"}.get(issue, "120G")
    if split:
        text = {"different": "11GG6", "conflict": "114G0", "other_label": "114C6"}.get(issue, "114G6")
    items = _screen([("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95), ("可用", 1885, 96),
                     ("完成", 2392, 1343), (text, 1666 if split else 1663, 98)])[0]
    items[-1]["score"] = .49 if issue == "weak" else (.8004 if split else .8699)
    if issue == "duplicate":
        items.append(items[-1].copy())
    if issue == "masked":
        items.append(dict(cx=1000, cy=400, text="是否购买", score=.97))
    if issue == "missing_done":
        items.pop(3)
    if issue == "weak_header":
        items[1]["score"] = .6
    screen = dict(source="live_display", display=":2", display_alive=True, processes=dict(ops_runners=[], limbus=[1]),
                  image_size=list(image.size), ocr_items=items, saved_path=str(second))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **_: (screen, 0))
    prior = items[:-1] + [dict(items[-1], text="1200")] if issue == "first_conflict" else items
    monkeypatch.setattr(credit, "_ocr", lambda _: (prior, image.size))
    reads = []

    def engine(pixels, *, use_cls):
        assert not use_cls
        reads.append(pixels.shape[:2])
        return SimpleNamespace(txts=["1200" if issue == "last_digit" and len(reads) == 3 else str(amount)],
                               scores=[.979 if issue == "low_crop" and len(reads) == 4 else .99])

    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=engine))
    summary = dict(mode="endless_15f", team=3, formation_number=3, starlight_preset="full_3", opening_cost=930,
                   start_floor=0, entry_starlight=None, modules_before=64, outcome="running", gift_systems=["charge", "tremor"])
    if issue == "normal":
        summary["team"] = 2
    if issue == "unavailable":
        first.unlink()

    def run():
        recovery.record_opening(summary, 1096 if issue == "low_balance" else amount, tmp_path, ":2", resuming=False)

    if issue == "ok":
        run()
        assert summary["entry_starlight"] == amount and len(reads) == 4 and len(set(reads)) == 2
        assert credit._report_opening(second, (items, image.size), amount)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            run()
        assert summary["entry_starlight"] is None
    with pytest.raises(recovery.RecoveryDenied):
        recovery.owned_starlight(screen)


@pytest.mark.parametrize("issue", ["ok", "hidden_confirm", "overflow", "another_amount"])
def test_push_opening_keeps_bottom_actions_and_checks_entire_page(tmp_path, monkeypatch, issue):
    from scripts.ops import mirror_recovery as recovery
    items = [dict(cx=x, cy=95, score=.99, text=text) for x,text in (
        (495,"西西弗的星之恩惠"),(1488,"拥有"),(1670,"1116"),(1885,"可用"))]
    items += [dict(cx=500,cy=940,score=.99,text="星") for i in range(85)]
    items.append(dict(cx=2392,cy=1340,score=.99,text="完成"))
    if issue=="hidden_confirm":
        items.append(dict(cx=1440,cy=1210,score=.99,text="确认"))
    elif issue=="another_amount":
        items.append(dict(cx=1675,cy=97,score=.99,text="65"))
    elif issue=="overflow":
        items*=4
    def inspect(*,max_lines=80, **kw):
        return dict(source="live_display",display_alive=True,display=":2",image_size=[2560,1440],
                    processes=dict(ops_runners=[],limbus=[23]),ocr_items=items[:max_lines],ocr_total=len(items)),0
    monkeypatch.setattr(recovery,"inspect_screen",inspect)
    summary = dict(starlight_preset="full_3",outcome="running",team=3)
    if issue=="ok":
        items[2]["score"]=.8095
        summary.update(formation_number=3,mode="endless_15f",gift_systems=["charge","tremor"],
                       start_floor=0,opening_cost=930,modules_before=50)
        def proof(run,screen,value):
            return len(screen["ocr_items"])==len(items) and screen["ocr_items"][-1]["text"]=="完成"
        monkeypatch.setattr(credit,"matched_push_opening",proof)
        recovery.record_opening(summary,1116,tmp_path,":2",resuming=False)
        assert summary["entry_starlight"]==1116
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.record_opening(summary,1116,tmp_path,":2",resuming=False)
        assert not (tmp_path/"cycle_summary.json").exists()


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "clean",
        "too_weak",
        "other_digits",
        "misplaced",
        "second",
        "no_sign",
        "bad_crop",
        "missing_digit",
        "old_mode",
        "edited_text",
        "wrong_amount",
    ],
)
def test_pass_total_requires_two_independent_upright_reads_if_rotated(monkeypatch, tmp_path, case):
    frame = _screen(
        [
            ("探索完成", 473, 257),
            ("通行证等级提升", 1279, 509),
            ("通行证经验", 1174, 658),
            ("确认", 1310, 936),
            ("5层[HARD]", 470, 843),
            ("总进度", 470, 974),
            ("100%", 470, 1075),
            ("星芒奖励", 2175, 357),
            ("总拥有量", 2141, 886),
            ("152", 2175, 659),
            ("hh=", 2067, 970),
        ]
    )
    token = frame[0][-1]
    token.update(score=0.35 if case == "too_weak" else 0.788)
    if case == "clean":
        token.update(text="=1,044", score=0.999)
    if case == "other_digits":
        token["text"] = "1,043"
    if case == "misplaced":
        token["cx"] += 50
    if case == "second":
        frame[0].append(dict(token))
    if case == "edited_text":
        token["text"] = "价格"
    if case == "wrong_amount":
        frame[0][-2]["text"] = "151"
    p = tmp_path / "pass.png"
    shot = Image.new("L", (2560, 1440), 20)
    if case != "no_sign":
        for y in (953, 976):
            shot.paste(65, (1889, y, 1952, y + 15))
    shot.save(p)
    asked = []

    def upright(image, box):
        asked.append(box)
        if case == "bad_crop" and len(asked) == 2:
            return "1,043"
        if case == "missing_digit":
            return "044"
        return "1,044"

    monkeypatch.setattr(credit, "_upright_region", upright, raising=False)
    expected = "152" if case in ("ok", "clean") else None
    assert credit._delayed_delta(frame, 892, p, debit=case != "old_mode") == expected
    if case == "ok":
        assert len(set(asked)) == 2


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "weak",
        "clear",
        "conflict",
        "wrong_digits",
        "distant",
        "second",
        "prompt",
        "weak_crops",
        "short",
        "long",
        "bad_size",
        "upside_down",
        "empty",
        "other_label",
        "dim",
    ],
)
def test_lobby_only_corroborates_module_debit_with_identical_digits(tmp_path, monkeypatch, case):
    p = tmp_path / "lobby.png"
    Image.new("L", (2560, 1440)).save(p)
    frame = _screen([("驾驶席", 1963, 1311), ("66", 928, 1282)])
    row = frame[0][-1]
    row["score"] = 0.99 if case == "clear" else 0.76
    if case == "missing":
        frame[0].pop()
    if case == "distant":
        row["cx"] = 870
    if case == "second":
        frame[0].append(dict(row))
    if case == "prompt":
        frame[0].append(dict(row, text="确认", cx=1300))
    if case == "wrong_digits":
        row["text"] = "65"
    if case == "other_label":
        frame[0][0]["text"] = "购买"
    if case == "dim":
        row["score"] = 0.42
    if case == "bad_size":
        frame = (frame[0], (1920, 1080))
    if case == "upside_down":
        row["text"] = "99"
    variants = {
        "conflict": ["66", "65"],
        "weak_crops": ["66", None],
        "short": ["6", "6"],
        "long": ["166", "166"],
        "empty": [None, None],
    }
    it = iter(variants.get(case, ["66", "66"]))
    monkeypatch.setattr(credit, "_upright_region", lambda im, box: next(it), raising=False)
    assert credit._lobby_modules(p, frame, 66) is (case in ("missing", "weak", "clear"))


@pytest.mark.parametrize(
    "tokens,scores,expected",
    [
        (("66",), (0.9558,), "66"),
        (("1,044",), (0.991,), "1,044"),
        (("66",), (0.949,), None),
        (("66", "66"), (0.99, 0.99), None),
        (("66",), None, None),
        (None, (0.99,), None),
    ],
)
def test_upright_corroboration_does_not_rotate_or_discard_tokens(monkeypatch, tokens, scores, expected):
    from module import ocr as ocr_module

    def recognize(pixels, *, use_det, use_cls):
        assert not use_det and not use_cls
        assert pixels.shape == (40, 60, 3)
        return SimpleNamespace(txts=tokens, scores=scores)

    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=recognize))
    assert credit._upright_region(Image.new("L", (96, 96)), (10, 10, 70, 50)) == expected


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "clean",
        "contradiction",
        "weak_numeric",
        "hidden",
        "header",
        "overlay",
        "wrong_art",
        "fifth_digit",
        "wrong_digit",
        "misread",
        "unsure",
        "multiple",
        "symlink",
        "threshold",
        "wrong_size",
        "inside",
        "drift",
    ],
)
def test_archived_farm_opening_can_recover_only_a_missing_four_digit_field(tmp_path, monkeypatch, issue):
    from PIL import ImageDraw

    from module import ocr as ocr_module

    path = tmp_path / "starlight_entry.png"
    frame = Image.new("L", (2560, 1440))
    draw = ImageDraw.Draw(frame)
    if issue != "wrong_art":
        draw.rectangle((1604, 80, 1639, 113), fill=195)
    for i, x in enumerate((1649, 1663, 1684, 1704)):
        width = 9 if i == 0 else 14
        if issue == "wrong_digit" and i == 3:
            width = 6
        draw.rectangle((x, 79, x + width - 1, 112), fill=187)
    if issue == "fifth_digit":
        draw.rectangle((1721, 79, 1731, 112), fill=187)
    frame.save(path)
    if issue == "symlink":
        path.symlink_to(path.rename(tmp_path / "other.png"))
    items, size = _screen([("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95), ("可用", 1885, 96), ("完成", 2392, 1343)])
    if issue == "header":
        items.pop()
    if issue == "overlay":
        items.append(dict(text="是否购买", cx=1260, cy=710, score=0.98))
    if issue != "clean":
        items.append(dict(text="C", cx=1650, cy=59, score=0.6668))
    if issue == "contradiction":
        items.append(dict(text="1045", cx=1667, cy=96, score=0.97))
    if issue == "weak_numeric":
        items[-1].update(text="1", score=0.5)
    if issue == "hidden":
        items.append(dict(text="hZh", cx=1650, cy=96, score=0.48))
    if issue == "inside":
        items[-1].update(cy=72)
    if issue == "drift":
        items[-1].update(cx=1749)
    if issue == "multiple":
        items.append(dict(items[-1]))
    target = 1100 if issue == "threshold" else 1044
    calls = []

    def read(pixels, *, use_cls):
        assert not use_cls
        calls.append(pixels.shape)
        bad = issue == "misread" and len(calls) == 2
        return SimpleNamespace(txts=("1043" if bad else str(target),), scores=(0.979 if issue == "unsure" else 0.991,))

    monkeypatch.setattr(ocr_module, "ocr", SimpleNamespace(engine=read))
    screen = (items, (1280, 720) if issue == "wrong_size" else size)
    assert not credit._narrow_owned(path, screen, target)
    assert credit._archived_opening(path, screen, target) is (issue in ("ok", "clean"))
    if issue in ("ok", "clean", "misread"):
        assert len(set(calls)) == 2
