"""Only verified segments can contribute to a Hard 5 timing report."""
import os
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json, write_json


def _stamp(path: Path, at: int) -> None:
    path.touch()
    os.utime(path, (at, at))


def _quote_run(tmp_path, *, denied=True, direct=False):
    from scripts.ops.mirror_decisions import compact_decisions

    first, check, last = [tmp_path / "ops" / f"farm_20261216_0{i}0000" for i in (1, 2, 3)]
    first.mkdir(parents=True)
    last.mkdir()
    refusal = dict(reason="当前余额与货架不符", slot=0, before=249, offer=["替换良秀的技能", 240])
    for kind in ("choice", "quote"):
        refusal[kind + "_frame"] = f"skill_refusal_{kind}_frame.png"
        _stamp(first / refusal[kind + "_frame"], 198)
    debits = [dict(kind="skill_replacement", before=v, after=v-120, cost=120,
                   selection=dict(sinner=name, source="shelf")) for v, name in [(489, "李箱"), (369, "堂吉诃德")]]
    shop = dict(entry=489, exit=None, returned=False, debits=debits, skill_refusal=refusal, unconfirmed=1)
    route = dict(direction="M", path=["shop"], available={"M": "shop"}, enter_clicked=True)
    visit = dict(floor=4, packs=[dict(refresh=False, candidate="区的奇")], pack_exit=dict(title="区的奇", left_screen=True),
                 routes=[route], shops=[shop])
    write_json(first / "floor_decisions.json", dict(run=first.name, version=1, floors=[visit]))
    start = dict(floor=4, scene="shop", modules_before=114, started_at=100, last_progress_at=187, last_touch_at=190)
    write_json(first / "last_progress.json", start)
    common = dict(mode="farm_hard", team=2, starlight_preset="value", gift_systems=["bleed", "slash"],
                  modules_before=114, entry_starlight=784, starlight_after=None)
    old = dict(**common, start_floor=0, max_floor=4, opening_cost=30, outcome=recovery.SKILL_REFUSAL,
               error_detail="技能替换报价或画面不符，未提交购买", interrupted_at=200, elapsed_sec=111,
               modules_after=None, floor_decisions=compact_decisions(first),
               battle_events=[dict(floor=3, elapsed_sec=65, battle_restarts=0, stalled=False)])
    write_json(first / "cycle_summary.json", old)
    _stamp(first / "starlight_entry.png", 105)
    _stamp(first / "unverified_after.png", 204)
    _stamp(first / "cycle_summary.json", 205)
    receipt = recovery.checkpoint(first, "farm_hard", 2, "value")
    initial = check if denied else last
    initial.mkdir(exist_ok=True)
    files = ["initial", "skill_pause", "skill_pause_after", "skill_quote", "skill_quote_after"]
    if not direct:
        files += ["skill_choice", "skill_choice_after"]
    for i, name in enumerate(files):
        _stamp(initial / f"recover_{name}.png", 220+i)
    if denied:
        write_json(check / "cycle_summary.json", dict(mode="farm_hard", team=2, outcome="recovery_denied",
                                                      error_detail="未核实取消后的原货架与经费", timestamp="t"))
        _stamp(check / "cycle_summary.json", 227)
        _stamp(last / "recover_initial.png", 240)
        receipt["cancelled_quote_source"] = check.name
    _stamp(last / "recover_skill_shelf.png", 249)
    receipt.update(resumed_scene="shop", confirmed_at=250, gap_sec=63, recovery_sec=50)
    write_json(last / "recovery.json", receipt)
    _stamp(last / "recovery.json", 250)
    _stamp(last / "resume_before.png", 251)
    write_json(last / "last_progress.json", dict(started_at=252, last_progress_at=395, modules_before=114, floor=5))
    after = dict(entry=249, exit=149, returned=True, unconfirmed=0, debits=[
        dict(kind="party_heal", before=249, after=149, cost=100)])
    write_json(last / "floor_decisions.json", dict(run=last.name, version=1, floors=[
        dict(floor=4, packs=[], routes=[], shops=[after])]))
    final = dict(**common, recovery=receipt, advisor_source=first.name, start_floor=4, max_floor=5,
                 outcome="completed", opening_cost=0, elapsed_sec=151, modules_after=109,
                 floor_decisions=compact_decisions(last),
                 battle_events=[dict(floor=5, elapsed_sec=54, battle_restarts=1, stalled=False)])
    write_json(last / "cycle_summary.json", final)
    _stamp(last / "lobby_after.png", 400)
    _stamp(last / "cycle_summary.json", 402)
    return first, check, last, final


@pytest.mark.parametrize("denied,direct", [(True, False), (False, False), (False, True)])
def test_cancelled_search_quote_restores_original_farm_without_an_extra_charge(tmp_path, denied, direct):
    first, check, last, summary = _quote_run(tmp_path, denied=denied, direct=direct)
    report = review_cycle(last, summary)
    before, = report["before_recovery"]
    assert before["run"] == first.name and before["skill_stop"]["skill_balance"] == 249
    assert before["skill_stop"].get("denied_run") == (check.name if denied else None)
    linked = report["linked_evidence"]
    assert linked["runner_elapsed_sec"] == 262 and linked["observed_window_sec"] == 300
    assert "interrupted_openings" not in linked and "daily_exp_modules" not in linked
    assert linked["segments"] == 2 and linked["battle_samples"] == 2 and linked["battle_sample_sec"] == 119
    assert linked["slowest_battle"]["run"] == first.name and linked["restarts"] == 1
    assert linked["confirmed_debits"] == {"count": 3, "spent": 340} and linked["unconfirmed_debits"] == 0
    assert report["elapsed_sec"] == 151 and report["resources"]["starlight_after"] is None
    assert review_cycle(last, summary, reuse=True) == report


@pytest.mark.parametrize("issue", [
    "wrong_floor", "different_gifts", "wrong_currency", "payment", "check_acted", "unknown_check",
    "second_check", "check_disputed", "changed_photo", "missing_button", "shelf_missing", "repeated_skill",
    "stale", "wrong_cost", "duplicate_debit", "bad_receipt", "other_team", "different_source", "no_original",
])
def test_rejected_shop_never_links_conflicting_farm_history(tmp_path, issue):
    from scripts.ops.mirror_decisions import compact_decisions

    first, check, last, summary = _quote_run(tmp_path)
    assert "linked_evidence" in review_cycle(last, summary)
    receipt = summary["recovery"]
    if issue == "wrong_floor":
        summary["start_floor"] = 3
    elif issue == "other_team":
        summary["team"] = 1
    elif issue == "different_source":
        summary["advisor_source"] = check.name
    elif issue == "wrong_cost":
        summary["opening_cost"] = 30
    elif issue == "different_gifts":
        summary["gift_systems"] = ["bleed", "charge"]
    elif issue in ("wrong_currency", "repeated_skill"):
        book = read_json(last / "floor_decisions.json")
        shelf = book["floors"][0]["shops"][0]
        if issue == "wrong_currency":
            shelf["entry"] = 9
        else:
            shelf["debits"][0]["kind"] = "skill_replacement"
        write_json(last / "floor_decisions.json", book)
        summary["floor_decisions"] = compact_decisions(last)
    elif issue == "payment":
        summary["modules_before"] = 109
    elif issue == "check_acted":
        (check / "last_progress.json").touch()
    elif issue == "unknown_check":
        receipt.pop("cancelled_quote_source")
    elif issue == "second_check":
        (first.parent / "farm_20261216_022300").mkdir()
    elif issue == "check_disputed":
        receipt["cancelled_quote_source"] = first.name
    elif issue == "changed_photo":
        (first / "skill_refusal_quote_frame.png").write_bytes(b"new")
        _stamp(first / "skill_refusal_quote_frame.png", 198)
    elif issue == "missing_button":
        (check / "recover_skill_quote.png").unlink()
    elif issue == "shelf_missing":
        (last / "recover_skill_shelf.png").unlink()
    elif issue == "stale":
        _stamp(last / "recover_initial.png", 225)
    elif issue == "duplicate_debit":
        (first / "floor_decisions.json").write_text("{}")
    elif issue == "bad_receipt":
        receipt["recovery_sec"] = 51
    elif issue == "no_original":
        receipt.pop("farm_quote_hashes")
    write_json(last / "recovery.json", receipt)
    _stamp(last / "recovery.json", 250)
    write_json(last / "cycle_summary.json", summary)
    _stamp(last / "cycle_summary.json", 402)
    report = review_cycle(last, summary, reuse=True)
    assert "linked_evidence" not in report and report["elapsed_sec"] == 151


@pytest.mark.parametrize("issue", [
    "ok", "no_deny", "wrong_order", "missing_check", "no_receipt", "wrong_amount", "extra_launch", "stale",
])
def test_shop_credit_verifies_all_four_images_and_counts_only_the_real_segments(tmp_path, monkeypatch, issue):
    from PIL import Image

    from scripts.ops import mirror_credit as credit
    from scripts.ops import mirror_validation as validation

    first, check, last, final = _quote_run(tmp_path, denied=issue != "no_deny")
    following = first.parent / "farm_20261216_040000"
    write_json(following / "last_progress.json", dict(started_at=420, last_progress_at=440))
    write_json(following / "cycle_summary.json", dict(mode="farm_hard", team=1, outcome="running", entry_starlight=884))
    frames = {}

    def image(p, at, tokens):
        Image.new("L", (32, 18), at % 256).save(p)
        _stamp(p, at)
        frames[p] = ([dict(text=t, cx=x, cy=y, score=.999) for t, x, y in tokens], (2560, 1440))

    for folder, balance, at in [(first, 784, 105), (following, 884, 425)]:
        image(folder / "starlight_entry.png", at, [
            ("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95), (str(balance), 1670, 98), ("可用", 1885, 96)])
    image(last / "resume_before.png", 251, [])
    image(first / "lobby_before.png", 99, [])
    image(last / "reward_offer.png", 396, [
        ("星芒", 994, 873), ("90" if issue == "wrong_amount" else "100", 993, 940),
        ("领取", 1723, 1090), ("-5", 1938, 1090)])
    if issue != "no_receipt":
        image(last / "reward_pending_total.png", 398, [
            ("探索完成", 474, 257), ("获得奖励", 1281, 503), ("确认", 1311, 944),
            ("总进度", 474, 974), ("100%", 470, 1076)])
    monkeypatch.setattr(credit, "_ocr", frames.__getitem__)
    earlier = [first] if issue in ("no_deny", "missing_check") else [check, first]
    if issue == "wrong_order":
        earlier.reverse()
    if issue == "extra_launch":
        earlier.insert(1, first.parent / "mirror_loop/run_20261216_014500")
    if issue == "stale":
        _stamp(check / "recover_skill_choice_after.png", 251)
    window = dict(start=40, end=500, renderer="Direct3D 11")
    state = tmp_path / "state"
    result = credit.verified_farm_interval(last, following, window, state, earlier=earlier, save=True)
    if issue not in ("ok", "no_deny"):
        assert result is None
        return
    assert result["source"] == first.name and result["cost"] == 5 and result["delta"] == 100
    assert result["reopened"] - result["opened"] == 320
    if issue == "ok":
        # Crediting a historical reward gives no permission for a live launch.
        assert credit._opening_run(last, final, iter(earlier), window) is None
    monkeypatch.setattr(credit, "_ocr", lambda _: pytest.fail("no repeat OCR on cached evidence"))
    monkeypatch.setattr(validation, "STATE", state)
    cohorts = validation.compare(first.parent, [window])
    measured = [row["entry_to_entry"] for row in cohorts if "entry_to_entry" in row]
    assert len(measured) == 1 and measured[0]["net_starlight"] == 100 and measured[0]["elapsed_sec"] == 320
    if issue == "ok":
        (check / "last_progress.json").touch()
        assert credit.verified_farm_interval(last, following, window, state, earlier=earlier) is None


@pytest.mark.parametrize("issue", [
    "ok", "intermediate", "no_receipt", "weak", "wrong_session", "changed_menu", "weak_menu",
    "wrong_opening", "crop", "last_crop", "wrong_award", "missing_total", "visible_total", "dim_delta",
    "partial_panel", "bright_panel", "modal", "wrong_floor", "second_charge", "wrong_lobby",
    "reordered", "swapped", "second_opening", "other_error", "wrong_next", "wrong_next_opening",
    "drive", "drive_order", "drive_acted", "drive_amount", "drive_menu", "drive_modal", "drive_wrong",
])
def test_returned_shop_needs_both_old_menus_and_item_receipt_before_an_empty_entrance_check(
    tmp_path, monkeypatch, issue,
):
    from PIL import Image

    from scripts.ops import farm_chain
    from scripts.ops import mirror_credit as credit

    first, check, last, final = _quote_run(tmp_path)
    final.update(outcome="exception:cannotOperateGameError", error_detail="奖励确认后回执仍在，停止重复提交",
                 pass_coins=30)
    if issue == "other_error":
        final["error_detail"] = "无法核实奖励回执，保留当前画面"
    if issue == "second_charge":
        final["opening_cost"] = 30
    write_json(last / "cycle_summary.json", final)
    _stamp(last / "cycle_summary.json", 402)
    _stamp(last / "last_progress.json", 395)
    following = first.parent / "farm_20261216_040000"
    write_json(following / "last_progress.json", dict(started_at=420))
    write_json(following / "cycle_summary.json", dict(mode="farm_hard", team=1, outcome="running", start_floor=0,
                                                    starlight_preset="value", entry_starlight=884, modules_before=109))
    frames = {}

    def frame(p, at, tokens, *, bright=False):
        image = Image.new("L", (1280, 720), 18)
        if bright:
            image.putpixel((1087, 329), 170)
        image.save(p)
        _stamp(p, at)
        items = [dict(text=t, cx=x/2, cy=y/2, score=.99) for t, x, y in tokens]
        frames[p] = (items, image.size)
        return items

    def menu(path, at, value):
        return frame(path, at, [("西西弗之镜", 1348, 271), ("探索状态", 2243, 220), ("探索前", 2214, 315),
                                ("进入", 2200, 990), ("星芒", 1800, 326), (value, 2317, 230)])

    def opening(path, at, value):
        return frame(path, at, [("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95),
                                ("可用", 1885, 96), (value, 1670, 98)])

    frame(first / "lobby_before.png", 95, [("114", 922, 1282), ("驾驶席", 1963, 1311)])
    menu(first / "recover_menu.png", 96, "773" if issue == "changed_menu" else "784")
    original = menu(first / "recover_empty.png", 101 if issue == "reordered" else 97, "784")
    if issue == "weak_menu":
        original[-1]["score"] = .81
    opening(first / "starlight_entry.png", 105, "783" if issue == "wrong_opening" else "h82")[-1]["score"] = .71
    frame(last / "reward_offer.png", 396, [
        ("探索结束奖励", 1280, 244), ("星芒", 994, 873), ("100", 993, 940),
        ("领取", 1723, 1090), ("-5", 1938, 1090), ("120", 1936, 728)])
    receipt = last / "reward_pending_total.png"
    if issue != "no_receipt":
        received = frame(receipt, 398, [
            ("探索完成", 474, 257), ("获得奖励", 1281, 503), ("确认", 1311, 944),
            ("4层[HARD]" if issue == "wrong_floor" else "5层[HARD]", 471, 843),
            ("总进度", 474, 974), ("90%" if issue == "missing_total" else "100%", 470, 1076),
            ("119" if issue == "wrong_award" else "120", 1310, 749)], bright=issue == "bright_panel")
        if issue == "weak":
            received[-1]["score"] = .5
        extra = {"partial_panel": ("星芒奖励", 2175, 357), "dim_delta": ("91", 2175, 659),
                 "visible_total": ("=875", 2040, 962), "modal": ("取消", 1480, 740)}
        if issue in extra:
            t, x, y = extra[issue]
            received.append(dict(text=t, cx=x/2, cy=y/2, score=.4))
    frame(last / "lobby_after.png", 400, [("108" if issue == "wrong_lobby" else "109", 922, 1282),
                                         ("驾驶席", 1963, 1311)])
    if issue == "intermediate":
        (check / "last_progress.json").touch()
    if issue == "second_opening":
        (last / "starlight_entry.png").touch()
    menu(following / "recover_menu.png", 406, "884")
    menu(following / "recover_empty.png", 410, "883" if issue == "wrong_next" else "884")
    opening(following / "starlight_entry.png", 425, "882" if issue == "wrong_next_opening" else "884")

    def ocr(path):
        if issue == "swapped" and path == receipt:
            _stamp(first / "recover_menu.png", 97)
        return frames[path]

    def region(path, box):
        if box[0] == 845:
            return ["106" if issue == "drive_amount" and path.name == "recover_drive.png" else "109"]
        if path.name == "starlight_entry.png":
            return ["774"] if (issue, box[0]) in {("crop", credit._OWNED_CROPS[0][0]), ("last_crop", credit._OWNED_CROPS[1][0])} else ["784"]
        if path == receipt:
            return ["120"]
        return ["-5", "领取"] if box[0] == 1530 else ["CLEAR", "5层", "[HARD]"]

    monkeypatch.setattr(credit, "_ocr", ocr)
    monkeypatch.setattr(credit, "_offer_region", region)
    window = dict(start=96 if issue == "wrong_session" else 40, end=500)
    expected = issue in ("ok", "wrong_next", "wrong_next_opening") or issue.startswith("drive")
    assert farm_chain.next_launch(final, run_dir=last) is None
    assert credit.farm_debit_balance(last, final, window["start"]) == (884 if expected else None)
    if not expected:
        return
    state = tmp_path / "proof"
    if issue.startswith("drive"):
        refused = first.parent / "farm_20261216_033000"
        refused.mkdir()
        denial = dict(mode="farm_hard", team=1, outcome="recovery_denied", timestamp="t",
                      error_detail="未确认导航按钮 home/mirror_dungeons_assets.png")
        if issue == "drive_wrong":
            denial["error_detail"] = "unknown"
        write_json(refused / "cycle_summary.json", denial)
        _stamp(refused / "cycle_summary.json", 404)
        tabs = [("玻璃窗", 1648, 1322), ("驾驶席", 1963, 1311)]
        for j, name in enumerate(("lobby_before", "recover_lobby", "recover_drive")):
            view = frame(refused / f"{name}.png", 403 + j * .25, tabs)
        if issue == "drive_modal":
            view.append(dict(text="确认", cx=640, cy=480, score=.99))
        if issue == "drive_acted":
            (refused / "last_progress.json").touch()
        if issue == "drive_menu":
            (refused / "recover_menu.png").touch()
        frame(following / "lobby_before.png", 403 if issue == "drive_order" else 405, tabs)
        assert credit.verified_debit_interval(last, following, window, state) is None
        result = credit.verified_debit_interval(last, following, window, state, save=True, refused=refused)
        assert bool(result) == (issue == "drive")
        if result:
            from scripts.ops import mirror_validation as validation

            assert result["source"] == first.name and result["delta"] == 100
            monkeypatch.setattr(validation, "STATE", state)
            window["renderer"] = "Direct3D 11"
            rows = validation.compare(first.parent, [window])
            assert sum(r["settlements"] for r in rows) == 1
            assert window["verified_farm_sequences"][0]["elapsed_sec"] == 320
            (refused / "recover_menu.png").touch()
            assert credit.verified_debit_interval(last, following, window, state, refused=refused) is None
        return
    result = credit.verified_debit_interval(last, following, window, state, save=True)
    if issue == "ok":
        assert result["source"] == first.name and result["cancelled_quote_source"] == check.name
        assert result["delta"] == 100 and result["opened"] == 105 and result["reopened"] == 425
        (check / "last_progress.json").touch()
        assert credit.verified_debit_interval(last, following, window, state) is None
    else:
        assert result is None


def _farm(tmp_path, monkeypatch):
    first, mid, denied, last = [tmp_path / f"farm_20261216_0{i}0000" for i in range(4)]
    for p in (first, mid, denied, last):
        p.mkdir()
    common = dict(mode="farm_hard", team=1, formation_number=9, farm_profile="hollow",
                  gift_systems=["poise", "sinking"], starlight_preset="value", entry_starlight=784, max_floor=1)
    old = dict(**common, outcome="hollow_unverified", elapsed_sec=100, start_floor=0, modules_before=119,
               error_detail="困五首回合未确认胜率和伤害按钮，保留当前画面",
               battle_events=[dict(floor=1, elapsed_sec=48, battle_restarts=0, stalled=False),
                              dict(floor=1, elapsed_sec=1, battle_restarts=0, interrupted_by="hollow_unverified")])
    a = dict(source=first.name, floor=1, attempt=1, hollow_controls=True, modules_before=119,
             entry_starlight=784, interrupted_at=200., started_at=100., last_progress_at=195.)
    b = dict(source=mid.name, floor=1, attempt=2, original_farm=first.name, hollow_restart=True,
             modules_before=119, entry_starlight=784, interrupted_at=330., started_at=320., last_progress_at=320.)
    receipts = {first: a, mid: b}
    monkeypatch.setattr(recovery, "checkpoint", lambda p, *args: receipts[p])
    resume = dict(a, confirmed_at=319., resumed_scene="battle", gap_sec=124.)
    stop = dict(old, start_floor=1, recovery=resume, advisor_source=first.name, elapsed_sec=10,
                error_detail="自动选牌后未确认相同战斗栏", lineup_actions=[],
                battle_events=[dict(floor=1, elapsed_sec=2, battle_restarts=0, interrupted_by="hollow_unverified")])
    write_json(mid / "recovery.json", resume)
    write_json(denied / "cycle_summary.json", dict(mode="farm_hard", team=1, outcome="recovery_denied",
                                                  error_detail="一层困难卡包或重登进程与原局不符", timestamp="t"))
    for index, name in enumerate(("lobby_before.png", "recover_lobby.png", "recover_drive.png", "recover_menu.png",
                                  "cycle_summary.json")):
        _stamp(denied / name, 390 + index)
    reload = dict(b, confirmed_at=450., resumed_scene="mirror_map", gap_sec=130., landing_source=denied.name,
                  landing_game=350., landing_modules=113, hollow_menu=True,
                  daily_exp_debits=[dict(number=2, before=119, after=116), dict(number=3, before=116, after=113)])
    write_json(last / "recovery.json", reload)
    end = dict(**common, start_floor=1, elapsed_sec=160, outcome="hopeless_forfeit_failed", advisor_source=mid.name,
               modules_before=113, modules_after=113, recovery=reload, opening_cost=0,
               battle_events=[dict(floor=1, elapsed_sec=120, battle_restarts=4, stalled=True)])
    for path, data, start, progress, finish in ((first, old, 100, 195, 200), (mid, stop, 320, 320, 330),
                                                (last, end, 451, 590, 610)):
        write_json(path / "cycle_summary.json", data)
        write_json(path / "last_progress.json", dict(floor=1, started_at=start, last_progress_at=progress,
                                                    modules_before=data["modules_before"]))
        _stamp(path / "cycle_summary.json", finish)
    _stamp(first / "starlight_entry.png", 110)
    _stamp(mid / "recover_battle_1.png", 300)
    _stamp(mid / "recover_battle_2.png", 310)
    _stamp(mid / "resume_before.png", 319)
    _stamp(mid / "hollow_assignment_空洞.png", 327)
    reload["frozen_hashes"] = [sha256((mid / f).read_bytes()).hexdigest() for f in (
        "recover_battle_1.png", "recover_battle_2.png", "recovery.json", "resume_before.png",
        "last_progress.json", "hollow_assignment_空洞.png", "cycle_summary.json",
    )]
    write_json(last / "recovery.json", reload)
    write_json(last / "cycle_summary.json", end)
    os.utime(last / "cycle_summary.json", (610, 610))
    _stamp(last / "recover_menu.png", 420)
    _stamp(last / "recover_dialog.png", 430)
    _stamp(last / "recover_after.png", 440)
    _stamp(last / "unverified_receipt.png", 604)
    _stamp(last / "lobby_after.png", 609)
    return first, mid, denied, last, end


def test_restart_preserves_original_start_and_separates_daily_costs(tmp_path, monkeypatch):
    first, mid, _, last, summary = _farm(tmp_path, monkeypatch)
    review = review_cycle(last, summary)
    assert review_cycle(last, summary, reuse=True) == review
    assert [s["run"] for s in review["before_recovery"]] == [first.name, mid.name]
    linked = review["linked_evidence"]
    assert linked["observed_window_sec"] == 509
    assert linked["runner_elapsed_sec"] == 270
    assert linked["daily_exp_modules"] == 6 and linked["restarts"] == 4
    assert linked["battle_samples"] == 4 and linked["interrupted_openings"] == 2
    assert review["elapsed_sec"] == 160 and review["resources"]["modules_before"] == 113
    assert review["resources"]["starlight_after"] is None


@pytest.mark.parametrize("issue", ["new_run", "wrong_floor", "missing_receipt", "conflicting_daily", "source",
                                   "duplicate", "wrong_team", "wrong_balance", "later_clock", "before_entry", "moved",
                                   "changed_frame", "different_boss"])
def test_farm_history_drops_broken_link(tmp_path, monkeypatch, issue):
    first, mid, check, last, summary = _farm(tmp_path, monkeypatch)
    assert "linked_evidence" in review_cycle(last, summary)
    r = summary["recovery"]
    if issue == "new_run":
        (check / "last_progress.json").touch()
    elif issue == "wrong_floor":
        summary["start_floor"] = 2
    elif issue == "missing_receipt":
        (mid / "recovery.json").unlink()
    elif issue == "conflicting_daily":
        r["daily_exp_debits"][-1]["before"] = 118
    elif issue == "source":
        r["source"] = "../" + mid.name
    elif issue == "duplicate":
        r["daily_exp_debits"].append(r["daily_exp_debits"][0])
    elif issue == "wrong_team":
        summary["team"] = 2
    elif issue == "wrong_balance":
        r["landing_modules"] = 115
    elif issue == "later_clock":
        r["confirmed_at"] = 453
    elif issue == "before_entry":
        _stamp(last / "recover_after.png", 400)
    elif issue == "moved":
        _stamp(check / "cycle_summary.json", 460)
    elif issue == "changed_frame":
        (mid / "hollow_assignment_空洞.png").write_bytes(b"other board")
    elif issue == "different_boss":
        r["original_farm"] = last.name
    write_json(last / "recovery.json", r)
    fresh = review_cycle(last, summary, reuse=True)
    assert "linked_evidence" not in fresh and "before_recovery" not in fresh
    assert read_json(last / "cycle_summary.json")["outcome"] == "hopeless_forfeit_failed"
