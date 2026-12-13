"""Cross-run reward checks never control the game or change its original report."""

import os
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.ops import mirror_credit as credit
from scripts.ops import mirror_validation as validation
from scripts.ops.mirror_state import read_json, write_json


def _screen(rows):
    return ([dict(text=t, cx=x, cy=y, score=.99) for t, x, y in rows], (2560, 1440))


def _start(amount):
    return _screen([("西西弗的星之恩惠", 495, 89), ("拥有", 1488, 95), (str(amount), 1670, 98),
                    ("可用", 1885, 96), ("65", 2019, 93)])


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


def test_full_credit_requires_four_frames_and_keeps_original_report(pair, monkeypatch):
    previous, current, images, window, state = pair
    source = (previous / "cycle_summary.json").read_bytes()
    group, = validation.compare(previous.parent, [window])
    assert group["confirmed_net_starlight"] == [100] and group["reconciled_runs"] == [previous.name]
    assert group["net_starlight_per_hour"] == round(3600 * 100 / 520, 2)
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
