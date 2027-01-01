"""No live display, account data or keyboard access."""

import json
import time
from pathlib import Path

import pytest

from module.box_sync import Reading, claim, complete_scan, merge_verified, needs_detail, queue_scan, same_pair, status
from module.expert.team_data import analyze_team, load_roster, save_roster
from module.state_store import StateStore


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    st = StateStore.from_env(tmp_path)
    save_roster(
        {
            "owned_identities": ["10512"],
            "owned_egos": [],
            "teams": {"saved": {"id": 42}},
            "extension": {"user": 1},
            "identity_notes": {
                "10512": {"level": 65, "uptie": 3, "note": "已兑换并培养，当前3阶（非4阶）", "custom": 1}
            },
        },
        st.account_roster,
    )
    return st


def test_only_two_matching_frames_and_monotone_merge(store):
    before = load_roster(store.account_roster)
    sample = Reading("10512", 65, 4)
    assert not same_pair(sample, None)
    assert not same_pair(sample, Reading("10512", 65, 3))
    assert not same_pair(sample, Reading("10514", 65, 4))
    assert not same_pair(Reading("10512", 65, 5), Reading("10512", 65, 5))
    assert same_pair(sample, sample)
    result = merge_verified(store, [sample, Reading("10501", 16, 3), Reading("20501", None, 3)])
    assert result["changed"] == 3
    got = load_roster(store.account_roster)
    assert got["extension"] == before["extension"] and got["teams"] == before["teams"]
    assert got["owned_identities"] == ["10501", "10512"] and got["owned_egos"] == ["20501"]
    note = got["identity_notes"]["10512"]
    assert note["uptie"] == 4 and "3阶" not in note["note"] and note["custom"] == 1
    assert got["ego_notes"]["20501"]["uptie"] == 3
    assert list((store.data_dir / "roster_backups").glob("*.json"))
    bad = merge_verified(store, [Reading("10512", 65, 3), Reading("10501", 15, 4), Reading("20501", None, 2)])
    assert len(bad["rejected"]) == 3 and load_roster(store.account_roster) == got


def test_no_conflicts_or_empty_writes(store):
    old = store.account_roster.read_bytes()
    actual = merge_verified(store, [Reading("10512", 65, 3), Reading("10512", 65, 4), Reading("20000", None, 4)])
    assert actual["changed"] == 0 and store.account_roster.read_bytes() == old
    store.account_roster.write_text("{")
    with pytest.raises(ValueError):
        merge_verified(store, [Reading("10501", 16, 3)])
    assert store.account_roster.read_text() == "{"


def test_refresh_rules():
    t = time.time()
    old = dict(level=65, uptie=4, visual_at=t)
    assert not needs_detail(old, 65, False, t)
    for note, level, full in [
        (old, 65, True),
        (old, 64, False),
        (dict(old, uptie=3), 65, False),
        ({}, 65, False),
        (dict(old, visual_at=t - 8 * 86400), 65, False),
        (old, None, False),
    ]:
        assert needs_detail(note, level, full, t)


def test_queue_keeps_requests_during_scan(store):
    queue_scan(store, "daily")
    queue_scan(store, "manual", full=True)
    task = claim(store)
    assert task["full"] and status(store)["running"]
    queue_scan(store, "mirror")
    complete_scan(store, task, {"state": "complete", "changed": 1})
    assert status(store)["pending"]["reasons"] == ["mirror"]
    assert not status(store).get("running")
    assert not claim(store)["full"]


def test_audit_uses_recorded_speed_skills_and_ego(store, tmp_path):
    stats = tmp_path / "stats"
    (stats / "identities").mkdir(parents=True)
    meta = {
        "defCorrection": 2,
        "speedList": [[1, 2], [1, 3], [2, 4], [4, 6]],
        "skillTypes": [{"id": 1, "num": 3, "type": {"affinity": "lust"}}],
    }
    (stats / "identities.json").write_text(json.dumps({"10512": meta}))
    (stats / "identities/10512.json").write_text(
        json.dumps(
            {
                "skills": {
                    "1": {
                        "data": [
                            {"uptie": 1, "affinity": "wrath", "levelCorrection": 3},
                            {"uptie": 4, "affinity": "lust"},
                        ]
                    }
                }
            }
        )
    )
    merge_verified(store, [Reading("20501", None, 2)])
    audit = analyze_team(
        [""] * 4 + ["10512"],
        deployment_order=[5],
        egos=[[]] * 4 + [["20501"]],
        stats_dir=stats,
        roster_path=store.account_roster,
    )
    row = audit["frontline"][0]
    assert (row["level"], row["uptie"], row["speed"]) == (65, 3, [2, 4])
    assert audit["speed_range"] == [2, 4] and audit["sin_deck"]["wrath"] == 3
    assert row["ego_upties"] == {"20501": 2}
    assert row["defense_level"] == 67 and row["offense_levels"] == {"1": 68}


@pytest.mark.parametrize("tier", [1, 2, 3, 4])
def test_verified_list_ornament_requires_unchanged_note(tier):
    now = time.time()
    old = {"level": 8, "uptie": tier, "visual_at": now - 1}
    assert not needs_detail(old, 8, False, now, border=tier)
    assert needs_detail(old, 8, True, now, border=tier)
    assert not needs_detail(old, 8, True, now, border=tier, fresh_title=True)
    assert needs_detail(old, 8, False, now + 7 * 86400, border=tier)
    assert needs_detail(old, 9, False, now, border=tier)
    assert needs_detail(old, 8, False, now, border=tier % 4 + 1)
    assert needs_detail({"level": 8, "uptie": tier}, 8, False, now, border=tier)
