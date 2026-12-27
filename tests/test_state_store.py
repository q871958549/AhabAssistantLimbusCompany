"""Unit tests for unified StateStore sandboxing and pure lobby resource perception."""

from __future__ import annotations

from pathlib import Path

from module.perception.lobby import (
    is_ambiguous_g_token,
    parse_module_token,
    parse_stamina_ratio,
    resolve_ambiguous_g_candidate,
    resolve_subthreshold_module_candidate,
)
from module.state_store import REPO_ROOT, StateStore, get_state_store


def test_state_store_sandboxes_all_roots_when_env_set(monkeypatch, tmp_path: Path) -> None:
    sandbox = tmp_path / "isolated"
    monkeypatch.setenv("AALC_STATE_ROOT", str(sandbox))
    store = get_state_store()
    assert store.state_dir == sandbox / "state"
    assert store.data_dir == sandbox / "data"
    assert store.recordings_dir == sandbox / "recordings"
    assert store.ops_dir == sandbox / "ops"
    assert store.stamina_ledger == sandbox / "state" / "stamina_ledger.json"
    assert store.account_roster == sandbox / "data" / "account_roster.json"
    assert store.learned_memory == sandbox / "recordings" / "learned_memory.json"
    assert store.mirror_loop_state == sandbox / "ops" / "mirror_loop" / "loop_state.json"

    store.ensure_dirs()
    assert store.mirror_loop_dir.is_dir()
    assert store.state_dir.is_dir()


def test_state_store_default_uses_xdg_and_repo_roots(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AALC_STATE_ROOT", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg_state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    store = StateStore.from_env()
    assert store.stamina_ledger == tmp_path / "xdg_state" / "aalc" / "stamina_ledger.json"
    assert store.account_roster == tmp_path / "xdg_data" / "aalc" / "account_roster.json"
    assert store.recordings_dir == REPO_ROOT / "recordings"
    assert store.ops_dir == REPO_ROOT / "logs" / "ops"


def test_lobby_perception_tokens_and_ambiguous_g_resolution() -> None:
    assert parse_module_token("56") == 56
    assert parse_module_token("G1") == 61
    assert parse_module_token("10B") == 108
    assert parse_module_token("LUNACY") is None

    assert parse_stamina_ratio("120/136") == (120, 136)
    assert parse_stamina_ratio("17 / 136") == (17, 136)
    assert parse_stamina_ratio("15/0") == (None, None)
    assert parse_stamina_ratio(None) == (None, None)

    assert is_ambiguous_g_token("G1") is True
    assert is_ambiguous_g_token("10G") is True
    assert is_ambiguous_g_token("61") is False
    assert is_ambiguous_g_token("0G") is False

    real_61_tokens = [
        ("G1", 930.0, 1282.0, 0.8457),
        ("G1", 930.0, 1282.0, 0.8013),
        ("G1", 930.0, 1282.0, 0.8820),
        ("61", 930.0, 1282.0, 0.7762),
    ]
    assert resolve_ambiguous_g_candidate(real_61_tokens) == "61"

    weak_single_peak = [("106", 930.0, 1282.0, 0.83), ("10G", 930.0, 1282.0, 0.82), ("10G", 930.0, 1282.0, 0.85)]
    assert resolve_ambiguous_g_candidate(weak_single_peak) is None

    conflicting = [("G1", 930.0, 1282.0, 0.88), ("G1", 930.0, 1282.0, 0.87), ("68", 930.0, 1282.0, 0.91)]
    assert resolve_ambiguous_g_candidate(conflicting) is None


def test_subthreshold_module_candidate_requires_unanimous_digits_and_no_noise() -> None:
    real_050044 = [
        ("6G", 930.0, 1282.0, 0.775),
        ("66", 930.0, 1282.0, 0.709),
        ("66", 930.0, 1282.0, 0.842),
        ("6G", 930.0, 1282.0, 0.697),
    ]
    assert resolve_subthreshold_module_candidate(real_050044) == "66"

    real_105003 = [
        ("66", 930.0, 1282.0, 0.880),
        ("66", 930.0, 1282.0, 0.763),
        ("66", 930.0, 1282.0, 0.838),
        ("6G", 930.0, 1282.0, 0.696),
    ]
    assert resolve_subthreshold_module_candidate(real_105003) == "66"

    real_084642 = [
        ("6G", 930.0, 1282.0, 0.7759),
        ("6G", 930.0, 1282.0, 0.7062),
        ("66", 930.0, 1282.0, 0.8384),
        ("6G", 930.0, 1282.0, 0.6958),
    ]
    assert resolve_subthreshold_module_candidate(real_084642) == "66"

    assert resolve_subthreshold_module_candidate([("88", 930.0, 1282.0, 0.85), ("88", 930.0, 1282.0, 0.78)]) == "88"
    assert resolve_subthreshold_module_candidate([("66", 930.0, 1282.0, 0.85)]) is None
    assert resolve_subthreshold_module_candidate([("66", 930.0, 1282.0, 0.80), ("66", 930.0, 1282.0, 0.79)]) is None
    assert (
        resolve_subthreshold_module_candidate(
            [("66", 930.0, 1282.0, 0.88), ("66", 930.0, 1282.0, 0.84), ("99", 930.0, 1282.0, 0.70)]
        )
        is None
    )
    assert (
        resolve_subthreshold_module_candidate(
            [("66", 930.0, 1282.0, 0.88), ("66", 930.0, 1282.0, 0.84), ("LG", 930.0, 1282.0, 0.70)]
        )
        is None
    )
    assert (
        resolve_subthreshold_module_candidate(
            [("106", 930.0, 1282.0, 0.83), ("106", 930.0, 1282.0, 0.83), ("10G", 930.0, 1282.0, 0.82), ("10G", 930.0, 1282.0, 0.85)]
        )
        is None
    )
