"""Unified StateStore — single source of truth for AALC runtime, data, and ops paths.

Eliminates scattered hardcoded paths across `~/.local/state/aalc`, `~/.local/share/aalc`,
`recordings/`, and `logs/ops/`. Setting `AALC_STATE_ROOT` (or passing `sandbox_root`)
redirects ALL state, data, recordings, and ops paths into an isolated directory tree,
guaranteeing unit tests can never mutate live production ledgers or locks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class StateStore:
    """Resolved directory roots and canonical file locations for one AALC environment."""

    state_dir: Path
    data_dir: Path
    recordings_dir: Path
    ops_dir: Path

    @classmethod
    def from_env(cls, sandbox_root: Path | str | None = None) -> StateStore:
        raw_sandbox = str(sandbox_root or os.environ.get("AALC_STATE_ROOT", "")).strip()
        if raw_sandbox:
            base = Path(raw_sandbox)
            return cls(
                state_dir=base / "state",
                data_dir=base / "data",
                recordings_dir=base / "recordings",
                ops_dir=base / "ops",
            )
        xdg_state = Path(os.environ.get("XDG_STATE_HOME", "") or (Path.home() / ".local" / "state"))
        xdg_data = Path(os.environ.get("XDG_DATA_HOME", "") or (Path.home() / ".local" / "share"))
        return cls(
            state_dir=xdg_state / "aalc",
            data_dir=xdg_data / "aalc",
            recordings_dir=REPO_ROOT / "recordings",
            ops_dir=REPO_ROOT / "logs" / "ops",
        )

    @property
    def stamina_ledger(self) -> Path:
        return self.state_dir / "stamina_ledger.json"

    @property
    def daily_refill(self) -> Path:
        return self.state_dir / "daily_refill.json"

    @property
    def continuity(self) -> Path:
        return self.state_dir / "continuity.json"

    @property
    def continuity_alerts(self) -> Path:
        return self.state_dir / "continuity-alerts.json"

    @property
    def notify_state(self) -> Path:
        return self.state_dir / "notify_state.json"

    @property
    def account_roster(self) -> Path:
        return self.data_dir / "account_roster.json"

    @property
    def box_queue(self) -> Path:
        return self.state_dir / "box_sync.json"

    @property
    def box_evidence(self) -> Path:
        return self.state_dir / "box_evidence"

    @property
    def game_kb(self) -> Path:
        return self.data_dir / "game_kb.sqlite"

    @property
    def learned_memory(self) -> Path:
        return self.recordings_dir / "learned_memory.json"

    @property
    def policy_ledger(self) -> Path:
        return self.recordings_dir / "ledger.jsonl"

    @property
    def run_metrics(self) -> Path:
        return self.recordings_dir / "run_metrics.jsonl"

    @property
    def event_cache(self) -> Path:
        return self.recordings_dir / "event_cache.json"

    @property
    def stockpile_lock(self) -> Path:
        return self.ops_dir / "stockpile.lock"

    @property
    def runner_lock(self) -> Path:
        return self.ops_dir / "mirror-runner.lock"

    @property
    def mirror_loop_dir(self) -> Path:
        return self.ops_dir / "mirror_loop"

    @property
    def mirror_loop_state(self) -> Path:
        return self.mirror_loop_dir / "loop_state.json"

    @property
    def mirror_loop_lock(self) -> Path:
        return self.mirror_loop_dir / "loop.lock"

    @property
    def page_nav_events(self) -> Path:
        return self.ops_dir / "page_nav_events.jsonl"

    @property
    def autoheal_alerts(self) -> Path:
        return self.ops_dir / "autoheal_alerts.json"

    @property
    def metrics_trend_svg(self) -> Path:
        return self.ops_dir / "metrics_trend.svg"

    @property
    def metrics_trend_png(self) -> Path:
        return self.ops_dir / "metrics_trend.png"

    @property
    def metrics_trend_md(self) -> Path:
        return self.ops_dir / "metrics_trend.md"

    def ensure_dirs(self) -> None:
        for d in (self.state_dir, self.data_dir, self.recordings_dir, self.ops_dir, self.mirror_loop_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_state_store(sandbox_root: Path | str | None = None) -> StateStore:
    """Resolve the active StateStore dynamically (respecting `AALC_STATE_ROOT` in tests)."""
    return StateStore.from_env(sandbox_root=sandbox_root)


__all__ = ["REPO_ROOT", "StateStore", "get_state_store"]
