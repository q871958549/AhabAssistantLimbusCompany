"""Non-blocking Linux desktop notifications for AALC autonomous mode & failure alerts.

Prevents silent multi-hour failure backoffs by surfacing deduplicated desktop toasts
via `notify-send` while automatically no-oping inside unit test sandboxes (`AALC_STATE_ROOT`)
unless an explicit `sender` callback is provided.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from module.state_store import StateStore, get_state_store


def _default_notify_sender(title: str, body: str, urgency: str) -> bool:
    if os.environ.get("AALC_DISABLE_NOTIFY", "").strip() == "1":
        return False
    # Never fire real host desktop notifications when running inside a test sandbox.
    if os.environ.get("AALC_STATE_ROOT", "").strip():
        return False
    binary = shutil.which("notify-send")
    if not binary:
        return False
    try:
        proc = subprocess.run(
            [binary, "-a", "AALC Control", "-u", urgency, title, body],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _load_notify_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_notify_state(path: Path, data: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def send_ops_alert(
    key: str,
    title: str,
    body: str,
    *,
    urgency: str = "normal",
    cooldown_sec: float = 1800.0,
    now: float | None = None,
    store: StateStore | None = None,
    sender: Callable[[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    """Record and emit a deduplicated desktop alert if outside `cooldown_sec`."""
    resolved_store = store or get_state_store()
    state_path = resolved_store.notify_state
    state = _load_notify_state(state_path)
    now_ts = time.time() if now is None else float(now)

    prev = state.get(key) if isinstance(state.get(key), dict) else {}
    last_ts = float(prev.get("last_ts", 0.0) or 0.0)
    if last_ts > 0 and (now_ts - last_ts) < max(0.0, float(cooldown_sec)):
        return {"sent": False, "suppressed": True, "key": key, "last_ts": last_ts}

    send_fn = sender or _default_notify_sender
    delivered = bool(send_fn(title, body, urgency))
    state[key] = {
        "last_ts": now_ts,
        "title": title,
        "body": body,
        "urgency": urgency,
        "delivered": delivered,
        "count": int(prev.get("count", 0) or 0) + 1,
    }
    _save_notify_state(state_path, state)
    return {"sent": delivered, "suppressed": False, "key": key, "count": state[key]["count"]}


def list_recent_alerts(store: StateStore | None = None, *, limit: int = 10) -> list[dict[str, Any]]:
    """Return recent alert records ordered newest-first for CLI and Web UI."""
    resolved_store = store or get_state_store()
    state = _load_notify_state(resolved_store.notify_state)
    rows: list[dict[str, Any]] = []
    for k, val in state.items():
        if isinstance(val, dict):
            rows.append({"key": k, **val})
    rows.sort(key=lambda r: float(r.get("last_ts", 0.0) or 0.0), reverse=True)
    return rows[: max(1, int(limit))]


__all__ = ["list_recent_alerts", "send_ops_alert"]
