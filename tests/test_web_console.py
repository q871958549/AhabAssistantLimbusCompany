"""End-to-end tests for the local lightweight AALC Web Control Tower (`web_console.py`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from module.expert.team_data import save_roster
from module.state_store import StateStore
from scripts.ops import stamina_stockpile
from scripts.ops.web_console import create_console_server, validate_bind_host


def _http_request(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, str, bytes]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


def test_web_console_rejects_non_loopback_without_allow_lan() -> None:
    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    assert validate_bind_host("localhost") == "localhost"
    assert validate_bind_host("::1") == "::1"
    with pytest.raises(ValueError, match="non-loopback"):
        validate_bind_host("0.0.0.0")
    assert validate_bind_host("0.0.0.0", allow_lan=True) == "0.0.0.0"


def test_web_console_ephemeral_server_routes(monkeypatch, tmp_path: Path) -> None:
    store = StateStore.from_env(sandbox_root=tmp_path / "sb")
    store.ensure_dirs()
    store.game_kb.write_bytes(b"k" * 2048)
    save_roster({"owned_identities": ["10512"], "owned_egos": [], "teams": {}, "identity_notes": {}}, store.account_roster)

    monkeypatch.setattr(
        stamina_stockpile,
        "_systemctl_user",
        lambda *a, **_kw: SimpleNamespace(returncode=0, stdout="enabled\n"),
    )
    monkeypatch.setattr(stamina_stockpile, "close_managed_game", lambda: False)

    srv = create_console_server("127.0.0.1", 0, store=store, query_timers=False)
    host, port = srv.server_address[:2]
    base = f"http://{host}:{port}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Index HTML
        code, ctype, raw = _http_request(f"{base}/")
        assert code == 200 and "text/html" in ctype
        assert "AALC 本地控制塔" in raw.decode("utf-8")

        # 2. Status JSON
        code, ctype, raw = _http_request(f"{base}/api/status")
        assert code == 200 and "application/json" in ctype
        snap = json.loads(raw.decode("utf-8"))
        assert snap["mode"] == "paused"

        # 3. Mode switching (auto -> pause) + validation error
        code, _, raw = _http_request(f"{base}/api/mode", method="POST", payload={"mode": "auto", "target_modules": 100})
        assert code == 200 and json.loads(raw.decode("utf-8"))["mode"] == "auto_cycle"

        code, _, raw = _http_request(f"{base}/api/mode", method="POST", payload={"mode": "invalid_mode"})
        assert code == 400

        code, _, raw = _http_request(f"{base}/api/mode", method="POST", payload={"mode": "pause"})
        assert code == 200 and json.loads(raw.decode("utf-8"))["mode"] == "paused"

        _, _, html = _http_request(f"{base}/")
        assert b"saveBoxRow(this.dataset.id)" in html and b"queueBox()" in html

        # 4. BOX update + list
        code, _, raw = _http_request(
            f"{base}/api/box",
            method="POST",
            payload={"id": "10512", "level": 65, "uptie": 4, "note": "Web更新核实"},
        )
        assert code == 200 and json.loads(raw.decode("utf-8"))["ok"] is True

        code, _, raw = _http_request(f"{base}/api/box")
        box_items = json.loads(raw.decode("utf-8"))["items"]
        assert len(box_items) == 1 and box_items[0]["level"] == 65 and box_items[0]["uptie"] == 4
        assert box_items[0]["note"] == "Web更新核实"
        code, _, raw = _http_request(f"{base}/api/box/sync", method="POST", payload={})
        assert code == 200 and json.loads(raw)["sync"]["pending"]["reasons"] == ["manual"]
        _, _, raw = _http_request(f"{base}/api/box")
        assert json.loads(raw)["sync"]["pending"] and "egos" in json.loads(raw)

        # 5. Doctor check
        code, _, raw = _http_request(f"{base}/api/doctor", method="POST", payload={"clean": False})
        assert code == 200 and json.loads(raw.decode("utf-8"))["ok"] is True

        # 6. Dynamic SVG fallback when metrics_trend.svg is not yet written on disk
        code, ctype, raw = _http_request(f"{base}/api/trend.svg")
        assert code == 200 and "image/svg+xml" in ctype
        assert raw.decode("utf-8").lstrip().startswith("<svg")

        # 7. Latest frame 404 before screenshot exists, 200 PNG after
        code, _, _ = _http_request(f"{base}/api/latest-frame.png")
        assert code == 404
        (store.ops_dir / "latest_inspect.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        code, ctype, raw = _http_request(f"{base}/api/latest-frame.png")
        assert code == 200 and "image/png" in ctype and raw.startswith(b"\x89PNG")
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
