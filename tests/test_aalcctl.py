"""Tests for desktop alert deduplication (`ops_notify`) and unified `aalcctl` control plane."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from module.expert.team_data import save_roster
from module.ops_notify import list_recent_alerts, send_ops_alert
from module.state_store import StateStore
from scripts.ops import aalcctl, stamina_stockpile


def test_ops_notify_deduplicates_within_cooldown_and_lists_newest_first(tmp_path: Path) -> None:
    store = StateStore.from_env(sandbox_root=tmp_path / "sb")
    sent: list[tuple[str, str, str]] = []

    def fake_sender(title: str, body: str, urgency: str) -> bool:
        sent.append((title, body, urgency))
        return True

    r1 = send_ops_alert("fail:ocr", "Title 1", "Body 1", urgency="critical", cooldown_sec=600, now=1000.0, store=store, sender=fake_sender)
    assert r1["sent"] is True and r1["suppressed"] is False and r1["count"] == 1

    r2 = send_ops_alert("fail:ocr", "Title 1", "Body 1", urgency="critical", cooldown_sec=600, now=1200.0, store=store, sender=fake_sender)
    assert r2["sent"] is False and r2["suppressed"] is True

    r3 = send_ops_alert("mode:auto", "Title 2", "Body 2", urgency="normal", cooldown_sec=60, now=1300.0, store=store, sender=fake_sender)
    assert r3["sent"] is True and len(sent) == 2

    recent = list_recent_alerts(store)
    assert [a["key"] for a in recent] == ["mode:auto", "fail:ocr"]


def test_stockpile_failure_triggers_alert_only_at_two_or_more_failures(monkeypatch, tmp_path: Path) -> None:
    store = StateStore.from_env(sandbox_root=tmp_path / "sb")
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        stamina_stockpile,
        "send_ops_alert",
        lambda key, title, body, **kw: alerts.append((key, kw.get("urgency", "normal"))) or {"sent": True},
    )
    ledger: dict = {}
    stamina_stockpile._record_failure(ledger, "first_glitch", store.stamina_ledger)
    assert alerts == []
    stamina_stockpile._record_failure(ledger, "second_glitch", store.stamina_ledger)
    assert alerts == [("stockpile_failure:second_glitch", "normal")]
    stamina_stockpile._record_failure(ledger, "third_glitch", store.stamina_ledger)
    assert alerts[-1] == ("stockpile_failure:third_glitch", "critical")


def test_aalcctl_snapshot_modes_box_and_doctor(monkeypatch, tmp_path: Path) -> None:
    store = StateStore.from_env(sandbox_root=tmp_path / "sb")
    store.ensure_dirs()
    store.game_kb.write_bytes(b"x" * 2048)
    store.mirror_loop_state.write_text(json.dumps({"phase": "PAUSED", "paused_phase": "STARTING"}), encoding="utf-8")

    monkeypatch.setattr(
        stamina_stockpile,
        "_systemctl_user",
        lambda *a, **_kw: SimpleNamespace(returncode=0, stdout="enabled\n"),
    )
    monkeypatch.setattr(stamina_stockpile, "close_managed_game", lambda: True)

    # 1. Mode switching: auto -> pause -> mirror -> stockpile
    res_auto = aalcctl.switch_mode("auto", target_modules=100, store=store)
    assert res_auto["ok"] is True and res_auto["mode"] == "auto_cycle"

    snap_auto = aalcctl.collect_control_snapshot(store, query_timers=False)
    assert snap_auto["mode"] == "auto_cycle"
    assert snap_auto["resources"]["target_modules"] == 100

    res_pause = aalcctl.switch_mode("pause", store=store)
    assert res_pause["mode"] == "paused" and res_pause["closed_idle_game"] is True
    assert aalcctl.collect_control_snapshot(store, query_timers=False)["mode"] == "paused"

    res_mirror = aalcctl.switch_mode("mirror", store=store)
    assert res_mirror["mode"] == "mirror_active"
    assert aalcctl.collect_control_snapshot(store, query_timers=False)["mode"] == "mirror_active"

    # 2. BOX roster list & set
    save_roster({"owned_identities": ["10512"], "owned_egos": [], "teams": {}, "identity_notes": {}}, store.account_roster)
    upd = aalcctl.update_box_entry("10512", level=65, uptie=4, note="已拉满四阶", store=store)
    assert upd["ok"] is True and upd["entry"]["uptie"] == 4
    box_rows = aalcctl.list_box_entries(store)
    assert len(box_rows) == 1
    assert box_rows[0]["id"] == "10512"
    assert box_rows[0]["sinner"] == "默尔索"
    assert box_rows[0]["level"] == 65 and box_rows[0]["uptie"] == 4

    # 3. Doctor hygiene & stale screenshot cleanup
    old_png = store.ops_dir / "diag_old.png"
    keep_png = store.ops_dir / "metrics_trend.png"
    old_png.write_bytes(b"png")
    keep_png.write_bytes(b"png")
    old_mtime = 1_700_000_000.0
    os.utime(old_png, (old_mtime, old_mtime))

    doc_dry = aalcctl.run_doctor(store, clean=False, now=old_mtime + 10 * 86400)
    assert doc_dry["ok"] is True and doc_dry["stale_screenshots"] == 1 and old_png.is_file()

    doc_clean = aalcctl.run_doctor(store, clean=True, now=old_mtime + 10 * 86400)
    assert doc_clean["ok"] is True and doc_clean["removed_screenshots"] == ["diag_old.png"]
    assert not old_png.exists() and keep_png.is_file()
