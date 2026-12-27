"""Unified AALC Control CLI (`aalcctl`) — single entrypoint for status, modes, BOX, doctor, and UI.

Replaces memorizing 42 ad-hoc `scripts/ops/*.py` commands with one cohesive,
StateStore-backed control surface shared by both CLI and the local Web Control Tower.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module import box_sync  # noqa: E402
from module.expert.policy_gate import PolicyGate  # noqa: E402
from module.expert.run_metrics import RunMetricsLedger, compute_period_summary  # noqa: E402
from module.expert.team_data import SINNER_NAMES_ZH, load_roster, set_identity_notes  # noqa: E402
from module.ops_notify import list_recent_alerts  # noqa: E402
from module.state_store import StateStore, get_state_store  # noqa: E402
from scripts.ops import daily_schedule, stamina_stockpile  # noqa: E402
from scripts.ops.mirror_state import read_json  # noqa: E402

STALE_DIAG_AGE_SEC = 7 * 86400
_PROTECTED_OPS_PNGS: frozenset[str] = frozenset({"metrics_trend.png"})


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _query_timer_state(unit: str) -> str:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        state = (proc.stdout or "").strip()
        return state or "inactive"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _load_identity_names_from_kb(kb_sqlite: Path, kind: str = "identity") -> dict[str, str]:
    if not kb_sqlite.is_file():
        return {}
    names: dict[str, str] = {}
    try:
        conn = sqlite3.connect(f"file:{kb_sqlite}?mode=ro", uri=True)
        try:
            for row_id, name in conn.execute("SELECT id, name FROM records WHERE kind = ?", (kind,)):
                if row_id and name:
                    names[str(row_id)] = str(name)
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return names


def _sinner_name_for_identity(identity_id: str) -> str:
    s = str(identity_id).strip()
    if len(s) >= 5 and s.startswith(("1", "2")) and s[1:3].isdigit():
        idx = int(s[1:3]) - 1
        if 0 <= idx < len(SINNER_NAMES_ZH):
            return SINNER_NAMES_ZH[idx]
    return ""


def _read_recent_jsonl(path: Path, limit: int = 8) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for ln in lines[-max(1, int(limit)) :]:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def find_latest_preview_frame(store: StateStore) -> Path | None:
    """Locate the freshest diagnostic or lobby screenshot under `store.ops_dir`."""
    candidates: list[Path] = []
    if not store.ops_dir.is_dir():
        return None
    for pat in ("latest_inspect.png", "diag_updated_lobby.png", "stockpile_*/diag_post_daily_lobby.png", "run_*/lobby_after.png"):
        for p in store.ops_dir.glob(pat):
            if p.is_file():
                candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _resolve_daily_status(st: StateStore) -> tuple[str, str]:
    if st.state_dir == daily_schedule.STATE.parent:
        plan = daily_schedule.DailyPlan()
        return plan.day, plan.status()
    day = daily_schedule.daily_refill.game_day()
    daily_dir = st.state_dir / "daily"
    first_day = read_json(daily_dir / "schedule.json").get("first_day", "")
    if day < first_day:
        return day, "not_due"
    data = read_json(daily_dir / f"{day}.json")
    exp_cnt = data.get("exp_count", int(data.get("exp") is True))
    if (
        data.get("completed") is True
        and exp_cnt == daily_schedule.EXP_TARGET
        and not daily_schedule.daily_refill.needs_post_battle_quote(data.get("refill", {}), day)
    ):
        return day, "complete"
    return day, "pending"


def collect_control_snapshot(
    store: StateStore | None = None,
    *,
    query_timers: bool = True,
) -> dict[str, Any]:
    """Assemble the single authoritative status snapshot for CLI and Web Control Tower."""
    st = store or get_state_store()
    ledger = stamina_stockpile.load_ledger(st.stamina_ledger)
    est = stamina_stockpile.estimate_stamina(ledger)
    daily_day, daily_stat = _resolve_daily_status(st)
    should_wake, wake_reason = stamina_stockpile.should_wake(ledger, daily_stat)

    loop_state = read_json(st.mirror_loop_state)
    if not isinstance(loop_state, dict):
        loop_state = {}
    mirror_phase = loop_state.get("phase")

    try:
        from scripts.ops import watchdog_mirror as wd

        runners, games = wd.scan_procs()
    except Exception:
        runners, games = [], []

    enabled = bool(ledger.get("enabled", False))
    auto_cycle = bool(ledger.get("auto_resume_mirror", False))
    if enabled and auto_cycle:
        mode = "auto_cycle"
        target_num = ledger.get("target_modules") or stamina_stockpile.DEFAULT_TARGET_MODULES
        mode_label = f"自动闭环（满 {target_num} 饼刷牢 / <{stamina_stockpile.MIN_MODULES_STOP_FLOOR} 饼攒饼）"
    elif enabled:
        mode = "stockpile_only"
        mode_label = "纯攒饼 + 每日任务"
    elif mirror_phase and mirror_phase != "PAUSED":
        mode = "mirror_active"
        mode_label = f"自动刷镜牢中（{mirror_phase}）"
    else:
        mode = "paused"
        mode_label = "已安全暂停"

    failures = int(ledger.get("consecutive_failures", 0) or 0)
    if wake_reason == "failure_backoff" or failures >= stamina_stockpile.FAILURE_BACKOFF_LIMIT:
        health_level = "backoff"
    elif failures > 0:
        health_level = "warning"
    else:
        health_level = "healthy"

    policy_version = 0
    if st.learned_memory.parent.is_dir():
        try:
            policy_version = int(PolicyGate(memory_path=st.learned_memory).status().get("current_version", 0) or 0)
        except Exception:
            policy_version = 0

    metrics_rows = RunMetricsLedger(st.run_metrics).load_all() if st.run_metrics.is_file() else []
    recent_60 = metrics_rows[-60:]
    kpi_summary = compute_period_summary(recent_60)
    total_casts = int(kpi_summary.get("total_ego_casts", 0) or 0)
    total_waste = int(kpi_summary.get("total_ego_waste", 0) or 0)
    ego_waste_rate = round(total_waste / total_casts * 100.0, 1) if total_casts > 0 else 0.0
    latest_frame = find_latest_preview_frame(st)

    timers = (
        {
            "stockpile": _query_timer_state(stamina_stockpile.TIMER_UNIT),
            "mirror_loop": _query_timer_state("aalc-mirror-loop.timer"),
            "daily": _query_timer_state(stamina_stockpile.DAILY_TIMER_UNIT),
        }
        if query_timers
        else {"stockpile": "skipped", "mirror_loop": "skipped", "daily": "skipped"}
    )

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "mode_label": mode_label,
        "health": {
            "ok": health_level == "healthy",
            "level": health_level,
            "consecutive_failures": failures,
            "last_error": ledger.get("last_error"),
            "last_failure_iso": ledger.get("last_failure_iso"),
            "should_wake": should_wake,
            "wake_reason": wake_reason,
        },
        "resources": {
            "modules": ledger.get("modules"),
            "target_modules": ledger.get("target_modules"),
            "stop_floor_modules": stamina_stockpile.MIN_MODULES_STOP_FLOOR,
            "auto_resume_mirror": auto_cycle,
            "observed_stamina": ledger.get("stamina"),
            "observed_iso": ledger.get("observed_iso"),
            "estimated_stamina": est.get("estimated_stamina"),
            "stamina_cap": est.get("stamina_cap"),
            "wake_threshold": est.get("wake_threshold"),
            "sec_to_wake": est.get("sec_to_wake"),
            "next_wake_iso": est.get("next_wake_iso"),
            "full_iso": est.get("full_iso"),
            "daily_day": daily_day,
            "daily_status": daily_stat,
        },
        "runtime": {
            "games_running": len(games),
            "runners_running": len(runners),
            "mirror_loop_phase": mirror_phase,
            "mirror_wait_reason": loop_state.get("wait_reason"),
            "timers": timers,
            "latest_frame": str(latest_frame) if latest_frame else None,
            "trend_svg_exists": st.metrics_trend_svg.is_file(),
        },
        "kpi": {
            "policy_version": policy_version,
            "total_runs_recorded": len(metrics_rows),
            "window_runs": kpi_summary.get("count", 0),
            "avg_floor": kpi_summary.get("avg_floor", 0.0),
            "avg_min": kpi_summary.get("avg_min", 0.0),
            "zero_casualty_rate": kpi_summary.get("zero_cas_rate", 0.0),
            "ego_waste_count": total_waste,
            "ego_casts": total_casts,
            "ego_waste_rate": ego_waste_rate,
            "recent_runs": metrics_rows[-8:][::-1],
        },
        "recent_nav_events": _read_recent_jsonl(st.page_nav_events, limit=6)[::-1],
        "recent_alerts": list_recent_alerts(st, limit=6),
    }


def switch_mode(
    target_mode: str,
    *,
    target_modules: int = stamina_stockpile.DEFAULT_TARGET_MODULES,
    wake_margin: int = stamina_stockpile.DEFAULT_WAKE_MARGIN,
    store: StateStore | None = None,
) -> dict[str, Any]:
    """Safely switch between `auto`, `stockpile`, `mirror`, and `pause` modes."""
    st = store or get_state_store()
    st.ensure_dirs()
    ledger = stamina_stockpile.load_ledger(st.stamina_ledger)
    now_ts = time.time()

    if target_mode in ("auto", "stockpile"):
        auto_resume = target_mode == "auto"
        eff_target = int(target_modules) if auto_resume else ledger.get("target_modules")
        is_en = stamina_stockpile._systemctl_user("is-enabled", stamina_stockpile.DAILY_TIMER_UNIT)
        if is_en.returncode == 0 and is_en.stdout.strip() == "enabled":
            ledger["prev_daily_timer_enabled"] = True
            stamina_stockpile._systemctl_user("disable", "--now", stamina_stockpile.DAILY_TIMER_UNIT)
        ledger.update(
            enabled=True,
            refill_tier=3,
            wake_margin=int(wake_margin),
            regen_sec_per_point=stamina_stockpile.REGEN_SEC_PER_POINT,
            target_modules=eff_target,
            auto_resume_mirror=auto_resume,
            target_reached=False,
            consecutive_failures=0,
            last_error=None,
            enabled_at=now_ts,
            enabled_iso=stamina_stockpile._iso(now_ts),
        )
        stamina_stockpile.save_ledger(ledger, st.stamina_ledger)
        pause_reason = (
            f"攒饼模式运行中（满 {eff_target} 饼自动恢复刷牢）"
            if auto_resume and isinstance(eff_target, int)
            else "攒饼模式运行中（3次换体+临满体压饼+压完即退）"
        )
        stamina_stockpile._pause_mirror_loop(
            wait_reason=pause_reason,
            loop_state_path=st.mirror_loop_state,
            loop_lock_path=st.mirror_loop_lock,
        )
        stamina_stockpile.enable_stockpile_timer()
        return {"ok": True, "mode": "auto_cycle" if auto_resume else "stockpile_only", "target_modules": eff_target}

    if target_mode == "mirror":
        info = stamina_stockpile.handoff_to_mirror_loop(
            ledger,
            ledger_path=st.stamina_ledger,
            loop_state_path=st.mirror_loop_state,
            loop_lock_path=st.mirror_loop_lock,
        )
        return {"ok": True, "mode": "mirror_active", **info}

    if target_mode == "pause":
        ledger["enabled"] = False
        ledger["disabled_at"] = now_ts
        ledger["disabled_iso"] = stamina_stockpile._iso(now_ts)
        stamina_stockpile.save_ledger(ledger, st.stamina_ledger)
        stamina_stockpile._systemctl_user("disable", "--now", stamina_stockpile.TIMER_UNIT)
        stamina_stockpile._pause_mirror_loop(
            wait_reason="用户通过 aalcctl 安全暂停",
            loop_state_path=st.mirror_loop_state,
            loop_lock_path=st.mirror_loop_lock,
        )
        closed = stamina_stockpile.close_managed_game()
        return {"ok": True, "mode": "paused", "closed_idle_game": closed}

    raise ValueError(f"Unsupported mode: {target_mode!r}")


def list_box_entries(store: StateStore | None = None) -> list[dict[str, Any]]:
    """Return owned identities enriched with sinner name, KB display name, level, uptie, and note."""
    st = store or get_state_store()
    roster = load_roster(st.account_roster)
    kb_names = _load_identity_names_from_kb(st.game_kb)
    owned = list(roster.get("owned_identities") or [])
    notes = dict(roster.get("identity_notes") or {})
    all_ids = sorted(set(owned) | set(notes.keys()))
    rows: list[dict[str, Any]] = []
    for iid in all_ids:
        meta = notes.get(iid) if isinstance(notes.get(iid), dict) else {}
        rows.append(
            {
                "id": iid,
                "sinner": _sinner_name_for_identity(iid),
                "name": kb_names.get(iid) or str(meta.get("name") or iid),
                "owned": iid in owned,
                "level": meta.get("level"),
                "uptie": meta.get("uptie"),
                "note": str(meta.get("note") or ""),
                "source": str(meta.get("source") or ""),
                "verified_at": str(meta.get("verified_at") or ""),
            }
        )
    return rows


def box_snapshot(store: StateStore) -> dict[str, Any]:
    roster = load_roster(store.account_roster)
    names = _load_identity_names_from_kb(store.game_kb, "ego")
    notes = roster.get("ego_notes") or {}
    egos = [{"id": k, "name": names.get(k, notes.get(k, {}).get("name") or k), "sinner": _sinner_name_for_identity(k),
             "uptie": notes.get(k, {}).get("uptie")} for k in roster["owned_egos"]]
    return {"ok": True, "items": list_box_entries(store), "egos": egos, "sync": box_sync.status(store)}


def request_box_sync(store: StateStore, full: bool = False) -> dict[str, Any]:
    state = box_sync.queue_scan(store, "manual", full=full)
    return {"ok": True, "sync": state, "calibrated": (store.box_evidence / "controls.npz").is_file()}


def update_box_entry(
    identity_id: str,
    *,
    level: int | None = None,
    uptie: int | None = None,
    note: str | None = None,
    store: StateStore | None = None,
) -> dict[str, Any]:
    """Update level/uptie/note for one identity under the atomic roster lock."""
    clean_id = str(identity_id).strip()
    if not clean_id:
        raise ValueError("identity_id cannot be empty")
    fields: dict[str, Any] = {"source": "aalcctl"}
    if level is not None:
        if not (1 <= int(level) <= 100):
            raise ValueError("level must be in [1, 100]")
        fields["level"] = int(level)
    if uptie is not None:
        if not (1 <= int(uptie) <= 4):
            raise ValueError("uptie must be in [1, 4]")
        fields["uptie"] = int(uptie)
    if note is not None:
        fields["note"] = str(note).strip()
    st = store or get_state_store()
    stamp = datetime.now().strftime("%Y-%m-%d")
    merged = set_identity_notes({clean_id: fields}, roster_path=st.account_roster, verified_at=stamp)
    return {"ok": True, "id": clean_id, "entry": merged.get(clean_id, {})}


def run_doctor(
    store: StateStore | None = None,
    *,
    clean: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Run fast health, hygiene, and governance checks; optionally prune >7d loose PNGs."""
    from module.expert.replay_gate import DEFAULT_CORPUS_PATH, check_candidate_invariants
    from module.expert.self_audit import load_learned_memory

    st = store or get_state_store()
    now_ts = time.time() if now is None else float(now)
    checks: list[dict[str, Any]] = []

    stray_py = sorted(p.name for p in st.ops_dir.glob("*.py")) if st.ops_dir.is_dir() else []
    checks.append(
        {
            "name": "ops_no_stray_scripts",
            "ok": len(stray_py) == 0,
            "detail": "clean" if not stray_py else f"stray scripts: {stray_py}",
        }
    )

    kb_ok = st.game_kb.is_file() and st.game_kb.stat().st_size > 1024
    checks.append(
        {
            "name": "game_kb_present",
            "ok": kb_ok,
            "detail": str(st.game_kb) if kb_ok else f"missing: {st.game_kb}",
        }
    )

    corpus_ok = DEFAULT_CORPUS_PATH.is_file()
    mem_violations = (
        check_candidate_invariants(load_learned_memory(st.learned_memory), baseline_memory=load_learned_memory(st.learned_memory))
        if st.learned_memory.is_file()
        else []
    )
    checks.append(
        {
            "name": "policy_and_replay_corpus",
            "ok": corpus_ok and len(mem_violations) == 0,
            "detail": "ok" if (corpus_ok and not mem_violations) else f"corpus={corpus_ok} violations={mem_violations}",
        }
    )

    stale_pngs: list[Path] = []
    if st.ops_dir.is_dir():
        for png in sorted(st.ops_dir.glob("*.png")):
            if png.name in _PROTECTED_OPS_PNGS:
                continue
            if (now_ts - png.stat().st_mtime) >= STALE_DIAG_AGE_SEC:
                stale_pngs.append(png)

    removed: list[str] = []
    if clean and stale_pngs:
        for png in stale_pngs:
            try:
                png.unlink()
                removed.append(png.name)
            except OSError:
                continue

    checks.append(
        {
            "name": "ops_loose_screenshots",
            "ok": True,
            "detail": f"removed={len(removed)}" if clean else f"stale_over_7d={len(stale_pngs)}",
        }
    )

    overall_ok = all(bool(c["ok"]) for c in checks)
    return {
        "ok": overall_ok,
        "checks": checks,
        "stale_screenshots": len(stale_pngs),
        "removed_screenshots": removed,
    }


def _format_status_human(snap: dict[str, Any]) -> str:
    res = snap["resources"]
    hl = snap["health"]
    rt = snap["runtime"]
    kpi = snap["kpi"]
    icon = "✅" if hl["ok"] else ("🚨" if hl["level"] == "backoff" else "⚠️")
    lines = [
        f"=== AALC 控制塔实况 ({snap['generated_at']}) ===",
        f"模式     : {snap['mode_label']}",
        f"健康状态 : {icon} {hl['level']} (连续失败={hl['consecutive_failures']}"
        + (f", 最近错误={hl['last_error']}" if hl.get("last_error") else "")
        + ")",
        f"模块(饼) : {res['modules']} / 目标 {res['target_modules'] or '-'} (停机线 <{res['stop_floor_modules']})",
        f"推算体力 : {res['estimated_stamina']}/{res['stamina_cap']} (下次唤醒: {res['next_wake_iso'] or '-'})",
        f"今日日常 : {res['daily_day']} -> {res['daily_status']}",
        f"运行进程 : 游戏={rt['games_running']} | 执行器={rt['runners_running']} | 镜牢协调器={rt['mirror_loop_phase'] or '-'}",
        f"定时器   : stockpile={rt['timers']['stockpile']} | mirror_loop={rt['timers']['mirror_loop']} | daily={rt['timers']['daily']}",
        f"近{kpi['window_runs']}局指标: 策略=v{kpi['policy_version']} | 均层={kpi['avg_floor']} | 均时={kpi['avg_min']}m | 零减员={kpi['zero_casualty_rate']}% | E.G.O浪费={kpi['ego_waste_count']}/{kpi['ego_casts']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AALC 统一控制入口 (状态 / 模式切换 / BOX名册 / 健康自检 / 本地Web控制塔)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="一屏查看模式、饼数、推算体力、定时器与近期KPI")
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_md = sub.add_parser("mode", help="安全切换运行模式 (auto / stockpile / mirror / pause)")
    p_md.add_argument("target_mode", choices=["auto", "stockpile", "mirror", "pause"])
    p_md.add_argument("--target", type=int, default=stamina_stockpile.DEFAULT_TARGET_MODULES, help="auto 模式攒饼目标")

    p_bx = sub.add_parser("box", help="查看或更新账号 BOX 人格等级与同步阶数")
    bx_sub = p_bx.add_subparsers(dest="box_cmd", required=True)
    p_bxl = bx_sub.add_parser("list", help="列出已拥有与已备注的人格")
    p_bxl.add_argument("--json", action="store_true", dest="as_json")
    p_sync = bx_sub.add_parser("sync", help="排队等待独立游戏窗口空闲")
    p_sync.add_argument("--full", action="store_true", help="逐卡复核全部人格")
    bx_sub.add_parser("status", help="展示排队进度和最近回执")
    p_bxs = bx_sub.add_parser("set", help="更新指定人格的等级/同步阶数/备注")
    p_bxs.add_argument("identity_id", help="5位人格ID，例如 10512")
    p_bxs.add_argument("--level", type=int, default=None)
    p_bxs.add_argument("--uptie", type=int, default=None)
    p_bxs.add_argument("--note", default=None)

    p_doc = sub.add_parser("doctor", help="检查目录卫生、知识库、策略不变式并可选清理过期临时图")
    p_doc.add_argument("--clean", action="store_true", help="清理 logs/ops 顶层超过 7 天的临时截图")
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    p_tr = sub.add_parser("trend", help="重算并刷新近 60 局 SVG/PNG/MD 指标趋势图")
    p_tr.add_argument("--last", type=int, default=60)

    p_ui = sub.add_parser("ui", help="启动本地轻量 Web 控制塔 (默认 http://127.0.0.1:8765)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--allow-lan", action="store_true", help="显式允许绑定非本地回环地址")

    args = parser.parse_args(argv)

    if args.command == "status":
        snap = collect_control_snapshot()
        _emit(json.dumps(snap, ensure_ascii=False, indent=2) if args.as_json else _format_status_human(snap))
        return 0

    if args.command == "mode":
        res = switch_mode(args.target_mode, target_modules=args.target)
        _emit(json.dumps(res, ensure_ascii=False))
        return 0

    if args.command == "box":
        if args.box_cmd in {"sync", "status"}:
            st = get_state_store()
            data = request_box_sync(st, args.full) if args.box_cmd == "sync" else box_sync.status(st)
            _emit(json.dumps(data, ensure_ascii=False))
            return 0
        if args.box_cmd == "list":
            rows = list_box_entries()
            if args.as_json:
                _emit(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                _emit(f"BOX 已登记人格: {len(rows)} 项")
                for r in rows:
                    lv = r["level"] if r["level"] is not None else "-"
                    up = r["uptie"] if r["uptie"] is not None else "-"
                    note = f" | {r['note']}" if r["note"] else ""
                    _emit(f"  {r['id']} [{r['sinner'] or '--'}] {r['name']} | LV={lv} 阶={up}{note}")
            return 0
        res = update_box_entry(args.identity_id, level=args.level, uptie=args.uptie, note=args.note)
        _emit(json.dumps(res, ensure_ascii=False))
        return 0

    if args.command == "doctor":
        rep = run_doctor(clean=bool(args.clean))
        if args.as_json:
            _emit(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            tag = "PASS" if rep["ok"] else "FAIL"
            _emit(f"[DOCTOR] status={tag} stale_pngs={rep['stale_screenshots']} removed={len(rep['removed_screenshots'])}")
            for c in rep["checks"]:
                mark = "OK" if c["ok"] else "ERR"
                _emit(f"  [{mark}] {c['name']}: {c['detail']}")
        return 0 if rep["ok"] else 1

    if args.command == "trend":
        from scripts.ops import run_metrics as rm_cli

        return rm_cli.main(["trend", "--last", str(args.last)])

    if args.command == "ui":
        from scripts.ops.web_console import serve_console

        serve_console(host=args.host, port=args.port, allow_lan=bool(args.allow_lan))
        return 0

    return 2


__all__ = [
    "SimpleNamespace",
    "collect_control_snapshot",
    "find_latest_preview_frame",
    "list_box_entries",
    "main",
    "run_doctor",
    "switch_mode",
    "update_box_entry",
]


if __name__ == "__main__":
    sys.exit(main())
