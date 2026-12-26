"""Per-run KPI ledger (floor, duration, casualties, E.G.O waste) and trend renderer."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_METRICS_LEDGER_PATH = Path("recordings/run_metrics.jsonl")
DEFAULT_OPS_DIR = Path("logs/ops")
_SKIP_OUTCOMES: frozenset[str] = frozenset({"stopped_low_modules", "lobby_ocr_failed", "running", ""})
_FAVORED_MARKERS: tuple[str, ...] = ("优势", "压倒", "FAVORED", "DOMINATING")
_BAD_RECHECK_MARKERS: tuple[str, ...] = ("绝对劣势", "劣势", "HOPELESS", "STRUGGLING", "UNFAVORABLE")
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/harmonyos-sans/HarmonyOS_Sans_SC.ttf",
    "/usr/share/fonts/TTF/MiSans-Normal.ttf",
    "/usr/share/fonts/MapleMono-NF-CN/MapleMono-NF-CN-Regular.ttf",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
)


def _is_favored(label: Any) -> bool:
    s = str(label or "").upper()
    return any(tok in s for tok in _FAVORED_MARKERS)


def _is_bad_recheck(label: Any) -> bool:
    s = str(label or "").upper()
    return any(tok in s for tok in _BAD_RECHECK_MARKERS)


def extract_ego_waste(summary: dict[str, Any], review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Derive verifiable E.G.O cast and waste counts from battle_events and telemetry."""
    telemetry = summary.get("telemetry") if isinstance(summary.get("telemetry"), dict) else {}
    battle_events = summary.get("battle_events") if isinstance(summary.get("battle_events"), list) else []

    obs_casts = 0
    waste_favored = 0
    waste_cancelled = 0
    waste_heal_blocked = 0
    has_obs = False
    seen_turns: set[tuple[Any, ...]] = set()

    for ev in battle_events:
        if not isinstance(ev, dict):
            continue
        floor = ev.get("floor")
        rows = ev.get("clash_observations")
        if not isinstance(rows, list) or not rows:
            continue
        has_obs = True
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            marker = row.get("marker")
            key = (floor, row.get("attempt"), *(marker if isinstance(marker, list) else [idx]))
            if key in seen_turns:
                continue
            seen_turns.add(key)

            departed = row.get("departed")
            cards = row.get("clash_cards")
            if isinstance(cards, list):
                for card in cards:
                    if not isinstance(card, dict) or not card.get("loaded"):
                        continue
                    obs_casts += 1
                    before = card.get("before")
                    recheck = card.get("recheck")
                    if _is_favored(before):
                        waste_favored += 1
                    elif card.get("defense_requested") is True or card.get("badge_gone") is True:
                        waste_cancelled += 1
                    elif departed is False and _is_bad_recheck(recheck):
                        waste_cancelled += 1

            support = row.get("support")
            if isinstance(support, dict) and support.get("loaded"):
                obs_casts += 1
                if support.get("block") or support.get("heal_blocked"):
                    waste_heal_blocked += 1
                elif departed is False and not support.get("retained"):
                    waste_cancelled += 1

    # Also capture explicit summary counts from cycle_review.high_floor_clashes when present.
    if isinstance(review, dict):
        hfc = review.get("high_floor_clashes")
        if isinstance(hfc, dict):
            extra_blocked = int(hfc.get("heal_blocked", 0) or 0)
            if extra_blocked > waste_heal_blocked:
                waste_heal_blocked = extra_blocked
            if int(hfc.get("boards", 0) or 0) > 0:
                has_obs = True

    telemetry_casts = (
        int(telemetry.get("ego_overrides", 0) or 0)
        + int(telemetry.get("proactive_heals", 0) or 0)
        + int(telemetry.get("proactive_sp_egos", 0) or 0)
    )
    ego_casts = max(obs_casts, telemetry_casts)
    waste_count = waste_favored + waste_cancelled + waste_heal_blocked
    if ego_casts > 0 and waste_count > ego_casts:
        ego_casts = waste_count
    waste_rate = round(waste_count / ego_casts, 4) if ego_casts > 0 else 0.0
    return {
        "ego_casts": ego_casts,
        "ego_waste_count": waste_count,
        "ego_waste_rate": waste_rate,
        "ego_waste_breakdown": {
            "favored_cast": waste_favored,
            "cancelled_or_failed": waste_cancelled,
            "heal_blocked": waste_heal_blocked,
        },
        "ego_telemetry_available": has_obs or telemetry_casts > 0,
    }


def _parse_timestamp(raw: Any, fallback_path: Path) -> str:
    if isinstance(raw, (int, float)) and raw > 0:
        return datetime.fromtimestamp(float(raw)).strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    name = fallback_path.name
    # Try run_YYYYMMDD_HHMMSS / farm_YYYYMMDD_HHMMSS
    parts = name.split("_")
    if len(parts) >= 3 and len(parts[-2]) == 8 and len(parts[-1]) == 6 and parts[-2].isdigit() and parts[-1].isdigit():
        d, t = parts[-2], parts[-1]
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}T{t[:2]}:{t[2:4]}:{t[4:6]}"
    try:
        return datetime.fromtimestamp(fallback_path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
    except OSError:
        return "1970-01-01T00:00:00"


def extract_run_metrics(run_dir: Path | str) -> dict[str, Any] | None:
    """Extract normalized per-run KPIs from a cycle directory."""
    rdir = Path(run_dir)
    summary_path = rdir / "cycle_summary.json"
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(summary, dict):
        return None

    outcome = str(summary.get("outcome") or "").strip()
    if outcome.lower() in _SKIP_OUTCOMES:
        return None

    review: dict[str, Any] | None = None
    review_path = rdir / "cycle_review.json"
    if review_path.is_file():
        try:
            loaded_rev = json.loads(review_path.read_text(encoding="utf-8"))
            if isinstance(loaded_rev, dict):
                review = loaded_rev
        except (OSError, ValueError):
            review = None

    telemetry = summary.get("telemetry") if isinstance(summary.get("telemetry"), dict) else {}
    battle_events = summary.get("battle_events") if isinstance(summary.get("battle_events"), list) else []

    max_floor = int(summary.get("max_floor") or 0)
    start_floor = int(summary.get("start_floor") or 1)
    elapsed_sec = round(float(summary.get("elapsed_sec") or 0.0), 2)
    elapsed_min = round(elapsed_sec / 60.0, 2)
    floors_cleared = max(1, max_floor - start_floor + 1) if max_floor > 0 else 1
    sec_per_floor = round(elapsed_sec / floors_cleared, 1) if elapsed_sec > 0 else 0.0

    casualties_raw = summary.get("casualties")
    if casualties_raw is None:
        casualties_raw = telemetry.get("casualties", 0)
    defeats_raw = summary.get("defeats")
    if defeats_raw is None:
        defeats_raw = telemetry.get("defeats", 0)
    hopeless_raw = summary.get("hopeless_aborts")
    if hopeless_raw is None:
        hopeless_raw = telemetry.get("hopeless_aborts", 0)

    battle_stalls = int(
        summary.get("battle_stalls")
        if summary.get("battle_stalls") is not None
        else sum(1 for ev in battle_events if isinstance(ev, dict) and ev.get("stalled") is True)
    )
    if battle_stalls == 0 and outcome.lower() == "stuck_repeated_battle":
        battle_stalls = 1
    battle_timeouts = int(summary.get("battle_timeouts") or 0)

    ego = extract_ego_waste(summary, review)
    net_sl = summary.get("net_starlight_est")
    if net_sl is None:
        net_sl = summary.get("net_starlight")

    return {
        "run_id": str(summary.get("run_id") or rdir.name),
        "run_dir": str(rdir),
        "timestamp": _parse_timestamp(summary.get("timestamp"), rdir),
        "mode": str(summary.get("mode") or "unknown"),
        "team": summary.get("team"),
        "policy_version": summary.get("policy_version") or summary.get("farm_policy"),
        "outcome": outcome,
        "completed": outcome.lower() == "completed",
        "max_floor": max_floor,
        "start_floor": start_floor,
        "elapsed_sec": elapsed_sec,
        "elapsed_min": elapsed_min,
        "sec_per_floor": sec_per_floor,
        "casualties": int(casualties_raw or 0),
        "defeats": int(defeats_raw or 0),
        "hopeless_aborts": int(hopeless_raw or 0),
        "battle_stalls": battle_stalls,
        "battle_timeouts": battle_timeouts,
        "ego_casts": ego["ego_casts"],
        "ego_waste_count": ego["ego_waste_count"],
        "ego_waste_rate": ego["ego_waste_rate"],
        "ego_waste_breakdown": ego["ego_waste_breakdown"],
        "ego_telemetry_available": ego["ego_telemetry_available"],
        "net_starlight": int(net_sl) if isinstance(net_sl, (int, float)) else None,
    }


@contextlib.contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class RunMetricsLedger:
    """Append/upsert JSONL ledger deduplicated by `run_id` and sorted chronologically."""

    def __init__(self, path: Path | str = DEFAULT_METRICS_LEDGER_PATH) -> None:
        self.path = Path(path)

    def _read_map(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return records
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("run_id"):
                records[str(rec["run_id"])] = rec
        return records

    def _write_map(self, records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(
            records.values(),
            key=lambda r: (str(r.get("timestamp") or ""), str(r.get("run_id") or "")),
        )
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered)
        _atomic_write_text(self.path, (payload + "\n") if payload else "")
        return ordered

    def upsert(self, record: dict[str, Any]) -> dict[str, Any]:
        run_id = str(record.get("run_id") or "").strip()
        if not run_id:
            raise ValueError("record missing run_id")
        with _ledger_lock(self.path):
            records = self._read_map()
            records[run_id] = dict(record)
            self._write_map(records)
        return record

    def backfill(self, ops_dir: Path | str = DEFAULT_OPS_DIR) -> dict[str, Any]:
        root = Path(ops_dir)
        found = 0
        added = 0
        skipped = 0
        if not root.is_dir():
            return {"found": 0, "added": 0, "skipped": 0, "total": 0}
        summaries: list[Path] = []
        for pattern in ("*/cycle_summary.json", "*/*/cycle_summary.json"):
            summaries.extend(root.glob(pattern))
        unique_dirs = sorted({p.parent for p in summaries})
        with _ledger_lock(self.path):
            records = self._read_map()
            for rdir in unique_dirs:
                found += 1
                rec = extract_run_metrics(rdir)
                if rec is None:
                    skipped += 1
                    continue
                if rec["run_id"] not in records:
                    added += 1
                records[rec["run_id"]] = rec
            ordered = self._write_map(records)
        return {"found": found, "added": added, "skipped": skipped, "total": len(ordered)}

    def load_all(self, *, mode: str | None = None, last: int | None = None) -> list[dict[str, Any]]:
        rows = sorted(
            self._read_map().values(),
            key=lambda r: (str(r.get("timestamp") or ""), str(r.get("run_id") or "")),
        )
        if mode:
            rows = [r for r in rows if r.get("mode") == mode]
        if last is not None and last > 0:
            rows = rows[-int(last) :]
        return rows


def _load_font(size: int) -> tuple[ImageFont.ImageFont, bool]:
    for cand in _CJK_FONT_CANDIDATES:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size), True
            except OSError:
                continue
    return ImageFont.load_default(), False


def _xml_esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _moving_avg(values: Sequence[float], window: int = 5) -> list[float]:
    out: list[float] = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def _compute_period_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "avg_floor": 0.0, "avg_min": 0.0, "zero_cas_rate": 0.0, "total_ego_waste": 0, "total_ego_casts": 0}
    total = len(records)
    zero_cas = sum(1 for r in records if int(r.get("casualties") or 0) == 0)
    return {
        "count": total,
        "avg_floor": round(sum(float(r.get("max_floor") or 0) for r in records) / total, 2),
        "avg_min": round(sum(float(r.get("elapsed_min") or 0) for r in records) / total, 1),
        "zero_cas_rate": round(zero_cas / total * 100.0, 1),
        "total_ego_waste": sum(int(r.get("ego_waste_count") or 0) for r in records),
        "total_ego_casts": sum(int(r.get("ego_casts") or 0) for r in records),
    }


compute_period_summary = _compute_period_summary


def _render_svg(records: Sequence[dict[str, Any]], title: str) -> str:
    w, h = 1600, 1000
    panels = [
        (60, 100, 720, 380, "最高层数 (Max Floor)", "floor"),
        (820, 100, 720, 380, "单局用时 (Minutes + MA5)", "time"),
        (60, 560, 720, 380, "减员人数 (Casualties)", "cas"),
        (820, 560, 720, 380, "E.G.O 施放 vs 浪费 (Casts / Waste)", "ego"),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="60" y="58" fill="#f8fafc" font-size="30" font-family="sans-serif" font-weight="bold">{_xml_esc(title)}</text>',
        f'<text x="1540" y="56" fill="#94a3b8" font-size="16" font-family="sans-serif" text-anchor="end">Runs: {len(records)}</text>',
    ]
    n = max(1, len(records))
    for px, py, pw, ph, ptitle, kind in panels:
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#1e293b" stroke="#334155"/>')
        parts.append(f'<text x="{px + 20}" y="{py + 34}" fill="#e2e8f0" font-size="20" font-family="sans-serif" font-weight="bold">{_xml_esc(ptitle)}</text>')
        gx0, gy0, gx1, gy1 = px + 58, py + 58, px + pw - 26, py + ph - 36
        gw, gh = gx1 - gx0, gy1 - gy0

        if kind == "floor":
            vals = [float(r.get("max_floor") or 0) for r in records]
            ymax = max(15.0, max(vals, default=15.0))
            for ref, lbl, col in ((14.0, "14F", "#f59e0b"), (15.0, "15F", "#ef4444")):
                ry = gy1 - (ref / ymax) * gh
                parts.append(f'<line x1="{gx0}" y1="{ry:.1f}" x2="{gx1}" y2="{ry:.1f}" stroke="{col}" stroke-dasharray="6,4" stroke-width="1.5"/>')
                parts.append(f'<text x="{gx1 - 4}" y="{ry - 4:.1f}" fill="{col}" font-size="12" text-anchor="end">{lbl}</text>')
            if records:
                pts = []
                for i, r in enumerate(records):
                    x = gx0 + (i / max(1, n - 1)) * gw if n > 1 else gx0 + gw / 2
                    y = gy1 - (float(r.get("max_floor") or 0) / ymax) * gh
                    pts.append(f"{x:.1f},{y:.1f}")
                    col = "#fb923c" if r.get("mode") == "endless_15f" else "#38bdf8"
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
                parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2" points="{" ".join(pts)}" opacity="0.65"/>')
            for tick in (0, 5, 10, 15):
                ty = gy1 - (tick / ymax) * gh
                parts.append(f'<text x="{gx0 - 8}" y="{ty + 4:.1f}" fill="#94a3b8" font-size="12" text-anchor="end">{tick}</text>')
        elif kind == "time":
            vals = [float(r.get("elapsed_min") or 0) for r in records]
            ymax = max(20.0, max(vals, default=20.0) * 1.1)
            for frac in (0.0, 0.5, 1.0):
                ty = gy1 - frac * gh
                parts.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="#334155" stroke-width="1"/>')
                parts.append(f'<text x="{gx0 - 8}" y="{ty + 4:.1f}" fill="#94a3b8" font-size="12" text-anchor="end">{int(ymax * frac)}m</text>')
            if records:
                pts = []
                ma_pts = []
                mas = _moving_avg(vals, 5)
                for i, v in enumerate(vals):
                    x = gx0 + (i / max(1, n - 1)) * gw if n > 1 else gx0 + gw / 2
                    y = gy1 - (v / ymax) * gh
                    my = gy1 - (mas[i] / ymax) * gh
                    pts.append(f"{x:.1f},{y:.1f}")
                    ma_pts.append(f"{x:.1f},{my:.1f}")
                parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{" ".join(pts)}" opacity="0.55"/>')
                parts.append(f'<polyline fill="none" stroke="#facc15" stroke-width="3" points="{" ".join(ma_pts)}"/>')
        elif kind == "cas":
            vals = [int(r.get("casualties") or 0) for r in records]
            ymax = max(4.0, float(max(vals, default=4)))
            bw = max(3.0, (gw / n) * 0.65)
            for tick in (0, int(ymax // 2), int(ymax)):
                ty = gy1 - (tick / ymax) * gh
                parts.append(f'<text x="{gx0 - 8}" y="{ty + 4:.1f}" fill="#94a3b8" font-size="12" text-anchor="end">{tick}</text>')
            for i, v in enumerate(vals):
                x = gx0 + (i + 0.5) * (gw / n)
                bh = max(2.0 if v > 0 else 0.0, (v / ymax) * gh)
                col = "#22c55e" if v == 0 else "#f87171"
                parts.append(f'<rect x="{x - bw / 2:.1f}" y="{gy1 - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        else:
            casts = [int(r.get("ego_casts") or 0) for r in records]
            wastes = [int(r.get("ego_waste_count") or 0) for r in records]
            ymax = max(5.0, float(max(casts, default=5)))
            bw = max(3.0, (gw / n) * 0.65)
            for tick in (0, int(ymax // 2), int(ymax)):
                ty = gy1 - (tick / ymax) * gh
                parts.append(f'<text x="{gx0 - 8}" y="{ty + 4:.1f}" fill="#94a3b8" font-size="12" text-anchor="end">{tick}</text>')
            for i, (c, wst) in enumerate(zip(casts, wastes)):
                x = gx0 + (i + 0.5) * (gw / n)
                ch = (c / ymax) * gh
                wh = (wst / ymax) * gh
                parts.append(f'<rect x="{x - bw / 2:.1f}" y="{gy1 - ch:.1f}" width="{bw:.1f}" height="{ch:.1f}" fill="#818cf8" rx="2"/>')
                if wst > 0:
                    parts.append(f'<rect x="{x - bw / 2:.1f}" y="{gy1 - wh:.1f}" width="{bw:.1f}" height="{wh:.1f}" fill="#fb7185" rx="2"/>')

        parts.append(f'<line x1="{gx0}" y1="{gy1}" x2="{gx1}" y2="{gy1}" stroke="#64748b" stroke-width="1.5"/>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _render_png(records: Sequence[dict[str, Any]], out_png: Path, title: str) -> None:
    w, h = 1600, 1000
    img = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    font_title, has_cjk = _load_font(28)
    font_panel, _ = _load_font(20)
    font_sm, _ = _load_font(14)

    hdr = title if has_cjk else "AALC Mirror Metrics Trend"
    draw.text((60, 28), hdr, fill=(248, 250, 252), font=font_title)
    draw.text((1350, 38), f"Runs: {len(records)}", fill=(148, 163, 184), font=font_sm)

    summary = _compute_period_summary(records)
    sub = (
        f"均层 {summary['avg_floor']} | 均时 {summary['avg_min']}m | 零减员率 {summary['zero_cas_rate']}% | E.G.O浪费 {summary['total_ego_waste']}/{summary['total_ego_casts']}"
        if has_cjk
        else f"Avg Floor {summary['avg_floor']} | Avg Min {summary['avg_min']}m | Zero Cas {summary['zero_cas_rate']}% | EGO Waste {summary['total_ego_waste']}/{summary['total_ego_casts']}"
    )
    draw.text((60, 66), sub, fill=(148, 163, 184), font=font_sm)

    panel_defs = [
        (60, 105, 720, 395, "最高层数 (橙=15牢 蓝=困5)" if has_cjk else "Max Floor (Orange=15F Blue=Farm)", "floor"),
        (820, 105, 720, 395, "单局用时 (分钟 / 黄=5局均线)" if has_cjk else "Run Duration (min / Yellow=MA5)", "time"),
        (60, 545, 720, 395, "减员人数 (绿=0 红>0)" if has_cjk else "Casualties (Green=0 Red>0)", "cas"),
        (820, 545, 720, 395, "E.G.O 施放(紫) vs 浪费(红)" if has_cjk else "EGO Casts(Purple) vs Waste(Red)", "ego"),
    ]
    n = max(1, len(records))
    for px, py, pw, ph, ptitle, kind in panel_defs:
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=12, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
        draw.text((px + 20, py + 16), ptitle, fill=(226, 232, 240), font=font_panel)
        gx0, gy0, gx1, gy1 = px + 62, py + 62, px + pw - 28, py + ph - 38
        gw, gh = gx1 - gx0, gy1 - gy0

        if kind == "floor":
            vals = [float(r.get("max_floor") or 0) for r in records]
            ymax = max(15.0, max(vals, default=15.0))
            for ref, lbl, col in ((14.0, "14F", (245, 158, 11)), (15.0, "15F", (239, 68, 68))):
                ry = gy1 - (ref / ymax) * gh
                for sx in range(gx0, gx1, 14):
                    draw.line([(sx, ry), (min(sx + 8, gx1), ry)], fill=col, width=2)
                draw.text((gx1 - 30, ry - 18), lbl, fill=col, font=font_sm)
            for tick in (0, 5, 10, 15):
                ty = gy1 - (tick / ymax) * gh
                draw.text((px + 20, ty - 8), str(tick), fill=(148, 163, 184), font=font_sm)
            if records:
                pts = []
                for i, r in enumerate(records):
                    x = gx0 + (i / max(1, n - 1)) * gw if n > 1 else gx0 + gw / 2
                    y = gy1 - (float(r.get("max_floor") or 0) / ymax) * gh
                    pts.append((x, y))
                if len(pts) >= 2:
                    draw.line(pts, fill=(148, 163, 184), width=2)
                for (x, y), r in zip(pts, records):
                    col = (251, 146, 60) if r.get("mode") == "endless_15f" else (56, 189, 248)
                    draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=col)
        elif kind == "time":
            vals = [float(r.get("elapsed_min") or 0) for r in records]
            ymax = max(20.0, max(vals, default=20.0) * 1.1)
            for frac in (0.0, 0.5, 1.0):
                ty = gy1 - frac * gh
                draw.line([(gx0, ty), (gx1, ty)], fill=(51, 65, 85), width=1)
                draw.text((px + 12, ty - 8), f"{int(ymax * frac)}m", fill=(148, 163, 184), font=font_sm)
            if records:
                mas = _moving_avg(vals, 5)
                pts = [(gx0 + (i / max(1, n - 1)) * gw if n > 1 else gx0 + gw / 2, gy1 - (v / ymax) * gh) for i, v in enumerate(vals)]
                mpts = [(gx0 + (i / max(1, n - 1)) * gw if n > 1 else gx0 + gw / 2, gy1 - (v / ymax) * gh) for i, v in enumerate(mas)]
                if len(pts) >= 2:
                    draw.line(pts, fill=(56, 189, 248), width=2)
                    draw.line(mpts, fill=(250, 204, 21), width=3)
        elif kind == "cas":
            vals = [int(r.get("casualties") or 0) for r in records]
            ymax = max(4.0, float(max(vals, default=4)))
            bw = max(3, int((gw / n) * 0.65))
            for tick in (0, int(ymax // 2), int(ymax)):
                ty = gy1 - (tick / ymax) * gh
                draw.text((px + 24, ty - 8), str(tick), fill=(148, 163, 184), font=font_sm)
            for i, v in enumerate(vals):
                x = gx0 + (i + 0.5) * (gw / n)
                bh = max(3 if v > 0 else 1, (v / ymax) * gh)
                col = (34, 197, 94) if v == 0 else (248, 113, 113)
                draw.rectangle([x - bw / 2, gy1 - bh, x + bw / 2, gy1], fill=col)
        else:
            casts = [int(r.get("ego_casts") or 0) for r in records]
            wastes = [int(r.get("ego_waste_count") or 0) for r in records]
            ymax = max(5.0, float(max(casts, default=5)))
            bw = max(3, int((gw / n) * 0.65))
            for tick in (0, int(ymax // 2), int(ymax)):
                ty = gy1 - (tick / ymax) * gh
                draw.text((px + 24, ty - 8), str(tick), fill=(148, 163, 184), font=font_sm)
            for i, (c, wst) in enumerate(zip(casts, wastes)):
                x = gx0 + (i + 0.5) * (gw / n)
                ch = (c / ymax) * gh
                wh = (wst / ymax) * gh
                if ch > 0:
                    draw.rectangle([x - bw / 2, gy1 - ch, x + bw / 2, gy1], fill=(129, 140, 248))
                if wh > 0:
                    draw.rectangle([x - bw / 2, gy1 - wh, x + bw / 2, gy1], fill=(251, 113, 133))
        draw.line([(gx0, gy1), (gx1, gy1)], fill=(100, 116, 139), width=2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def _render_markdown(records: Sequence[dict[str, Any]], title: str) -> str:
    recent5 = _compute_period_summary(records[-5:])
    prev5 = _compute_period_summary(records[-10:-5])
    lines = [
        f"# {title}",
        "",
        f"- 统计局数：`{len(records)}`",
        f"- 近期 5 局 vs 前 5 局：均层 `{recent5['avg_floor']}` vs `{prev5['avg_floor']}`；"
        f"均时 `{recent5['avg_min']}m` vs `{prev5['avg_min']}m`；"
        f"零减员率 `{recent5['zero_cas_rate']}%` vs `{prev5['zero_cas_rate']}%`；"
        f"E.G.O 浪费 `{recent5['total_ego_waste']}/{recent5['total_ego_casts']}` vs `{prev5['total_ego_waste']}/{prev5['total_ego_casts']}`",
        "",
        "## 最近 20 局明细",
        "",
        "| 对局 | 模式 | 结果 | 最高层 | 用时(分) | 减员 | E.G.O 浪费/施放 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in reversed(records[-20:]):
        lines.append(
            f"| `{r.get('run_id')}` | `{r.get('mode')}` | `{r.get('outcome')}` | "
            f"{r.get('max_floor')} | {r.get('elapsed_min')} | {r.get('casualties')} | "
            f"{r.get('ego_waste_count')}/{r.get('ego_casts')} |"
        )
    return "\n".join(lines) + "\n"


def render_metrics_trend(
    records: Sequence[dict[str, Any]],
    *,
    out_svg: Path | str,
    out_png: Path | str,
    out_md: Path | str,
    title: str = "AALC 镜牢核心指标趋势",
) -> dict[str, Any]:
    """Render 4-panel SVG, Pillow PNG, and Markdown trend summary."""
    svg_path, png_path, md_path = Path(out_svg), Path(out_png), Path(out_md)
    _atomic_write_text(svg_path, _render_svg(records, title))
    _render_png(records, png_path, title)
    _atomic_write_text(md_path, _render_markdown(records, title))
    return {
        "runs": len(records),
        "svg": str(svg_path),
        "png": str(png_path),
        "md": str(md_path),
        "summary": _compute_period_summary(records),
    }
