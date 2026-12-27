"""Zero-build-dependency Local Web Control Tower for AALC (`./aalcctl ui`).

Serves a single-page tactical dashboard over stdlib `ThreadingHTTPServer` bound strictly
to loopback (`127.0.0.1` / `localhost` / `::1`) by default so mode switching and BOX
editing endpoints are never unintentionally exposed on LAN.
"""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert.run_metrics import RunMetricsLedger, _render_svg  # noqa: E402
from module.state_store import StateStore, get_state_store  # noqa: E402
from scripts.ops import aalcctl, stamina_stockpile  # noqa: E402

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_JSON_BODY_BYTES = 64 * 1024


def validate_bind_host(host: str, *, allow_lan: bool = False) -> str:
    """Reject non-loopback bind addresses unless explicitly authorized via `allow_lan`."""
    cleaned = str(host or "").strip()
    if not cleaned:
        raise ValueError("Bind host cannot be empty")
    if cleaned.lower() not in _LOOPBACK_HOSTS and not allow_lan:
        raise ValueError(
            f"Refusing to bind non-loopback host {cleaned!r} without --allow-lan "
            "(control endpoints can switch modes and edit BOX roster)."
        )
    return cleaned


_INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AALC 本地控制塔</title>
<style>
:root {
  --bg: #0b101b;
  --panel: #131c2e;
  --panel-alt: #182338;
  --border: #263552;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --amber: #f59e0b;
  --green: #22c55e;
  --red: #ef4444;
  --blue: #38bdf8;
  --indigo: #818cf8;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif;
  font-variant-numeric: tabular-nums;
  line-height: 1.45;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 16px 24px;
  background: #0f172a;
  border-bottom: 1px solid var(--border);
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand h1 { margin: 0; font-size: 19px; letter-spacing: 0.4px; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--panel-alt);
}
.badge.ok { color: #86efac; border-color: #166534; background: rgba(22, 101, 52, 0.28); }
.badge.warn { color: #fde68a; border-color: #92400e; background: rgba(146, 64, 14, 0.3); }
.badge.err { color: #fca5a5; border-color: #991b1b; background: rgba(153, 27, 27, 0.35); }
main { max-width: 1520px; margin: 0 auto; padding: 18px 24px 40px; display: grid; gap: 16px; }
.alert-banner {
  display: none;
  padding: 12px 16px;
  border-radius: 10px;
  border: 1px solid #991b1b;
  background: rgba(127, 29, 29, 0.35);
  color: #fecaca;
  font-size: 14px;
}
.hero-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 14px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 15px 17px;
}
.card h2 {
  margin: 0 0 10px;
  font-size: 14px;
  font-weight: 600;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.metric-big { font-size: 26px; font-weight: 700; margin: 2px 0 6px; }
.sub { font-size: 12px; color: var(--muted); }
.bar {
  width: 100%;
  height: 8px;
  background: #0b1324;
  border-radius: 999px;
  overflow: hidden;
  margin: 8px 0;
  border: 1px solid #1e293b;
}
.bar > i { display: block; height: 100%; background: var(--amber); transition: width 0.25s ease; }
.bar.blue > i { background: var(--blue); }
.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
}
button, input, select {
  font: inherit;
  color: var(--text);
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 12px;
  font-size: 13px;
}
button { cursor: pointer; font-weight: 600; transition: border-color 0.15s, background 0.15s; }
button:hover { border-color: var(--blue); background: #1e2d47; }
button.primary { border-color: #d97706; background: rgba(217, 119, 6, 0.2); color: #fde68a; }
button.danger { border-color: #991b1b; background: rgba(153, 27, 27, 0.22); color: #fecaca; }
.two-col {
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 16px;
}
@media (max-width: 1080px) { .two-col { grid-template-columns: 1fr; } }
.visual-frame {
  width: 100%;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: #090e18;
  display: block;
}
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td {
  padding: 7px 9px;
  text-align: left;
  border-bottom: 1px solid rgba(38, 53, 82, 0.65);
}
th { color: var(--muted); font-weight: 600; font-size: 12px; }
.table-wrap { max-height: 360px; overflow: auto; }
.box-input { width: 68px; padding: 4px 7px; }
.note-input { width: 100%; min-width: 160px; padding: 4px 8px; }
#toast {
  position: fixed;
  right: 22px;
  bottom: 22px;
  padding: 10px 16px;
  border-radius: 9px;
  background: #1e293b;
  border: 1px solid var(--blue);
  color: var(--text);
  font-size: 13px;
  display: none;
  z-index: 50;
  box-shadow: 0 10px 25px rgba(0, 0, 0, 0.45);
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>AALC 本地控制塔</h1>
    <span id="modeBadge" class="badge">加载中...</span>
    <span id="healthBadge" class="badge">--</span>
  </div>
  <div class="controls">
    <span id="updatedAt" class="sub">--</span>
    <label class="sub"><input type="checkbox" id="autoRefresh" checked> 15秒自动刷新</label>
    <button type="button" onclick="refreshAll()">刷新实况</button>
  </div>
</header>

<main>
  <div id="alertBanner" class="alert-banner"></div>

  <section class="card">
    <h2>
      <span>一键运行模式与健康维护</span>
      <span class="sub">所有切换均走 StateStore 原子锁，不强杀对局中游戏</span>
    </h2>
    <div class="controls">
      <label class="sub">满饼目标 <input id="targetModules" type="number" min="25" max="999" value="100" class="box-input"></label>
      <button type="button" class="primary" onclick="setMode('auto')">自动闭环 (满目标刷牢 / &lt;20攒饼)</button>
      <button type="button" onclick="setMode('stockpile')">纯攒饼 + 每日任务</button>
      <button type="button" onclick="setMode('mirror')">立即切回刷镜牢</button>
      <button type="button" class="danger" onclick="setMode('pause')">安全暂停并释放空闲游戏</button>
      <button type="button" onclick="runDoctor(false)">健康自检</button>
      <button type="button" onclick="runDoctor(true)">清理 &gt;7天旧截图</button>
    </div>
  </section>

  <section class="hero-grid">
    <div class="card">
      <h2><span>脑啡肽模块 (饼)</span><span id="stopFloorTag" class="sub">停机线 &lt;20</span></h2>
      <div id="modulesBig" class="metric-big">--</div>
      <div class="bar"><i id="modulesBar" style="width:0%"></i></div>
      <div id="modulesSub" class="sub">--</div>
    </div>
    <div class="card">
      <h2><span>推算体力 &amp; 日常</span><span id="dailyTag" class="badge">--</span></h2>
      <div id="staminaBig" class="metric-big">--</div>
      <div class="bar blue"><i id="staminaBar" style="width:0%"></i></div>
      <div id="wakeSub" class="sub">--</div>
    </div>
    <div class="card">
      <h2><span>运行进程 &amp; 定时器</span><span id="phaseTag" class="sub">--</span></h2>
      <div id="procBig" class="metric-big">--</div>
      <div id="timerSub" class="sub">--</div>
      <div id="waitReasonSub" class="sub" style="margin-top:4px">--</div>
    </div>
    <div class="card">
      <h2><span>近期战绩 KPI</span><span id="policyTag" class="badge">策略 v--</span></h2>
      <div id="kpiBig" class="metric-big">--</div>
      <div id="kpiSub" class="sub">--</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2><span>近 60 局核心指标趋势 (层数 / 用时 / 减员 / E.G.O 浪费)</span><span id="runsCountSub" class="sub">--</span></h2>
      <img id="trendImg" class="visual-frame" alt="KPI 趋势图" src="/api/trend.svg">
      <div class="table-wrap" style="margin-top:12px">
        <table>
          <thead><tr><th>对局</th><th>模式</th><th>结果</th><th>层数</th><th>用时</th><th>减员</th><th>E.G.O 浪费/施放</th></tr></thead>
          <tbody id="runsBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2><span>隔离显示 (:2) 最新诊断帧 &amp; 页面守卫日志</span><span id="framePathSub" class="sub">--</span></h2>
      <img id="frameImg" class="visual-frame" alt="暂无最新诊断截图" style="max-height:300px;object-fit:contain" onerror="this.style.display='none';document.getElementById('noFrameMsg').style.display='block'">
      <div id="noFrameMsg" class="sub" style="display:none;padding:18px 0">当前无诊断截图（待机零显存状态正常）。</div>
      <h2 style="margin-top:14px"><span>最近页面导航守卫事件</span></h2>
      <div class="table-wrap" style="max-height:165px">
        <table>
          <thead><tr><th>时间</th><th>识别页</th><th>动作</th><th>详情</th></tr></thead>
          <tbody id="navBody"></tbody>
        </table>
      </div>
      <h2 style="margin-top:14px"><span>最近告警记录</span></h2>
      <div class="table-wrap" style="max-height:140px">
        <table>
          <thead><tr><th>时间</th><th>级别</th><th>标题</th><th>次数</th></tr></thead>
          <tbody id="alertBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>
      <span>账号 BOX 人格名册管理 (等级 / 同步阶数 / 备注)</span>
      <span id="boxCountSub" class="sub">--</span>
    </h2>
    <div class="controls" style="margin-bottom:10px">
      <button id="boxSync" type="button" onclick="queueBox()">同步 BOX</button>
      <span class="sub" id="boxProgress" role="status"></span>
      <input id="boxSearch" type="search" placeholder="搜索 ID / 罪人 / 人格名称 / 备注..." oninput="renderBox()" style="min-width:260px">
      <label class="sub"><input id="boxMissingOnly" type="checkbox" onchange="renderBox()"> 仅看未登记等级或阶数</label>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>ID</th><th>罪人</th><th>人格名称</th><th>等级</th><th>同步阶数</th><th>备注</th><th>操作</th></tr></thead>
        <tbody id="boxBody"></tbody>
      </table>
    </div>
    <details><summary id="egoCount">E.G.O 解析阶数</summary>
      <div class="table-wrap"><table>
        <thead><tr><th>编号</th><th>罪人</th><th>E.G.O</th><th>解析阶数</th></tr></thead>
        <tbody id="egoRows"></tbody>
      </table></div>
    </details>
  </section>
</main>

<div id="toast"></div>

<script>
let boxItems = [];

function esc(v) {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg, isErr) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.borderColor = isErr ? 'var(--red)' : 'var(--blue)';
  el.style.display = 'block';
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3400);
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || ('HTTP ' + res.status));
  }
  return data;
}

async function refreshStatus() {
  const s = await apiJson('/api/status');
  document.getElementById('updatedAt').textContent = '更新于 ' + (s.generated_at || '--');
  document.getElementById('modeBadge').textContent = s.mode_label || s.mode;

  const hl = s.health || {};
  const hb = document.getElementById('healthBadge');
  hb.textContent = hl.ok ? '健康 (0 失败)' : (hl.level + ' (失败 ' + hl.consecutive_failures + ')');
  hb.className = 'badge ' + (hl.ok ? 'ok' : (hl.level === 'backoff' ? 'err' : 'warn'));

  const banner = document.getElementById('alertBanner');
  if (!hl.ok) {
    banner.style.display = 'block';
    banner.textContent = '异常提示：连续失败 ' + hl.consecutive_failures + ' 次'
      + (hl.last_error ? (' | 最近错误：' + hl.last_error) : '')
      + (hl.last_failure_iso ? (' (' + hl.last_failure_iso + ')') : '');
  } else {
    banner.style.display = 'none';
  }

  const r = s.resources || {};
  const mods = r.modules ?? '--';
  const target = r.target_modules || 100;
  if (r.target_modules) document.getElementById('targetModules').value = r.target_modules;
  document.getElementById('modulesBig').textContent = mods + ' / ' + (r.target_modules || '∞');
  const modPct = typeof r.modules === 'number' ? Math.min(100, Math.round(r.modules / Math.max(1, target) * 100)) : 0;
  document.getElementById('modulesBar').style.width = modPct + '%';
  document.getElementById('stopFloorTag').textContent = '停机线 <' + (r.stop_floor_modules ?? 20);
  document.getElementById('modulesSub').textContent = r.auto_resume_mirror ? '达标后自动切回刷镜牢' : '纯攒饼待命';

  const est = r.estimated_stamina ?? '--';
  const cap = r.stamina_cap || 136;
  document.getElementById('staminaBig').textContent = est + ' / ' + cap;
  const stPct = typeof r.estimated_stamina === 'number' ? Math.min(100, Math.round(r.estimated_stamina / Math.max(1, cap) * 100)) : 0;
  document.getElementById('staminaBar').style.width = stPct + '%';
  document.getElementById('wakeSub').textContent = '下次唤醒：' + (r.next_wake_iso || '随时/待校准');
  const dt = document.getElementById('dailyTag');
  dt.textContent = (r.daily_day || '') + ' ' + (r.daily_status || '--');
  dt.className = 'badge ' + (r.daily_status === 'complete' ? 'ok' : 'warn');

  const rt = s.runtime || {};
  document.getElementById('procBig').textContent = '游戏 ' + (rt.games_running ?? 0) + ' | 执行器 ' + (rt.runners_running ?? 0);
  document.getElementById('phaseTag').textContent = '镜牢：' + (rt.mirror_loop_phase || 'IDLE');
  const tm = rt.timers || {};
  document.getElementById('timerSub').textContent = '定时器 stockpile=' + (tm.stockpile || '-') + ' | mirror=' + (tm.mirror_loop || '-');
  document.getElementById('waitReasonSub').textContent = rt.mirror_wait_reason || '';

  const k = s.kpi || {};
  document.getElementById('policyTag').textContent = '策略 v' + (k.policy_version ?? 0);
  document.getElementById('kpiBig').textContent = '均层 ' + (k.avg_floor ?? 0) + ' | 零减员 ' + (k.zero_casualty_rate ?? 0) + '%';
  document.getElementById('kpiSub').textContent = '均时 ' + (k.avg_min ?? 0) + 'm | E.G.O浪费 ' + (k.ego_waste_count ?? 0) + '/' + (k.ego_casts ?? 0) + ' (' + (k.ego_waste_rate ?? 0) + '%)';
  document.getElementById('runsCountSub').textContent = '累计 ' + (k.total_runs_recorded ?? 0) + ' 局';

  document.getElementById('runsBody').innerHTML = (k.recent_runs || []).map(x =>
    '<tr><td>' + esc(x.run_id) + '</td><td>' + esc(x.mode) + '</td><td>' + esc(x.outcome)
    + '</td><td>' + esc(x.max_floor) + '</td><td>' + esc(x.elapsed_min) + 'm</td><td>' + esc(x.casualties)
    + '</td><td>' + esc(x.ego_waste_count) + '/' + esc(x.ego_casts) + '</td></tr>'
  ).join('') || '<tr><td colspan="7" class="sub">暂无对局记录</td></tr>';

  document.getElementById('navBody').innerHTML = (s.recent_nav_events || []).map(e =>
    '<tr><td>' + esc((e.iso || e.ts || '').toString().slice(11, 19)) + '</td><td>' + esc(e.page || e.current_page || '-')
    + '</td><td>' + esc(e.action || e.event || '-') + '</td><td>' + esc(e.reason || e.detail || '') + '</td></tr>'
  ).join('') || '<tr><td colspan="4" class="sub">暂无导航事件</td></tr>';

  document.getElementById('alertBody').innerHTML = (s.recent_alerts || []).map(a =>
    '<tr><td>' + esc((a.last_iso || '').slice(5, 19)) + '</td><td>' + esc(a.urgency)
    + '</td><td>' + esc(a.title) + '</td><td>' + esc(a.count) + '</td></tr>'
  ).join('') || '<tr><td colspan="4" class="sub">近期无告警</td></tr>';

  const ts = Date.now();
  document.getElementById('trendImg').src = '/api/trend.svg?t=' + ts;
  const fimg = document.getElementById('frameImg');
  if (rt.latest_frame) {
    document.getElementById('framePathSub').textContent = rt.latest_frame.split('/').slice(-2).join('/');
    document.getElementById('noFrameMsg').style.display = 'none';
    fimg.style.display = 'block';
    fimg.src = '/api/latest-frame.png?t=' + ts;
  } else {
    document.getElementById('framePathSub').textContent = '待机无截图';
    fimg.style.display = 'none';
    document.getElementById('noFrameMsg').style.display = 'block';
  }
}

function boxProgress(s) {
  const last = s.last || {};
  const text = s.running ? '正在核对游戏名册' : s.pending ? '已排队，等待空闲大厅' :
    last.state === 'stopped' ? '已停止 · ' + last.error :
    last.state ? '最近一次更新 ' + last.changed + ' 项，待核实 ' + last.missing.length + ' 项' : '空闲时自动同步';
  document.getElementById('boxProgress').textContent = text;
  document.getElementById('boxSync').disabled = !!(s.pending || s.running);
}

async function queueBox() {
  const btn = document.getElementById('boxSync');
  btn.disabled = true;
  try {
    const result = await apiJson('/api/box/sync', {method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    boxProgress(result.sync);
    showToast(result.calibrated ? '已排队，镜牢和日常结束后自动检查' : '已排队，等待本机校准');
  } catch (e) { btn.disabled = false; showToast(e.message, true); }
}

async function refreshBox() {
  const data = await apiJson('/api/box');
  boxProgress(data.sync || {});
  const egos = data.egos || [];
  document.getElementById('egoCount').textContent = 'E.G.O 解析阶数 · ' + egos.filter(e => e.uptie).length + ' / ' + egos.length;
  document.getElementById('egoRows').innerHTML = egos.map(e =>
    '<tr>' + [e.id,e.sinner,e.name,e.uptie ?? '待核实'].map(x => '<td>' + esc(x) + '</td>').join('') + '</tr>').join('');
  boxItems = data.items || [];
  renderBox();
}

function renderBox() {
  const q = (document.getElementById('boxSearch').value || '').trim().toLowerCase();
  const missingOnly = document.getElementById('boxMissingOnly').checked;
  const filtered = boxItems.filter(it => {
    if (missingOnly && it.level && it.uptie) return false;
    if (!q) return true;
    return [it.id, it.sinner, it.name, it.note].some(v => String(v || '').toLowerCase().includes(q));
  });
  document.getElementById('boxCountSub').textContent = '显示 ' + filtered.length + ' / 共 ' + boxItems.length + ' 项';
  document.getElementById('boxBody').innerHTML = filtered.map(it =>
    '<tr>'
    + '<td><code>' + esc(it.id) + '</code></td>'
    + '<td>' + esc(it.sinner || '--') + '</td>'
    + '<td>' + esc(it.name) + '</td>'
    + '<td><input id="lv_' + esc(it.id) + '" class="box-input" type="number" min="1" max="100" value="' + esc(it.level ?? '') + '" placeholder="-"></td>'
    + '<td><input id="up_' + esc(it.id) + '" class="box-input" type="number" min="1" max="4" value="' + esc(it.uptie ?? '') + '" placeholder="-"></td>'
    + '<td><input id="nt_' + esc(it.id) + '" class="note-input" type="text" value="' + esc(it.note || '') + '" placeholder="备注..."></td>'
    + '<td><button type="button" data-id="' + esc(it.id) + '" onclick="saveBoxRow(this.dataset.id)">保存</button></td>'
    + '</tr>'
  ).join('') || '<tr><td colspan="7" class="sub">无匹配人格</td></tr>';
}

async function saveBoxRow(id) {
  const lvRaw = document.getElementById('lv_' + id).value.trim();
  const upRaw = document.getElementById('up_' + id).value.trim();
  const note = document.getElementById('nt_' + id).value;
  try {
    await apiJson('/api/box', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        id: id,
        level: lvRaw ? Number(lvRaw) : null,
        uptie: upRaw ? Number(upRaw) : null,
        note: note
      })
    });
    showToast('已保存人格 ' + id);
    await refreshBox();
  } catch (e) {
    showToast('保存失败：' + e.message, true);
  }
}

async function setMode(mode) {
  const target = Number(document.getElementById('targetModules').value || 100);
  try {
    const res = await apiJson('/api/mode', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode: mode, target_modules: target})
    });
    showToast('已切换模式 -> ' + res.mode);
    await refreshStatus();
  } catch (e) {
    showToast('模式切换失败：' + e.message, true);
  }
}

async function runDoctor(clean) {
  try {
    const rep = await apiJson('/api/doctor', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({clean: Boolean(clean)})
    });
    const msg = (rep.ok ? '自检通过' : '自检发现异常')
      + (clean ? ('，已清理 ' + (rep.removed_screenshots || []).length + ' 张过期截图') : ('，>7天旧图 ' + rep.stale_screenshots + ' 张'));
    showToast(msg, !rep.ok);
    await refreshStatus();
  } catch (e) {
    showToast('自检失败：' + e.message, true);
  }
}

async function refreshAll() {
  try {
    await Promise.all([refreshStatus(), refreshBox()]);
  } catch (e) {
    showToast('刷新失败：' + e.message, true);
  }
}

setInterval(() => {
  if (document.getElementById('autoRefresh').checked) {
    refreshStatus().catch(() => {});
    if (document.getElementById('boxSync').disabled && !document.activeElement.closest('#boxBody')) {
      refreshBox().catch(() => {});
    }
  }
}, 15000);

refreshAll();
</script>
</body>
</html>
"""


class ConsoleHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying an isolated `StateStore` and timer-query flag."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        store: StateStore,
        query_timers: bool = True,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.store = store
        self.query_timers = query_timers


class ConsoleRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for the local AALC Control Tower."""

    server: ConsoleHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep console quiet during normal polling; errors still surface via structured responses.
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise OverflowError(f"Payload exceeds {MAX_JSON_BODY_BYTES} bytes")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        st = self.server.store

        if path in ("/", "/index.html"):
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", _INDEX_HTML.encode("utf-8"))
            return

        if path == "/api/status":
            snap = aalcctl.collect_control_snapshot(st, query_timers=self.server.query_timers)
            self._send_json(HTTPStatus.OK, snap)
            return

        if path == "/api/box":
            self._send_json(HTTPStatus.OK, aalcctl.box_snapshot(st))
            return

        if path == "/api/trend.svg":
            if st.metrics_trend_svg.is_file():
                svg_bytes = st.metrics_trend_svg.read_bytes()
            else:
                records = RunMetricsLedger(st.run_metrics).load_all(last=60) if st.run_metrics.is_file() else []
                svg_bytes = _render_svg(records, "AALC 镜牢核心指标趋势").encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "image/svg+xml; charset=utf-8", svg_bytes)
            return

        if path == "/api/latest-frame.png":
            frame = aalcctl.find_latest_preview_frame(st)
            if frame is None or not frame.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "no_preview_frame"})
                return
            self._send_bytes(HTTPStatus.OK, "image/png", frame.read_bytes())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        st = self.server.store

        try:
            body = self._read_json_body()
        except OverflowError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": str(exc)})
            return
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        try:
            if path == "/api/mode":
                mode = str(body.get("mode") or "").strip()
                if mode not in ("auto", "stockpile", "mirror", "pause"):
                    raise ValueError(f"Unsupported mode: {mode!r}")
                target_raw = body.get("target_modules", stamina_stockpile.DEFAULT_TARGET_MODULES)
                target_num = int(target_raw)
                if not (1 <= target_num <= 9999):
                    raise ValueError("target_modules must be in [1, 9999]")
                res = aalcctl.switch_mode(mode, target_modules=target_num, store=st)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/box/sync":
                self._send_json(HTTPStatus.OK, aalcctl.request_box_sync(st))
                return
            if path == "/api/box":
                identity_id = str(body.get("id") or "").strip()
                lv_raw = body.get("level")
                up_raw = body.get("uptie")
                note_raw = body.get("note")
                res = aalcctl.update_box_entry(
                    identity_id,
                    level=int(lv_raw) if lv_raw is not None and str(lv_raw).strip() != "" else None,
                    uptie=int(up_raw) if up_raw is not None and str(up_raw).strip() != "" else None,
                    note=str(note_raw) if note_raw is not None else None,
                    store=st,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/doctor":
                clean = bool(body.get("clean", False))
                rep = aalcctl.run_doctor(st, clean=clean)
                self._send_json(HTTPStatus.OK, rep)
                return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})


def create_console_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    store: StateStore | None = None,
    allow_lan: bool = False,
    query_timers: bool = True,
) -> ConsoleHTTPServer:
    """Create a bound `ConsoleHTTPServer` without starting its serve loop (ideal for tests)."""
    safe_host = validate_bind_host(host, allow_lan=allow_lan)
    st = store or get_state_store()
    return ConsoleHTTPServer((safe_host, int(port)), ConsoleRequestHandler, store=st, query_timers=query_timers)


def serve_console(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    store: StateStore | None = None,
    allow_lan: bool = False,
) -> None:
    """Run the local AALC Web Control Tower until interrupted with Ctrl-C."""
    srv = create_console_server(host=host, port=port, store=store, allow_lan=allow_lan)
    bound_host, bound_port = srv.server_address[:2]
    sys.stdout.write(f"AALC 本地控制塔已启动: http://{bound_host}:{bound_port} (按 Ctrl+C 停止)\n")
    sys.stdout.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


__all__ = [
    "ConsoleHTTPServer",
    "ConsoleRequestHandler",
    "create_console_server",
    "serve_console",
    "validate_bind_host",
]
