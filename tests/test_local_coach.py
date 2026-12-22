"""Unit tests for LocalLLMClient, LocalCoach, postmortem CLI, and runner hook."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from module.expert.local_coach import (
    MAX_OVERRIDE_KEYS,
    LocalCoach,
    LocalLLMClient,
    extract_json_payload,
    validate_and_clamp_proposal,
)
from module.expert.self_audit import load_learned_memory, save_learned_memory
from scripts.ops import postmortem as postmortem_cli
from scripts.ops import run_mirror_cycle

ROOT = Path(__file__).resolve().parents[1]


class _FakeClient:
    def __init__(self, reply: str | None) -> None:
        self.reply = reply
        self.calls: list[dict[str, object]] = []
        self.last_model = "qwen4-35b-a3b-think"
        self.last_endpoint = "http://127.0.0.1:7842/v1"

    def chat(self, messages, model=None, max_tokens=1600, temperature=0.2, timeout=None):
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": timeout,
            }
        )
        return self.reply


class _FakeKB:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, kinds=None, limit: int = 5):
        self.queries.append(query)
        return [
            {
                "kind": "theme_pack",
                "id": "pack_1",
                "name": "血雾主题包",
                "text": "高难层 Boss 带有不可破坏硬币强化。",
            }
        ][:limit]


def _write_synthetic_run(run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "endless_15f",
        "team": 2,
        "start_floor": 1,
        "max_floor": 12,
        "outcome": "forfeited",
        "error_detail": "F12 Boss 拼点失败减员",
        "elapsed_sec": 1840.5,
        "battle_total_time": 1200.0,
        "net_starlight_est": 220,
        "owned_gifts": ["血雾", "月之记忆"],
        "trial_ledger": {"破坏力+3": 2},
        "telemetry": {"battles_count": 18, "casualties": 3, "defeats": 1},
        "floor_decisions": [{"floor": 12, "chosen_pack": "切磋"}],
    }
    (run_dir / "cycle_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "runner.log").write_text(
        "[INFO] Floor 12 entered\n[WARN] Casualties detected on boss wave\n",
        encoding="utf-8",
    )
    return run_dir


def test_local_llm_client_endpoint_fallback_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        calls.append((url, str(payload.get("model"))))
        if "7842" in url:
            raise urllib.error.URLError("connection refused")
        return {"choices": [{"message": {"content": '{"diagnosis": "ok"}'}}]}

    client = LocalLLMClient(timeout=5.0)
    monkeypatch.setattr(client, "_post_json", fake_post)

    reply = client.chat([{"role": "user", "content": "hi"}], model="qwen4-35b-a3b-think")
    assert reply == '{"diagnosis": "ok"}'
    assert calls == [
        ("http://127.0.0.1:7842/v1/chat/completions", "qwen4-35b-a3b-think"),
        ("http://127.0.0.1:18080/v1/chat/completions", "qwen4-35b-a3b"),
    ]
    assert client.last_endpoint == "http://127.0.0.1:18080/v1"
    assert client.last_model == "qwen4-35b-a3b"

    def always_timeout(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        raise TimeoutError("timed out")

    monkeypatch.setattr(client, "_post_json", always_timeout)
    assert client.chat([{"role": "user", "content": "hi"}]) is None


def test_extract_json_payload_variants() -> None:
    assert extract_json_payload('{"diagnosis": "正常"}') == {"diagnosis": "正常"}
    fenced = '<think>internal {not_json}</think>\n```json\n{"diagnosis": "围栏", "notes": ["n1"]}\n```'
    assert extract_json_payload(fenced) == {"diagnosis": "围栏", "notes": ["n1"]}
    assert extract_json_payload("not json garbage") is None
    assert extract_json_payload("") is None


def test_validate_and_clamp_proposal() -> None:
    current = {
        "pack_danger_overrides": {
            "已有高位": 55.0,
            "已有低位": 5.0,
            "常规包": 10.0,
        },
        "trial_keyword_overrides": {},
    }
    raw = {
        "diagnosis": "  第12层减员  ",
        "root_causes": ["高难苦难叠加", "", 123],
        "pack_danger_overrides": {
            "已有高位": 90.0,  # delta <= 15 -> 70, clamped to max 60
            "已有低位": -20.0,  # delta >= -15 -> -10, clamped to min 0
            "常规包": 40.0,  # 10 + 15 = 25
            "布尔忽略": True,
            "字符串错误": "bad",
            "NaN忽略": float("nan"),
            "新增4": 25.0,  # 0 + 15 = 15
            "新增5": 5.0,
            "新增6": 6.0,
            "新增7": 7.0,
            "新增8": 8.0,
            "新增9": 9.0,  # exceeds MAX_OVERRIDE_KEYS=8
        },
        "trial_keyword_overrides": {
            "破坏力": 20.0,  # 0 + 15 = 15
            "": 10.0,
        },
        "notes": ["建议1"],
        "unknown_top_level": "should be dropped",
    }
    validated = validate_and_clamp_proposal(raw, current)
    assert validated is not None
    assert "unknown_top_level" not in validated
    assert validated["diagnosis"] == "第12层减员"
    assert validated["root_causes"] == ["高难苦难叠加"]
    packs = validated["pack_danger_overrides"]
    assert len(packs) == MAX_OVERRIDE_KEYS
    assert packs["已有高位"] == 60.0
    assert packs["已有低位"] == 0.0
    assert packs["常规包"] == 25.0
    assert packs["新增4"] == 15.0
    assert "布尔忽略" not in packs
    assert "新增9" not in packs
    assert validated["trial_keyword_overrides"] == {"破坏力": 15.0}

    assert validate_and_clamp_proposal({"unrelated": 1}, current) is None


def test_local_coach_postmortem_valid_fenced_and_writes_files(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_01")
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"]["切磋"] = 10.0
    save_learned_memory(mem, mem_path)

    fenced_reply = (
        "<think>分析过程</think>\n"
        "```json\n"
        + json.dumps(
            {
                "diagnosis": "第12层主题包危险度偏低估",
                "root_causes": ["切磋包遭遇高威力首领"],
                "pack_danger_overrides": {"切磋": 22.0},
                "trial_keyword_overrides": {"破坏力": 12.0},
                "notes": ["提高切磋危险度权重"],
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    kb = _FakeKB()
    client = _FakeClient(fenced_reply)
    coach = LocalCoach(client=client, memory_path=mem_path, kb=kb)

    proposal = coach.postmortem(run_dir)
    assert proposal is not None
    assert proposal["diagnosis"] == "第12层主题包危险度偏低估"
    assert proposal["pack_danger_overrides"] == {"切磋": 22.0}
    assert proposal["trial_keyword_overrides"] == {"破坏力": 12.0}
    assert len(kb.queries) >= 1

    prop_path = Path(proposal["proposal_path"])
    assert prop_path.is_file()
    assert prop_path.parent == tmp_path / "recordings" / "proposals"
    assert (run_dir / "postmortem.md").is_file()

    # Learned memory itself must NOT be mutated directly by Step 2.
    reloaded = load_learned_memory(mem_path)
    assert reloaded["pack_danger_overrides"] == {"切磋": 10.0}
    assert reloaded["trial_keyword_overrides"] == {}


@pytest.mark.parametrize("reply", ["not valid json", None])
def test_local_coach_postmortem_garbage_and_offline(tmp_path: Path, reply: str | None) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_bad")
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    coach = LocalCoach(client=_FakeClient(reply), memory_path=mem_path, kb=False)

    assert coach.postmortem(run_dir) is None
    assert not (tmp_path / "recordings" / "proposals").exists()
    assert not (run_dir / "postmortem.md").exists()


def test_postmortem_cli_dry_run_and_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_cli")
    mem_path = tmp_path / "recordings" / "learned_memory.json"

    valid_json = json.dumps(
        {
            "diagnosis": "干跑验证正常",
            "root_causes": ["测试"],
            "pack_danger_overrides": {"切磋": 10.0},
            "trial_keyword_overrides": {},
            "notes": ["仅干跑"],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(LocalLLMClient, "chat", lambda self, *a, **kw: valid_json)

    rc = postmortem_cli.main(
        ["--run-dir", str(run_dir), "--dry-run", "--memory-path", str(mem_path), "--model", "qwen4-35b-a3b-fast"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "status=ok" in out
    assert "parsed=True" in out
    assert "dry_run=True" in out
    assert not (tmp_path / "recordings" / "proposals").exists()
    assert not (run_dir / "postmortem.md").exists()

    monkeypatch.setattr(LocalLLMClient, "chat", lambda self, *a, **kw: None)
    rc_off = postmortem_cli.main(
        ["--run-dir", str(run_dir), "--dry-run", "--memory-path", str(mem_path)]
    )
    assert rc_off == 0
    out_off = capsys.readouterr().out
    assert "status=offline" in out_off
    assert "parsed=False" in out_off

    def fake_unparsed_chat(self, *a, **kw):
        self.last_status = "ok"
        self.last_finish_reason = "length"
        self.last_endpoint = "http://127.0.0.1:7842/v1"
        return '{"diagnosis": "cut off mid json'

    monkeypatch.setattr(LocalLLMClient, "chat", fake_unparsed_chat)
    rc_unp = postmortem_cli.main(
        ["--run-dir", str(run_dir), "--dry-run", "--memory-path", str(mem_path)]
    )
    assert rc_unp == 0
    out_unp = capsys.readouterr().out
    assert "status=unparsed" in out_unp
    assert "finish_reason=length" in out_unp
    assert "retried_nothink=True" in out_unp
    assert "parsed=False" in out_unp


def test_postmortem_cli_help_and_no_hardcodes() -> None:
    script = ROOT / "scripts" / "ops" / "postmortem.py"
    text = script.read_text(encoding="utf-8")
    assert ".gemini/antigravity/brain" not in text
    assert "/home/timmy/Projects/AALC" not in text

    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_run_mirror_cycle_postmortem_flag_and_spawn_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    help_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ops" / "run_mirror_cycle.py"), "--help"],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--postmortem" in help_proc.stdout
    assert "--no-postmortem" in help_proc.stdout

    captured: dict[str, object] = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(run_mirror_cycle.subprocess, "Popen", fake_popen)
    out_dir = tmp_path / "out_run"
    out_dir.mkdir()
    run_mirror_cycle._spawn_postmortem(out_dir)
    assert captured["cmd"][1].endswith("scripts/ops/postmortem.py")
    assert "--run-dir" in captured["cmd"]
    assert captured["kwargs"]["start_new_session"] is True
    assert (out_dir / "postmortem.log").exists()

    def failing_popen(*a, **kw):
        raise OSError("spawn failed")

    monkeypatch.setattr(run_mirror_cycle.subprocess, "Popen", failing_popen)
    run_mirror_cycle._spawn_postmortem(out_dir)  # must not raise


def test_local_llm_client_reasoning_content_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "",
                        "reasoning_content": '{"diagnosis": "from reasoning"}',
                    },
                }
            ]
        }

    client = LocalLLMClient(timeout=5.0)
    monkeypatch.setattr(client, "_post_json", fake_post)
    reply = client.chat([{"role": "user", "content": "hi"}])
    assert reply == '{"diagnosis": "from reasoning"}'
    assert client.last_status == "ok"
    assert client.last_finish_reason == "stop"


def test_local_coach_retries_nothink_on_truncated_think_output(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run(tmp_path / "run_retry")
    mem_path = tmp_path / "recordings" / "learned_memory.json"

    class _RetryingClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int, float | None]] = []
            self.last_model: str | None = None
            self.last_endpoint = "http://127.0.0.1:7842/v1"
            self.last_finish_reason: str | None = None
            self.last_status = "ok"
            self.timeout = 60.0

        def chat(self, messages, model=None, max_tokens=4096, temperature=0.2, timeout=None):
            self.calls.append((str(model), max_tokens, timeout))
            self.last_model = str(model)
            if str(model).endswith("-think"):
                self.last_finish_reason = "length"
                return '{"diagnosis": "truncated mid-json'
            self.last_finish_reason = "stop"
            return json.dumps(
                {
                    "diagnosis": "nothink 重试成功",
                    "root_causes": ["超时拖沓"],
                    "pack_danger_overrides": {"切磋": 11.0},
                    "trial_keyword_overrides": {},
                    "notes": ["提速"],
                },
                ensure_ascii=False,
            )

    client = _RetryingClient()
    coach = LocalCoach(client=client, memory_path=mem_path, kb=False, model="qwen4-35b-a3b-think")
    proposal = coach.postmortem(run_dir, timeout=45.0)
    assert proposal is not None
    assert coach.last_status == "ok"
    assert coach.last_retried_nothink is True
    assert proposal["diagnosis"] == "nothink 重试成功"
    assert proposal["pack_danger_overrides"] == {"切磋": 11.0}
    assert len(client.calls) == 2
    assert client.calls[0][0] == "qwen4-35b-a3b-think"
    assert client.calls[1][0] == "qwen4-35b-a3b"
    assert client.calls[0][1] == 4096
    assert client.calls[1][2] is not None and client.calls[1][2] <= 45.0


def test_trim_summary_compacts_large_fields() -> None:
    from module.expert.local_coach import _trim_summary

    big = {
        "mode": "endless_15f",
        "owned_gifts": [f"gift_{i}" for i in range(40)],
        "trial_ledger": {f"trial_{i}": i for i in range(30)},
        "battle_events": [
            {"floor": i, "elapsed_sec": 10.0, "stalled": False, "huge_blob": "x" * 500}
            for i in range(15)
        ],
        "health_gate": {"status": "warn", "offense_level": 6, "extra_blob": "y" * 500},
    }
    trimmed = _trim_summary(big)
    assert trimmed["owned_gifts_count"] == 40
    assert len(trimmed["owned_gifts_sample"]) == 12
    assert trimmed["trial_ledger_count"] == 30
    assert len(trimmed["trial_ledger"]) == 12
    assert trimmed["battle_events_count"] == 15
    assert len(trimmed["battle_events_tail"]) == 5
    assert "huge_blob" not in trimmed["battle_events_tail"][0]
    assert "extra_blob" not in trimmed["health_gate"]


@pytest.mark.parametrize("problem", ["ok", "stale", "incomplete", "unpaid", "wrong_team", "wrong_time"])
def test_postmortem_uses_scoped_facts_and_rejects_unearned_trial_penalties(tmp_path, problem):
    run = tmp_path / "farm_test"
    run.mkdir()
    key = dict(mode="farm_hard", team=2, outcome="completed", max_floor=5, elapsed_sec=4675.61)
    summary = dict(key, trial_ledger=dict(max_hp_pct=50, damage_dealt_pct=7.5, clash_power=0, base_power=True),
                   health_gate=dict(status="warning", violations=["单场战斗耗时过长 (425.6s)"]),
                   telemetry=dict(battles_count=16, roster_reads=10, proactive_heals=0),
                   owned_gifts=["出血"], floor_decisions=[dict(floor=i, routes=["unused"]*500) for i in range(3, 6)])
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    shop = dict(entry=879, exit=299, returned=True, unconfirmed=0, unattributed_delta=0,
                skill_replacement=dict(count=3, spent=480), party_heal=dict(count=1, spent=100))
    review = dict(key, run=run.name, decisions=[
        dict(floor=4, shops=[shop], pack_exit=dict(title="工坊", left_screen=True)),
    ])
    if problem == "incomplete":
        shop["unconfirmed"] = 1
    if problem == "unpaid":
        shop["exit"] = 879
    if problem == "stale":
        review["run"] = "other_run"
    if problem == "wrong_team":
        review["team"] = 1
    if problem == "wrong_time":
        review["elapsed_sec"] = 3
    (run / "cycle_review.json").write_text(json.dumps(review))
    memory = tmp_path / "recordings"
    (memory / "telemetry").mkdir(parents=True)
    (memory / "telemetry/battle_telemetry.jsonl").write_text("previous_run_not_ours")
    client = _FakeClient(json.dumps(dict(diagnosis="旧提案", trial_keyword_overrides={
        "出血": 36, "体力上限": 7, "造成伤害": 6, "拼点威力": 9, "基础威力": 8, "伤": 11,
    })))
    coach = LocalCoach(client=client, memory_dir=memory, kb=False)
    result = coach.postmortem(run, dry_run=True)
    assert result["trial_keyword_overrides"] == {"体力上限": 7, "造成伤害": 6}
    prompt = client.calls[0]["messages"][1]["content"]
    assert "previous_run_not_ours" not in prompt
    evidence = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    assert evidence["enemy_trial_modifiers"] == {"体力上限": 50, "造成伤害": 7.5}
    assert evidence["run_warnings"]["violations"] == ["单场战斗耗时过长 (425.6s)"]
    assert ("confirmed_shop_debits" in evidence) == (problem == "ok")
    assert any("体力上限 +50%" in line for line in result["verified_notes"])
    if problem == "ok":
        assert evidence["pack_screen_titles"] == {"4": "工坊"}
        assert evidence["confirmed_shop_debits"]["party_heal"] == dict(count=1, spent=100)
        assert evidence["confirmed_shop_debits"]["skill_replacement"] == dict(count=3, spent=480)
    assert not (run / "postmortem.md").exists()


@pytest.mark.parametrize("flags,expected", [([False, False], 0), ([True, False], 1), ([False, None], None), ([], None)])
def test_coach_distinguishes_slow_battles_from_deadlines_and_missing_extreme_data(flags, expected):
    from module.expert.local_coach import _trim_summary

    summary = dict(telemetry=dict(extreme_battles_count=0, proactive_heals=0, proactive_sp_egos=0, ego_overrides=0),
                   battle_events=[dict(deadline_reached=flag, elapsed_sec=425.61) for flag in flags],
                   health_gate={"violations": ["单场战斗耗时过长"]})
    facts = _trim_summary(summary)
    assert facts.get("battle_deadlines_reached") == expected
    assert "proactive_heals" not in facts["telemetry"]
    assert summary["telemetry"]["proactive_heals"] == 0
    summary["telemetry"]["extreme_battles_count"] = 1
    assert _trim_summary(summary)["telemetry"]["proactive_heals"] == 0


@pytest.mark.parametrize("claim,accepted", [
    ("耗时过长，触发血线告警", False), ("全程零阵亡", False), ("全程0次阵亡", False),
    ("第5层连续两场超时", False), ("有慢战，但无战斗超时", True), ("未触发血线告警", True),
    ("战损记录不全，体力上限加成和慢战可能有关", True),
])
def test_unsupported_run_claims_do_not_update_policy(tmp_path, claim, accepted):
    run = _write_synthetic_run(tmp_path / "test_run")
    summary_path = run / "cycle_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(outcome="completed", error_detail=None, health_gate={"violations": ["单场战斗耗时过长 (425.6s)"]},
                   telemetry=dict(battles_count=2, casualty_samples=1, casualties=0),
                   battle_events=[dict(deadline_reached=False, elapsed_sec=425.61)]*2)
    summary_path.write_text(json.dumps(summary))
    client = _FakeClient(json.dumps(dict(diagnosis=claim, trial_keyword_overrides={"破坏力": 12},
                                         pack_danger_overrides={"切磋": 9})))
    result = LocalCoach(client=client, memory_dir=tmp_path/"test", kb=False).postmortem(run, dry_run=True)
    assert bool(result["trial_keyword_overrides"]) is accepted
    assert bool(result["pack_danger_overrides"]) is accepted
    assert any("1/2" in note for note in result["verified_notes"])
    assert not (run / "postmortem.md").exists()


@pytest.mark.parametrize("fault", ["ok", "paid", "missing", "mismatch", "purchase", "changed", "false"])
def test_unverified_free_refresh_does_not_invent_a_charge_or_hide_verified_charges(fault):
    from module.expert.local_coach import _confirmed_debits

    refresh = dict(kind="normal_refresh", before=648, after=None, quote=0, shelf_changed=False)
    shop = dict(entry=1418, exit=18, returned=True, unconfirmed=1, unattributed_delta=0, unconfirmed_actions=[refresh],
                party_heal=dict(count=1, spent=100), skill_replacement=dict(count=1, spent=120),
                purchase=dict(count=3, spent=550), enhance=dict(count=6, spent=630))
    if fault == "paid":
        refresh["quote"] = 30
    if fault == "false":
        refresh["quote"] = False
    if fault == "missing":
        shop.pop("unconfirmed_actions")
    if fault == "mismatch":
        shop["unconfirmed"] = 2
    if fault == "purchase":
        refresh["kind"] = "purchase"
    if fault == "changed":
        refresh["after"] = 603
    totals = _confirmed_debits([dict(floor=1, shops=[shop])])
    assert "normal_refresh" not in totals and shop["unconfirmed"] >= 1
    assert sum(d["spent"] for d in totals.values()) == (1400 if fault == "ok" else 0)


@pytest.mark.parametrize("fault", ["none", "wrong_run", "unknown", "bad_sum", "other", "negative"])
def test_settlement_only_uses_validated_wave_facts_and_cannot_adjust_weights(tmp_path, fault):
    run = tmp_path / "run_20261222_091254"
    run.mkdir()
    common = dict(team=3, mode="endless_15f", outcome="hopeless_settled", max_floor=15, elapsed_sec=24.59)
    summary = dict(common, recovery=dict(settlement_only=True), battle_events=[],
                   telemetry=dict(battles_count=0), trial_ledger=dict(offense_level=87))
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    sample = dict(boards=4, slots=23, hopeless=11, loaded=2, favorable=0, still_bad=0, unknown=2)
    report = dict(common, run=run.name, decisions=[], final_waves={"2/2": sample}, final_restarts=3)
    if fault == "wrong_run":
        report["run"] = "other"
    if fault == "unknown":
        sample["slots"] = True
    if fault == "bad_sum":
        sample["favorable"] = 2
    if fault == "other":
        report["team"] = 2
    if fault == "negative":
        sample["hopeless"] = -1
    (run / "cycle_review.json").write_text(json.dumps(report))
    client = _FakeClient(json.dumps(dict(diagnosis="猜测", pack_danger_overrides={"其他": 6},
                                        trial_keyword_overrides={"攻击等级": 6})))
    coach = LocalCoach(client=client, memory_dir=tmp_path / "memory", kb=False)
    result = coach.postmortem(run, dry_run=True)
    prompt = client.calls[0]["messages"][1]["content"]
    evidence = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    assert evidence["settlement_only"] is True and "battle_events_count" not in evidence
    assert ("final_waves" in evidence) == (fault == "none")
    assert result["trial_keyword_overrides"] == result["pack_danger_overrides"] == {}
    assert ("11/23" in str(result["verified_notes"])) == (fault == "none")


def test_pending_combat_resume_is_reviewed_without_carrying_fragment_overrides(tmp_path):
    run = tmp_path / "mirror_loop" / "run_20261222_061041"
    run.mkdir(parents=True)
    summary = dict(mode="endless_15f", outcome="stuck_battle_timeout", team=3, max_floor=15,
                   trial_ledger={"offense_level": 87}, battle_events=[dict(floor=15, deadline_reached=True)])
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    client = _FakeClient(json.dumps(dict(diagnosis="中断", pack_danger_overrides={"顾客": 5},
                                        trial_keyword_overrides={"攻击等级": 5})))
    result = LocalCoach(client=client, memory_dir=tmp_path / "kpi", kb=False).postmortem(run, dry_run=True)
    assert result["pack_danger_overrides"] == result["trial_keyword_overrides"] == {}
    assert result["diagnosis"] == "中断"
    assert "中断" in str(result["verified_notes"])


@pytest.mark.parametrize("bad", ["none", "word", "neg", "many", "attempt", "turn", "unpaired"])
def test_coach_sees_only_numeric_final_wave_snapshots(bad):
    from module.expert.local_coach import _wave_facts

    snap = dict(attempt=2, first_turn=16, entry_hp=[92, 114, None, 40], after_two_hp=[83, 30], caption="omit")
    if bad == "word":
        snap["entry_hp"] = ["ignore"]
    if bad == "neg":
        snap["after_two_hp"] = [-1]
    if bad == "many":
        snap["after_two_hp"] = [32]*8
    if bad == "attempt":
        snap["attempt"] = True
    if bad == "turn":
        snap["first_turn"] = 0
    if bad == "unpaired":
        snap.pop("entry_hp")
    wave = dict(boards=2, slots=12, hopeless=6, loaded=1, favorable=1, still_bad=0, unknown=0, frontline=[snap])
    result = _wave_facts(dict(mode="endless_15f", max_floor=15, final_waves={"2/2":wave}))["2/2"]
    assert result["hopeless"] == 6
    assert result.get("frontline") == ([dict(attempt=2, first_turn=16, entry_hp=[92, 114, None, 40],
                                             after_two_hp=[83, 30])] if bad == "none" else None)


@pytest.mark.parametrize("fault", ["ok", "missing", "wrong_team", "negative", "bad_count", "gap", "detached", "mismatch",
                                   "duplicate", "partial", "infinite"])
def test_victory_resume_never_learns_from_zero_battles_or_guesses_credit(tmp_path, fault):
    run = tmp_path / "mirror_loop" / "run_20261222_181803"
    run.mkdir(parents=True)
    common = dict(team=3, mode="endless_15f", outcome="exception:cannotOperateGameError",
                  max_floor=15, elapsed_sec=30.12)
    source = "run_20261222_172407"
    summary = dict(common, recovery=dict(final_victory=True, source=source), start_floor=15, battle_events=[],
                   battle_total_time=0., shop_total_time=0., telemetry=dict(battles_count=0),
                   trial_ledger=dict(offense_level=74), prior_combat={"seconds": 1})
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    linked = dict(battle_samples=43, battle_sample_sec=12616.23, without_battle_samples=[])
    prev = [dict(run=source, battle_samples=43, battle_sample_sec=12616.23, battle_deadlines_reached=1)]
    report = dict(common, run=run.name, decisions=[], linked_evidence=linked, before_recovery=prev,
                  settlement_only=True)
    if fault == "wrong_team":
        report["team"] = 2
    if fault == "duplicate":
        prev.insert(0, dict(prev[0]))
        linked.update(battle_samples=86, battle_sample_sec=25232.46)
    if fault == "partial":
        prev[0]["battle_samples"] = None
    if fault == "infinite":
        linked["battle_sample_sec"] = float("inf")
    if fault == "negative":
        linked["battle_sample_sec"] = -1
    if fault == "bad_count":
        linked["battle_samples"] = True
    if fault == "gap":
        linked["without_battle_samples"] = ["previous"]
    if fault == "detached":
        prev[0]["run"] = "other"
    if fault == "mismatch":
        prev[0]["battle_sample_sec"] = 9000
    if fault != "missing":
        (run / "cycle_review.json").write_text(json.dumps(report))
    client = _FakeClient(json.dumps(dict(diagnosis="本段收尾", pack_danger_overrides={"绿林": 5},
                                        trial_keyword_overrides={"攻击等级": 5})))
    result = LocalCoach(client=client, memory_dir=tmp_path / "kpi", kb=False).postmortem(run, dry_run=True)
    prompt = client.calls[0]["messages"][1]["content"]
    data = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    assert data["settlement_only"] and data["settlement_segment_sec"] == 30.12
    assert not {"battle_events_count", "elapsed_sec", "battle_deadlines_reached", "telemetry",
                "battle_total_time", "shop_total_time"} & data.keys()
    assert result["pack_danger_overrides"] == result["trial_keyword_overrides"] == {}
    assert ("12616.23" in str(result["verified_notes"])) == (fault == "ok")
    if fault == "ok":
        assert data["prior_combat"] == {"samples": 43, "seconds": 12616.23, "battle_deadlines_reached": 1}
        assert "触发单场时限 1 次" in str(result["verified_notes"])
    else:
        assert "prior_combat" not in data


@pytest.mark.parametrize("bad", [None, True, -1, 10000, "32", 32])
def test_wave_heal_search_does_not_report_casts_or_healing(tmp_path, bad):
    run = tmp_path / "mirror_loop" / "run_20261222_181803"
    run.mkdir(parents=True)
    common = dict(team=3, mode="endless_15f", outcome="completed", max_floor=15, elapsed_sec=30.12)
    summary = dict(common, recovery=dict(final_victory=True), start_floor=15, battle_events=[])
    sample = dict(boards=22, slots=154, hopeless=11, loaded=7, favorable=0, still_bad=1, unknown=6,
                  heal_target=4, heal_miss=bad)
    review = dict(common, run=run.name, decisions=[], final_waves={"2/3": sample})
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    (run / "cycle_review.json").write_text(json.dumps(review))
    client = _FakeClient(json.dumps(dict(diagnosis="检查治疗轮盘")))
    result = LocalCoach(client=client, memory_dir=tmp_path / "kpi", kb=False).postmortem(run, dry_run=True)
    system, request = client.calls[0]["messages"]
    data = json.loads(request["content"].split("Run summary:\n")[1].split("\n\n")[0])
    row = data["final_waves"]["2/3"]
    assert not {"heal_target", "heal_miss"} & row.keys()
    assert "十五层同一首领" in system["content"]
    if bad == 32:
        assert row["heal_card_search"] == {"located": 4, "not_located": 32}
        assert "未定位 32 次" in str(result["verified_notes"])
    else:
        assert "heal_card_search" not in row


@pytest.mark.parametrize("bad", [True, -1, None, 2, "0", 0])
def test_only_explicit_deadlines_from_every_combat_segment_count(bad):
    from module.expert.local_coach import _prior_combat

    source = "run_20261222_172407"
    summary = dict(mode="endless_15f", max_floor=15, recovery=dict(final_victory=True, source=source))
    first = dict(run="run_20261222_135050", battle_samples=1, battle_sample_sec=2., battle_deadlines_reached=bad)
    last = dict(run=source, battle_samples=1, battle_sample_sec=3., battle_deadlines_reached=1)
    report = dict(run="run_20261222_181803", settlement_only=True, before_recovery=[first, last],
                  linked_evidence=dict(battle_samples=2, battle_sample_sec=5., without_battle_samples=[]))
    result = _prior_combat(summary, report)
    assert result["seconds"] == 5.
    if type(bad) is int and bad == 0:
        assert result["battle_deadlines_reached"] == 1
    else:
        assert "battle_deadlines_reached" not in result
