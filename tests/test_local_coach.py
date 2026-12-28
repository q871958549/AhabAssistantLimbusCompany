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


def _green_review(tmp_path):
    run = tmp_path / "mirror_loop" / "run_20261223_030049"
    run.mkdir(parents=True)
    source = "run_20261222_231710"
    common = dict(mode="endless_15f", team=3, max_floor=15, elapsed_sec=1333.63, outcome="completed")
    stop = dict(floor=15, pack_left=3, recovery_sec=815.35)
    receipt = dict(stop, source=source, resumed_scene="theme_pack", attempt=1)
    events = [
        dict(floor=15, elapsed_sec=420.97, last_wave_turn=[2, 3, 6], hard_limit_remaining_sec=1374.83,
             battle_restarts=0, stalled=False, deadline_reached=False),
        dict(floor=15, elapsed_sec=640.7, last_wave_turn=[3, 3, 15], hard_limit_remaining_sec=730.38,
             battle_restarts=0, stalled=False, deadline_reached=False,
             after_battle_event=[2, 3, 6], event_first_turn=[2, 3, 7]),
    ]
    summary = dict(common, start_floor=15, recovery=receipt, advisor_source=source, opening_cost=0,
                   entry_starlight=1116, last_map_starlight=385, net_starlight_est=-731, starlight_after=None,
                   battle_events=events, battle_total_time=1061.67, shop_total_time=101.34,
                   telemetry=dict(battles_count=2, extreme_battles_count=2, casualty_samples=0, casualties=0,
                                  avg_battle_sec=530.84, max_battle_sec=640.7),
                   trial_ledger=dict(offense_level=90))
    wave = dict(boards=6, slots=42, hopeless=3, loaded=0, favorable=0, still_bad=0, unknown=0,
                frontline=[dict(attempt=1,first_turn=7,entry_hp=[330,355,None,279,319,None,356])])
    linked = dict(segments=2, battle_samples=40, battle_sample_sec=9022.31, observed_window_sec=14748.15,
                  without_battle_samples=[], restarts=0)
    prior = dict(run=source, battle_samples=38, battle_sample_sec=7960.64, pack_stop=stop)
    report = dict(common, run=run.name, decisions=[], battle_samples=2, battle_sample_sec=1061.67, restarts=0,
                  event_continuations=1, final_waves={"2/3":wave}, before_recovery=[prior], linked_evidence=linked)
    return run, summary, report


def _replay_green(run, summary, review, claim, extra=None):
    (run/"cycle_summary.json").write_text(json.dumps(summary))
    (run/"cycle_review.json").write_text(json.dumps(review))
    payload = dict(diagnosis=claim, root_causes=extra or [], pack_danger_overrides={"绿林": 9})
    client = _FakeClient(json.dumps(payload))
    result = LocalCoach(client=client,memory_dir=run/"private",kb=False).postmortem(run,dry_run=True)
    prompt = client.calls[0]["messages"][1]["content"]
    evidence = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    assert not (run/"postmortem.md").exists()
    return result, evidence


def test_coach_separates_one_boss_from_dispatches_and_actual_elapsed_time(tmp_path):
    run, summary, review = _green_review(tmp_path)
    diagnosis = "两段计时来自同一场首领战，战损未知。"
    result, evidence = _replay_green(run,summary,review,diagnosis)
    assert "net_starlight_est" not in evidence and "-731" not in str(evidence)
    assert "elapsed_sec" not in evidence and "battle_total_time" not in evidence
    assert evidence["resumed_segment"]["elapsed_sec"] == 1333.63
    assert evidence["resumed_segment"]["battle_total_time"] == 1061.67
    assert evidence["linked_run"] == dict(samples=40, battle_sec=9022.31, elapsed_sec=14748.15, recovery_sec=815.35)
    assert evidence["boss_timing"] == dict(samples=2, seconds=1061.67, event_returns=1)
    assert not {"battles_count", "extreme_battles_count", "avg_battle_sec", "max_battle_sec",
                "casualties_in_observed_subset_only"} & evidence["telemetry"].keys()
    assert evidence["final_waves"]["2/3"]["frontline"][0]["entry_hp"][2] is None
    notes = "\n".join(result["verified_notes"])
    assert "共 2 场战斗" not in notes and "同一场" in notes and "1061.67" in notes
    assert "末波第 7 回合" not in notes and "2/3 波第 7 回合" in notes
    assert "9022.31" in notes and "14748.15" in notes and "815.35" in notes
    assert result["pack_danger_overrides"] == {"绿林":9}


@pytest.mark.parametrize("bad", [
    "link", "clock", "wrong_wave", "wrong_turn", "missing", "moved", "retry", "exit", "time", "multiple",
    "bool", "infinite", "mixed", "stale", "unbound", "prior_time", "window", "negative", "first", "red",
])
def test_coach_never_imports_mismatched_final_clock_or_link(tmp_path,bad):
    run, summary, review = _green_review(tmp_path)
    a,b = summary["battle_events"]
    if bad=="link":
        b["after_battle_event"]=[1,3,6]
    if bad=="clock":
        b["hard_limit_remaining_sec"]=1750.
    if bad=="wrong_wave":
        b["event_first_turn"]=[1,3,7]
    if bad=="wrong_turn":
        b["event_first_turn"]=[2,3,8]
    if bad=="missing":
        a.pop("last_wave_turn")
    if bad=="moved":
        a["floor"]=14
    if bad=="retry":
        b["battle_restarts"]=1
    if bad=="exit":
        a["exit_scene"]="mirror_map"
    if bad=="time":
        review["battle_sample_sec"]=650
    if bad=="multiple":
        review["event_continuations"]=2
    if bad=="bool":
        review["event_continuations"]=True
    if bad=="infinite":
        a["elapsed_sec"]=float("inf")
    if bad=="mixed":
        review["before_recovery"][0]["run"]="run_20261222_000000"
    if bad=="stale":
        review["elapsed_sec"]=1
    if bad=="unbound":
        summary["advisor_source"]="other"
    if bad=="prior_time":
        review["before_recovery"][0]["battle_sample_sec"]=120
    if bad=="window":
        review["linked_evidence"]["observed_window_sec"]=1000
    if bad=="negative":
        review["before_recovery"][0]["pack_stop"]["recovery_sec"]=-5
    if bad=="first":
        summary["recovery"]["pack_left"]=2
    if bad=="red":
        summary["team"]=2
    summary["boss_timing"] = summary["linked_run"] = {"forged": True}
    result, evidence = _replay_green(run,summary,review,"证据不足")
    assert "linked_run" not in evidence
    if bad not in {"mixed","unbound","prior_time","window","negative","first"}:
        assert "boss_timing" not in evidence
    assert "共 2 场战斗" not in str(result["verified_notes"])


@pytest.mark.parametrize("claim,allowed", [
    ("首领耗时421秒与640秒、星光净损-731",False), ("星芒净亏 731",False),
    ("净收益为 731 星芒",False), ("本局没有阵亡",False), ("无减员",False),
    ("确认两场独立战斗",False), ("共2场战斗",False), ("战斗时间占整局79.6%",False),
    ("两段计时合计1061.67秒",True), ("第二波首次看到七人，全局阵亡人数未知",True),
    ("无法确认星芒净收益",True), ("无法确认是否有减员",True), ("没有阵亡数据",True),
    ("战斗时间占续局段79.6%", True),
])
def test_coach_rejects_unsupported_green_claims_before_adjusting_pack_risk(tmp_path,claim,allowed):
    run, summary, review = _green_review(tmp_path)
    proposal,_ = _replay_green(run,summary,review,"复核绿林",[claim])
    assert bool(proposal["pack_danger_overrides"]) is allowed


@pytest.mark.parametrize("claim", ["两场战斗超时（421.0s、640.7s）", "发生战斗超时", "净收益731星芒",
                                   "整局战斗占比79.6%", "共三场战斗", "零人阵亡"])
def test_blocked_f15_advice_is_kept_for_audit_not_treated_as_a_diagnosis(tmp_path, claim):
    run, summary, review = _green_review(tmp_path)
    summary["health_gate"] = dict(status="warning", violations=["单场战斗耗时过长 (421.0s)",
                                                                 "单场战斗耗时过长 (640.7s)"])
    proposal, evidence = _replay_green(run, summary, review, claim, ["推断建议"])
    assert "battle_events_tail" not in evidence and "battle_events_count" not in evidence
    assert evidence["slow_timing_warnings"] == 2 and "violations" not in evidence["run_warnings"]
    assert "421.0" not in str(evidence) and "640.7" not in str(evidence)
    assert not proposal["diagnosis"] and proposal["rejected_analysis"]["diagnosis"] == claim
    assert not proposal["pack_danger_overrides"] and not proposal["trial_keyword_overrides"]
    md = LocalCoach._render_postmortem_md(proposal, run, None)
    assert claim not in md and "推断建议" not in md
    assert "已拦截" in md and "1061.67" in md and "触发战斗时限 0 次" in md


@pytest.mark.parametrize("claim", ["没有触发战斗超时", "未发生战斗超时", "不是两场独立战斗",
                                   "整局战斗占比61.2%", "战斗占整局61%", "战斗耗时占续局段79.6%"])
def test_verified_evidence_is_not_rejected_as_a_positive_timeout_claim(tmp_path, claim):
    run, summary, review = _green_review(tmp_path)
    result, _ = _replay_green(run, summary, review, claim)
    assert result["diagnosis"] == claim and "rejected_analysis" not in result
    assert result["pack_danger_overrides"] == {"绿林": 9}


def test_ordinary_warning_during_an_event_chain_is_not_hidden(tmp_path):
    run, summary, review = _green_review(tmp_path)
    summary["health_gate"] = dict(status="warning", violations=["单场战斗耗时过长 (421.0s)", "连续减员"])
    _, evidence = _replay_green(run, summary, review, "首领耗时较长")
    assert evidence["run_warnings"]["violations"] == ["连续减员"]
    assert evidence["slow_timing_warnings"] == 1


@pytest.mark.parametrize(("claim","hp","ok"), [
    ("最低在场血量读数仅7，血线承压",233,False), ("开局血线一度压到7",233,False),
    ("最低HP为7",233,False), ("仅剩7血",233,False), ("最低可见体力为233",233,True),
    ("全程最低在场7人，尚无全员阵亡依据",233,True), ("剩余7人，体力上限+887.5%",233,True),
    ("最低在场血量读数仅7",7,True), ("最低体力未知",None,True), ("最低可见体力为7",None,False),
    ("第一波体力压到7%",233,True), ("7人中有两人血量未读到",233,True),
])
def test_distinguish_frontline_count_from_lowest_health(tmp_path, claim, hp, ok):
    run, summary, review = _green_review(tmp_path)
    row = review["final_waves"]["2/3"]
    row.update(min_hp=hp, lowest_fielded=7)
    result, evidence = _replay_green(run, summary, review, claim)
    facts = evidence["final_waves"]["2/3"]
    assert facts["最少在场人数"] == "7人" and "lowest_fielded" not in facts
    assert facts.get("最低可见体力") == hp
    assert bool(result["pack_danger_overrides"]) is ok
    if not ok:
        assert result["rejected_analysis"]["diagnosis"] == claim


def _roster_event(visible=7):
    return dict(last_wave_turn=[1, 1, 3], battle_restarts=0, wave_rosters=[
        dict(attempt=1, wave=1, first_turn=1, last_turn=3, first_visible=visible, last_visible=visible)
    ])


@pytest.mark.parametrize("bad", ["missing", "attempt", "future", "duplicate", "bool", "over", "reversed",
                                 "contradiction", "wrong_wave", "partial", "bad_marker"])
def test_coach_roster_evidence_uses_only_verified_wave_rows(bad):
    from module.expert.local_coach import _trim_summary

    invalid = _roster_event(12)
    row = invalid["wave_rosters"][0]
    if bad == "missing":
        invalid.pop("wave_rosters")
    elif bad == "attempt":
        row["attempt"] = 2
    elif bad == "future":
        row["last_turn"] = 4
    elif bad == "duplicate":
        invalid["wave_rosters"].append(row.copy())
    elif bad == "bool":
        row["first_visible"] = True
    elif bad == "over":
        row["first_visible"] = 13
    elif bad == "reversed":
        row["first_turn"] = 4
    elif bad == "contradiction":
        row.update(first_turn=3, first_visible=4)
    elif bad == "wrong_wave":
        row["wave"] = 2
    elif bad == "partial":
        row.pop("last_visible")
    elif bad == "bad_marker":
        invalid["last_wave_turn"] = None
    raw = dict(mode="farm_hard", team=1, formation_number=3, battle_events=[invalid, {}])
    assert "在场观测" not in _trim_summary(raw)
    valid = _roster_event()
    valid["wave_rosters"][0]["last_visible"] = 4
    raw["battle_events"].extend([valid, _roster_event(5)])
    facts = _trim_summary(raw)
    assert "team" not in facts and "formation_number" not in facts
    assert facts["在场观测"] == {"计时段覆盖": "2/4", "最多同时可见": "7人"}
    assert raw["team"] == 1 and raw["formation_number"] == 3


@pytest.mark.parametrize(("section", "claim", "allowed"), [
    ("diagnosis", "双人队伍在高血环境下输出不足", False),
    ("diagnosis", "二队只有两个人", False),
    ("root_causes", "队伍仅2人、礼物15件", False),
    ("root_causes", "2人队容错过低", False),
    ("root_causes", "编队仅有 3 名队员", False),
    ("notes", "沿用当前3人队与26件礼物配置", False),
    ("diagnosis", "单人阵容承压", False),
    ("diagnosis", "队伍只有4人。", False),
    ("diagnosis", "二队最多看到7人，战损不全", True),
    ("diagnosis", "三队末波只剩2人", True),
    ("diagnosis", "七人队，第二波2人受伤", True),
    ("diagnosis", "第2层遇到敌方三人队伍", True),
    ("root_causes", "队伍仅2人残血", True),
    ("root_causes", "不是双人队伍，末波可见人数未知", True),
    ("notes", "建议两人配合拦截，三人准备防御", True),
    ("notes", "观察两人队友的拼点", True),
    ("root_causes", "首波减员后队伍仅2人。", True),
    ("diagnosis", "遭遇敌方的三人小队", True),
    ("root_causes", "末波仅剩3人队伍", True),
])
def test_team_numbers_never_justify_policy_when_more_sinners_were_seen(tmp_path, section, claim, allowed):
    run = _write_synthetic_run(tmp_path / "run")
    path = run / "cycle_summary.json"
    original = json.loads(path.read_text())
    original.update(team=3, formation_number=3, gift_systems=["charge", "tremor"], battle_events=[
        _roster_event(), _roster_event(2), {}, {},
    ])
    path.write_text(json.dumps(original))
    proposed = dict(diagnosis="观察本局", trial_keyword_overrides={"破坏力": 3}, pack_danger_overrides={"切磋": 4})
    proposed[section] = claim if section == "diagnosis" else [claim]
    client = _FakeClient(json.dumps(proposed))
    result = LocalCoach(client=client, memory_dir=tmp_path/"policy", kb=False).postmortem(run, dry_run=True)
    assert bool(result["trial_keyword_overrides"]) is allowed
    assert bool(result["pack_danger_overrides"]) is allowed
    report = LocalCoach._render_postmortem_md(result, run, None)
    assert (claim in report) is allowed
    if not allowed:
        assert result["rejected_analysis"][section] == proposed[section]
    assert "2/4" in report and "最多同时可见 7 人" in report
    prompt = client.calls[0]["messages"][1]["content"]
    evidence = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    assert "team" not in evidence and "formation_number" not in evidence
    assert evidence["饰品路线"] == "充能、震颤"
    assert evidence["在场观测"] == {"计时段覆盖": "2/4", "最多同时可见": "7人"}
    assert json.loads(path.read_text()) == original
    assert not (run / "postmortem.md").exists()


@pytest.mark.parametrize("case", ["retry", "out_of_order", "past_restart", "no_prior", "bad_route"])
def test_roster_evidence_checks_each_attempt_and_never_infers_a_route_from_team(case):
    from module.expert.local_coach import _trim_summary

    fight = _roster_event(3)
    fight.update(battle_restarts=1, last_restart_from=[2, 2, 4], last_wave_turn=[1, 2, 3])
    fight["wave_rosters"][0].update(wave=2, last_visible=7)
    fight["wave_rosters"].append(dict(_roster_event(2)["wave_rosters"][0], attempt=2))
    if case == "out_of_order":
        fight["wave_rosters"].reverse()
    elif case == "past_restart":
        fight["wave_rosters"][0]["last_turn"] = 5
    elif case == "no_prior":
        fight.pop("last_restart_from")
    route = ["bleed", "charge"] if case != "bad_route" else ["bleed", "other"]
    facts = _trim_summary(dict(mode="farm_hard", team=1, gift_systems=route, battle_events=[fight]))
    if case in {"retry", "bad_route"}:
        assert facts["在场观测"] == {"计时段覆盖": "1/1", "最多同时可见": "7人"}
    else:
        assert "在场观测" not in facts
    assert facts.get("饰品路线") == ("流血、充能" if case != "bad_route" else None)


def test_durability_trial_keywords_capped_at_25() -> None:
    raw = {
        "diagnosis": "耐力词条限幅",
        "root_causes": [],
        "pack_danger_overrides": {},
        "trial_keyword_overrides": {"体力上限": 50.0, "最大体力": 40.0, "防御等级": 35.0, "硬币威力": 40.0},
        "notes": [],
    }
    cur = {"trial_keyword_overrides": {"体力上限": 20.0, "硬币威力": 30.0}}
    res = validate_and_clamp_proposal(raw, current_memory=cur)
    assert res is not None
    t = res["trial_keyword_overrides"]
    assert t["体力上限"] == 25.0
    assert t["最大体力"] == 15.0
    assert t["防御等级"] == 15.0
    assert t["硬币威力"] == 40.0

    # Existing legacy >25 durability entry gets clamped down toward 25.
    res_legacy = validate_and_clamp_proposal(
        {"diagnosis": "收敛旧值", "trial_keyword_overrides": {"体力上限": 20.0}},
        current_memory={"trial_keyword_overrides": {"体力上限": 60.0}},
    )
    assert res_legacy is not None
    assert res_legacy["trial_keyword_overrides"]["体力上限"] == 25.0



@pytest.mark.parametrize("case", ["lost", "intact", "other_source", "advanced", "changed", "retry", "ordinary"])
def test_stalled_battle_rejoin_cannot_teach_pack_or_trial_weights(tmp_path, case):
    run = tmp_path / "farm_20261228_225042"
    run.mkdir()
    resume = dict(source="prior", resumed_scene="battle", floor=3, last_wave_turn=[1, 1, 3])
    event = dict(floor=3, deadline_reached=True, stalled=True, verified_advances=0,
                 battle_restarts=0, last_wave_turn=[1, 1, 3], recent_wave_turns=[[1, 1, 3]])
    summary = dict(mode="farm_hard", outcome="stuck_battle_timeout", max_floor=3, team=2, recovery=resume,
                   advisor_source="prior", owned_gifts=["采血包"], trial_ledger={"offense_level": 3},
                   battle_events=[event])
    if case == "lost":
        summary.update(advisor_source=None, owned_gifts=[], trial_ledger={"offense_level": 0})
    if case == "other_source":
        summary["advisor_source"] = "other"
    if case == "advanced":
        event["verified_advances"] = 1
    if case == "changed":
        event["last_wave_turn"] = [1, 1, 4]
    if case == "retry":
        event["battle_restarts"] = 1
    if case == "ordinary":
        summary.pop("recovery")
    (run / "cycle_summary.json").write_text(json.dumps(summary))
    missing = case in ("lost", "other_source")
    claim = "0饰品硬打导致超时" if missing else "本段计时触发上限"
    client = _FakeClient(json.dumps(dict(diagnosis=claim, pack_danger_overrides={"木偶": 5},
                                        trial_keyword_overrides={"攻击等级": 5})))
    result = LocalCoach(client=client, memory_dir=tmp_path / "kpi", kb=False).postmortem(run, dry_run=True)
    prompt = client.calls[0]["messages"][1]["content"]
    evidence = json.loads(prompt.split("Run summary:\n")[1].split("\n\n")[0])
    if missing or case == "intact":
        assert result["pack_danger_overrides"] == result["trial_keyword_overrides"] == {}
        assert "第3回合" in str(result["verified_notes"])
        assert "第3回合" in evidence["续局核验"]
    else:
        assert "续局核验" not in evidence and result["pack_danger_overrides"]
    if missing:
        assert "owned_gifts_count" not in evidence and "owned_gifts_sample" not in evidence
        assert "enemy_trial_modifiers" not in evidence
        assert result["rejected_analysis"]["diagnosis"] == claim
        assert claim not in LocalCoach._render_postmortem_md(result, run, None)
        assert "攻击等级" not in str(result["verified_notes"])
    else:
        assert evidence["owned_gifts_count"] == 1 and result["diagnosis"] == claim
