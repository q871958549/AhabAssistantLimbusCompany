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
