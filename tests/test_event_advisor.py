from __future__ import annotations

import json
from pathlib import Path

from module.expert.event_advisor import (
    DEFAULT_EVENT_MODEL,
    EventAdvisor,
    install_event_advisor,
    make_event_cache_key,
)


class FakeKB:
    def __init__(self, events: dict[str, dict] | None = None) -> None:
        self.events = events or {}
        self.lookup_calls: list[str] = []
        self.search_calls: list[str] = []

    def lookup_event(self, title_or_text: str) -> dict | None:
        self.lookup_calls.append(title_or_text)
        return self.events.get(title_or_text)

    def search(self, query: str, kinds=None, limit: int = 5) -> list[dict]:
        self.search_calls.append(query)
        hits = []
        for ev in self.events.values():
            if query in ev.get("text", "") or query in ev.get("name", ""):
                hits.append(ev)
        return hits[:limit]


class FakeClient:
    def __init__(self, replies: list[str | None | Exception]) -> None:
        self._replies = list(replies)
        self.calls: list[dict] = []
        self.last_model: str | None = DEFAULT_EVENT_MODEL

    def chat(self, messages, model=None, max_tokens=200, temperature=0.1, timeout=10.0):
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "timeout": timeout,
            }
        )
        if not self._replies:
            return None
        nxt = self._replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_event_advisor_cache_miss_then_hit_and_record_outcome(tmp_path: Path) -> None:
    cache_path = tmp_path / "event_cache.json"
    kb = FakeKB(
        {
            "炸鸡对决": {
                "kind": "abnormality_event",
                "id": "action:910301",
                "name": "炸鸡对决",
                "text": "选项1: 鸡肉就是鸡肉喽。 [获得E.G.O饰品]\n选项2: 绝对是鸡腿",
                "keywords": ["鸡肉就是鸡肉喽。"],
            }
        }
    )
    client = FakeClient(
        ['<think>选0稳妥拿双饰品</think>\n```json\n{"choice_index": 0, "reason": "同时获得两件饰品"}\n```']
    )
    advisor = EventAdvisor(kb=kb, client=client, cache_path=cache_path, timeout=8.0)

    opts = ["鸡肉就是鸡肉喽。", "绝对是鸡腿，满满的汁液。", "鸡胸，肯定的，纯净无瑕。"]
    idx1 = advisor.choose("炸鸡对决", opts, context={"floor": 3, "archetype": "bleed"})
    assert idx1 == 0
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == DEFAULT_EVENT_MODEL
    assert client.calls[0]["timeout"] == 8.0
    assert "炸鸡对决" in client.calls[0]["messages"][1]["content"]
    assert "同时获得两件饰品" in json.loads(cache_path.read_text(encoding="utf-8"))[advisor.last_cache_key]["reason"]

    # Second call with slight OCR noise hits in-memory cache without calling LLM
    noisy_opts = ["鸡肉就是鸡肉喽", "绝对是鸡腿 满满的汁液", "鸡胸 肯定的 纯净无瑕"]
    idx2 = advisor.choose("炸 鸡 对 决!", noisy_opts, context={"floor": 4})
    assert idx2 == 0
    assert len(client.calls) == 1

    # Fresh EventAdvisor instance reads disk cache
    advisor2 = EventAdvisor(kb=kb, client=FakeClient([]), cache_path=cache_path)
    idx3 = advisor2.choose("炸鸡对决", opts)
    assert idx3 == 0

    key = make_event_cache_key("炸鸡对决", opts)
    assert advisor2.record_outcome(key, {"floor": 3, "result": "gift_gained"}) is True
    assert advisor2.record_outcome("missing-key", "nope") is False
    saved = json.loads(cache_path.read_text(encoding="utf-8"))[key]
    assert saved["choice"] == 0
    assert saved["model"] == DEFAULT_EVENT_MODEL
    assert isinstance(saved["ts"], float)
    assert saved["outcome"] == {"floor": 3, "result": "gift_gained"}


def test_event_advisor_fallback_on_none_timeout_and_garbage(tmp_path: Path) -> None:
    kb = FakeKB()
    cases = [
        None,
        TimeoutError("timed out"),
        "not json at all",
        '{"choice_index": 99, "reason": "越界"}',
        '{"choice_index": true, "reason": "布尔非法"}',
        '{"reason": "缺少索引"}',
    ]
    for idx, reply in enumerate(cases):
        cache_path = tmp_path / f"cache_{idx}.json"
        client = FakeClient([reply])
        advisor = EventAdvisor(kb=kb, client=client, cache_path=cache_path)
        assert advisor.choose("某事件", ["选项A", "选项B"]) is None
        assert not cache_path.exists()


def test_event_advisor_never_picks_give_up_or_unknown_in_solo(tmp_path: Path) -> None:
    kb = FakeKB()
    cache_path = tmp_path / "cache.json"

    # LLM tries to select option containing 放弃 -> rejected
    client = FakeClient(['{"choice_index": 1, "reason": "不想打"}'])
    advisor = EventAdvisor(kb=kb, client=client, cache_path=cache_path)
    assert advisor.choose("危险事件", ["强行前进", "放弃并离开"]) is None

    # All options contain 放弃 -> immediate None without calling LLM
    client2 = FakeClient(['{"choice_index": 0, "reason": "不应调用"}'])
    advisor2 = EventAdvisor(kb=kb, client=client2, cache_path=cache_path)
    assert advisor2.choose("撤退", ["放弃推进", "放弃奖励"]) is None
    assert len(client2.calls) == 0

    # Solo mode forbids ??? / 未知 options
    client3 = FakeClient(['{"choice_index": 0, "reason": "未知事件"}'])
    advisor3 = EventAdvisor(kb=kb, client=client3, cache_path=cache_path)
    assert (
        advisor3.choose(
            "十字路口",
            ["进入 ??? 未知事件", "稳健休息"],
            context={"solo_mode": True},
        )
        is None
    )


def test_event_advisor_kb_fallback_search_by_option_text(tmp_path: Path) -> None:
    kb = FakeKB(
        {
            "去往休息的选项": {
                "kind": "abnormality_event",
                "id": "action:971092",
                "name": "去往休息的选项",
                "text": "选项1: 说我们是从上层下来的，并展示E.G.O饰品。 [获得1件泛用E.G.O饰品]",
                "keywords": ["说我们是从上层下来的，并展示E.G.O饰品。"],
            }
        }
    )
    client = FakeClient(['{"choice_index": 0, "reason": "免费拿饰品"}'])
    advisor = EventAdvisor(kb=kb, client=client, cache_path=tmp_path / "cache.json")

    choice = advisor.choose(
        "",
        ["说我们是从上层下来的，并展示E.G.O饰品。", "说我们是从惩戒部来的。"],
    )
    assert choice == 0
    assert kb.search_calls
    assert "去往休息的选项" in client.calls[0]["messages"][1]["content"]


def test_install_event_advisor_wrapper_and_restore(tmp_path: Path) -> None:
    class StubMirrorAdvisor:
        archetype = "bleed"
        hard_mode = True
        owned_gifts = ["血雾"]

        def __init__(self) -> None:
            self.fallback_calls: list[list[dict]] = []

        def choose_event_option(
            self,
            floor: int,
            options: list[dict],
            avg_hp_pct: float = 1.0,
            solo_mode: bool = False,
            screenshot=None,
        ) -> int:
            self.fallback_calls.append(options)
            return int(options[0].get("index", 0))

    stub = StubMirrorAdvisor()
    kb = FakeKB()
    client = FakeClient(
        [
            '{"choice_index": 1, "reason": "第二个实际索引是2"}',
            None,
        ]
    )
    advisor = EventAdvisor(kb=kb, client=client, cache_path=tmp_path / "cache.json")

    restore = install_event_advisor(advisor, target=(StubMirrorAdvisor, "choose_event_option"))
    try:
        # 1) Advisor returns position 1 -> maps back to option's original index 2
        res1 = stub.choose_event_option(
            floor=5,
            options=[
                {"index": 0, "text": "选项甲", "is_unknown": False},
                {"index": 2, "text": "选项乙", "is_unknown": False},
            ],
        )
        assert res1 == 2
        assert stub.fallback_calls == []

        # 2) Advisor returns None (different event) -> original fallback executes
        res2 = stub.choose_event_option(
            floor=5,
            options=[
                {"index": 0, "text": "另一个选项一", "is_unknown": False},
                {"index": 1, "text": "另一个选项二", "is_unknown": False},
            ],
        )
        assert res2 == 0
        assert len(stub.fallback_calls) == 1

        # 3) Empty OCR texts -> skips advisor and goes directly to original
        res3 = stub.choose_event_option(
            floor=5,
            options=[
                {"index": 0, "text": "", "is_unknown": False},
                {"index": 1, "text": "  ", "is_unknown": False},
            ],
        )
        assert res3 == 0
        assert len(stub.fallback_calls) == 2
    finally:
        restore()
        restore()  # idempotent

    # After restore, original method runs directly without calling advisor
    res4 = stub.choose_event_option(
        floor=5,
        options=[
            {"index": 0, "text": "选项甲", "is_unknown": False},
            {"index": 2, "text": "选项乙", "is_unknown": False},
        ],
    )
    assert res4 == 0
    assert len(stub.fallback_calls) == 3
    assert len(client.calls) == 2
