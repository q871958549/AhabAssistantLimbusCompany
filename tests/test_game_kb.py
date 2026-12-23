"""《边狱巴士》游戏知识库构建与检索单元测试。"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.game_kb import DEFAULT_STEAM_LANG_DIR, GameKB, build_game_kb  # noqa: E402
from scripts.kb.build_game_kb import main as build_cli_main  # noqa: E402


def _write_json(path: Path, payload: object, *, bom: bool = False) -> None:
    encoding = "utf-8-sig" if bom else "utf-8"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding=encoding)


def _create_synthetic_lang_dir(base: Path) -> Path:
    lang_dir = base / "LLC_zh-CN"
    lang_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        lang_dir / "Egos.json",
        {
            "dataList": [
                {"id": 20101, "name": "乌瞰刀", "desc": "李箱的基础E.G.O装备"},
                {"id": 20202, "name": "水袋", "desc": "浮士德的专用E.G.O装备"},
            ]
        },
        bom=True,
    )
    _write_json(
        lang_dir / "Skills_Ego.json",
        {
            "dataList": [
                {
                    "id": 2020211,
                    "levelList": [
                        {
                            "level": 4,
                            "name": "水袋",
                            "desc": "广域恢复全体友方体力与理智值",
                            "coinlist": [{"coindescs": [{"desc": "[OnSucceedAttack] 全体友方恢复25点理智值"}]}],
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        lang_dir / "EGOgift_MirrorDungeon.json",
        {
            "dataList": [
                {
                    "id": 9701,
                    "name": "火热多汁琵琶腿",
                    "desc": "通过技能效果对敌方单位施加<color=#f8c200>[Combustion]</color>时，额外施加3层[Combustion]",
                    "simpleDesc": [{"abilityID": 9701, "simpleDesc": "额外施加烧伤层数"}],
                },
                {
                    "id": 9090,
                    "name": "血雾",
                    "desc": "触发[Laceration]时硬币威力+2，造成伤害+100%",
                },
            ]
        },
    )
    _write_json(
        lang_dir / "MirrorDungeonTheme-1.json",
        {
            "dataList": [
                {"id": 1001, "name": "被遗忘者们"},
                {"id": 1029, "name": "纷繁的色彩"},
            ]
        },
    )
    _write_json(
        lang_dir / "ActionEvents_Mirror4.json",
        {
            "dataList": [
                {
                    "id": 971001,
                    "name": "炸鸡对决",
                    "desc": "几个人挡住了前进的路线，争论哪种炸鸡更好。",
                    "options": [
                        {
                            "message": "鸡肉就是鸡肉喽。",
                            "messageDesc": "获得1件烧伤E.G.O饰品和1件破裂E.G.O饰品",
                            "result": ["他们冷静下来并递出炸鸡桶。"],
                        },
                        {
                            "message": "放弃并离开。",
                            "messageDesc": "无事发生",
                            "result": ["你选择了离开。"],
                        },
                    ],
                },
                {
                    "id": 971003,
                    "name": "鸡群的激情探戈",
                    "desc": "其中一只鸡身上流出了酱汁。",
                    "options": [{"message": "真心提醒。", "messageDesc": "获得流血饰品"}],
                },
            ]
        },
    )
    _write_json(
        lang_dir / "AbEvents_Mirror4.json",
        {
            "dataList": [
                {
                    "id": 97100301,
                    "title": "",
                    "eventDesc": "用翅膀拿着针线的鸡两眼闪闪地望向了罪人。",
                    "behaveDesc": "最为心灵手巧的罪人是谁呢？",
                    "successDesc": ["缝合结束，鸡扑进了怀里。"],
                    "failureDesc": ["线越缝越歪。"],
                },
                {
                    "id": 810001,
                    "title": "人皮预言者",
                    "prevDesc": "它一直书写着永无止境的记录。",
                    "eventDesc": "以燃烧的羽毛笔书写下的文字。",
                    "behaveDesc": "哪位罪人去阅读记录？",
                    "successDesc": ["罪人令火焰熄灭并窥视文字。"],
                    "failureDesc": ["火焰吞噬了记录。"],
                },
            ]
        },
    )
    _write_json(
        lang_dir / "Personalities.json",
        {"dataList": [{"id": 10101, "title": "LCB\n罪人", "name": "李箱", "nameWithTitle": "李箱", "desc": "李箱的第1人格"}]},
    )
    _write_json(
        lang_dir / "BattleKeywords.json",
        {"dataList": [{"id": "Combustion", "name": "烧伤", "desc": "回合结束时受到等同于强度的伤害"}]},
    )

    # Malformed & odd JSON fixtures to ensure graceful skipping
    (lang_dir / "EGOgift_broken.json").write_text("{not valid json", encoding="utf-8")
    _write_json(lang_dir / "ActionEvents_odd.json", {"dataList": ["bad_entry", {"id": None, "name": "无ID"}, {"id": 1}]})
    _write_json(lang_dir / "Bufs_odd.json", ["unexpected_top_level_list_without_dicts"])
    return lang_dir


def test_load_missing_or_corrupt_returns_none(tmp_path: Path) -> None:
    assert GameKB.load(tmp_path / "does_not_exist.sqlite") is None

    bad_db = tmp_path / "corrupt.sqlite"
    bad_db.write_text("not a sqlite database", encoding="utf-8")
    assert GameKB.load(bad_db) is None


def test_build_search_get_and_like_fallback(tmp_path: Path) -> None:
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    db_path = tmp_path / "out" / "game_kb.sqlite"

    counts = build_game_kb(lang_dir=lang_dir, out_path=db_path)
    assert counts["ego"] == 2
    assert counts["ego_gift"] == 2
    assert counts["theme_pack"] == 2
    assert counts["abnormality_event"] == 4
    assert counts["identity"] == 1
    assert counts["status"] == 1

    kb = GameKB.load(db_path)
    assert kb is not None
    with kb:
        assert kb.counts() == counts

        # Short (<3 char) Chinese query falls back cleanly to LIKE
        burn_hits = kb.search("烧伤", kinds=["ego_gift", "keyword"], limit=5)
        assert len(burn_hits) >= 2
        assert any(r["name"] == "火热多汁琵琶腿" for r in burn_hits)
        assert any(r["kind"] == "status" and r["name"] == "烧伤" for r in burn_hits)

        # Trigram FTS5 query (>=3 chars)
        gift_hits = kb.search("琵琶腿", kinds=["ego_gift"], limit=3)
        assert gift_hits and gift_hits[0]["name"] == "火热多汁琵琶腿"
        assert "烧伤" in gift_hits[0]["keywords"]
        assert "<color=" not in gift_hits[0]["text"]

        # EGO enriched with skill summary
        ego = kb.get("ego", "水袋")
        assert ego is not None
        assert "理智值" in ego["text"]

        # Exact & missing get()
        pack = kb.get("theme_pack", "被遗忘者们")
        assert pack is not None and pack["id"] == "1001"
        assert kb.get("ego_gift", "不存在的饰品") is None

        # Empty / non-positive limit edge cases
        assert kb.search("   ") == []
        assert kb.search("血雾", limit=0) == []
        assert kb.search("血雾", kinds=[]) == []

        # Force LIKE fallback path explicitly (simulate sqlite without FTS5)
        kb_no_fts = GameKB(kb._conn, db_path, fts_mode="none")
        no_fts_hits = kb_no_fts.search("广域恢复", kinds=["ego"], limit=3)
        assert no_fts_hits and no_fts_hits[0]["name"] == "水袋"


def test_lookup_event_ocr_fuzzy_matching(tmp_path: Path) -> None:
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    db_path = tmp_path / "game_kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=db_path)

    kb = GameKB.load(db_path)
    assert kb is not None
    with kb:
        assert kb.lookup_event("") is None
        assert kb.lookup_event("完全不相干的乱码测试文本XYZ999") is None

        # Exact title
        ev_exact = kb.lookup_event("炸鸡对决")
        assert ev_exact is not None and ev_exact["name"] == "炸鸡对决"
        assert "鸡肉就是鸡肉喽" in ev_exact["text"]

        # OCR noise: spaces, punctuation, dropped/substituted char, extra multi-line options
        ev_noisy = kb.lookup_event("「人皮预言 者」\n它一直书写着永无止境的记录")
        assert ev_noisy is not None and ev_noisy["name"] == "人皮预言者"

        ev_typo = kb.lookup_event("炸鸡对块")
        assert ev_typo is not None and ev_typo["name"] == "炸鸡对决"

        ev_prefix = kb.lookup_event("事件：鸡群的激情探文")
        assert ev_prefix is not None and ev_prefix["name"] == "鸡群的激情探戈"

        # Untitled AbEvent inherits parent ActionEvent name via ID prefix
        conn = sqlite3.connect(str(db_path))
        ab_row = conn.execute(
            "SELECT name FROM records WHERE kind = 'abnormality_event' AND id = 'ab:97100301'"
        ).fetchone()
        conn.close()
        assert ab_row is not None and ab_row[0] == "鸡群的激情探戈"


def test_build_cli(tmp_path: Path) -> None:
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    out_db = tmp_path / "cli_kb.sqlite"
    rc = build_cli_main(["--lang-dir", str(lang_dir), "--out", str(out_db)])
    assert rc == 0
    assert out_db.is_file()

    rc_missing = build_cli_main(["--lang-dir", str(tmp_path / "missing"), "--out", str(out_db)])
    assert rc_missing == 1


@pytest.mark.skipif(not DEFAULT_STEAM_LANG_DIR.is_dir(), reason="真实游戏 LLC_zh-CN 目录不存在")
def test_build_real_game_kb_into_tmp(tmp_path: Path) -> None:
    out_db = tmp_path / "real_game_kb.sqlite"
    counts = build_game_kb(lang_dir=DEFAULT_STEAM_LANG_DIR, out_path=out_db)
    for required_kind in ("ego", "ego_gift", "theme_pack", "abnormality_event"):
        assert counts[required_kind] > 0

    kb = GameKB.load(out_db)
    assert kb is not None
    with kb:
        assert len(kb.search("血雾", kinds=["ego_gift"], limit=3)) > 0
        assert kb.lookup_event("炸鸡对决") is not None
        identities = kb.search("呼吸", kinds=["identity"], limit=5)
        assert len(identities) > 0
        assert any("技能" in item["text"] for item in identities)


def test_identity_enrichment_with_skills_and_passives(tmp_path: Path) -> None:
    lang_dir = _create_synthetic_lang_dir(tmp_path)
    _write_json(
        lang_dir / "Personalities.json",
        {
            "dataList": [
                {"id": 10105, "title": "臼齿事务所\n收尾人", "name": "李箱", "nameWithTitle": "李箱", "desc": "李箱的第5人格"},
            ]
        },
    )
    _write_json(
        lang_dir / "Skills_personality-01.json",
        {
            "dataList": [
                {
                    "id": 1010501,
                    "levelList": [
                        {
                            "level": 1,
                            "name": "旧版沉着冷静",
                            "desc": "一破旧文案不应入选",
                            "coinlist": [{"coindescs": [{"desc": "一破硬币"}]}],
                        },
                        {
                            "level": 4,
                            "name": "沉着冷静",
                            "desc": "若本技能被丢弃，则对自身施加4层[Vibration]",
                            "coinlist": [
                                {},
                                {"coindescs": [{"desc": "[OnSucceedAttack] 对目标施加2层震颤"}]},
                            ],
                        },
                    ],
                },
            ]
        },
    )
    _write_json(
        lang_dir / "Passives.json",
        {
            "dataList": [
                {"id": 1010501, "name": "全力工作", "desc": "回合开始时获得强壮与傲慢增益"},
                {"id": 1010521, "name": "饮酒作乐", "desc": "后备支援：体力最低的友方获得震颤层数"},
                {"id": 9018101, "name": "无关敌方被动", "desc": "不应混入人格文本"},
            ]
        },
    )
    _write_json(
        lang_dir / "Passives_Abnormality-test.json",
        {"dataList": [{"id": 1010599, "name": "异想体被动", "desc": "不应被录入"}]},
    )

    out_db = tmp_path / "enriched_kb.sqlite"
    build_game_kb(lang_dir=lang_dir, out_path=out_db)
    kb = GameKB.load(out_db)
    assert kb is not None
    with kb:
        rec = kb.get("identity", "臼齿事务所 收尾人 李箱")
        assert rec is not None
        assert "技能01 沉着冷静" in rec["text"]
        assert "对自身施加4层[Vibration]" in rec["text"]
        assert "[硬币2] [OnSucceedAttack] 对目标施加2层震颤" in rec["text"]
        assert "战斗被动 全力工作" in rec["text"]
        assert "支援被动 饮酒作乐" in rec["text"]
        assert "一破旧文案不应入选" not in rec["text"]
        assert "无关敌方被动" not in rec["text"]
        assert "异想体被动" not in rec["text"]
        assert "震颤" in rec["keywords"]
        assert "傲慢" in rec["keywords"]

        hits = kb.search("震颤", kinds=["identity"], limit=3)
        assert hits and hits[0]["id"] == "10105"


def test_is_kb_stale_and_if_stale_cli(tmp_path: Path, capsys) -> None:
    import os
    import time

    from module.expert.game_kb import is_kb_stale
    from scripts.kb import build_game_kb as kb_cli

    lang_dir = tmp_path / "LLC_zh-CN"
    lang_dir.mkdir()
    json_file = lang_dir / "MirrorDungeonTheme-1.json"
    json_file.write_text('{"dataList":[{"id":1502,"name":"绽放的绿林"}]}', encoding="utf-8")
    db_path = tmp_path / "kb.sqlite"

    assert is_kb_stale(lang_dir=lang_dir, db_path=db_path) is True
    assert kb_cli.main(["--lang-dir", str(lang_dir), "--out", str(db_path), "--no-stats", "--if-stale"]) == 0
    assert "游戏知识库构建完成" in capsys.readouterr().out
    assert is_kb_stale(lang_dir=lang_dir, db_path=db_path) is False

    assert kb_cli.main(["--lang-dir", str(lang_dir), "--out", str(db_path), "--no-stats", "--if-stale"]) == 0
    assert "status=fresh" in capsys.readouterr().out

    future = time.time() + 10.0
    os.utime(json_file, (future, future))
    assert is_kb_stale(lang_dir=lang_dir, db_path=db_path) is True
    assert kb_cli.main(["--lang-dir", str(lang_dir), "--out", str(db_path), "--no-stats", "--if-stale"]) == 0
    assert "游戏知识库构建完成" in capsys.readouterr().out


