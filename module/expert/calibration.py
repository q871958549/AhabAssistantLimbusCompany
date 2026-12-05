"""实机截图 ROI 标定检查工具与可视化叠加图导出 CLI。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from module.expert import ExpertEngine
from module.expert.battle_controller import load_playbook
from module.expert.perception import BattleCalibrationProfile, LiveBattleFrameExtractor


def _draw_roi(draw: ImageDraw.ImageDraw, roi: dict[str, int], color: tuple[int, int, int], label: str) -> None:
    x1, y1 = roi["x"], roi["y"]
    x2, y2 = x1 + roi["w"], y1 + roi["h"]
    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
    draw.text((x1 + 2, max(0, y1 - 14)), label, fill=color)


def inspect_battle_frame(
    image_path: Path | str,
    win_height: int | None = None,
    output_overlay_path: Path | str | None = None,
    ally_count: int = 6,
    enemy_count: int = 4,
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """在单张战斗截图中抽取各槽位 ROI 指标，并可选导出调试叠加图。"""
    src = Path(image_path)
    img = Image.open(src).convert("RGB")
    width, height = img.size
    resolved_h = int(win_height or height)

    profile = BattleCalibrationProfile.from_json_file(calibration_path) if calibration_path else BattleCalibrationProfile()
    geom = profile.to_geometry(win_height=resolved_h)
    engine = ExpertEngine()
    rgb_bytes = img.tobytes()

    ally_hp_rois = [geom.ally_hp_roi(i) for i in range(max(0, ally_count))]
    ally_skill_rois = [geom.ally_skill_roi(i, row) for i in range(max(0, ally_count)) for row in (0, 1)]
    enemy_coin_rois = [geom.enemy_coin_roi(i) for i in range(max(0, enemy_count))]

    hp_metrics = engine.analyze_rgb_rois(rgb_bytes, width, height, ally_hp_rois) if ally_hp_rois else []
    coin_metrics = engine.analyze_rgb_rois(rgb_bytes, width, height, enemy_coin_rois) if enemy_coin_rois else []
    sin_classes = engine.classify_sin_rois(rgb_bytes, width, height, ally_skill_rois) if ally_skill_rois else []

    if output_overlay_path is not None:
        overlay = img.copy()
        draw = ImageDraw.Draw(overlay)
        for i, roi in enumerate(ally_hp_rois):
            hp_ratio = hp_metrics[i]["green_hp_ratio"] if i < len(hp_metrics) else 0.0
            _draw_roi(draw, roi, (50, 220, 80), f"A{i}_HP:{hp_ratio:.2f}")
        for idx, roi in enumerate(ally_skill_rois):
            slot_idx, row_idx = divmod(idx, 2)
            sin_name = sin_classes[idx].get("sin") or "?"
            _draw_roi(draw, roi, (240, 190, 60), f"A{slot_idx}_S{row_idx}:{sin_name}")
        for i, roi in enumerate(enemy_coin_rois):
            red_ratio = coin_metrics[i]["red_coin_ratio"] if i < len(coin_metrics) else 0.0
            _draw_roi(draw, roi, (235, 65, 65), f"E{i}_RED:{red_ratio:.2f}")
        cx1, cy1, cx2, cy2 = geom.clash_preview_roi()
        draw.rectangle([cx1, cy1, cx2, cy2], outline=(70, 200, 240), width=2)
        draw.text((cx1 + 4, max(0, cy1 - 14)), "CLASH_PREVIEW", fill=(70, 200, 240))

        out_path = Path(output_overlay_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path)

    return {
        "image_size": [width, height],
        "win_height": resolved_h,
        "ally_hp": [{"slot_id": i, **m} for i, m in enumerate(hp_metrics)],
        "ally_skills": [
            {
                "slot_id": idx // 2,
                "slot_row": idx % 2,
                **sin_classes[idx],
            }
            for idx in range(len(ally_skill_rois))
        ],
        "enemy_coins": [{"slot_id": i, **m} for i, m in enumerate(coin_metrics)],
        "clash_preview_roi": list(geom.clash_preview_roi()),
    }


def dryrun_battle_frame(
    image_path: Path | str,
    *,
    output_overlay_path: Path | str | None = None,
    calibration_path: Path | str | None = None,
    playbook_path: Path | str | None = None,
    win_height: int | None = None,
    ally_count: int = 6,
    enemy_count: int = 5,
    floor: int = 1,
    turn: int = 1,
    mode: str = "focused",
) -> dict[str, Any]:
    """零键鼠输入对单张截图执行完整感知+Rust求解推演，并可选绘制连线可视化叠加图。"""
    src = Path(image_path)
    img = Image.open(src).convert("RGB")
    width, height = img.size
    resolved_h = int(win_height or height)

    profile = BattleCalibrationProfile.from_json_file(calibration_path) if calibration_path else BattleCalibrationProfile()
    geom = profile.to_geometry(win_height=resolved_h)
    engine = ExpertEngine()
    extractor = LiveBattleFrameExtractor(
        engine=engine,
        geometry=geom,
        max_allies=ally_count,
        max_enemies=enemy_count,
    )
    battle_state = extractor.extract_battle_state(
        img,
        turn=turn,
        floor=floor,
        mode=mode,
    )
    playbook = load_playbook(playbook_path) if playbook_path else None
    plan = engine.solve_battle_turn(battle_state, playbook=playbook)

    if output_overlay_path is not None:
        overlay = img.copy()
        draw = ImageDraw.Draw(overlay)
        for ally in battle_state.get("allies", []):
            slot_id = int(ally["slot_id"])
            _draw_roi(draw, geom.ally_hp_roi(slot_id), (50, 220, 80), f"A{slot_id} HP:{ally['hp_pct']:.2f}")
            for row, skill in enumerate(ally.get("skills", [])):
                _draw_roi(draw, geom.ally_skill_roi(slot_id, row), (240, 190, 60), f"{skill.get('sin', '?')}")
        for enemy in battle_state.get("enemies", []):
            eslot = int(enemy["slot_id"])
            _draw_roi(
                draw,
                geom.enemy_coin_roi(eslot),
                (235, 65, 65),
                f"E{eslot}:{'UNBRK' if enemy.get('coin_kind') == 'unbreakable' else 'NORM'}",
            )

        for assignment in plan.get("assignments", []):
            ally_id = int(assignment["ally_slot_id"])
            enemy_id = int(assignment["target_enemy_slot"])
            action = str(assignment["action"]).lower()
            if action == "ego":
                start = geom.ally_portrait_pos(ally_id)
                color = (255, 110, 40)
            elif action in ("guard", "evade", "counter"):
                start = geom.ally_defense_pos(ally_id)
                color = (80, 190, 255)
            else:
                row = 1 if action in ("skill2", "skill3") else 0
                start = geom.ally_skill_pos(ally_id, row)
                color = (120, 255, 140)
            end = geom.enemy_target_pos(enemy_id)
            draw.line([start, end], fill=color, width=3)
            draw.ellipse([end[0] - 6, end[1] - 6, end[0] + 6, end[1] + 6], fill=color)
            mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
            tag = assignment.get("ego_name") or action.upper()
            draw.text(mid, f"{tag} ({float(assignment.get('score', 0.0)):.0f})", fill=color)

        out_path = Path(output_overlay_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path)

    return {
        "image_size": [width, height],
        "win_height": resolved_h,
        "battle_state": battle_state,
        "plan": plan,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查集中战斗关键帧 ROI 与 Rust 战术离线推演可视化 CLI")
    parser.add_argument("image", help="输入战斗截图路径")
    parser.add_argument("--out", default=None, help="输出标注叠加图 PNG 路径")
    parser.add_argument("--calibration", default=None, help="可选自定义标定 JSON 路径")
    parser.add_argument("--height", type=int, default=None, help="覆盖窗口逻辑高度")
    parser.add_argument("--allies", type=int, default=6, help="我方槽位数量")
    parser.add_argument("--enemies", type=int, default=5, help="敌方槽位数量")
    parser.add_argument("--dryrun", action="store_true", help="对截图执行全自动感知+Rust连线推演并输出路径连线图")
    parser.add_argument("--playbook", default=None, help="dryrun 模式下可选折射轨道剧本 JSON 路径")
    parser.add_argument("--floor", type=int, default=1, help="dryrun 模式下当前楼层")
    parser.add_argument("--turn", type=int, default=1, help="dryrun 模式下当前回合")
    parser.add_argument("--mode", default="focused", help="dryrun 模式下战斗模式 (focused/endless_high_floor/railway)")
    args = parser.parse_args(argv)

    if args.dryrun:
        report = dryrun_battle_frame(
            image_path=args.image,
            output_overlay_path=args.out,
            calibration_path=args.calibration,
            playbook_path=args.playbook,
            win_height=args.height,
            ally_count=args.allies,
            enemy_count=args.enemies,
            floor=args.floor,
            turn=args.turn,
            mode=args.mode,
        )
    else:
        report = inspect_battle_frame(
            image_path=args.image,
            win_height=args.height,
            output_overlay_path=args.out,
            ally_count=args.allies,
            enemy_count=args.enemies,
            calibration_path=args.calibration,
        )
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
