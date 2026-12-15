pub mod gift;
pub mod railway;
pub mod trial;
pub mod types;

pub use gift::{GiftEntry, KnowledgeBase, PackMeta, SynthesisRecipe};
pub use railway::{FallbackPolicy, RailwayPlaybook, SinPoolSpec, TurnDirective};
pub use trial::{evaluate_trial_threat, floor_danger_multiplier, parse_trial_effects, TrialEffect, TrialLedger};
pub use types::{ActionKind, Archetype, ClashOutcome, CoinKind, DamageType, Sin};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_parser_extracts_cn_and_en_modifiers() {
        let effects = parse_trial_effects("硬币威力 +1，攻击等级 +5，体力上限 +30%，不可破坏硬币");
        assert!(effects.contains(&TrialEffect::CoinPower(1)));
        assert!(effects.contains(&TrialEffect::OffenseLevel(5)));
        assert!(effects.contains(&TrialEffect::MaxHpPct(30.0)));
        assert!(effects.contains(&TrialEffect::UnbreakableCoins));
    }

    #[test]
    fn trial_threat_scales_nonlinearly_with_floor_and_coin_stacks() {
        let empty = TrialLedger::default();
        let stacked = TrialLedger {
            coin_power: 2,
            ..Default::default()
        };
        let coin = [TrialEffect::CoinPower(1)];
        let hp = [TrialEffect::MaxHpPct(30.0)];

        let threat_coin_f3 = evaluate_trial_threat(3, &empty, &coin);
        let threat_coin_f13_empty = evaluate_trial_threat(13, &empty, &coin);
        let threat_coin_f13_stacked = evaluate_trial_threat(13, &stacked, &coin);
        let threat_hp_f13 = evaluate_trial_threat(13, &empty, &hp);

        assert!(threat_coin_f13_empty > threat_coin_f3 * 2.5);
        assert!(threat_coin_f13_stacked > threat_coin_f13_empty);
        assert!(threat_coin_f13_empty > threat_hp_f13 * 4.0);
    }

    #[test]
    fn knowledge_base_loads_json_and_matches_gifts() {
        let raw = r#"{
            "version": "test-1",
            "gifts": [
                {"id": 9800, "name": "富", "tier": 4, "archetype": "universal", "price": 400, "clash_power_bonus": 0.0},
                {"id": 9799, "name": "某种哲学", "tier": 4, "archetype": "universal", "price": 400}
            ],
            "recipes": [
                {"id": "rec_lunar", "result_name": "明镜止水", "result_tier": 4, "archetype": "poise", "ingredients": ["四叶草", "绿松石"], "priority": 100}
            ],
            "dangerous_packs": []
        }"#;
        let kb = KnowledgeBase::from_json_str(raw).unwrap();
        assert_eq!(kb.find_gift("9800").unwrap().name, "富");
        assert_eq!(kb.recipes_for_archetype(Archetype::Poise).len(), 1);
    }

    #[test]
    fn trial_parser_isolates_gift_text_and_handles_truncated_titles() {
        // Pure gift card without 追加的苦难 must yield 0 trial effects even when mentioning 拼点威力+1
        let pure_gift = "获得E.G.O饰品\n留恋\n[第1、第2顺位人格专属]\n拼点威力+1并获得1层伤害强化";
        assert!(parse_trial_effects(pure_gift).is_empty());

        // Real recorded Floor 6 card: gift has 拼点威力+1 above 追加的苦难, trial below is 肉体强化VI
        let f6_remembrance = "获得E.G.O饰品\n留恋\n[第1、第2顺位人格专属]\n拼点威力+1并获得1层伤害强化\n追加的苦难\n敌方等级增加\n+2\n肉体强化VI";
        let eff_rem = parse_trial_effects(f6_remembrance);
        assert!(!eff_rem.iter().any(|e| matches!(e, TrialEffect::ClashPower(_))));
        assert!(eff_rem.iter().any(|e| matches!(e, TrialEffect::OffenseLevel(_))));

        // Real recorded Floor 6 truncated lethal title with OCR corruption (破坏力川)
        let f6_cube = "获得E.G.O饰品\n吞噬一切的魔方\n追加的苦难\n敌方等级增加\n+2\n破坏力川";
        let eff_cube = parse_trial_effects(f6_cube);
        assert!(eff_cube.iter().any(|e| matches!(e, TrialEffect::CoinPower(v) if *v >= 1)));

        // Floor 7 & Floor 9 truncated clash/final power titles must outweigh 生长VII / 强韧X
        let f7_clash = "已持有\n获得E.G.O饰品\n预约优惠券\n追加的苦难\n敌方等级增加\n+2\n拼点威力增强IV";
        let f7_hp = "已持有\n获得E.G.O饰品\n便携式急救包\n追加的苦难\n敌方等级增加\n+2\n生长VII";
        let empty = TrialLedger::default();
        assert!(
            evaluate_trial_threat(7, &empty, &parse_trial_effects(f7_clash))
                > evaluate_trial_threat(7, &empty, &parse_trial_effects(f7_hp)) * 3.0
        );

        let f9_final = "已持有\n获得E.G.O饰品\n翻新的商品\n追加的苦难\n敌方等级增加\n+2\n最终威力增强VI";
        let f9_eye = "已持有\n获得E.G.O饰品\n融化的眼球\n下回合对其施加5层攻击等级降低\n追加的苦难\n敌方等级增加\n+2\n强韧X";
        assert!(
            evaluate_trial_threat(9, &empty, &parse_trial_effects(f9_final))
                > evaluate_trial_threat(9, &empty, &parse_trial_effects(f9_eye)) * 2.5
        );
    }

    #[test]
    fn pack_meta_matches_slash_separated_cn_and_en_keywords() {
        let raw = r#"{
            "version": "test-2",
            "gifts": [],
            "recipes": [],
            "dangerous_packs": [
                {"keyword": "ending/终焉", "display_name": "终焉/桑丘", "base_danger": 32.0, "lethal_unbreakable": true, "min_safe_floor": 1, "max_safe_floor": 8},
                {"keyword": "seismic/地震", "display_name": "妖精/地震", "base_danger": 6.0, "lethal_unbreakable": false, "min_safe_floor": 1, "max_safe_floor": 15}
            ]
        }"#;
        let kb = KnowledgeBase::from_json_str(raw).unwrap();
        assert_eq!(kb.pack_meta("终焉").unwrap().base_danger, 32.0);
        assert_eq!(kb.pack_meta("地震").unwrap().base_danger, 6.0);
        assert!(kb.pack_meta("unknown").is_none());
        assert!(kb.pack_meta("未知").is_none());
    }
}
