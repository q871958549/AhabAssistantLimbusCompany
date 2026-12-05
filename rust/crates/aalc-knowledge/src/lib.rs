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
        assert!(effects.contains(&TrialEffect::MaxHpPct(30)));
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
        let hp = [TrialEffect::MaxHpPct(30)];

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
}
