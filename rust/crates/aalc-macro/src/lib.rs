pub mod events;
pub mod pack_selector;
pub mod route;
pub mod synthesis;
pub mod trials;

pub use events::{
    evaluate_event_choices, EventDecisionRequest, EventDecisionResult, EventOptionInput, ScoredEventOption,
};
pub use pack_selector::{rank_theme_packs, PackCandidate, PackDecision, PackRankRequest, ScoredPack};
pub use route::{
    plan_mirror_route, MirrorNodeKind, RouteDecisionRequest, RouteDecisionResult, RouteNodeInput, ScoredRouteNode,
};
pub use synthesis::{plan_shop_actions, ShopAction, ShopItem, ShopPlan, ShopState};
pub use trials::{evaluate_trial_choices, ScoredTrialChoice, TrialChoiceOption, TrialDecisionRequest, TrialDecisionResult};

#[cfg(test)]
mod tests {
    use super::*;
    use aalc_knowledge::{Archetype, KnowledgeBase, TrialLedger};

    fn sample_kb() -> KnowledgeBase {
        KnowledgeBase::from_json_str(
            r#"{
                "version": "test",
                "gifts": [
                    {"id": 9001, "name": "四叶草", "tier": 2, "archetype": "poise", "price": 180, "clash_power_bonus": 0.0},
                    {"id": 9002, "name": "绿松石", "tier": 2, "archetype": "poise", "price": 180, "clash_power_bonus": 1.0},
                    {"id": 9003, "name": "明镜止水", "tier": 4, "archetype": "poise", "price": 450, "clash_power_bonus": 2.0},
                    {"id": 9004, "name": "血雾", "tier": 4, "archetype": "bleed", "price": 450, "clash_power_bonus": 2.0}
                ],
                "recipes": [
                    {"id": "rec_lunar", "result_name": "明镜止水", "result_tier": 4, "archetype": "poise", "ingredients": ["四叶草", "绿松石"], "priority": 100, "min_floor": 1}
                ],
                "dangerous_packs": [
                    {"keyword": "abyss", "display_name": "深渊/人皮预言者", "base_danger": 30.0, "lethal_unbreakable": true, "min_safe_floor": 1, "max_safe_floor": 8},
                    {"keyword": "seismic", "display_name": "震动/妖精", "base_danger": 8.0, "lethal_unbreakable": false, "min_safe_floor": 1, "max_safe_floor": 15}
                ]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn floor_13_trial_selector_avoids_coin_power_trap() {
        let kb = sample_kb();
        let req = TrialDecisionRequest {
            secondary_archetype: None,
            hollow_farm: false,
            noir_push: false,
            floor: 13,
            archetype: Archetype::Poise,
            owned_gifts: vec![],
            ledger: TrialLedger {
                coin_power: 2,
                ..Default::default()
            },
            choices: vec![
                TrialChoiceOption {
                    index: 0,
                    gift_name: "四叶草".into(),
                    gift_tier: 2,
                    trial_text: "硬币威力 +1，最终威力 +2".into(),
                },
                TrialChoiceOption {
                    index: 1,
                    gift_name: "普通杯".into(),
                    gift_tier: 1,
                    trial_text: "体力上限 +25%".into(),
                },
            ],
        };
        let res = evaluate_trial_choices(&req, &kb);
        assert_eq!(res.recommended_index, 1);
    }

    #[test]
    fn shop_planner_buys_missing_ingredient_and_synthesizes_t4() {
        let kb = sample_kb();
        let state = ShopState {
            secondary_archetype: None,
            floor: 4,
            cost: 420,
            archetype: Archetype::Poise,
            owned_gifts: vec!["四叶草".into()],
            shop_items: vec![
                ShopItem {
                    slot: 0,
                    name: "血雾".into(),
                    price: 380,
                    tier: 4,
                    owned: false,
                    enhanced_level: 0,
                },
                ShopItem {
                    slot: 1,
                    name: "绿松石".into(),
                    price: 180,
                    tier: 2,
                    owned: false,
                    enhanced_level: 0,
                },
            ],
            refresh_cost: 80,
            free_refreshes: 1,
        };
        let plan = plan_shop_actions(&state, &kb);
        assert!(plan.actions.iter().any(|a| matches!(a, ShopAction::Buy { name, .. } if name == "绿松石")));
        assert!(plan.actions.iter().any(|a| matches!(a, ShopAction::Synthesize { target_name, .. } if target_name == "明镜止水")));
    }

    #[test]
    fn pack_ranker_avoids_lethal_pack_on_floor_13() {
        let kb = sample_kb();
        let req = PackRankRequest {
            secondary_archetype: None,
            floor: 13,
            hard_mode: true,
            archetype: Archetype::Poise,
            owned_gifts: vec![],
            candidates: vec![
                PackCandidate {
                    index: 0,
                    name: "深渊/人皮预言者 abyss".into(),
                    reward_gifts: vec!["四叶草".into()],
                },
                PackCandidate {
                    index: 1,
                    name: "seismic".into(),
                    reward_gifts: vec![],
                },
            ],
            refreshes_left: 2,
        };
        let decision = rank_theme_packs(&req, &kb);
        assert_eq!(decision.recommended_index, 1);
    }

    #[test]
    fn pack_ranker_penalizes_unknown_and_triggers_refresh_on_floor_7() {
        let kb = KnowledgeBase::from_json_str(
            r#"{
                "version": "test",
                "gifts": [],
                "recipes": [],
                "dangerous_packs": [
                    {"keyword": "开园/曼却领", "display_name": "重新开园的拉·曼却领", "base_danger": 34.0, "lethal_unbreakable": true, "min_safe_floor": 1, "max_safe_floor": 5},
                    {"keyword": "seismic/地震", "display_name": "地震", "base_danger": 6.0, "lethal_unbreakable": false, "min_safe_floor": 1, "max_safe_floor": 15}
                ]
            }"#,
        )
        .unwrap();
        let req = PackRankRequest {
            secondary_archetype: None,
            floor: 7,
            hard_mode: true,
            archetype: Archetype::Bleed,
            owned_gifts: vec![],
            candidates: vec![
                PackCandidate {
                    index: 0,
                    name: "开园".into(),
                    reward_gifts: vec![],
                },
                PackCandidate {
                    index: 1,
                    name: "unknown".into(),
                    reward_gifts: vec![],
                },
            ],
            refreshes_left: 2,
        };
        let decision = rank_theme_packs(&req, &kb);
        assert!(decision.should_refresh);
        assert!(decision.ranked.iter().all(|r| r.score < -20.0));
    }

    #[test]
    fn event_evaluator_prefers_safe_gift_and_avoids_high_floor_combat_and_solo_curse() {
        let kb = sample_kb();
        let req = EventDecisionRequest {
            floor: 13,
            hard_mode: true,
            archetype: Archetype::Poise,
            avg_hp_pct: 0.55,
            solo_mode: true,
            options: vec![
                EventOptionInput {
                    index: 0,
                    text: "进入未知 ??? 选项".into(),
                    is_unknown: true,
                },
                EventOptionInput {
                    index: 1,
                    text: "进行判定（极高）获得四叶草饰品".into(),
                    is_unknown: false,
                },
                EventOptionInput {
                    index: 2,
                    text: "直接进入战斗并受到伤害".into(),
                    is_unknown: false,
                },
            ],
        };
        let res = evaluate_event_choices(&req, &kb);
        assert_eq!(res.recommended_index, 1);
        assert_ne!(res.ranked.last().unwrap().index, 1);
    }

    #[test]
    fn route_planner_prefers_rest_and_event_over_risky_battle_on_floor_13() {
        let req = RouteDecisionRequest {
            floor: 13,
            hard_mode: true,
            avg_hp_pct: 0.52,
            cost: 400,
            confirmed_alive: None,
            ledger: TrialLedger {
                coin_power: 2,
                ..Default::default()
            },
            nodes: vec![
                RouteNodeInput {
                    id: "risky_1".into(),
                    kind: MirrorNodeKind::RiskyBattle,
                    is_reachable: true,
                    next_ids: vec!["boss".into()],
                    label: "高危遇敌".into(),
                },
                RouteNodeInput {
                    id: "rest_1".into(),
                    kind: MirrorNodeKind::RestStop,
                    is_reachable: true,
                    next_ids: vec!["event_2".into()],
                    label: "休息站".into(),
                },
                RouteNodeInput {
                    id: "event_2".into(),
                    kind: MirrorNodeKind::AbnormalityEvent,
                    is_reachable: false,
                    next_ids: vec!["boss".into()],
                    label: "异想体事件".into(),
                },
                RouteNodeInput {
                    id: "boss".into(),
                    kind: MirrorNodeKind::Boss,
                    is_reachable: false,
                    next_ids: vec![],
                    label: "关底Boss".into(),
                },
            ],
        };
        let dec = plan_mirror_route(&req);
        assert_eq!(dec.recommended_node_id, "rest_1");
        assert_eq!(dec.best_path, vec!["rest_1", "event_2", "boss"]);
    }

    #[test]
    fn shop_priority_uses_current_resources_and_keeps_detour_costs() {
        let mut req: RouteDecisionRequest = serde_json::from_str(r#"{
            "hard_mode": true, "floor": 13, "cost": 400,
            "nodes": [
                {"id":"shop","kind":"shop","is_reachable":true},
                {"id":"event","kind":"abnormality_event","is_reachable":true}
            ]
        }"#).unwrap();
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "event");
        req.confirmed_alive = Some(10);
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "shop");
        req.cost = 0;
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "event");
        req.confirmed_alive = Some(12);
        req.cost = 2499;
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "event");
        req.cost = 2500;
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "shop");
        req.confirmed_alive = Some(8);
        req.nodes[0].is_reachable = false;
        req.nodes.push(RouteNodeInput {
            id: "detour".into(),
            kind: MirrorNodeKind::FocusedBattle,
            is_reachable: true,
            next_ids: vec!["shop".into()],
            label: String::new(),
        });
        req.nodes[1].kind = MirrorNodeKind::NormalBattle;
        assert_eq!(plan_mirror_route(&req).recommended_node_id, "event");
    }
}
