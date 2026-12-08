pub mod board_solver;
pub mod evaluator;
pub mod playbook;
pub mod solver;
pub mod state;

pub use board_solver::{
    solve_post_p_board, PostPAction, PostPBoardPlan, PostPBoardRequest, PostPSlotDecision, PostPSlotState,
};
pub use evaluator::{can_redirect, score_sin_resonance, score_sin_resonance_weighted};
pub use playbook::apply_playbook;
pub use solver::{solve_turn, solve_turn_with_playbook};
pub use state::{
    AllySlot, BattleMode, BattleState, EgoOption, EnemySlot, PlannedAssignment, SinPool, SkillOption, TurnPlan,
};

#[cfg(test)]
mod tests {
    use super::*;
    use aalc_knowledge::{
        ActionKind, ClashOutcome, CoinKind, DamageType, FallbackPolicy, RailwayPlaybook, Sin, SinPoolSpec, TurnDirective,
    };

    fn skill(kind: ActionKind, sin: Sin, clash: ClashOutcome, dmg: f64) -> SkillOption {
        SkillOption {
            slot_row: 0,
            kind,
            sin,
            damage_type: DamageType::Slash,
            clash_estimate: Some(clash),
            expected_damage: dmg,
            power_rating: 12,
            attack_weight: 1,
        }
    }

    fn base_enemy(slot_id: usize, speed: i32, target_ally_slot: Option<usize>) -> EnemySlot {
        EnemySlot {
            slot_id,
            enemy_name: "Enemy".into(),
            part_name: "Body".into(),
            speed,
            hp_pct: 1.0,
            stagger_distance: 0.6,
            is_staggered: false,
            incoming_damage: 25.0,
            coin_kind: CoinKind::Normal,
            unbreakable_coins: 0,
            target_ally_slot,
            priority_weight: 1.0,
            weak_damage_types: vec![],
            resist_damage_types: vec![],
        }
    }

    #[test]
    fn fast_ally_redirects_dangerous_enemy_with_ego_when_normal_is_hopeless() {
        let state = BattleState {
            turn: 3,
            wave: 1,
            floor: 13,
            mode: BattleMode::EndlessHighFloor,
            sin_pool: SinPool {
                wrath: 5,
                pride: 4,
                ..Default::default()
            },
            allies: vec![
                AllySlot {
                    slot_id: 0,
                    sinner_name: "良秀".into(),
                    speed: 7,
                    hp_pct: 0.9,
                    sanity: 35,
                    is_staggered: false,
                    skills: vec![
                        skill(ActionKind::Skill1, Sin::Wrath, ClashOutcome::Hopeless, 18.0),
                        skill(ActionKind::Skill2, Sin::Lust, ClashOutcome::Struggling, 26.0),
                    ],
                    defense: Some(skill(ActionKind::Evade, Sin::Wrath, ClashOutcome::Neutral, 0.0)),
                    egos: vec![EgoOption {
                        name: "森罗炎象".into(),
                        sin: Sin::Wrath,
                        cost: SinPool {
                            wrath: 3,
                            pride: 2,
                            ..Default::default()
                        },
                        sanity_cost: 20,
                        clash_estimate: ClashOutcome::Dominating,
                        expected_damage: 70.0,
                        is_healing: false,
                        attack_weight: 1,
                    }],
                },
                AllySlot {
                    slot_id: 1,
                    sinner_name: "以实玛利".into(),
                    speed: 2,
                    hp_pct: 0.85,
                    sanity: 30,
                    is_staggered: false,
                    skills: vec![skill(ActionKind::Skill2, Sin::Gloom, ClashOutcome::Neutral, 28.0)],
                    defense: None,
                    egos: vec![],
                },
            ],
            enemies: vec![EnemySlot {
                target_ally_slot: Some(1),
                priority_weight: 1.5,
                incoming_damage: 65.0,
                speed: 5,
                hp_pct: 0.8,
                stagger_distance: 0.5,
                enemy_name: "Boss".into(),
                part_name: "躯干".into(),
                ..base_enemy(0, 5, Some(1))
            }],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        let ryoshu = plan.assignments.iter().find(|a| a.sinner_name == "良秀").unwrap();
        assert_eq!(ryoshu.action, ActionKind::Ego);
        assert_eq!(ryoshu.ego_name.as_deref(), Some("森罗炎象"));
    }

    #[test]
    fn corrosion_guard_prevents_suicidal_ego_at_low_sanity() {
        let state = BattleState {
            turn: 2,
            wave: 1,
            floor: 12,
            mode: BattleMode::EndlessHighFloor,
            sin_pool: SinPool {
                wrath: 6,
                ..Default::default()
            },
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "堂吉诃德".into(),
                speed: 6,
                hp_pct: 0.9,
                sanity: -15,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill2, Sin::Wrath, ClashOutcome::Favored, 35.0)],
                defense: None,
                egos: vec![EgoOption {
                    name: "电柱".into(),
                    sin: Sin::Wrath,
                    cost: SinPool {
                        wrath: 3,
                        ..Default::default()
                    },
                    sanity_cost: 20, // -15 - 20 = -35 <= -28 -> blocked!
                    clash_estimate: ClashOutcome::Dominating,
                    expected_damage: 90.0,
                    is_healing: false,
                    attack_weight: 1,
                }],
            }],
            enemies: vec![base_enemy(0, 4, Some(0))],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_ne!(plan.assignments[0].action, ActionKind::Ego);
    }

    #[test]
    fn vulnerable_ally_chooses_evade_against_unbreakable_boss_coin() {
        let state = BattleState {
            turn: 4,
            wave: 1,
            floor: 14,
            mode: BattleMode::EndlessHighFloor,
            sin_pool: SinPool::default(),
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "默尔索".into(),
                speed: 6,
                hp_pct: 0.25,
                sanity: 20,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill1, Sin::Sloth, ClashOutcome::Struggling, 14.0)],
                defense: Some(skill(ActionKind::Evade, Sin::Sloth, ClashOutcome::Neutral, 0.0)),
                egos: vec![],
            }],
            enemies: vec![EnemySlot {
                enemy_name: "高难BOSS".into(),
                part_name: "武器".into(),
                hp_pct: 0.7,
                stagger_distance: 0.8,
                incoming_damage: 50.0,
                coin_kind: CoinKind::Unbreakable,
                unbreakable_coins: 3,
                ..base_enemy(0, 4, Some(0))
            }],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].action, ActionKind::Evade);
    }

    #[test]
    fn railway_playbook_triggers_directive_and_falls_back_on_low_hp() {
        let playbook = RailwayPlaybook {
            name: "RR5 Sample".into(),
            line: 5,
            description: "Target core".into(),
            fallback: FallbackPolicy {
                min_alive_allies: 1,
                min_avg_hp_pct: 0.4,
                min_sanity: -25,
            },
            turns: vec![TurnDirective {
                turn: 2,
                wave: Some(1),
                priority_parts: vec!["核心".into()],
                ego_triggers: vec!["水袋".into()],
                preserve_sin: SinPoolSpec {
                    gloom: 3,
                    ..Default::default()
                },
                notes: "Focus core".into(),
            }],
        };

        let mut state = BattleState {
            turn: 2,
            wave: 1,
            floor: 1,
            mode: BattleMode::Railway,
            sin_pool: SinPool {
                gloom: 6,
                ..Default::default()
            },
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "浮士德".into(),
                speed: 6,
                hp_pct: 0.85,
                sanity: 20,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill2, Sin::Gloom, ClashOutcome::Favored, 30.0)],
                defense: None,
                egos: vec![],
            }],
            enemies: vec![
                EnemySlot {
                    enemy_name: "Boss".into(),
                    part_name: "装甲".into(),
                    stagger_distance: 0.5,
                    incoming_damage: 15.0,
                    ..base_enemy(0, 3, Some(0))
                },
                EnemySlot {
                    enemy_name: "Boss".into(),
                    part_name: "核心".into(),
                    hp_pct: 0.7,
                    stagger_distance: 0.4,
                    incoming_damage: 20.0,
                    ..base_enemy(1, 4, None)
                },
            ],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: true,
        };

        let plan = solve_turn_with_playbook(&state, Some(&playbook), 8);
        assert!(plan.used_playbook);
        assert!(!plan.fallback_triggered);
        assert_eq!(plan.assignments[0].target_enemy_slot, 1);

        // Breach HP threshold -> fallback triggers!
        state.allies[0].hp_pct = 0.2;
        let fallback_plan = solve_turn_with_playbook(&state, Some(&playbook), 8);
        assert!(!fallback_plan.used_playbook);
        assert!(fallback_plan.fallback_triggered);
    }

    #[test]
    fn aoe_ego_preferred_against_dense_enemy_wave() {
        let state = BattleState {
            turn: 1,
            wave: 1,
            floor: 11,
            mode: BattleMode::EndlessHighFloor,
            sin_pool: SinPool {
                gloom: 5,
                lust: 4,
                ..Default::default()
            },
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "浮士德".into(),
                speed: 6,
                hp_pct: 0.95,
                sanity: 35,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill2, Sin::Gloom, ClashOutcome::Favored, 28.0)],
                defense: None,
                egos: vec![EgoOption {
                    name: "水袋".into(),
                    sin: Sin::Gloom,
                    cost: SinPool {
                        gloom: 3,
                        lust: 2,
                        ..Default::default()
                    },
                    sanity_cost: 18,
                    clash_estimate: ClashOutcome::Dominating,
                    expected_damage: 45.0,
                    is_healing: true,
                    attack_weight: 5,
                }],
            }],
            enemies: vec![
                base_enemy(0, 4, Some(0)),
                base_enemy(1, 3, None),
                base_enemy(2, 2, None),
            ],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].action, ActionKind::Ego);
        assert_eq!(plan.assignments[0].ego_name.as_deref(), Some("水袋"));
    }

    #[test]
    fn damage_type_weakness_guides_skill_selection() {
        let slash_skill = skill(ActionKind::Skill1, Sin::Wrath, ClashOutcome::Favored, 30.0);
        let blunt_skill = SkillOption {
            damage_type: DamageType::Blunt,
            ..skill(ActionKind::Skill2, Sin::Sloth, ClashOutcome::Favored, 30.0)
        };
        let state = BattleState {
            turn: 1,
            wave: 1,
            floor: 8,
            mode: BattleMode::Focused,
            sin_pool: SinPool::default(),
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "默尔索".into(),
                speed: 6,
                hp_pct: 0.9,
                sanity: 25,
                is_staggered: false,
                skills: vec![slash_skill, blunt_skill],
                defense: None,
                egos: vec![],
            }],
            enemies: vec![EnemySlot {
                weak_damage_types: vec![DamageType::Blunt],
                resist_damage_types: vec![DamageType::Slash],
                ..base_enemy(0, 4, Some(0))
            }],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].action, ActionKind::Skill2);
    }

    #[test]
    fn sin_generation_bonus_prefers_scarce_preserved_sin() {
        let state = BattleState {
            turn: 1,
            wave: 1,
            floor: 1,
            mode: BattleMode::Railway,
            sin_pool: SinPool {
                wrath: 5,
                gloom: 0,
                ..Default::default()
            },
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "以实玛利".into(),
                speed: 6,
                hp_pct: 1.0,
                sanity: 20,
                is_staggered: false,
                skills: vec![
                    skill(ActionKind::Skill1, Sin::Wrath, ClashOutcome::Favored, 24.0),
                    skill(ActionKind::Skill2, Sin::Gloom, ClashOutcome::Favored, 24.0),
                ],
                defense: None,
                egos: vec![],
            }],
            enemies: vec![base_enemy(0, 3, Some(0))],
            priority_parts: vec![],
            preserve_sin: SinPool {
                gloom: 3,
                ..Default::default()
            },
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].action, ActionKind::Skill2);
        assert_eq!(plan.assignments[0].sin, Sin::Gloom);
    }

    #[test]
    fn fast_ally_rescues_low_hp_teammate_via_redirect() {
        let state = BattleState {
            turn: 2,
            wave: 1,
            floor: 13,
            mode: BattleMode::EndlessHighFloor,
            sin_pool: SinPool::default(),
            allies: vec![
                AllySlot {
                    slot_id: 0,
                    sinner_name: "良秀".into(),
                    speed: 7,
                    hp_pct: 0.95,
                    sanity: 30,
                    is_staggered: false,
                    skills: vec![skill(ActionKind::Skill2, Sin::Wrath, ClashOutcome::Favored, 30.0)],
                    defense: None,
                    egos: vec![],
                },
                AllySlot {
                    slot_id: 1,
                    sinner_name: "堂吉诃德".into(),
                    speed: 2,
                    hp_pct: 0.28,
                    sanity: 15,
                    is_staggered: false,
                    skills: vec![skill(ActionKind::Skill1, Sin::Lust, ClashOutcome::Hopeless, 14.0)],
                    defense: None,
                    egos: vec![],
                },
            ],
            enemies: vec![
                EnemySlot {
                    enemy_name: "护卫".into(),
                    part_name: "左翼".into(),
                    incoming_damage: 32.0,
                    ..base_enemy(0, 4, Some(0))
                },
                EnemySlot {
                    enemy_name: "收割者".into(),
                    part_name: "镰刀".into(),
                    incoming_damage: 28.0,
                    ..base_enemy(1, 5, Some(1))
                },
            ],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        let ryoshu = plan.assignments.iter().find(|a| a.ally_slot_id == 0).unwrap();
        assert_eq!(ryoshu.target_enemy_slot, 1);
    }

    #[test]
    fn stagger_break_bonus_prioritizes_nearly_staggered_enemy() {
        let state = BattleState {
            turn: 2,
            wave: 1,
            floor: 10,
            mode: BattleMode::Focused,
            sin_pool: SinPool::default(),
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "希斯克利夫".into(),
                speed: 6,
                hp_pct: 0.9,
                sanity: 25,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill2, Sin::Envy, ClashOutcome::Favored, 32.0)],
                defense: None,
                egos: vec![],
            }],
            enemies: vec![
                EnemySlot {
                    enemy_name: "目标A".into(),
                    stagger_distance: 0.90,
                    ..base_enemy(0, 4, Some(0))
                },
                EnemySlot {
                    enemy_name: "目标B".into(),
                    stagger_distance: 0.18,
                    ..base_enemy(1, 4, None)
                },
            ],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].target_enemy_slot, 1);
    }

    #[test]
    fn high_hp_tank_chooses_counter_against_hopeless_clash() {
        let state = BattleState {
            turn: 3,
            wave: 1,
            floor: 9,
            mode: BattleMode::Focused,
            sin_pool: SinPool::default(),
            allies: vec![AllySlot {
                slot_id: 0,
                sinner_name: "默尔索".into(),
                speed: 3,
                hp_pct: 0.88,
                sanity: 20,
                is_staggered: false,
                skills: vec![skill(ActionKind::Skill1, Sin::Pride, ClashOutcome::Hopeless, 12.0)],
                defense: Some(skill(ActionKind::Counter, Sin::Pride, ClashOutcome::Neutral, 26.0)),
                egos: vec![],
            }],
            enemies: vec![EnemySlot {
                incoming_damage: 24.0,
                ..base_enemy(0, 5, Some(0))
            }],
            priority_parts: vec![],
            preserve_sin: SinPool::default(),
            preferred_sins: vec![],
            use_playbook: false,
        };

        let plan = solve_turn(&state, 8);
        assert_eq!(plan.assignments[0].action, ActionKind::Counter);
    }
}
