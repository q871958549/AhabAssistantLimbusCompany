use aalc_knowledge::{ActionKind, ClashOutcome, CoinKind, DamageType, Sin};

use crate::state::{AllySlot, BattleMode, BattleState, EgoOption, EnemySlot, SinPool, SkillOption};

#[derive(Debug, Clone)]
pub struct CandidateMove {
    pub action: ActionKind,
    pub ego_name: Option<String>,
    pub ego_cost: Option<SinPool>,
    pub target_enemy_slot: usize,
    pub sin: Sin,
    pub initiates_clash: bool,
    pub local_score: f64,
    pub reason: String,
}

pub fn can_redirect(ally: &AllySlot, enemy: &EnemySlot) -> bool {
    ally.speed > enemy.speed || enemy.target_ally_slot == Some(ally.slot_id)
}

fn is_priority_part(enemy: &EnemySlot, state: &BattleState) -> bool {
    if state.priority_parts.is_empty() {
        return false;
    }
    let part_l = enemy.part_name.to_ascii_lowercase();
    let name_l = enemy.enemy_name.to_ascii_lowercase();
    state.priority_parts.iter().any(|p| {
        let pl = p.to_ascii_lowercase();
        !pl.is_empty() && (part_l.contains(&pl) || name_l.contains(&pl))
    })
}

fn enemy_part_multiplier(enemy: &EnemySlot, state: &BattleState) -> f64 {
    let mut mult = enemy.priority_weight.max(0.2);
    if is_priority_part(enemy, state) {
        mult *= 1.85;
    }
    if enemy.is_staggered {
        mult *= 1.45;
    } else if enemy.stagger_distance <= 0.25 {
        mult *= 1.25;
    }
    mult
}

fn damage_type_multiplier(dmg: DamageType, enemy: &EnemySlot) -> f64 {
    if enemy.weak_damage_types.contains(&dmg) {
        1.6
    } else if enemy.resist_damage_types.contains(&dmg) {
        0.65
    } else {
        1.0
    }
}

fn aoe_target_multiplier(attack_weight: u8, state: &BattleState) -> f64 {
    if attack_weight <= 1 {
        return 1.0;
    }
    let targets = attack_weight.min(state.enemies.len().max(1) as u8);
    1.0 + 0.52 * f64::from(targets.saturating_sub(1))
}

fn sin_generation_bonus(sin: Sin, remaining_sin: &SinPool, state: &BattleState) -> f64 {
    if state.preserve_sin.count_for(sin) > remaining_sin.count_for(sin) {
        9.0
    } else {
        0.0
    }
}

fn rescue_teammate_bonus(
    ally: &AllySlot,
    enemy: &EnemySlot,
    initiates_clash: bool,
    state: &BattleState,
    reasons: &mut Vec<String>,
) -> f64 {
    if !initiates_clash || ally.speed <= enemy.speed {
        return 0.0;
    }
    let Some(tgt_id) = enemy.target_ally_slot else {
        return 0.0;
    };
    if tgt_id == ally.slot_id {
        return 0.0;
    }
    let Some(target_ally) = state.allies.iter().find(|a| a.slot_id == tgt_id) else {
        return 0.0;
    };
    let unbreakable = enemy.coin_kind == CoinKind::Unbreakable || enemy.unbreakable_coins > 0;
    let target_can_evade_unbreakable = unbreakable
        && !target_ally.is_staggered
        && target_ally
            .defense
            .as_ref()
            .is_some_and(|d| d.kind == ActionKind::Evade);
    if target_can_evade_unbreakable {
        return 0.0;
    }
    if target_ally.is_staggered {
        reasons.push("高速截击救援混乱队友".to_string());
        34.0
    } else if target_ally.hp_pct < 0.45 {
        reasons.push("高速截击救援残血队友".to_string());
        26.0
    } else {
        0.0
    }
}

fn stagger_break_bonus(enemy: &EnemySlot, effective_damage: f64, reasons: &mut Vec<String>) -> f64 {
    if !enemy.is_staggered && enemy.stagger_distance <= 0.30 && effective_damage >= 24.0 {
        reasons.push("击破混乱线打断敌方行动".to_string());
        18.0
    } else {
        0.0
    }
}

fn best_non_ego_clash(ally: &AllySlot) -> Option<ClashOutcome> {
    ally.skills
        .iter()
        .filter_map(|s| s.clash_estimate)
        .max()
}

pub fn score_skill_vs_enemy(
    ally: &AllySlot,
    skill: &SkillOption,
    enemy: &EnemySlot,
    enemy_already_clashed: bool,
    remaining_sin: &SinPool,
    state: &BattleState,
) -> CandidateMove {
    let redirect_ok = can_redirect(ally, enemy);
    let initiates_clash = !enemy.is_staggered && !enemy_already_clashed && redirect_ok;
    let part_mult = enemy_part_multiplier(enemy, state);
    let priority_flat = if is_priority_part(enemy, state) { 35.0 } else { 0.0 };
    let unbreakable = enemy.coin_kind == CoinKind::Unbreakable || enemy.unbreakable_coins > 0;
    let dmg_mult = damage_type_multiplier(skill.damage_type, enemy);
    let aoe_mult = aoe_target_multiplier(skill.attack_weight, state);
    let sin_gen = sin_generation_bonus(skill.sin, remaining_sin, state);

    if skill.kind.is_defense() {
        let mut score = 8.0;
        let mut reasons = Vec::new();
        let targeted_here = enemy.target_ally_slot == Some(ally.slot_id);
        let best_clash = best_non_ego_clash(ally);
        let losing_clash = matches!(best_clash, Some(ClashOutcome::Hopeless | ClashOutcome::Struggling));
        let vulnerable = ally.hp_pct < 0.50 || enemy.incoming_damage >= f64::from(ally.hp_pct * 55.0);

        if skill.kind == ActionKind::Evade && (unbreakable || targeted_here) && (losing_clash || vulnerable || unbreakable) {
            let dodge_val = enemy.incoming_damage * if targeted_here { 1.35 } else { 0.9 };
            score += dodge_val + if unbreakable { 28.0 } else { 12.0 };
            reasons.push("闪避规避高危/不可破坏硬币伤害");
        } else if skill.kind == ActionKind::Guard && targeted_here && (losing_clash || vulnerable) {
            score += enemy.incoming_damage * 0.95 + 14.0;
            reasons.push("防御减伤保命");
        } else if skill.kind == ActionKind::Counter && targeted_here && losing_clash && ally.hp_pct >= 0.55 {
            score += 22.0 + skill.expected_damage * dmg_mult * 0.55 + enemy.incoming_damage * 0.35;
            reasons.push("高血线反击换伤");
        } else {
            score -= 6.0;
            reasons.push("低收益防御");
        }
        return CandidateMove {
            action: skill.kind,
            ego_name: None,
            ego_cost: None,
            target_enemy_slot: enemy.slot_id,
            sin: skill.sin,
            initiates_clash: false,
            local_score: score,
            reason: reasons.join("；"),
        };
    }

    let clash = skill.clash_estimate.unwrap_or(ClashOutcome::Neutral);
    let win_prob = clash.win_probability();
    let mut score = sin_gen;
    let mut reasons: Vec<String> = Vec::new();
    if enemy.weak_damage_types.contains(&skill.damage_type) {
        reasons.push("命中弱点克制".to_string());
    }
    if sin_gen > 0.0 {
        reasons.push("补充急需保留罪孽".to_string());
    }
    score += rescue_teammate_bonus(ally, enemy, initiates_clash, state, &mut reasons);
    score += stagger_break_bonus(enemy, skill.expected_damage * dmg_mult, &mut reasons);

    if initiates_clash {
        score += win_prob * 42.0 + enemy.incoming_damage * win_prob * 0.9;
        score += skill.expected_damage * dmg_mult * aoe_mult * win_prob * 0.55 * part_mult + priority_flat * 0.5;
        if ally.speed > enemy.speed && enemy.target_ally_slot != Some(ally.slot_id) {
            reasons.push("高速截击抢拼点".to_string());
        } else {
            reasons.push(format!("常规拼点({})", clash.as_str()));
        }
        if matches!(clash, ClashOutcome::Hopeless | ClashOutcome::Struggling) {
            score -= (1.0 - win_prob) * enemy.incoming_damage * 0.95;
            if ally.hp_pct < 0.45 {
                score -= 22.0;
            }
        }
        if unbreakable {
            // Even when winning a clash, unbreakable coins deal follow-up damage.
            let residual_risk = enemy.incoming_damage * 0.45 * f64::from(enemy.unbreakable_coins.max(1));
            score -= if ally.hp_pct < 0.45 { residual_risk * 1.4 } else { residual_risk * 0.35 };
            reasons.push("含不可破坏硬币余伤风险".to_string());
        }
    } else {
        // One-sided / unopposed attack (against staggered or already-clashed slot)
        score += skill.expected_damage * dmg_mult * aoe_mult * 0.95 * part_mult + priority_flat;
        if enemy.is_staggered {
            reasons.push("集火混乱目标".to_string());
        } else if enemy_already_clashed {
            reasons.push("补充单方面输出".to_string());
        } else {
            // Slower ally hitting un-clashed non-staggered enemy: leaves enemy free to hit!
            score -= enemy.incoming_damage * 0.35;
            reasons.push("低速无法截击，转为补伤".to_string());
        }
    }

    CandidateMove {
        action: skill.kind,
        ego_name: None,
        ego_cost: None,
        target_enemy_slot: enemy.slot_id,
        sin: skill.sin,
        initiates_clash,
        local_score: score,
        reason: reasons.join("；"),
    }
}

pub fn score_ego_vs_enemy(
    ally: &AllySlot,
    ego: &EgoOption,
    enemy: &EnemySlot,
    enemy_already_clashed: bool,
    remaining_sin: &SinPool,
    state: &BattleState,
) -> Option<CandidateMove> {
    if !remaining_sin.can_afford(&ego.cost) {
        return None;
    }

    let post_sanity = ally.sanity - ego.sanity_cost;
    // Strict sanity guard against uncontrolled corrosion unless emergency healing is desperately needed.
    if post_sanity <= -28 && !ego.is_healing {
        return None;
    }

    let min_allies_hp = state.allies.iter().map(|a| a.hp_pct).fold(1.0_f32, f32::min);
    let initiates_clash = !enemy.is_staggered && !enemy_already_clashed && can_redirect(ally, enemy);
    let best_normal = best_non_ego_clash(ally);
    let normal_fails = matches!(best_normal, Some(ClashOutcome::Hopeless | ClashOutcome::Struggling));

    let win_prob = ego.clash_estimate.win_probability();
    let part_mult = enemy_part_multiplier(enemy, state);
    let aoe_mult = aoe_target_multiplier(ego.attack_weight, state);
    let priority_flat = if is_priority_part(enemy, state) { 35.0 } else { 0.0 };

    let mut score = if initiates_clash {
        win_prob * 44.0 + enemy.incoming_damage * win_prob * 1.05 + ego.expected_damage * aoe_mult * 0.45 * part_mult + priority_flat * 0.5
    } else {
        ego.expected_damage * aoe_mult * 0.70 * part_mult + priority_flat
    };

    let mut reasons = vec![format!("E.G.O「{}」({})", ego.name, ego.clash_estimate.as_str())];
    score += rescue_teammate_bonus(ally, enemy, initiates_clash, state, &mut reasons);
    score += stagger_break_bonus(enemy, ego.expected_damage, &mut reasons);
    if ego.attack_weight >= 3 && state.enemies.len() >= 2 {
        score += 18.0;
        reasons.push("多目标广域压制".to_string());
    }

    if initiates_clash && normal_fails {
        score += 34.0;
        reasons.push("普通技能劣势，E.G.O 覆盖救拼点".to_string());
    } else if !ego.is_healing {
        // Discourage burning Sin & Sanity when ordinary skills already dominate.
        let conserve_penalty = match state.mode {
            BattleMode::EndlessHighFloor => 14.0,
            BattleMode::Railway => 18.0,
            _ => 22.0,
        };
        score -= conserve_penalty;
    }

    if ego.is_healing && min_allies_hp < 0.60 {
        score += f64::from(0.65 - min_allies_hp) * 95.0;
        reasons.push("全队血线承压，释放回复 E.G.O".to_string());
    }

    if !remaining_sin.can_afford(&ego.cost.add_pool(&state.preserve_sin)) {
        // Respect wave sin reserve unless clash saving is critical.
        if !(initiates_clash && normal_fails && enemy.incoming_damage >= 35.0) {
            score -= 55.0;
        }
    }

    if post_sanity < -15 {
        score -= f64::from((-15 - post_sanity) * 3);
    }

    Some(CandidateMove {
        action: ActionKind::Ego,
        ego_name: Some(ego.name.clone()),
        ego_cost: Some(ego.cost.clone()),
        target_enemy_slot: enemy.slot_id,
        sin: ego.sin,
        initiates_clash,
        local_score: score,
        reason: reasons.join("；"),
    })
}

pub fn score_sin_resonance(sins: &[Sin]) -> f64 {
    score_sin_resonance_weighted(sins, &[])
}

pub fn score_sin_resonance_weighted(sins: &[Sin], preferred_sins: &[Sin]) -> f64 {
    if sins.is_empty() {
        return 0.0;
    }
    let mut bonus = 0.0;
    let all_sins = [
        Sin::Wrath,
        Sin::Lust,
        Sin::Sloth,
        Sin::Gluttony,
        Sin::Gloom,
        Sin::Pride,
        Sin::Envy,
    ];
    for sin in all_sins {
        let count = sins.iter().filter(|s| **s == sin).count();
        if count >= 3 {
            let weight = if preferred_sins.contains(&sin) { 1.5 } else { 1.0 };
            bonus += (count as f64) * 5.0 * weight;
        }
    }

    let mut run = 1usize;
    for i in 1..sins.len() {
        if sins[i] == sins[i - 1] {
            run += 1;
            let weight = if preferred_sins.contains(&sins[i]) { 1.5 } else { 1.0 };
            if run == 3 {
                bonus += 18.0 * weight;
            } else if run > 3 {
                bonus += 7.0 * weight;
            }
        } else {
            run = 1;
        }
    }
    bonus
}
