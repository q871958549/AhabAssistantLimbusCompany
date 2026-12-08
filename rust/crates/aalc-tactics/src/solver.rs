use std::time::Instant;

use aalc_knowledge::RailwayPlaybook;

use crate::evaluator::{score_ego_vs_enemy, score_sin_resonance_weighted, score_skill_vs_enemy, CandidateMove};
use crate::state::{AllySlot, BattleState, PlannedAssignment, SinPool, TurnPlan};

#[derive(Debug, Clone)]
struct BeamNode {
    total_local_score: f64,
    remaining_sin: SinPool,
    clashed_enemy_slots: Vec<usize>,
    assignments: Vec<PlannedAssignment>,
}

fn generate_candidates_for_ally(
    ally: &AllySlot,
    node: &BeamNode,
    state: &BattleState,
) -> Vec<CandidateMove> {
    let mut candidates = Vec::new();
    for enemy in &state.enemies {
        let already_clashed = node.clashed_enemy_slots.contains(&enemy.slot_id);
        for skill in &ally.skills {
            candidates.push(score_skill_vs_enemy(ally, skill, enemy, already_clashed, &node.remaining_sin, state));
        }
        if let Some(def) = &ally.defense {
            candidates.push(score_skill_vs_enemy(ally, def, enemy, already_clashed, &node.remaining_sin, state));
        }
        for ego in &ally.egos {
            if let Some(mv) = score_ego_vs_enemy(ally, ego, enemy, already_clashed, &node.remaining_sin, state) {
                candidates.push(mv);
            }
        }
    }
    candidates.sort_by(|a, b| b.local_score.total_cmp(&a.local_score));
    candidates.truncate(6);
    candidates
}

pub fn solve_turn(state: &BattleState, beam_width: usize) -> TurnPlan {
    solve_turn_with_meta(state, None, beam_width)
}

pub fn solve_turn_with_playbook(
    state: &BattleState,
    playbook: Option<&RailwayPlaybook>,
    beam_width: usize,
) -> TurnPlan {
    solve_turn_with_meta(state, playbook, beam_width)
}

fn solve_turn_with_meta(
    state: &BattleState,
    playbook: Option<&RailwayPlaybook>,
    beam_width: usize,
) -> TurnPlan {
    let start = Instant::now();
    let (effective_state, used_playbook, fallback_triggered) = match playbook {
        Some(pb) if state.use_playbook => crate::playbook::apply_playbook(state, pb),
        _ => (state.clone(), false, false),
    };

    if effective_state.allies.is_empty() || effective_state.enemies.is_empty() {
        return TurnPlan {
            used_playbook,
            fallback_triggered,
            total_score: 0.0,
            resonance_bonus: 0.0,
            solve_time_us: start.elapsed().as_micros() as u64,
            assignments: vec![],
        };
    }

    let mut ordered_allies: Vec<&AllySlot> = effective_state
        .allies
        .iter()
        .filter(|a| !a.is_staggered)
        .collect();
    ordered_allies.sort_by(|a, b| b.speed.cmp(&a.speed).then_with(|| a.slot_id.cmp(&b.slot_id)));

    let width = beam_width.clamp(1, 32);
    let mut beam = vec![BeamNode {
        total_local_score: 0.0,
        remaining_sin: effective_state.sin_pool.clone(),
        clashed_enemy_slots: Vec::new(),
        assignments: Vec::new(),
    }];

    for ally in ordered_allies {
        let mut next_beam = Vec::new();
        for node in &beam {
            let moves = generate_candidates_for_ally(ally, node, &effective_state);
            for mv in moves {
                let mut next_sin = node.remaining_sin.clone();
                if let Some(cost) = &mv.ego_cost {
                    if !next_sin.try_spend(cost) {
                        continue;
                    }
                }
                let mut next_clashed = node.clashed_enemy_slots.clone();
                if mv.initiates_clash && !next_clashed.contains(&mv.target_enemy_slot) {
                    next_clashed.push(mv.target_enemy_slot);
                }
                let mut next_assigns = node.assignments.clone();
                next_assigns.push(PlannedAssignment {
                    ally_slot_id: ally.slot_id,
                    sinner_name: ally.sinner_name.clone(),
                    action: mv.action,
                    ego_name: mv.ego_name,
                    target_enemy_slot: mv.target_enemy_slot,
                    sin: mv.sin,
                    score: mv.local_score,
                    reason: mv.reason,
                });
                next_beam.push(BeamNode {
                    total_local_score: node.total_local_score + mv.local_score,
                    remaining_sin: next_sin,
                    clashed_enemy_slots: next_clashed,
                    assignments: next_assigns,
                });
            }
        }
        if next_beam.is_empty() {
            break;
        }
        next_beam.sort_by(|a, b| {
            let sa = a.total_local_score
                + score_sin_resonance_weighted(
                    &a.assignments.iter().map(|x| x.sin).collect::<Vec<_>>(),
                    &effective_state.preferred_sins,
                );
            let sb = b.total_local_score
                + score_sin_resonance_weighted(
                    &b.assignments.iter().map(|x| x.sin).collect::<Vec<_>>(),
                    &effective_state.preferred_sins,
                );
            sb.total_cmp(&sa)
        });
        next_beam.truncate(width);
        beam = next_beam;
    }

    let best = beam.into_iter().next().unwrap_or(BeamNode {
        total_local_score: 0.0,
        remaining_sin: effective_state.sin_pool.clone(),
        clashed_enemy_slots: Vec::new(),
        assignments: Vec::new(),
    });
    let sins: Vec<_> = best.assignments.iter().map(|x| x.sin).collect();
    let resonance_bonus = score_sin_resonance_weighted(&sins, &effective_state.preferred_sins);

    TurnPlan {
        used_playbook,
        fallback_triggered,
        total_score: best.total_local_score + resonance_bonus,
        resonance_bonus,
        solve_time_us: start.elapsed().as_micros() as u64,
        assignments: best.assignments,
    }
}
