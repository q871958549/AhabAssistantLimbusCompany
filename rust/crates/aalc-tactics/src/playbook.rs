use aalc_knowledge::RailwayPlaybook;

use crate::state::{BattleMode, BattleState, SinPool};

pub fn apply_playbook(state: &BattleState, playbook: &RailwayPlaybook) -> (BattleState, bool, bool) {
    let alive_count = state.allies.iter().filter(|a| a.hp_pct > 0.0).count();
    let avg_hp = if state.allies.is_empty() {
        0.0
    } else {
        state.allies.iter().map(|a| a.hp_pct).sum::<f32>() / (state.allies.len() as f32)
    };
    let min_sanity = state.allies.iter().map(|a| a.sanity).min().unwrap_or(0);

    if alive_count < playbook.fallback.min_alive_allies
        || avg_hp < playbook.fallback.min_avg_hp_pct
        || min_sanity < playbook.fallback.min_sanity
    {
        let mut adjusted = state.clone();
        adjusted.preserve_sin = SinPool::default();
        return (adjusted, false, true);
    }

    let directive = playbook.turns.iter().find(|d| {
        d.turn == state.turn && (d.wave.is_none() || d.wave == Some(state.wave))
    });
    let Some(dir) = directive else {
        return (state.clone(), false, false);
    };

    let mut adjusted = state.clone();
    adjusted.mode = BattleMode::Railway;
    for part in &dir.priority_parts {
        if !adjusted.priority_parts.iter().any(|p| p == part) {
            adjusted.priority_parts.push(part.clone());
        }
    }
    adjusted.preserve_sin = SinPool::from(&dir.preserve_sin);

    // Boost listed E.G.O trigger priority for this turn.
    if !dir.ego_triggers.is_empty() {
        for ally in &mut adjusted.allies {
            for ego in &mut ally.egos {
                if dir.ego_triggers.iter().any(|t| ego.name.contains(t) || t.contains(&ego.name)) {
                    ego.expected_damage *= 1.35;
                }
            }
        }
    }

    (adjusted, true, false)
}
