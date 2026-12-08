use aalc_knowledge::{floor_danger_multiplier, Archetype, KnowledgeBase};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackCandidate {
    pub index: usize,
    pub name: String,
    #[serde(default)]
    pub reward_gifts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackRankRequest {
    pub floor: u8,
    #[serde(default)]
    pub hard_mode: bool,
    pub archetype: Archetype,
    #[serde(default)]
    pub owned_gifts: Vec<String>,
    pub candidates: Vec<PackCandidate>,
    #[serde(default)]
    pub refreshes_left: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredPack {
    pub index: usize,
    pub name: String,
    pub score: f64,
    pub danger_penalty: f64,
    pub reward_bonus: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackDecision {
    pub recommended_index: usize,
    pub should_refresh: bool,
    pub ranked: Vec<ScoredPack>,
}

pub fn rank_theme_packs(req: &PackRankRequest, kb: &KnowledgeBase) -> PackDecision {
    let mult = floor_danger_multiplier(req.floor);
    let recipes = kb.recipes_for_archetype(req.archetype);
    let owned_lower: Vec<String> = req.owned_gifts.iter().map(|s| s.to_ascii_lowercase()).collect();

    let mut ranked: Vec<ScoredPack> = req
        .candidates
        .iter()
        .map(|cand| {
            let mut danger_penalty = 0.0;
            let mut notes = Vec::new();
            if let Some(meta) = kb.pack_meta(&cand.name) {
                danger_penalty = meta.base_danger * mult;
                if meta.lethal_unbreakable && req.floor >= 11 {
                    danger_penalty += 45.0;
                    notes.push("高层致命不可破坏硬币/机制");
                }
                if req.floor < meta.min_safe_floor || req.floor > meta.max_safe_floor {
                    danger_penalty += 55.0;
                    notes.push("不在安全楼层区间");
                }
            } else if req.hard_mode && req.floor >= 6 {
                danger_penalty = 20.0 * mult;
                notes.push("未收录高危盲盒卡包");
            } else {
                danger_penalty = 12.0 * mult;
            }

            let mut reward_bonus = 0.0;
            for reward in &cand.reward_gifts {
                let rw_lower = reward.to_ascii_lowercase();
                let owned = owned_lower.iter().any(|g| g.contains(&rw_lower));
                if let Some(gift) = kb.find_gift(reward) {
                    if gift.archetype == req.archetype {
                        reward_bonus += if owned { 4.0 } else { 18.0 };
                    } else if gift.archetype == Archetype::Universal {
                        reward_bonus += 8.0;
                    }
                }
                if !owned
                    && recipes.iter().any(|r| {
                        r.ingredients
                            .iter()
                            .any(|ing| ing.to_ascii_lowercase().contains(&rw_lower) || rw_lower.contains(&ing.to_ascii_lowercase()))
                    })
                {
                    reward_bonus += 26.0;
                    notes.push("含合成缺口素材");
                }
            }

            let score = reward_bonus - danger_penalty;
            let reason = if notes.is_empty() {
                format!("收益 {:.1} - 风险 {:.1}", reward_bonus, danger_penalty)
            } else {
                format!("{}（收益 {:.1} - 风险 {:.1}）", notes.join("；"), reward_bonus, danger_penalty)
            };

            ScoredPack {
                index: cand.index,
                name: cand.name.clone(),
                score,
                danger_penalty,
                reward_bonus,
                reason,
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.danger_penalty.total_cmp(&b.danger_penalty))
            .then_with(|| a.index.cmp(&b.index))
    });

    let recommended_index = ranked.first().map(|p| p.index).unwrap_or(0);
    let best_score = ranked.first().map(|p| p.score).unwrap_or(0.0);
    let should_refresh = req.refreshes_left > 0 && best_score < -20.0;

    PackDecision {
        recommended_index,
        should_refresh,
        ranked,
    }
}
