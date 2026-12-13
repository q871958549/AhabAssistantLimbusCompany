use aalc_knowledge::{evaluate_trial_threat, parse_trial_effects, Archetype, KnowledgeBase, TrialLedger};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialChoiceOption {
    pub index: usize,
    #[serde(default)]
    pub gift_name: String,
    #[serde(default)]
    pub gift_tier: u8,
    #[serde(default)]
    pub trial_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialDecisionRequest {
    pub floor: u8,
    pub archetype: Archetype,
    #[serde(default)]
    pub owned_gifts: Vec<String>,
    #[serde(default)]
    pub ledger: TrialLedger,
    pub choices: Vec<TrialChoiceOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredTrialChoice {
    pub index: usize,
    pub gift_name: String,
    pub net_score: f64,
    pub gift_value: f64,
    pub threat_penalty: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialDecisionResult {
    pub recommended_index: usize,
    pub ranked: Vec<ScoredTrialChoice>,
}

fn has_owned_badge(choice: &TrialChoiceOption) -> bool {
    let mut lines = choice.trial_text.lines().map(str::trim);
    lines.next() == Some("已持有")
        && lines.next() == Some("获得E.G.O饰品")
        && lines.next() == Some(choice.gift_name.trim())
}

pub fn evaluate_trial_choices(req: &TrialDecisionRequest, kb: &KnowledgeBase) -> TrialDecisionResult {
    let recipes = kb.recipes_for_archetype(req.archetype);
    let owned_lower: Vec<String> = req.owned_gifts.iter().map(|s| s.to_ascii_lowercase()).collect();

    let mut ranked: Vec<ScoredTrialChoice> = req
        .choices
        .iter()
        .map(|choice| {
            let mut gift_value = f64::from(choice.gift_tier.max(1)) * 7.0;
            let mut tags = Vec::new();

            if let Some(meta) = kb.find_gift(&choice.gift_name) {
                gift_value = f64::from(meta.tier.max(choice.gift_tier).max(1)) * 8.0
                    + meta.clash_power_bonus * 16.0
                    + meta.damage_bonus * 6.0;
                if meta.archetype == req.archetype {
                    gift_value += 16.0;
                    tags.push("本体系契合");
                } else if meta.archetype == Archetype::Universal {
                    gift_value += 8.0;
                    tags.push("泛用加成");
                }
            }

            let gift_lower = choice.gift_name.to_ascii_lowercase();
            let already_owned = !gift_lower.is_empty()
                && (has_owned_badge(choice) || owned_lower.iter().any(|g| g.contains(&gift_lower)));
            let needed_for_recipe = !already_owned
                && !gift_lower.is_empty()
                && recipes.iter().any(|r| {
                    r.ingredients
                        .iter()
                        .any(|ing| ing.to_ascii_lowercase().contains(&gift_lower) || gift_lower.contains(&ing.to_ascii_lowercase()))
                });

            if needed_for_recipe {
                gift_value += 28.0;
                tags.push("缺口合成素材");
            } else if already_owned {
                gift_value *= 0.45;
                tags.push("已持有仅作合成胚");
            }

            let effects = parse_trial_effects(&choice.trial_text);
            let threat_penalty = evaluate_trial_threat(req.floor, &req.ledger, &effects);
            let net_score = gift_value - threat_penalty;
            let reason = if tags.is_empty() {
                format!("饰品价值 {:.1} - 苦难威胁 {:.1}", gift_value, threat_penalty)
            } else {
                format!("{}；价值 {:.1} - 威胁 {:.1}", tags.join("/"), gift_value, threat_penalty)
            };

            ScoredTrialChoice {
                index: choice.index,
                gift_name: choice.gift_name.clone(),
                net_score,
                gift_value,
                threat_penalty,
                reason,
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.net_score
            .total_cmp(&a.net_score)
            .then_with(|| a.threat_penalty.total_cmp(&b.threat_penalty))
            .then_with(|| a.index.cmp(&b.index))
    });

    let recommended_index = ranked.first().map(|c| c.index).unwrap_or(0);
    TrialDecisionResult {
        recommended_index,
        ranked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ownership_requires_the_badge_above_the_matching_gift_name() {
        let card = |text: &str| TrialChoiceOption {
            index: 0,
            gift_name: "金瓮".into(),
            gift_tier: 2,
            trial_text: text.into(),
        };
        assert!(has_owned_badge(&card(
            "已持有\n获得E.G.O饰品\n金瓮\n追加的苦难"
        )));
        assert!(!has_owned_badge(&card("已持有\n获得E.G.O饰品\n其他")));
        assert!(!has_owned_badge(&card("获得E.G.O饰品\n金瓮\n已持有")));
        assert!(!has_owned_badge(&card("已持有\n金瓮")));
    }
}
