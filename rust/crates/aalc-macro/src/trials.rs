use aalc_knowledge::{
    evaluate_trial_threat, parse_trial_effects, Archetype, KnowledgeBase, TrialEffect, TrialLedger,
};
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
    pub secondary_archetype: Option<Archetype>,
    #[serde(default)]
    pub hollow_farm: bool,
    #[serde(default)]
    pub noir_push: bool,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pair_costs: Vec<(usize, usize, f64)>,
}

fn has_owned_badge(choice: &TrialChoiceOption) -> bool {
    let mut lines = choice.trial_text.lines().map(str::trim);
    lines.next() == Some("已持有")
        && lines.next() == Some("获得E.G.O饰品")
        && lines.next() == Some(choice.gift_name.trim())
}

pub fn evaluate_trial_choices(req: &TrialDecisionRequest, kb: &KnowledgeBase) -> TrialDecisionResult {
    let recipes = kb.pending_recipes(req.archetype, req.secondary_archetype, &req.owned_gifts);

    let effects: Vec<_> = req.choices.iter().map(|c| parse_trial_effects(&c.trial_text)).collect();
    let mut pair_costs = Vec::new();
    // Only offer grids need pair costs. Never scale quadratically for a bulk request.
    if (3..=8).contains(&effects.len()) {
        for (i, first) in effects.iter().enumerate() {
            let after_first = req.ledger.apply(first);
            for (j, second) in effects.iter().enumerate().skip(i + 1) {
                let extra = evaluate_trial_threat(req.floor, &after_first, second)
                    - evaluate_trial_threat(req.floor, &req.ledger, second);
                if extra > 0.0 {
                    let (a, b) = (req.choices[i].index, req.choices[j].index);
                    pair_costs.push((a.min(b), a.max(b), extra));
                }
            }
        }
    }

    let mut ranked: Vec<ScoredTrialChoice> = req
        .choices
        .iter()
        .zip(&effects)
        .map(|(choice, effects)| {
            let mut gift_value = f64::from(choice.gift_tier.max(1)) * 7.0;
            let mut tags = Vec::new();
            // A missing ingredient must not buy its way past the clash penalty.
            let power_risk = (req.secondary_archetype.is_some() || req.hollow_farm)
                && effects.iter().any(|effect| match effect {
                    TrialEffect::CoinPower(v)
                    | TrialEffect::FinalPower(v)
                    | TrialEffect::ClashPower(v)
                    | TrialEffect::BasePower(v) => *v > 0,
                    TrialEffect::UnbreakableCoins | TrialEffect::Revive => true,
                    _ => false,
                });

            if let Some(meta) = kb.find_gift(&choice.gift_name) {
                // A corrected III/IV catalogue entry must not add a rarity
                // premium to an enemy power increase. Keep its actual effects
                // and the independent trial penalty in the comparison.
                let tier = meta.tier.max(choice.gift_tier).max(1);
                let off_team_attack = (req.secondary_archetype.is_some() || req.hollow_farm)
                    && meta.archetype != req.archetype
                    && Some(meta.archetype) != req.secondary_archetype
                    && effects.iter().any(|e| matches!(e, TrialEffect::OffenseLevel(v) if *v > 0));
                let valued_tier = if power_risk || off_team_attack {
                    tier.min(2)
                } else {
                    tier
                };
                gift_value = f64::from(valued_tier) * 8.0;
                // The managed Noir seven have no Sinking attacks. The trap
                // excludes E.G.O and its two-coin bonus still needs Sinking.
                // Retain material value and evaluate the enemy modifier in full.
                if req.noir_push
                    && !req.hollow_farm
                    && req.archetype == Archetype::Charge
                    && req.secondary_archetype == Some(Archetype::Tremor)
                    && (power_risk || off_team_attack)
                    && meta.archetype == Archetype::Sinking
                    && matches!(meta.id, 9122 | 19122 | 29122)
                    && meta.name.trim_end_matches('+') == "古木陷阱"
                {
                    tags.push("黑派首发缺少沉沦攻击，仅计材料价值");
                } else {
                    gift_value += meta.clash_power_bonus * 16.0;
                    gift_value += meta.damage_bonus * 6.0;
                }
                if meta.archetype == req.archetype {
                    gift_value += 16.0;
                    tags.push("本体系契合");
                } else if !power_risk && Some(meta.archetype) == req.secondary_archetype {
                    gift_value += 12.0;
                    tags.push("第二体系契合");
                } else if meta.archetype == Archetype::Universal {
                    gift_value += 8.0;
                    tags.push("泛用加成");
                }
            }

            let already_owned = !choice.gift_name.trim().is_empty()
                && (has_owned_badge(choice) || req.owned_gifts.iter()
                    .any(|g| aalc_knowledge::gift::same_gift(g, &choice.gift_name)));
            let needed_for_recipe = !already_owned
                && recipes.iter().any(|r| r.needs(&choice.gift_name, &req.owned_gifts));

            if needed_for_recipe && !power_risk {
                gift_value += 28.0;
                tags.push("缺口合成素材");
            } else if already_owned {
                gift_value *= 0.45;
                tags.push("已持有仅作合成胚");
            }

            // Only Faust or Yi Sang and Meursault are fielded on this route.
            // Five-person effects cannot activate. Preserve the same trial penalties.
            if req.hollow_farm && req.archetype == Archetype::Poise {
                match choice.gift_name.trim().trim_end_matches('+') {
                    "福袋" | "追忆" | "黑色乐谱" | "缠结的骨片" => {
                        gift_value = 0.0;
                        tags.clear();
                        tags.push("出战人数不足");
                    }
                    "锐利的针与线" | "盛情款待" | "石冢" | "撕裂的弹带"
                        if !already_owned && !power_risk => {
                        gift_value += 40.0;
                        tags.push("空洞凶弹路线");
                    }
                    _ => {}
                }
            }

            let threat_penalty = evaluate_trial_threat(req.floor, &req.ledger, effects);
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
        pair_costs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premium_tiers_cannot_offset_power_risk_on_specialized_teams() {
        let kb = KnowledgeBase::from_json_str(
            r#"{"version":"test","gifts":[
              {"id":9050,"name":"红染棉花","tier":4,"archetype":"bleed","price":382},
              {"id":9008,"name":"染血铁钉","tier":2,"archetype":"bleed","price":147}
            ],"recipes":[],"dangerous_packs":[]}"#,
        )
        .unwrap();
        let mut req = TrialDecisionRequest {
            floor: 3,
            archetype: Archetype::Bleed,
            secondary_archetype: Some(Archetype::Charge),
            hollow_farm: false,
            noir_push: false,
            owned_gifts: Vec::new(),
            ledger: TrialLedger::default(),
            choices: vec![
                TrialChoiceOption {
                    index: 0,
                    gift_name: "红染棉花".into(),
                    gift_tier: 4,
                    trial_text: "基础威力+1".into(),
                },
                TrialChoiceOption {
                    index: 1,
                    gift_name: "染血铁钉".into(),
                    gift_tier: 2,
                    trial_text: String::new(),
                },
            ],
        };
        let result = evaluate_trial_choices(&req, &kb);
        assert_eq!(result.recommended_index, 1);
        let penalty = result.ranked[1].threat_penalty;
        req.secondary_archetype = None;
        let normal = evaluate_trial_choices(&req, &kb);
        assert_eq!(normal.recommended_index, 0);
        assert_eq!(normal.ranked[0].threat_penalty, penalty);
        req.hollow_farm = true;
        req.archetype = Archetype::Poise;
        assert_eq!(evaluate_trial_choices(&req, &kb).recommended_index, 1);
        req.choices[0].trial_text = "攻击等级+2".into();
        assert_eq!(evaluate_trial_choices(&req, &kb).recommended_index, 1);
        req.choices[0].trial_text.clear();
        assert_eq!(evaluate_trial_choices(&req, &kb).recommended_index, 0);
    }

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
