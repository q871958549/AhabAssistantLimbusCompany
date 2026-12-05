use aalc_knowledge::{Archetype, KnowledgeBase};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventOptionInput {
    pub index: usize,
    pub text: String,
    #[serde(default)]
    pub is_unknown: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventDecisionRequest {
    #[serde(default = "default_floor")]
    pub floor: u8,
    #[serde(default)]
    pub hard_mode: bool,
    #[serde(default = "default_universal")]
    pub archetype: Archetype,
    #[serde(default = "default_full_hp")]
    pub avg_hp_pct: f32,
    #[serde(default)]
    pub solo_mode: bool,
    #[serde(default)]
    pub options: Vec<EventOptionInput>,
}

fn default_floor() -> u8 {
    1
}

fn default_universal() -> Archetype {
    Archetype::Universal
}

fn default_full_hp() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredEventOption {
    pub index: usize,
    pub score: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventDecisionResult {
    pub recommended_index: usize,
    pub ranked: Vec<ScoredEventOption>,
}

fn score_check_odds(lower: &str, reasons: &mut Vec<&'static str>) -> f64 {
    if lower.contains("极高") || lower.contains("very high") {
        reasons.push("极高判定概率");
        28.0
    } else if lower.contains("极低") || lower.contains("very low") {
        reasons.push("极低判定概率风险");
        -32.0
    } else if lower.contains("advantage") || lower.contains("优势") || lower.contains("高") || lower.contains("high") {
        reasons.push("优势/高成功概率");
        20.0
    } else if lower.contains("一般") || lower.contains("normal") {
        reasons.push("常规判定概率");
        4.0
    } else if lower.contains("低") || lower.contains("low") {
        reasons.push("低概率失败风险");
        -18.0
    } else {
        0.0
    }
}

pub fn evaluate_event_choices(req: &EventDecisionRequest, kb: &KnowledgeBase) -> EventDecisionResult {
    let mut ranked: Vec<ScoredEventOption> = req
        .options
        .iter()
        .map(|opt| {
            let trimmed = opt.text.trim();
            let lower = trimmed.to_ascii_lowercase();
            let mut score = 0.0;
            let mut reasons: Vec<&'static str> = Vec::new();

            score += score_check_odds(&lower, &mut reasons);

            let has_gift = lower.contains("饰品")
                || lower.contains("e.g.o gift")
                || lower.contains("ego gift");
            if has_gift {
                score += 38.0;
                reasons.push("直接/判定获取饰品");
                if let Some(gift) = kb
                    .gifts
                    .iter()
                    .find(|g| !g.name.is_empty() && lower.contains(&g.name.to_ascii_lowercase()))
                {
                    if gift.archetype == req.archetype || gift.archetype == Archetype::Universal {
                        score += 14.0;
                        reasons.push("契合当前体系/泛用饰品");
                    }
                }
            }

            let has_damage_loss = lower.contains("受到伤害")
                || lower.contains("体力减少")
                || lower.contains("lose hp")
                || lower.contains("damage");
            if has_damage_loss {
                score -= if req.avg_hp_pct < 0.65 { 26.0 } else { 12.0 };
                reasons.push("扣血惩罚");
            } else if lower.contains("恢复") || lower.contains("heal") || lower.contains("体力") || lower.contains(" hp") {
                score += if req.avg_hp_pct < 0.65 { 30.0 } else { 10.0 };
                reasons.push("体力回复收益");
            }

            if lower.contains("经费") || lower.contains("cost") {
                score += 14.0;
                reasons.push("经费收益");
            }
            if lower.contains("理智") || lower.contains("sanity") || lower.contains(" sp") {
                score += 12.0;
                reasons.push("理智回复");
            }
            if lower.contains("强化") || lower.contains("升级") || lower.contains("upgrade") {
                score += 18.0;
                reasons.push("饰品强化");
            }

            if lower.contains("战斗") || lower.contains("battle") || lower.contains("combat") {
                score -= if req.floor >= 11 { 28.0 } else { 10.0 };
                reasons.push(if req.floor >= 11 { "高层规避额外战斗" } else { "触发额外战斗" });
            }

            let unknown = opt.is_unknown || lower.contains("???") || lower.contains("未知");
            if unknown {
                if req.solo_mode {
                    score -= 45.0;
                    reasons.push("单通规避未知诅咒饰品");
                } else if req.floor >= 11 {
                    score -= 6.0;
                    reasons.push("高层未知事件谨慎");
                } else {
                    score += 8.0;
                    reasons.push("中低层探索未知收益");
                }
            }

            ScoredEventOption {
                index: opt.index,
                score,
                reason: if reasons.is_empty() {
                    "常规事件选项".to_string()
                } else {
                    reasons.join("；")
                },
            }
        })
        .collect();

    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
    let recommended_index = ranked.first().map(|r| r.index).unwrap_or(0);
    EventDecisionResult {
        recommended_index,
        ranked,
    }
}
