use aalc_knowledge::{gift::same_gift, Archetype, KnowledgeBase, SynthesisRecipe};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShopItem {
    pub slot: usize,
    pub name: String,
    pub price: u32,
    #[serde(default = "default_tier")]
    pub tier: u8,
    #[serde(default)]
    pub owned: bool,
    #[serde(default)]
    pub enhanced_level: u8,
}

fn default_tier() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShopState {
    pub floor: u8,
    pub cost: u32,
    pub archetype: Archetype,
    #[serde(default)]
    pub secondary_archetype: Option<Archetype>,
    #[serde(default)]
    pub owned_gifts: Vec<String>,
    #[serde(default)]
    pub shop_items: Vec<ShopItem>,
    #[serde(default = "default_refresh_cost")]
    pub refresh_cost: u32,
    #[serde(default)]
    pub free_refreshes: u8,
}

fn default_refresh_cost() -> u32 {
    80
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ShopAction {
    Synthesize {
        target_name: String,
        ingredients: Vec<String>,
        reason: String,
    },
    Buy {
        slot: usize,
        name: String,
        price: u32,
        reason: String,
    },
    Enhance {
        name: String,
        cost: u32,
        reason: String,
    },
    Refresh {
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShopPlan {
    pub phase: String,
    pub remaining_cost: u32,
    pub actions: Vec<ShopAction>,
}

/// Consume each ingredient once in the projected inventory. Only a real shop receipt
/// can change the caller's observed gifts. Multiple passes allow intermediate recipes.
fn plan_ready(recipes: &[&SynthesisRecipe], owned: &mut Vec<String>, actions: &mut Vec<ShopAction>) {
    for _ in 0..recipes.len() {
        let start = actions.len();
        for r in recipes {
            if r.ingredients.is_empty() || owned.iter().any(|g| same_gift(g, &r.result_name))
                || actions.iter().any(|a| matches!(a, ShopAction::Synthesize { target_name, .. }
                    if same_gift(target_name, &r.result_name))) {
                continue;
            }
            let mut projected = owned.clone();
            if r.ingredients.iter().all(|ing| {
                if let Some(i) = projected.iter().position(|g| same_gift(g, ing)) {
                    projected.swap_remove(i);
                    true
                } else {
                    false
                }
            }) {
                projected.push(r.result_name.clone());
                *owned = projected;
                actions.push(ShopAction::Synthesize {
                    target_name: r.result_name.clone(),
                    ingredients: r.ingredients.clone(),
                    reason: format!("按当前规划可合成 T{} 饰品，执行前须核对配方", r.result_tier),
                });
            }
        }
        if actions.len() == start {
            break;
        }
    }
}

pub fn plan_shop_actions(state: &ShopState, kb: &KnowledgeBase) -> ShopPlan {
    let phase = if state.floor <= 5 {
        "early_economy"
    } else if state.floor <= 10 {
        "mid_core_build"
    } else {
        "endless_survival"
    }
    .to_string();

    let mut remaining_cost = state.cost;
    let mut owned: Vec<String> = state.owned_gifts.clone();
    let mut actions: Vec<ShopAction> = Vec::new();
    let recipes = kb.pending_recipes(state.archetype, state.secondary_archetype, &owned);
    plan_ready(&recipes, &mut owned, &mut actions);
    // Keep a separate list of supplied inputs. Consuming an intermediate
    // must not reopen its purchase or its recipe in the same plan.
    let mut supplied = state.owned_gifts.clone();
    supplied.extend(actions.iter().filter_map(|action| match action {
        ShopAction::Synthesize { target_name, .. } => Some(target_name.clone()),
        _ => None,
    }));
    let recipes = kb.pending_recipes(state.archetype, state.secondary_archetype, &supplied);

    // 2. Score shop items by recipe need, archetype synergy, clash bonus, and tier.
    let mut scored_items: Vec<(f64, &ShopItem, String)> = state
        .shop_items
        .iter()
        .filter(|item| !item.owned && item.price <= remaining_cost)
        .filter(|item| !supplied.iter().any(|g| same_gift(g, &item.name)))
        .filter_map(|item| {
            let needed_recipe = recipes.iter().find(|r| r.needs(&item.name, &owned));
            let meta = kb.find_gift(&item.name);
            let mut score = f64::from(item.tier.max(1)) * 6.0;
            let mut reason_parts = Vec::new();

            if let Some(rec) = needed_recipe {
                score += 65.0 + f64::from(rec.priority) * 0.25;
                reason_parts.push(format!("合成「{}」所需素材", rec.result_name));
            }
            if let Some(gift) = meta {
                if gift.archetype == state.archetype {
                    score += 24.0;
                    reason_parts.push("本体系强协同".to_string());
                } else if Some(gift.archetype) == state.secondary_archetype {
                    score += 18.0;
                    reason_parts.push("第二体系契合".to_string());
                } else if gift.archetype == Archetype::Universal {
                    score += 12.0 + gift.clash_power_bonus * 18.0;
                    reason_parts.push("泛用增益".to_string());
                } else if state.floor <= 5 {
                    score -= 10.0;
                }
                if gift.clash_power_bonus > 0.0 {
                    score += gift.clash_power_bonus * (if state.floor >= 11 { 32.0 } else { 18.0 });
                    reason_parts.push("拼点威力加成".to_string());
                }
            }

            let min_threshold = if state.floor <= 5 { 24.0 } else { 16.0 };
            if score >= min_threshold {
                let reason = if reason_parts.is_empty() {
                    format!("高性价比 T{} 饰品", item.tier)
                } else {
                    reason_parts.join(" + ")
                };
                Some((score, item, reason))
            } else {
                None
            }
        })
        .collect();

    scored_items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.price.cmp(&b.1.price)));

    let mut bought_any = false;
    for (_score, item, reason) in scored_items {
        if item.price > remaining_cost || owned.iter().any(|g| same_gift(g, &item.name)) {
            continue;
        }
        // In early floors preserve a small buffer unless completing a core recipe.
        if state.floor <= 4 && !reason.contains("合成") && remaining_cost.saturating_sub(item.price) < 80 {
            continue;
        }
        remaining_cost -= item.price;
        owned.push(item.name.clone());
        bought_any = true;
        actions.push(ShopAction::Buy {
            slot: item.slot,
            name: item.name.clone(),
            price: item.price,
            reason,
        });
    }

    plan_ready(&recipes, &mut owned, &mut actions);

    // 3. Mid/Late game: enhance core clash-boosting or T4 gifts with leftover funds.
    if state.floor >= 6 {
        let enhance_cost = 120;
        let mut enhance_targets: Vec<(f64, String)> = owned
            .iter()
            .filter_map(|name| {
                let meta = kb.find_gift(name)?;
                if !meta.enhanceable {
                    return None;
                }
                let val = meta.clash_power_bonus * 30.0
                    + if meta.archetype == state.archetype { 20.0 } else { 0.0 }
                    + f64::from(meta.tier) * 5.0;
                if meta.tier >= 3 || meta.clash_power_bonus > 0.0 || meta.archetype == state.archetype {
                    Some((val, meta.name.clone()))
                } else {
                    None
                }
            })
            .collect();
        enhance_targets.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_val, gift_name) in enhance_targets.into_iter().take(2) {
            if remaining_cost >= enhance_cost {
                remaining_cost -= enhance_cost;
                actions.push(ShopAction::Enhance {
                    name: gift_name,
                    cost: enhance_cost,
                    reason: format!("第 {} 层提升核心饰品等级强化拼点与输出", state.floor),
                });
            }
        }
    }

    if !bought_any && (state.free_refreshes > 0 || (state.floor >= 6 && remaining_cost >= state.refresh_cost + 200)) {
        actions.push(ShopAction::Refresh {
            reason: "当前货架无高收益目标且经费充裕，建议刷新商店".to_string(),
        });
    }

    ShopPlan {
        phase,
        remaining_cost,
        actions,
    }
}
