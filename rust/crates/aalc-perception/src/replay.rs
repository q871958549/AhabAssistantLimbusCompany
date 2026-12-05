use std::time::Instant;

use aalc_knowledge::{ActionKind, KnowledgeBase, RailwayPlaybook};
use aalc_macro::{
    evaluate_event_choices, evaluate_trial_choices, plan_mirror_route, plan_shop_actions, rank_theme_packs,
    EventDecisionRequest, PackRankRequest, RouteDecisionRequest, ShopAction, ShopState, TrialDecisionRequest,
};
use aalc_tactics::{solve_turn_with_playbook, BattleState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedAllyAction {
    pub ally_slot_id: usize,
    #[serde(default)]
    pub action: Option<ActionKind>,
    #[serde(default)]
    pub target_enemy_slot: Option<usize>,
    #[serde(default)]
    pub ego_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplayScenario {
    Trial {
        name: String,
        request: TrialDecisionRequest,
        #[serde(default)]
        expected_recommended_index: Option<usize>,
    },
    Shop {
        name: String,
        state: ShopState,
        #[serde(default)]
        expected_actions: Vec<String>,
    },
    Pack {
        name: String,
        request: PackRankRequest,
        #[serde(default)]
        expected_recommended_index: Option<usize>,
    },
    Battle {
        name: String,
        state: BattleState,
        #[serde(default)]
        playbook: Option<RailwayPlaybook>,
        #[serde(default = "default_beam")]
        beam_width: usize,
        #[serde(default)]
        expected_ally_actions: Vec<ExpectedAllyAction>,
        #[serde(default)]
        expected_fallback_triggered: Option<bool>,
    },
    Event {
        name: String,
        request: EventDecisionRequest,
        #[serde(default)]
        expected_recommended_index: Option<usize>,
    },
    Route {
        name: String,
        request: RouteDecisionRequest,
        #[serde(default)]
        expected_recommended_node_id: Option<String>,
    },
}

fn default_beam() -> usize {
    8
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplaySuite {
    pub scenarios: Vec<ReplayScenario>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayCaseResult {
    pub name: String,
    pub kind: String,
    pub passed: bool,
    pub elapsed_us: u64,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub total_elapsed_us: u64,
    pub cases: Vec<ReplayCaseResult>,
}

fn shop_action_kind(act: &ShopAction) -> &'static str {
    match act {
        ShopAction::Synthesize { .. } => "synthesize",
        ShopAction::Buy { .. } => "buy",
        ShopAction::Enhance { .. } => "enhance",
        ShopAction::Refresh { .. } => "refresh",
    }
}

pub fn run_replay_suite(suite: &ReplaySuite, kb: &KnowledgeBase) -> ReplayReport {
    let total_start = Instant::now();
    let mut cases = Vec::with_capacity(suite.scenarios.len());

    for scenario in &suite.scenarios {
        let start = Instant::now();
        match scenario {
            ReplayScenario::Trial {
                name,
                request,
                expected_recommended_index,
            } => {
                let res = evaluate_trial_choices(request, kb);
                let ok = expected_recommended_index
                    .map(|exp| res.recommended_index == exp)
                    .unwrap_or(true);
                let top_reason = res.ranked.first().map(|r| r.reason.as_str()).unwrap_or("");
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "trial".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!("推荐选项 #{}: {}", res.recommended_index, top_reason),
                });
            }
            ReplayScenario::Shop {
                name,
                state,
                expected_actions,
            } => {
                let plan = plan_shop_actions(state, kb);
                let kinds: Vec<&'static str> = plan.actions.iter().map(shop_action_kind).collect();
                let ok = expected_actions.iter().all(|exp| kinds.contains(&exp.as_str()));
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "shop".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!(
                        "阶段 {}，规划动作 {:?}，余款 {}",
                        plan.phase, kinds, plan.remaining_cost
                    ),
                });
            }
            ReplayScenario::Pack {
                name,
                request,
                expected_recommended_index,
            } => {
                let dec = rank_theme_packs(request, kb);
                let ok = expected_recommended_index
                    .map(|exp| dec.recommended_index == exp)
                    .unwrap_or(true);
                let top_reason = dec.ranked.first().map(|r| r.reason.as_str()).unwrap_or("");
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "pack".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!(
                        "推荐卡包 #{}（建议刷新={}）：{}",
                        dec.recommended_index, dec.should_refresh, top_reason
                    ),
                });
            }
            ReplayScenario::Battle {
                name,
                state,
                playbook,
                beam_width,
                expected_ally_actions,
                expected_fallback_triggered,
            } => {
                let plan = solve_turn_with_playbook(state, playbook.as_ref(), *beam_width);
                let mut ok = !plan.assignments.is_empty();
                if let Some(exp_fb) = expected_fallback_triggered {
                    if plan.fallback_triggered != *exp_fb {
                        ok = false;
                    }
                }
                for exp in expected_ally_actions {
                    let Some(found) = plan.assignments.iter().find(|a| a.ally_slot_id == exp.ally_slot_id) else {
                        ok = false;
                        break;
                    };
                    if let Some(exp_act) = exp.action {
                        if found.action != exp_act {
                            ok = false;
                            break;
                        }
                    }
                    if let Some(exp_tgt) = exp.target_enemy_slot {
                        if found.target_enemy_slot != exp_tgt {
                            ok = false;
                            break;
                        }
                    }
                    if let Some(exp_ego) = &exp.ego_name {
                        if found.ego_name.as_deref() != Some(exp_ego.as_str()) {
                            ok = false;
                            break;
                        }
                    }
                }
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "battle".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!(
                        "总分 {:.1}，共 {} 条连线（剧本={}, 兜底={}，耗时 {}us）",
                        plan.total_score,
                        plan.assignments.len(),
                        plan.used_playbook,
                        plan.fallback_triggered,
                        plan.solve_time_us
                    ),
                });
            }
            ReplayScenario::Event {
                name,
                request,
                expected_recommended_index,
            } => {
                let res = evaluate_event_choices(request, kb);
                let ok = expected_recommended_index
                    .map(|exp| res.recommended_index == exp)
                    .unwrap_or(true);
                let top_reason = res.ranked.first().map(|r| r.reason.as_str()).unwrap_or("");
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "event".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!("推荐选项 #{}: {}", res.recommended_index, top_reason),
                });
            }
            ReplayScenario::Route {
                name,
                request,
                expected_recommended_node_id,
            } => {
                let dec = plan_mirror_route(request);
                let ok = expected_recommended_node_id
                    .as_ref()
                    .map(|exp| dec.recommended_node_id == *exp)
                    .unwrap_or(true);
                let top_reason = dec.ranked.first().map(|r| r.reason.as_str()).unwrap_or("");
                cases.push(ReplayCaseResult {
                    name: name.clone(),
                    kind: "route".into(),
                    passed: ok,
                    elapsed_us: start.elapsed().as_micros() as u64,
                    summary: format!("推荐路线 {:?}: {}", dec.best_path, top_reason),
                });
            }
        }
    }

    let passed = cases.iter().filter(|c| c.passed).count();
    let total = cases.len();
    ReplayReport {
        total,
        passed,
        failed: total.saturating_sub(passed),
        total_elapsed_us: total_start.elapsed().as_micros() as u64,
        cases,
    }
}
