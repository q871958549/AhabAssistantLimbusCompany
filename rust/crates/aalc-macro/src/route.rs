use std::collections::{HashMap, HashSet};

use aalc_knowledge::TrialLedger;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorNodeKind {
    NormalBattle,
    RiskyBattle,
    FocusedBattle,
    AbnormalityEvent,
    Shop,
    RestStop,
    Boss,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteNodeInput {
    pub id: String,
    pub kind: MirrorNodeKind,
    #[serde(default)]
    pub is_reachable: bool,
    #[serde(default)]
    pub next_ids: Vec<String>,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecisionRequest {
    #[serde(default = "default_floor")]
    pub floor: u8,
    #[serde(default)]
    pub hard_mode: bool,
    #[serde(default = "default_full_hp")]
    pub avg_hp_pct: f32,
    #[serde(default)]
    pub cost: u32,
    /// Settled map portrait count, corroborated on the current route frame.
    /// Never infer this from HP or a previous floor's revive request.
    #[serde(default)]
    pub confirmed_alive: Option<u8>,
    #[serde(default)]
    pub ledger: TrialLedger,
    #[serde(default)]
    pub nodes: Vec<RouteNodeInput>,
}

fn default_floor() -> u8 {
    1
}

fn default_full_hp() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredRouteNode {
    pub id: String,
    pub local_score: f64,
    pub total_score: f64,
    pub best_path: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDecisionResult {
    pub recommended_node_id: String,
    pub best_path: Vec<String>,
    pub ranked: Vec<ScoredRouteNode>,
}

fn score_single_node(node: &RouteNodeInput, req: &RouteDecisionRequest) -> (f64, String) {
    let f = req.floor.max(1);
    let hp = req.avg_hp_pct;
    let coin_stacks = f64::from(req.ledger.coin_power.max(0));
    let unbreakable_stacks = f64::from(req.ledger.unbreakable_count);

    match node.kind {
        MirrorNodeKind::RestStop => {
            if hp < 0.70 {
                (45.0, "全队血线承压，优先休息站回复与强化".to_string())
            } else if f >= 11 {
                (16.0, "高层稳定休息站强化与回血".to_string())
            } else {
                (8.0, "常规休息站过渡".to_string())
            }
        }
        MirrorNodeKind::Shop => {
            // Keep the bonus below the cost of a dangerous detour: even
            // -28 + 0.75 * 48 cannot beat a direct normal battle (12).
            if req.hard_mode && f >= 6 && req.cost >= 250 && matches!(req.confirmed_alive, Some(1..=11)) {
                (48.0, "地图确认减员且经费充足，优先到店检查复活".to_string())
            } else if req.hard_mode && f >= 11 && req.cost >= 2500 {
                (36.0, "高层经费充裕，优先进店强化本队饰品".to_string())
            } else if (6..=10).contains(&f) && req.cost >= 300 {
                (36.0, "中期经费充裕，商店采购合成核".to_string())
            } else if req.cost >= 250 {
                (28.0, "经费充足，进店补充关键饰品".to_string())
            } else {
                (8.0, "经费偏紧，商店收益有限".to_string())
            }
        }
        MirrorNodeKind::AbnormalityEvent => {
            if f <= 5 {
                (32.0, "前期事件无伤拿饰品/经费".to_string())
            } else if f <= 10 {
                (26.0, "中期事件高性价比白嫖饰品".to_string())
            } else {
                (30.0, "11+层低风险事件避战拿资源".to_string())
            }
        }
        MirrorNodeKind::RiskyBattle => {
            if f <= 5 {
                if hp >= 0.75 {
                    (22.0, "前期状态健康，高危战双倍经费与星光收益".to_string())
                } else {
                    (-14.0, "全队血线偏低，谨慎回避高危战斗".to_string())
                }
            } else if f <= 10 {
                (-6.0, "中期高危战斗耗时且存在减员风险".to_string())
            } else {
                let mut penalty = -45.0 - 15.0 * coin_stacks - 12.0 * unbreakable_stacks;
                if hp < 0.65 {
                    penalty -= 20.0;
                }
                (penalty, "11+层高危战受苦难加成极易翻车，坚决避让".to_string())
            }
        }
        MirrorNodeKind::FocusedBattle => {
            if f <= 5 {
                (10.0, "前期集中战稳定产资源".to_string())
            } else if f <= 10 {
                (-4.0, "中期集中战耗时较长".to_string())
            } else {
                let penalty = -28.0 - 10.0 * coin_stacks - 12.0 * unbreakable_stacks;
                (penalty, "高层集中战苦难威胁放大，优先绕行".to_string())
            }
        }
        MirrorNodeKind::NormalBattle => {
            if hp < 0.45 && f >= 11 {
                (0.0, "高层残血常规战需留意生存".to_string())
            } else if f <= 5 {
                (14.0, "前期普通战快刷积攒经费与罪孽".to_string())
            } else {
                (12.0, "常规战稳步推进".to_string())
            }
        }
        MirrorNodeKind::Boss => (5.0, "本层关底 Boss 节点".to_string()),
        MirrorNodeKind::Unknown => {
            if f <= 10 {
                (6.0, "未知节点备选".to_string())
            } else {
                (-8.0, "高层未知节点风险可控性较低".to_string())
            }
        }
    }
}

fn best_path_from(
    node_id: &str,
    node_map: &HashMap<&str, &RouteNodeInput>,
    local_scores: &HashMap<&str, (f64, String)>,
    visited: &mut HashSet<String>,
    depth: usize,
) -> (f64, Vec<String>) {
    if depth >= 16 || visited.contains(node_id) {
        return (0.0, vec![]);
    }
    let Some(node) = node_map.get(node_id) else {
        return (0.0, vec![]);
    };
    let local = local_scores.get(node_id).map(|(s, _)| *s).unwrap_or(0.0);

    visited.insert(node_id.to_string());
    let mut best_child: Option<(f64, Vec<String>)> = None;
    for next_id in &node.next_ids {
        if visited.contains(next_id) || !node_map.contains_key(next_id.as_str()) {
            continue;
        }
        let child = best_path_from(next_id, node_map, local_scores, visited, depth + 1);
        match &best_child {
            None => best_child = Some(child),
            Some((cur_score, _)) if child.0 > *cur_score => best_child = Some(child),
            _ => {}
        }
    }
    visited.remove(node_id);

    let (future_score, future_path) = best_child.unwrap_or((0.0, vec![]));
    let mut path = Vec::with_capacity(1 + future_path.len());
    path.push(node_id.to_string());
    path.extend(future_path);
    (local + 0.75 * future_score, path)
}

/// Break an early Hard tie only when the original exits are still available.
/// A wider branch is useful because the keyboard controller observes the
/// next column again after moving. No branch earns points for extra edges.
fn prefer_equal_exits(
    req: &RouteDecisionRequest,
    nodes: &HashMap<&str, &RouteNodeInput>,
    ranked: &mut [ScoredRouteNode],
) {
    if !req.hard_mode || !(1..=5).contains(&req.floor) || ranked.len() < 2 || nodes.len() != req.nodes.len() {
        return;
    }
    let first = &ranked[0];
    let start = nodes[first.id.as_str()];
    let ordinary = |kind| matches!(kind, MirrorNodeKind::NormalBattle | MirrorNodeKind::AbnormalityEvent);
    if !start.is_reachable || !ordinary(start.kind) || first.best_path.len() != 2 {
        return;
    }
    let exit = nodes[first.best_path[1].as_str()];
    if !ordinary(exit.kind) {
        return;
    }
    let equal_exits = |node: &RouteNodeInput| {
        let mut seen = HashSet::new();
        node.next_ids.iter().all(|id| {
            seen.insert(id)
                && nodes.get(id.as_str()).is_some_and(|child| {
                    !child.is_reachable
                        && child.next_ids.is_empty()
                        && child.kind == exit.kind
                        && child.label == exit.label
                })
        })
    };
    if !equal_exits(start) {
        return;
    }
    let mut preferred = 0;
    let mut width = start.next_ids.len();
    for (index, choice) in ranked.iter().enumerate().skip(1) {
        if choice.total_score != first.total_score {
            break;
        }
        let alternative = nodes[choice.id.as_str()];
        if alternative.is_reachable
            && alternative.kind == start.kind
            && alternative.label == start.label
            && choice.local_score == first.local_score
            && alternative.next_ids.len() > width
            && start.next_ids.iter().all(|id| alternative.next_ids.contains(id))
            && equal_exits(alternative)
        {
            preferred = index;
            width = alternative.next_ids.len();
        }
    }
    if preferred > 0 {
        ranked[..=preferred].rotate_right(1);
        ranked[0].reason.push_str("，同分保留更多同类出口");
    }
}

pub fn plan_mirror_route(req: &RouteDecisionRequest) -> RouteDecisionResult {
    if req.nodes.is_empty() {
        return RouteDecisionResult {
            recommended_node_id: String::new(),
            best_path: vec![],
            ranked: vec![],
        };
    }

    let node_map: HashMap<&str, &RouteNodeInput> = req.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let local_scores: HashMap<&str, (f64, String)> = req
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), score_single_node(n, req)))
        .collect();

    let any_reachable = req.nodes.iter().any(|n| n.is_reachable);
    let mut ranked: Vec<ScoredRouteNode> = req
        .nodes
        .iter()
        .filter(|n| !any_reachable || n.is_reachable)
        .map(|node| {
            let mut visited = HashSet::new();
            let (local_score, reason) = local_scores
                .get(node.id.as_str())
                .cloned()
                .unwrap_or((0.0, String::new()));
            let (total_score, best_path) = best_path_from(&node.id, &node_map, &local_scores, &mut visited, 0);
            ScoredRouteNode {
                id: node.id.clone(),
                local_score,
                total_score,
                best_path,
                reason,
            }
        })
        .collect();

    ranked.sort_by(|a, b| b.total_score.total_cmp(&a.total_score).then_with(|| a.id.cmp(&b.id)));
    prefer_equal_exits(req, &node_map, &mut ranked);
    let recommended_node_id = ranked.first().map(|r| r.id.clone()).unwrap_or_default();
    let best_path = ranked.first().map(|r| r.best_path.clone()).unwrap_or_default();

    RouteDecisionResult {
        recommended_node_id,
        best_path,
        ranked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn branch() -> RouteDecisionRequest {
        serde_json::from_str(
            r#"{
            "floor": 3, "hard_mode": true, "avg_hp_pct": 0.7,
            "nodes": [
                {"id":"1-BOTTOM", "kind":"normal_battle", "is_reachable":true, "next_ids":["2-BOTTOM"]},
                {"id":"1-MID", "kind":"normal_battle", "is_reachable":true, "next_ids":["2-MID","2-BOTTOM"]},
                {"id":"2-MID", "kind":"normal_battle"},
                {"id":"2-BOTTOM", "kind":"normal_battle"}
            ]
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn same_score_can_keep_the_original_exit_and_an_extra_one() {
        for kind in [MirrorNodeKind::NormalBattle, MirrorNodeKind::AbnormalityEvent] {
            let mut req = branch();
            req.nodes[0].kind = kind;
            req.nodes[1].kind = kind;
            let result = plan_mirror_route(&req);
            assert_eq!(result.recommended_node_id, "1-MID");
            assert_eq!(result.best_path, ["1-MID", "2-MID"]);
            assert_eq!(result.ranked[0].total_score, result.ranked[1].total_score);
            assert_eq!(result.ranked[0].best_path, result.best_path);
            req.nodes.reverse();
            assert_eq!(plan_mirror_route(&req).recommended_node_id, "1-MID");
        }
    }

    #[test]
    fn no_tie_break_for_different_risks_or_unverified_links() {
        let bottom = |r: &RouteDecisionRequest| {
            assert_eq!(plan_mirror_route(r).recommended_node_id, "1-BOTTOM");
        };
        for kind in [
            MirrorNodeKind::RiskyBattle,
            MirrorNodeKind::FocusedBattle,
            MirrorNodeKind::Unknown,
            MirrorNodeKind::Boss,
        ] {
            let mut req = branch();
            req.nodes[2].kind = kind;
            bottom(&req);
        }
        for links in [
            vec!["2-MID"],
            vec!["2-BOTTOM", "2-BOTTOM"],
            vec!["2-BOTTOM", "unseen"],
            vec!["2-BOTTOM", "2-MID", "2-MID"],
        ] {
            let mut req = branch();
            req.nodes[1].next_ids = links.into_iter().map(str::to_owned).collect();
            bottom(&req);
        }
        let mut req = branch();
        req.nodes[1].is_reachable = false;
        bottom(&req);
        let mut req = branch();
        req.nodes[2].label = "unverified".into();
        bottom(&req);
        let mut req = branch();
        req.nodes[1].label = "unverified".into();
        bottom(&req);
        let mut req = branch();
        req.nodes[2].is_reachable = true;
        bottom(&req);
        let mut req = branch();
        req.nodes[2].next_ids.push("unseen".into());
        bottom(&req);
        let mut req = branch();
        let mut extra = req.nodes[2].clone();
        extra.id = "2-TOP".into();
        req.nodes.push(extra);
        req.nodes[1].next_ids = vec!["2-MID".into(), "2-TOP".into()];
        bottom(&req);
        let mut req = branch();
        req.nodes.push(req.nodes[2].clone());
        bottom(&req);
        let mut req = branch();
        req.hard_mode = false;
        bottom(&req);
        req.hard_mode = true;
        req.floor = 13;
        bottom(&req);
    }
}
