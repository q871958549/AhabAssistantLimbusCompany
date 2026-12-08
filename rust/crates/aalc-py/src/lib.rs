use aalc_knowledge::{parse_trial_effects, KnowledgeBase, RailwayPlaybook};
use aalc_macro::{
    evaluate_event_choices, evaluate_trial_choices, plan_mirror_route, plan_shop_actions, rank_theme_packs,
    EventDecisionRequest, PackRankRequest, RouteDecisionRequest, ShopState, TrialDecisionRequest,
};
use aalc_perception::{
    analyze_rgb_rois, classify_sin_rois, detect_red_coin_ratio as rust_detect_red_coin_ratio,
    parse_clash_label as rust_parse_clash_label, parse_fraction_pair as rust_parse_fraction_pair,
    parse_signed_int as rust_parse_signed_int, run_replay_suite, ReplaySuite, RoiRect,
};
use aalc_tactics::{solve_post_p_board, solve_turn_with_playbook, BattleState, PostPBoardRequest};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn parse_kb(kb_json: &str) -> PyResult<KnowledgeBase> {
    if kb_json.trim().is_empty() {
        return Ok(KnowledgeBase::default());
    }
    KnowledgeBase::from_json_str(kb_json).map_err(|e| PyValueError::new_err(format!("invalid kb_json: {e}")))
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn score_trial_choices_json(request_json: &str, kb_json: &str) -> PyResult<String> {
    let req: TrialDecisionRequest =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let kb = parse_kb(kb_json)?;
    let result = evaluate_trial_choices(&req, &kb);
    serde_json::to_string(&result).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn plan_shop_json(request_json: &str, kb_json: &str) -> PyResult<String> {
    let state: ShopState =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let kb = parse_kb(kb_json)?;
    let plan = plan_shop_actions(&state, &kb);
    serde_json::to_string(&plan).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn rank_theme_packs_json(request_json: &str, kb_json: &str) -> PyResult<String> {
    let req: PackRankRequest =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let kb = parse_kb(kb_json)?;
    let decision = rank_theme_packs(&req, &kb);
    serde_json::to_string(&decision).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn solve_post_p_board_json(request_json: &str) -> PyResult<String> {
    let req: PostPBoardRequest =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let plan = solve_post_p_board(&req);
    serde_json::to_string(&plan).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
#[pyo3(signature = (state_json, playbook_json=None, beam_width=8))]
fn solve_battle_turn_json(state_json: &str, playbook_json: Option<&str>, beam_width: usize) -> PyResult<String> {
    let state: BattleState =
        serde_json::from_str(state_json).map_err(|e| PyValueError::new_err(format!("invalid state_json: {e}")))?;
    let playbook: Option<RailwayPlaybook> = match playbook_json {
        Some(raw) if !raw.trim().is_empty() => Some(
            serde_json::from_str(raw).map_err(|e| PyValueError::new_err(format!("invalid playbook_json: {e}")))?,
        ),
        _ => None,
    };
    let plan = solve_turn_with_playbook(&state, playbook.as_ref(), beam_width);
    serde_json::to_string(&plan).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn parse_clash_label(text: &str) -> Option<String> {
    rust_parse_clash_label(text).map(|c| c.as_str().to_string())
}

#[pyfunction]
fn detect_red_coin_ratio(rgb_bytes: &[u8], width: usize, height: usize) -> PyResult<f32> {
    rust_detect_red_coin_ratio(rgb_bytes, width, height).map_err(PyValueError::new_err)
}

#[pyfunction]
fn run_replay_suite_json(suite_json: &str, kb_json: &str) -> PyResult<String> {
    let suite: ReplaySuite =
        serde_json::from_str(suite_json).map_err(|e| PyValueError::new_err(format!("invalid suite_json: {e}")))?;
    let kb = parse_kb(kb_json)?;
    let report = run_replay_suite(&suite, &kb);
    serde_json::to_string(&report).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn analyze_rgb_rois_json(rgb_bytes: &[u8], width: usize, height: usize, rois_json: &str) -> PyResult<String> {
    let rois: Vec<RoiRect> =
        serde_json::from_str(rois_json).map_err(|e| PyValueError::new_err(format!("invalid rois_json: {e}")))?;
    let metrics = analyze_rgb_rois(rgb_bytes, width, height, &rois).map_err(PyValueError::new_err)?;
    serde_json::to_string(&metrics).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn parse_trial_effects_json(text: &str) -> PyResult<String> {
    let effects = parse_trial_effects(text);
    serde_json::to_string(&effects).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn score_event_choices_json(request_json: &str, kb_json: &str) -> PyResult<String> {
    let req: EventDecisionRequest =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let kb = parse_kb(kb_json)?;
    let result = evaluate_event_choices(&req, &kb);
    serde_json::to_string(&result).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn classify_sin_rois_json(rgb_bytes: &[u8], width: usize, height: usize, rois_json: &str) -> PyResult<String> {
    let rois: Vec<RoiRect> =
        serde_json::from_str(rois_json).map_err(|e| PyValueError::new_err(format!("invalid rois_json: {e}")))?;
    let classes = classify_sin_rois(rgb_bytes, width, height, &rois).map_err(PyValueError::new_err)?;
    serde_json::to_string(&classes).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pyfunction]
fn parse_signed_int(text: &str) -> Option<i32> {
    rust_parse_signed_int(text)
}

#[pyfunction]
fn parse_fraction_pair(text: &str) -> Option<(u32, u32)> {
    rust_parse_fraction_pair(text)
}

#[pyfunction]
fn plan_mirror_route_json(request_json: &str) -> PyResult<String> {
    let req: RouteDecisionRequest =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("invalid request_json: {e}")))?;
    let decision = plan_mirror_route(&req);
    serde_json::to_string(&decision).map_err(|e| PyValueError::new_err(format!("serialize error: {e}")))
}

#[pymodule]
fn aalc_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(score_trial_choices_json, m)?)?;
    m.add_function(wrap_pyfunction!(plan_shop_json, m)?)?;
    m.add_function(wrap_pyfunction!(rank_theme_packs_json, m)?)?;
    m.add_function(wrap_pyfunction!(solve_battle_turn_json, m)?)?;
    m.add_function(wrap_pyfunction!(solve_post_p_board_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_clash_label, m)?)?;
    m.add_function(wrap_pyfunction!(detect_red_coin_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(run_replay_suite_json, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_rgb_rois_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_trial_effects_json, m)?)?;
    m.add_function(wrap_pyfunction!(score_event_choices_json, m)?)?;
    m.add_function(wrap_pyfunction!(classify_sin_rois_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_signed_int, m)?)?;
    m.add_function(wrap_pyfunction!(parse_fraction_pair, m)?)?;
    m.add_function(wrap_pyfunction!(plan_mirror_route_json, m)?)?;
    Ok(())
}
