use std::time::Instant;

use aalc_knowledge::{ClashOutcome, Sin};
use serde::{Deserialize, Serialize};

use crate::evaluator::score_sin_resonance_weighted;

fn default_proactive_heal_hp() -> u32 {
    85
}

fn default_proactive_sp_threshold() -> i32 {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostPSlotState {
    pub slot_idx: usize,
    #[serde(default)]
    pub sinner_name: String,
    #[serde(default)]
    pub active_row: u8, // 0 = bottom, 1 = top
    pub bot_sin: Sin,
    pub top_sin: Sin,
    #[serde(default)]
    pub bot_is_s3: bool,
    #[serde(default)]
    pub top_is_s3: bool,
    #[serde(default = "default_favored")]
    pub clash_outcome: ClashOutcome,
    #[serde(default)]
    pub hp: Option<u32>,
    #[serde(default)]
    pub max_hp: Option<u32>,
    #[serde(default)]
    pub sp: Option<i32>,
    #[serde(default)]
    pub can_defense: bool,
    #[serde(default)]
    pub has_heal_ego: bool,
    #[serde(default)]
    pub has_sp_ego: bool,
    #[serde(default)]
    pub is_rouge_drain: bool,
}

fn default_favored() -> ClashOutcome {
    ClashOutcome::Favored
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostPBoardRequest {
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub preferred_sins: Vec<Sin>,
    pub slots: Vec<PostPSlotState>,
    #[serde(default)]
    pub enemy_all_staggered: bool,
    #[serde(default = "default_floor")]
    pub floor: u8,
    #[serde(default = "default_turn")]
    pub turn: u8,
    #[serde(default = "default_proactive_heal_hp")]
    pub proactive_heal_hp: u32,
    #[serde(default = "default_proactive_sp_threshold")]
    pub proactive_sp_threshold: i32,
}

fn default_floor() -> u8 {
    1
}

fn default_turn() -> u8 {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostPAction {
    Keep,
    ToggleRow,
    UseDefense,
    UseHealEgo,
    UseSpEgo,
    UseClashEgo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostPSlotDecision {
    pub slot_idx: usize,
    pub action: PostPAction,
    pub target_row: u8,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostPBoardPlan {
    pub actions: Vec<PostPSlotDecision>,
    pub expected_resonance_sin: Option<Sin>,
    pub expected_resonance_count: usize,
    pub score: f64,
    pub solve_time_us: u64,
}

impl PostPSlotState {
    fn sin_at(&self, row: u8) -> Sin {
        if row == 1 {
            self.top_sin
        } else {
            self.bot_sin
        }
    }

    fn is_s3_at(&self, row: u8) -> bool {
        if row == 1 {
            self.top_is_s3
        } else {
            self.bot_is_s3
        }
    }

    fn clamped_active_row(&self) -> u8 {
        if self.active_row == 1 {
            1
        } else {
            0
        }
    }
}

fn dominant_sin(sins: &[Sin]) -> (Option<Sin>, usize) {
    let all = [
        Sin::Wrath,
        Sin::Lust,
        Sin::Sloth,
        Sin::Gluttony,
        Sin::Gloom,
        Sin::Pride,
        Sin::Envy,
    ];
    let mut best_sin = None;
    let mut best_count = 0usize;
    for sin in all {
        let count = sins.iter().filter(|s| **s == sin).count();
        if count > best_count {
            best_count = count;
            best_sin = Some(sin);
        }
    }
    (best_sin, best_count)
}

pub fn solve_post_p_board(req: &PostPBoardRequest) -> PostPBoardPlan {
    let start = Instant::now();
    let n = req.slots.len();
    if n == 0 {
        return PostPBoardPlan {
            actions: vec![],
            expected_resonance_sin: None,
            expected_resonance_count: 0,
            score: 0.0,
            solve_time_us: start.elapsed().as_micros() as u64,
        };
    }

    // 1. Identify clash overrides (and Rouge self-drain defense saves)
    let mut fixed_actions: Vec<Option<PostPAction>> = vec![None; n];
    let mut fixed_reasons: Vec<String> = vec![String::new(); n];

    for (i, slot) in req.slots.iter().enumerate() {
        let losing = matches!(slot.clash_outcome, ClashOutcome::Hopeless | ClashOutcome::Struggling);
        let low_hp = slot.hp.is_some_and(|hp| hp <= req.proactive_heal_hp);
        if losing {
            if slot.can_defense && slot.is_rouge_drain && low_hp {
                fixed_actions[i] = Some(PostPAction::UseDefense);
                fixed_reasons[i] = "红派低血拼点劣势切守备保命".to_string();
            } else {
                fixed_actions[i] = Some(PostPAction::UseClashEgo);
                fixed_reasons[i] = "拼点劣势，安全 E.G.O 覆盖".to_string();
            }
        }
    }

    // 2. Check proactive HP/SP E.G.O need (at most one proactive E.G.O per turn)
    let need_heal = req
        .slots
        .iter()
        .any(|s| s.hp.is_some_and(|hp| hp > 0 && hp <= req.proactive_heal_hp));
    let low_sp_count = req
        .slots
        .iter()
        .filter(|s| s.sp.is_some_and(|sp| sp <= req.proactive_sp_threshold + 10))
        .count();
    let need_sp = req
        .slots
        .iter()
        .any(|s| s.sp.is_some_and(|sp| sp <= req.proactive_sp_threshold))
        || low_sp_count >= 2;

    if need_heal {
        let heal_cand = (0..n)
            .filter(|&i| fixed_actions[i].is_none() && req.slots[i].has_heal_ego)
            .max_by_key(|&i| {
                let s = &req.slots[i];
                let non_s3 = i32::from(!s.is_s3_at(s.clamped_active_row()));
                let hp_score = i32::from(s.hp.unwrap_or(200) <= req.proactive_heal_hp);
                (non_s3, hp_score, -(i as i32))
            });
        if let Some(idx) = heal_cand {
            fixed_actions[idx] = Some(PostPAction::UseHealEgo);
            fixed_reasons[idx] = "检测到残血队友，主动释放回复 E.G.O".to_string();
        }
    } else if need_sp {
        let sp_cand = (0..n)
            .filter(|&i| fixed_actions[i].is_none() && req.slots[i].has_sp_ego)
            .max_by_key(|&i| {
                let s = &req.slots[i];
                let non_s3 = i32::from(!s.is_s3_at(s.clamped_active_row()));
                let sp_val = -(s.sp.unwrap_or(45));
                (non_s3, sp_val, -(i as i32))
            });
        if let Some(idx) = sp_cand {
            fixed_actions[idx] = Some(PostPAction::UseSpEgo);
            fixed_reasons[idx] = "检测到理智偏低，主动释放回理智 E.G.O".to_string();
        }
    }

    // 3. Exhaustive search over free attack slots (<= 7 -> at most 128 states)
    let free_indices: Vec<usize> = (0..n).filter(|&i| fixed_actions[i].is_none()).collect();
    let conserve_s3 = req.enemy_all_staggered || req.floor <= 7;

    let max_states: usize = if free_indices.len() <= 10 {
        1usize << free_indices.len()
    } else {
        1usize << 10
    };

    let mut best_mask = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_sins: Vec<Sin> = Vec::with_capacity(n);

    for mask in 0..max_states {
        let mut sins = Vec::with_capacity(n);
        let mut local_score = 0.0_f64;

        let mut free_pos = 0usize;
        for (i, slot) in req.slots.iter().enumerate() {
            let active_row = slot.clamped_active_row();
            if fixed_actions[i].is_some() {
                sins.push(slot.sin_at(active_row));
                continue;
            }
            let toggled = free_pos < 10 && ((mask >> free_pos) & 1) == 1;
            free_pos += 1;
            let chosen_row = if toggled { 1 - active_row } else { active_row };
            let chosen_sin = slot.sin_at(chosen_row);
            sins.push(chosen_sin);

            if !toggled {
                local_score += 1.5; // stability tie-breaker: only toggle on real gain
            }

            let cur_s3 = slot.is_s3_at(active_row);
            let next_s3 = slot.is_s3_at(chosen_row);
            if conserve_s3 && cur_s3 && !next_s3 {
                local_score += 14.0;
            }
        }

        let res_score = score_sin_resonance_weighted(&sins, &req.preferred_sins);
        let total = local_score + res_score;
        if total > best_score {
            best_score = total;
            best_mask = mask;
            best_sins = sins;
        }
    }

    // 4. Materialize decisions
    let mut decisions = Vec::with_capacity(n);
    let mut free_pos = 0usize;
    for (i, slot) in req.slots.iter().enumerate() {
        let active_row = slot.clamped_active_row();
        if let Some(action) = fixed_actions[i] {
            decisions.push(PostPSlotDecision {
                slot_idx: slot.slot_idx,
                action,
                target_row: active_row,
                reason: fixed_reasons[i].clone(),
            });
            continue;
        }
        let toggled = free_pos < 10 && ((best_mask >> free_pos) & 1) == 1;
        free_pos += 1;
        if toggled {
            let next_row = 1 - active_row;
            let reason = if conserve_s3 && slot.is_s3_at(active_row) && !slot.is_s3_at(next_row) {
                "波次已稳/低层保留 S3 并兼顾共鸣".to_string()
            } else {
                "切换技能行以凑齐优势罪孽共鸣".to_string()
            };
            decisions.push(PostPSlotDecision {
                slot_idx: slot.slot_idx,
                action: PostPAction::ToggleRow,
                target_row: next_row,
                reason,
            });
        } else {
            decisions.push(PostPSlotDecision {
                slot_idx: slot.slot_idx,
                action: PostPAction::Keep,
                target_row: active_row,
                reason: "保持 P 选技能".to_string(),
            });
        }
    }

    let (dom_sin, dom_cnt) = dominant_sin(&best_sins);
    PostPBoardPlan {
        actions: decisions,
        expected_resonance_sin: dom_sin,
        expected_resonance_count: dom_cnt,
        score: best_score,
        solve_time_us: start.elapsed().as_micros() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_slot(
        slot_idx: usize,
        name: &str,
        active_row: u8,
        bot_sin: Sin,
        top_sin: Sin,
    ) -> PostPSlotState {
        PostPSlotState {
            slot_idx,
            sinner_name: name.into(),
            active_row,
            bot_sin,
            top_sin,
            bot_is_s3: false,
            top_is_s3: false,
            clash_outcome: ClashOutcome::Favored,
            hp: Some(250),
            max_hp: Some(280),
            sp: Some(45),
            can_defense: false,
            has_heal_ego: false,
            has_sp_ego: false,
            is_rouge_drain: false,
        }
    }

    #[test]
    fn toggles_row_to_form_preferred_lust_resonance() {
        let req = PostPBoardRequest {
            archetype: "bleed".into(),
            preferred_sins: vec![Sin::Lust, Sin::Envy],
            slots: vec![
                mk_slot(0, "良秀", 0, Sin::Lust, Sin::Wrath),
                mk_slot(1, "格里高尔", 0, Sin::Wrath, Sin::Lust), // toggling gives 3 consecutive Lust!
                mk_slot(2, "希斯克利夫", 0, Sin::Lust, Sin::Envy),
                mk_slot(3, "鸿璐", 0, Sin::Sloth, Sin::Gloom),
            ],
            enemy_all_staggered: false,
            floor: 8,
            turn: 1,
            proactive_heal_hp: 85,
            proactive_sp_threshold: 10,
        };
        let plan = solve_post_p_board(&req);
        assert_eq!(plan.actions[1].action, PostPAction::ToggleRow);
        assert_eq!(plan.actions[1].target_row, 1);
        assert_eq!(plan.expected_resonance_sin, Some(Sin::Lust));
        assert_eq!(plan.expected_resonance_count, 3);
    }

    #[test]
    fn conserves_s3_on_staggered_wave() {
        let mut s0 = mk_slot(0, "小指辛克莱", 0, Sin::Pride, Sin::Lust);
        s0.bot_is_s3 = true;
        let req = PostPBoardRequest {
            archetype: "bleed".into(),
            preferred_sins: vec![Sin::Lust],
            slots: vec![s0, mk_slot(1, "良秀", 0, Sin::Lust, Sin::Wrath)],
            enemy_all_staggered: true,
            floor: 10,
            turn: 3,
            proactive_heal_hp: 85,
            proactive_sp_threshold: 10,
        };
        let plan = solve_post_p_board(&req);
        assert_eq!(plan.actions[0].action, PostPAction::ToggleRow);
        assert_eq!(plan.actions[0].target_row, 1);
    }

    #[test]
    fn triggers_proactive_heal_ego_at_low_hp() {
        let mut ishmael = mk_slot(0, "以实玛利", 0, Sin::Lust, Sin::Envy);
        ishmael.hp = Some(24);
        let mut sinclair = mk_slot(1, "辛克莱", 0, Sin::Pride, Sin::Lust);
        sinclair.has_heal_ego = true;

        let req = PostPBoardRequest {
            archetype: "bleed".into(),
            preferred_sins: vec![Sin::Lust],
            slots: vec![ishmael, sinclair],
            enemy_all_staggered: false,
            floor: 3,
            turn: 3,
            proactive_heal_hp: 85,
            proactive_sp_threshold: 10,
        };
        let plan = solve_post_p_board(&req);
        assert_eq!(plan.actions[1].action, PostPAction::UseHealEgo);
    }

    #[test]
    fn triggers_proactive_sp_ego_when_sanity_drops() {
        let mut s0 = mk_slot(0, "良秀", 0, Sin::Lust, Sin::Wrath);
        s0.sp = Some(5);
        let mut faust = mk_slot(1, "浮士德", 0, Sin::Gloom, Sin::Lust);
        faust.has_sp_ego = true;

        let req = PostPBoardRequest {
            archetype: "bleed".into(),
            preferred_sins: vec![Sin::Lust],
            slots: vec![s0, faust],
            enemy_all_staggered: false,
            floor: 9,
            turn: 2,
            proactive_heal_hp: 85,
            proactive_sp_threshold: 10,
        };
        let plan = solve_post_p_board(&req);
        assert_eq!(plan.actions[1].action, PostPAction::UseSpEgo);
    }

    #[test]
    fn guards_low_hp_rouge_on_losing_clash() {
        let mut ishmael = mk_slot(0, "红派玛丽", 0, Sin::Lust, Sin::Envy);
        ishmael.hp = Some(40);
        ishmael.clash_outcome = ClashOutcome::Hopeless;
        ishmael.can_defense = true;
        ishmael.is_rouge_drain = true;

        let req = PostPBoardRequest {
            archetype: "bleed".into(),
            preferred_sins: vec![Sin::Lust],
            slots: vec![ishmael],
            enemy_all_staggered: false,
            floor: 12,
            turn: 2,
            proactive_heal_hp: 85,
            proactive_sp_threshold: 10,
        };
        let plan = solve_post_p_board(&req);
        assert_eq!(plan.actions[0].action, PostPAction::UseDefense);
    }
}
