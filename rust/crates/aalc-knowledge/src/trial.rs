use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum TrialEffect {
    CoinPower(i32),
    ClashPower(i32),
    FinalPower(i32),
    BasePower(i32),
    OffenseLevel(i32),
    DefenseLevel(i32),
    MaxHpPct(f64),
    DamageDealtPct(f64),
    DamageTakenPct(f64),
    Revive,
    UnbreakableCoins,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrialLedger {
    #[serde(default)]
    pub coin_power: i32,
    #[serde(default)]
    pub clash_power: i32,
    #[serde(default)]
    pub final_power: i32,
    #[serde(default)]
    pub base_power: i32,
    #[serde(default)]
    pub offense_level: i32,
    #[serde(default)]
    pub defense_level: i32,
    #[serde(default)]
    pub max_hp_pct: f64,
    #[serde(default)]
    pub damage_dealt_pct: f64,
    #[serde(default)]
    pub damage_taken_pct: f64,
    #[serde(default)]
    pub revive_count: u32,
    #[serde(default)]
    pub unbreakable_count: u32,
}

impl TrialLedger {
    pub fn apply(&self, effects: &[TrialEffect]) -> Self {
        let mut next = self.clone();
        for effect in effects {
            match effect {
                TrialEffect::CoinPower(v) => next.coin_power += v,
                TrialEffect::ClashPower(v) => next.clash_power += v,
                TrialEffect::FinalPower(v) => next.final_power += v,
                TrialEffect::BasePower(v) => next.base_power += v,
                TrialEffect::OffenseLevel(v) => next.offense_level += v,
                TrialEffect::DefenseLevel(v) => next.defense_level += v,
                TrialEffect::MaxHpPct(v) => next.max_hp_pct += v,
                TrialEffect::DamageDealtPct(v) => next.damage_dealt_pct += v,
                TrialEffect::DamageTakenPct(v) => next.damage_taken_pct += v,
                TrialEffect::Revive => next.revive_count += 1,
                TrialEffect::UnbreakableCoins => next.unbreakable_count += 1,
            }
        }
        next
    }
}

fn extract_first_signed_number(segment: &str) -> Option<f64> {
    let bytes = segment.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let ch = bytes[idx] as char;
        if ch == '+' || ch == '-' || ch.is_ascii_digit() {
            let start = idx;
            if ch == '+' || ch == '-' {
                idx += 1;
            }
            let digit_start = idx;
            while idx < bytes.len() && (bytes[idx] as char).is_ascii_digit() {
                idx += 1;
            }
            if idx > digit_start {
                if bytes.get(idx) == Some(&b'.') && bytes.get(idx + 1).is_some_and(u8::is_ascii_digit) {
                    idx += 1;
                    while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
                        idx += 1;
                    }
                }
                return segment[start..idx]
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (i32::MIN as f64..=i32::MAX as f64).contains(v));
            }
            continue;
        }
        idx += 1;
    }
    None
}

fn isolate_trial_section(text: &str) -> Option<&str> {
    let lower = text.to_ascii_lowercase();
    for marker in ["追加的苦难", "additional trial", "mounting trial"] {
        if let Some(idx) = text.find(marker) {
            return Some(&text[idx + marker.len()..]);
        }
        if marker.is_ascii() {
            if let Some(idx) = lower.find(marker) {
                return Some(&text[idx + marker.len()..]);
            }
        }
    }
    // OCR sometimes clips the final character of the rightmost card's
    // header. Require the next two lines to identify the enemy level row.
    if let Some((prefix, body)) = text.split_once("追加的苦\n") {
        let mut rows = body.lines().map(str::trim);
        if (prefix.is_empty() || prefix.ends_with('\n'))
            && rows.next() == Some("敌方等级增加")
            && rows
                .next()
                .and_then(|n| n.strip_prefix('+'))
                .and_then(|n| n.parse::<u8>().ok())
                .is_some()
        {
            return Some(body);
        }
    }
    if text.contains("获得E.G.O") || text.contains("已持有") || text.contains("人格专属") {
        return None;
    }
    Some(text)
}

fn parse_roman_tier(raw: &str) -> u8 {
    // Normalize common RapidOCR confusions (e.g. '川' -> 'III', lowercase -> uppercase)
    let normalized = raw
        .replace("VI川I", "VIII")
        .replace("VIIl", "VIII")
        .replace('川', "III")
        .to_ascii_uppercase();
    for (pat, val) in [
        ("VIII", 8),
        ("VII", 7),
        ("III", 3),
        ("VI", 6),
        ("IV", 4),
        ("IX", 9),
        ("II", 2),
        ("X", 10),
        ("V", 5),
        ("I", 1),
    ] {
        if normalized.contains(pat) {
            return val;
        }
    }
    1
}

fn continues_hp_label(previous: &str, row: &str) -> bool {
    let delimiters = ['\n', ',', '，', ';', '；'];
    let suffix = match previous.rsplit(delimiters).next().map(str::trim) {
        Some("体力") => "上限",
        Some("体力上") => "限",
        _ => return false,
    };
    let Some(number) = row
        .split(delimiters)
        .next()
        .and_then(|s| s.trim().strip_prefix(suffix))
        .and_then(|s| s.trim().strip_prefix(['+', '-']))
        .and_then(|s| s.strip_suffix('%'))
    else {
        return false;
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    match number.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(number),
    }
}

fn continues_integer_stat(previous: &str, row: &str) -> bool {
    let delimiters = ['\n', ',', '，', ';', '；'];
    let left = previous.rsplit(delimiters).next().unwrap_or("").trim();
    let right = row.split(delimiters).next().unwrap_or("").trim();
    if left.is_empty() || right.is_empty() {
        return false;
    }
    let joined = format!("{left}{right}");
    [
        "基础威力",
        "最终威力",
        "拼点威力",
        "加算硬币威力",
        "减算硬币威力",
        "硬币威力",
        "攻击等级",
        "防御等级",
    ]
    .iter()
    .any(|label| {
        // Never concatenate a completed modifier with another numeric row.
        left.len() <= label.len() + 1
            && joined
                .strip_prefix(label)
                .and_then(|s| s.strip_prefix(['+', '-']))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
    })
}

fn join_wrapped_stats(section: &str) -> String {
    let mut joined = String::with_capacity(section.len());
    for row in section.lines().map(str::trim) {
        // Keep titles and separate effects apart. Join only observed label
        // continuations, never an unrelated number (e.g. the selection count).
        let signed = row.starts_with(['+', '-']) && row.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
        let damage_value = joined.ends_with("造成的伤害")
            && row
                .split([',', '，', ';', '；'])
                .next()
                .and_then(|v| v.trim().strip_suffix('%'))
                .is_some_and(|v| v.parse::<f64>().is_ok());
        let value = continues_integer_stat(&joined, row) || (signed && (joined.ends_with("体力上限") || damage_value));
        let damage = (joined.ends_with("造成") && row.starts_with("的伤害"))
            || (joined.ends_with('造') && row.starts_with("成的伤害"));
        if !joined.is_empty() && !value && !damage && !continues_hp_label(&joined, row) {
            joined.push('\n');
        }
        joined.push_str(row);
    }
    joined
}

pub fn parse_trial_effects(text: &str) -> Vec<TrialEffect> {
    let Some(section) = isolate_trial_section(text) else {
        return Vec::new();
    };
    let section = join_wrapped_stats(section);
    let mut effects = Vec::new();
    for raw_line in section.split(['\n', ';', '；', ',', '，']) {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let val = extract_first_signed_number(line);

        if line.contains("不可破坏") || line.contains("不可摧毁") || lower.contains("unbreakable") {
            effects.push(TrialEffect::UnbreakableCoins);
        }
        if line.contains("复活") || lower.contains("revive") {
            effects.push(TrialEffect::Revive);
        }

        if let Some(value) = val {
            let n = value as i32;
            if line.contains("硬币威力") || lower.contains("coin power") {
                // The paired negative-coin line describes the same buff on
                // a different skill type. It must not erase the positive bonus.
                if !line.contains("减算硬币威力") {
                    effects.push(TrialEffect::CoinPower(n));
                }
            } else if line.contains("拼点威力") || lower.contains("clash power") {
                effects.push(TrialEffect::ClashPower(n));
            } else if line.contains("最终威力") || lower.contains("final power") {
                effects.push(TrialEffect::FinalPower(n));
            } else if line.contains("基础威力") || lower.contains("base power") {
                effects.push(TrialEffect::BasePower(n));
            } else if line.contains("攻击等级") || lower.contains("offense level") {
                effects.push(TrialEffect::OffenseLevel(n));
            } else if line.contains("防御等级") || lower.contains("defense level") {
                effects.push(TrialEffect::DefenseLevel(n));
            } else if line.contains("体力上限") || lower.contains("max hp") {
                effects.push(TrialEffect::MaxHpPct(value));
            } else if line.contains("造成伤害") || line.contains("造成的伤害") || lower.contains("damage dealt")
            {
                effects.push(TrialEffect::DamageDealtPct(value));
            } else if line.contains("受到伤害") || line.contains("受到的伤害") || lower.contains("damage taken")
            {
                effects.push(TrialEffect::DamageTakenPct(value));
            }
        }
    }

    // Fallback: if OCR truncated the numeric stat lines below the trial title (e.g. "破坏力IV"),
    // infer conservative effects directly from the named Chinese trial title + Roman tier.
    let has_specific_modifier = effects.iter().any(|e| {
        matches!(
            e,
            TrialEffect::CoinPower(_)
                | TrialEffect::ClashPower(_)
                | TrialEffect::FinalPower(_)
                | TrialEffect::BasePower(_)
                | TrialEffect::DefenseLevel(_)
                | TrialEffect::MaxHpPct(_)
                | TrialEffect::DamageDealtPct(_)
                | TrialEffect::DamageTakenPct(_)
        )
    });
    if !has_specific_modifier {
        for raw_line in section.split(['\n', ';', '；', ',', '，']) {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let tier = parse_roman_tier(line);
            if line.contains("破坏力") {
                effects.push(TrialEffect::CoinPower(if tier >= 5 { 2 } else { 1 }));
                effects.push(TrialEffect::DamageDealtPct(5.0 * f64::from(tier)));
            } else if line.contains("最终威力") {
                effects.push(TrialEffect::FinalPower(1 + i32::from(tier) / 3));
            } else if line.contains("拼点威力") {
                effects.push(TrialEffect::ClashPower(1 + i32::from(tier) / 3));
            } else if line.contains("基础威力") {
                effects.push(TrialEffect::BasePower(1 + i32::from(tier) / 3));
            } else if line.contains("锐利") {
                effects.push(TrialEffect::OffenseLevel(i32::from(tier) / 2 + 1));
                effects.push(TrialEffect::DamageDealtPct(5.0 * f64::from(tier)));
                if tier >= 6 {
                    effects.push(TrialEffect::ClashPower(1));
                }
            } else if line.contains("肉体强化") {
                effects.push(TrialEffect::OffenseLevel(i32::from(tier) / 2 + 1));
                effects.push(TrialEffect::DefenseLevel(2));
                effects.push(TrialEffect::MaxHpPct(5.0));
            } else if line.contains("强韧") {
                effects.push(TrialEffect::DefenseLevel(i32::from(tier) / 2 + 1));
                effects.push(TrialEffect::MaxHpPct(10.0));
            } else if line.contains("生长") {
                effects.push(TrialEffect::MaxHpPct(15.0 + 3.0 * f64::from(tier)));
                effects.push(TrialEffect::OffenseLevel(1));
            }
        }
    }
    effects
}

pub fn floor_danger_multiplier(floor: u8) -> f64 {
    if floor <= 5 {
        1.0
    } else if floor <= 10 {
        1.0 + 0.16 * f64::from(floor - 5)
    } else {
        1.8 + 0.35 * f64::from(floor - 10)
    }
}

pub fn evaluate_trial_threat(floor: u8, ledger: &TrialLedger, effects: &[TrialEffect]) -> f64 {
    let mult = floor_danger_multiplier(floor);
    let mut score = 0.0;
    let next = ledger.apply(effects);

    for effect in effects {
        match effect {
            TrialEffect::CoinPower(v) if *v > 0 => {
                // Coin power scales super-linearly when already stacked across 15 floors.
                let stack_penalty =
                    5.5 * f64::from(next.coin_power.max(0)).powi(2) - 5.5 * f64::from(ledger.coin_power.max(0)).powi(2);
                score += 26.0 * f64::from(*v) + stack_penalty;
            }
            TrialEffect::FinalPower(v) if *v > 0 => {
                let stack_penalty = 3.0 * f64::from(next.final_power.max(0)).powi(2)
                    - 3.0 * f64::from(ledger.final_power.max(0)).powi(2);
                score += 18.0 * f64::from(*v) + stack_penalty;
            }
            TrialEffect::ClashPower(v) if *v > 0 => {
                let stack_penalty = 2.5 * f64::from(next.clash_power.max(0)).powi(2)
                    - 2.5 * f64::from(ledger.clash_power.max(0)).powi(2);
                score += 16.0 * f64::from(*v) + stack_penalty;
            }
            TrialEffect::BasePower(v) if *v > 0 => {
                score += 14.0 * f64::from(*v);
            }
            TrialEffect::OffenseLevel(v) if *v > 0 => {
                score += 2.8 * f64::from(*v);
            }
            TrialEffect::DefenseLevel(v) if *v > 0 => {
                score += 1.6 * f64::from(*v);
            }
            TrialEffect::MaxHpPct(v) if *v > 0.0 => {
                score += 0.22 * v;
            }
            TrialEffect::DamageDealtPct(v) if *v > 0.0 => {
                score += 0.35 * v;
            }
            TrialEffect::DamageTakenPct(v) => {
                // Negative = enemies take less damage (+threat); positive = enemies take more damage (beneficial)
                score += -0.18 * v;
            }
            TrialEffect::Revive => {
                score += 22.0;
            }
            TrialEffect::UnbreakableCoins => {
                score += if floor >= 11 { 65.0 } else { 35.0 };
            }
            _ => {}
        }
    }

    // Approximate pressure, not a forecast of the actual clash. The
    // opponent's attack level only matters relative to our selected skill.
    // Price interactions between different sources as well as repeated ones.
    let pressure = |l: &TrialLedger| {
        f64::from(l.offense_level.max(0)) / 3.0
            + f64::from(l.base_power.max(0))
            + f64::from(l.final_power.max(0))
            + f64::from(l.clash_power.max(0))
            + f64::from(l.coin_power.max(0))
    };
    let before = pressure(ledger);
    let added = (pressure(&next) - before).max(0.0);
    score += 0.25 * added * (2.0 * before + added);
    score * mult
}

#[cfg(test)]
mod ocr_tests {
    use super::{evaluate_trial_threat, parse_trial_effects, TrialEffect::*, TrialLedger};

    #[test]
    fn wrapped_power_and_levels_do_not_cancel_or_borrow_a_counter() {
        let card = "追加的苦难\n敌方等级增加\n+2\n基础威力增强VII\n拼点威力+1，基础威力\n+2，攻击等级+2，防御\n等级+2，体力上限+32.5%";
        assert_eq!(
            parse_trial_effects(card),
            [
                ClashPower(1),
                BasePower(2),
                OffenseLevel(2),
                DefenseLevel(2),
                MaxHpPct(32.5)
            ]
        );
        let twin = "加算硬币威力+1，减算硬币威力-1，最终威力+2";
        for i in twin.char_indices().filter_map(|(i, _)| (i > 0).then_some(i)) {
            let (left, right) = twin.split_at(i);
            assert_eq!(
                parse_trial_effects(&format!("{left}\n{right}")),
                [CoinPower(1), FinalPower(2)]
            );
        }
        for tail in ["+2/2", "+2%", "选择\n+2", "+2.5", "+3个"] {
            assert_eq!(
                parse_trial_effects(&format!("拼点威力+1，基础威力\n{tail}")),
                [ClashPower(1)]
            );
        }
        assert_eq!(parse_trial_effects("硬币威力-1"), [CoinPower(-1)]);
    }

    #[test]
    fn combined_attack_and_power_costs_more_than_independent_choices() {
        let empty = TrialLedger::default();
        let loaded = empty.apply(&[OffenseLevel(24), ClashPower(2)]);
        for effect in [BasePower(2), OffenseLevel(3), CoinPower(1)] {
            let effects = std::slice::from_ref(&effect);
            assert!(evaluate_trial_threat(10, &loaded, effects) > evaluate_trial_threat(10, &empty, effects));
        }
    }

    #[test]
    fn wrapped_damage_keeps_fraction_for_scoring_and_accumulation() {
        let growth = parse_trial_effects("追加的苦难\n生长VIII\n攻击等级+3，体力上限\n+45%，造成的伤害\n+7.5%");
        let sharp =
            parse_trial_effects("追加的苦难\n锐利VIII\n攻击等级+6，体力上限\n+30%，造成的伤害\n+7.5%\n00000000");
        assert_eq!(growth, [OffenseLevel(3), MaxHpPct(45.0), DamageDealtPct(7.5)]);
        let initial = TrialLedger::default();
        let ledger = initial.apply(&growth).apply(&sharp);
        assert_eq!(
            (ledger.offense_level, ledger.max_hp_pct, ledger.damage_dealt_pct),
            (9, 75.0, 15.0)
        );
        assert_eq!(evaluate_trial_threat(5, &initial, &[DamageDealtPct(7.5)]), 2.625);
        assert_eq!(
            parse_trial_effects("追加的苦难\n拼点威力+2，攻击等级\n+1，体力上限+25%，造\n成的伤害+7.5%"),
            [ClashPower(2), OffenseLevel(1), MaxHpPct(25.0), DamageDealtPct(7.5)]
        );
        for stray in ["+2", "+2，体力上限+30%", "选择\n+7.5%", "+1/2%", "7.5%"] {
            let text = format!("追加的苦难\n造成的伤害\n{stray}");
            assert!(!parse_trial_effects(&text)
                .iter()
                .any(|e| matches!(e, DamageDealtPct(_))));
        }
    }

    #[test]
    fn clipped_label_requires_an_enemy_level_row_and_ignores_gift_stats() {
        let card =
            "获得E.G.O饰品\n返利礼券\n拼点威力+4\n追加的苦\n敌方等级增加\n+2\n锐利IV\n攻击等级+3，体力上限\n+15%";
        assert_eq!(parse_trial_effects(card), [OffenseLevel(3), MaxHpPct(15.0)]);
        for invalid in [
            card.replace("敌方等级增加", "描述"),
            card.replace("+2", "未知"),
            card.replace("追加的苦", "说明追加的苦"),
        ] {
            assert!(parse_trial_effects(&invalid).is_empty());
        }
    }

    #[test]
    fn wrapped_modifier_and_delta_are_each_counted_once() {
        let defense = "追加的苦难\n肉体强化II\n攻击等级+2，防御等级\n+3，体力上限+10%";
        assert_eq!(
            parse_trial_effects(defense),
            [OffenseLevel(2), DefenseLevel(3), MaxHpPct(10.0)]
        );
        let damage = "追加的苦难\n顽强II\n受到的伤害-25%，造成\n的伤害+25%";
        assert_eq!(parse_trial_effects(damage), [DamageTakenPct(-25.0), DamageDealtPct(25.0)]);
        let effects = parse_trial_effects("受到的伤害-7.5%，造成的伤害+7.5%");
        assert_eq!(effects, [DamageTakenPct(-7.5), DamageDealtPct(7.5)]);
        let old: TrialLedger = serde_json::from_str(r#"{"damage_taken_pct":-7}"#).unwrap();
        assert_eq!(old.apply(&effects).damage_taken_pct, -14.5);
        assert_eq!(
            parse_trial_effects("体力上限\n+7.5%"),
            parse_trial_effects("体力上限+7.5%")
        );
        assert!(parse_trial_effects("体力上限\n选择\n+2").is_empty());
        assert!(parse_trial_effects("获得E.G.O饰品\n饰品\n造成\n的伤害+25%").is_empty());
    }

    #[test]
    fn split_hp_labels_keep_percentages_without_borrowing_other_numbers() {
        let growth =
            parse_trial_effects("追加的苦难\n拼点威力+1，攻击等级\n+3，防御等级+3，体力\n上限+72.5%，造成的伤害");
        let armor = parse_trial_effects("追加的苦难\n防御等级+7，体力上\n限+35%，造成的伤害");
        assert_eq!(
            growth,
            [ClashPower(1), OffenseLevel(3), DefenseLevel(3), MaxHpPct(72.5)]
        );
        assert_eq!(armor, [DefenseLevel(7), MaxHpPct(35.0)]);
        assert_eq!(TrialLedger::default().apply(&growth).apply(&armor).max_hp_pct, 107.5);
        assert_eq!(parse_trial_effects("体力上限\n+7.5%"), [MaxHpPct(7.5)]);
        assert_eq!(parse_trial_effects("Max HP +32.5%"), [MaxHpPct(32.5)]);
        for tail in [
            "上限+2",
            "选择\n上限+2%",
            "上限+2/5%",
            "上限+7.5.0%",
            "上限+3e2%",
            "上限35%",
        ] {
            assert!(parse_trial_effects(&format!("追加的苦难\n体力\n{tail}")).is_empty());
        }
        assert!(parse_trial_effects("获得E.G.O饰品\n体力\n上限+35%\n追加的苦难\n选择").is_empty());
    }
}
