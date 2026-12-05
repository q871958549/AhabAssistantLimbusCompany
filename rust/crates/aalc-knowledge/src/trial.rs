use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum TrialEffect {
    CoinPower(i32),
    ClashPower(i32),
    FinalPower(i32),
    BasePower(i32),
    OffenseLevel(i32),
    DefenseLevel(i32),
    MaxHpPct(i32),
    DamageDealtPct(i32),
    DamageTakenPct(i32),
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
    pub max_hp_pct: i32,
    #[serde(default)]
    pub damage_dealt_pct: i32,
    #[serde(default)]
    pub damage_taken_pct: i32,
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

fn extract_first_signed_int(segment: &str) -> Option<i32> {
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
                if let Ok(parsed) = segment[start..idx].parse::<i32>() {
                    return Some(parsed);
                }
            }
            continue;
        }
        idx += 1;
    }
    None
}

pub fn parse_trial_effects(text: &str) -> Vec<TrialEffect> {
    let mut effects = Vec::new();
    for raw_line in text.split(['\n', ';', '；', ',', '，']) {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let val = extract_first_signed_int(line);

        if line.contains("不可破坏") || lower.contains("unbreakable") {
            effects.push(TrialEffect::UnbreakableCoins);
        }
        if line.contains("复活") || lower.contains("revive") {
            effects.push(TrialEffect::Revive);
        }

        if let Some(n) = val {
            if line.contains("硬币威力") || lower.contains("coin power") {
                effects.push(TrialEffect::CoinPower(n));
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
                effects.push(TrialEffect::MaxHpPct(n));
            } else if line.contains("造成伤害") || lower.contains("damage dealt") {
                effects.push(TrialEffect::DamageDealtPct(n));
            } else if line.contains("受到伤害") || lower.contains("damage taken") {
                effects.push(TrialEffect::DamageTakenPct(n));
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
                let stack_penalty = 5.5 * f64::from(next.coin_power.max(0)).powi(2)
                    - 5.5 * f64::from(ledger.coin_power.max(0)).powi(2);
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
            TrialEffect::MaxHpPct(v) if *v > 0 => {
                score += 0.22 * f64::from(*v);
            }
            TrialEffect::DamageDealtPct(v) if *v > 0 => {
                score += 0.35 * f64::from(*v);
            }
            TrialEffect::DamageTakenPct(v) => {
                // Negative = enemies take less damage (+threat); positive = enemies take more damage (beneficial)
                score += -0.18 * f64::from(*v);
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

    score * mult
}
