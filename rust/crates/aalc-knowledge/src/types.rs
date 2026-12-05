use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sin {
    Wrath,
    Lust,
    Sloth,
    Gluttony,
    Gloom,
    Pride,
    Envy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DamageType {
    Slash,
    Pierce,
    Blunt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Archetype {
    Burn,
    Bleed,
    Tremor,
    Rupture,
    Sinking,
    Poise,
    Charge,
    Slash,
    Pierce,
    Blunt,
    Universal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClashOutcome {
    Hopeless,
    Struggling,
    Neutral,
    Favored,
    Dominating,
}

impl ClashOutcome {
    pub fn win_probability(self) -> f64 {
        match self {
            Self::Dominating => 0.92,
            Self::Favored => 0.74,
            Self::Neutral => 0.50,
            Self::Struggling => 0.28,
            Self::Hopeless => 0.08,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dominating => "dominating",
            Self::Favored => "favored",
            Self::Neutral => "neutral",
            Self::Struggling => "struggling",
            Self::Hopeless => "hopeless",
        }
    }

    pub fn from_str_fuzzy(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.contains("占优") || lower.contains("dominating") || lower.contains("优势") {
            return Some(Self::Dominating);
        }
        if lower.contains("有利") || lower.contains("favored") || lower.contains("favoured") {
            return Some(Self::Favored);
        }
        if lower.contains("势均") || lower.contains("均势") || lower.contains("neutral") || lower.contains("均衡") {
            return Some(Self::Neutral);
        }
        if lower.contains("不利") || lower.contains("struggling") {
            return Some(Self::Struggling);
        }
        if lower.contains("惨败") || lower.contains("hopeless") || lower.contains("毫无胜算") {
            return Some(Self::Hopeless);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CoinKind {
    #[default]
    Normal,
    Unbreakable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    Skill1,
    Skill2,
    Skill3,
    Guard,
    Evade,
    Counter,
    Ego,
}

impl ActionKind {
    pub fn is_defense(self) -> bool {
        matches!(self, Self::Guard | Self::Evade | Self::Counter)
    }
}
