use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SinPoolSpec {
    #[serde(default)]
    pub wrath: u16,
    #[serde(default)]
    pub lust: u16,
    #[serde(default)]
    pub sloth: u16,
    #[serde(default)]
    pub gluttony: u16,
    #[serde(default)]
    pub gloom: u16,
    #[serde(default)]
    pub pride: u16,
    #[serde(default)]
    pub envy: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackPolicy {
    #[serde(default = "default_min_allies")]
    pub min_alive_allies: usize,
    #[serde(default = "default_min_hp_pct")]
    pub min_avg_hp_pct: f32,
    #[serde(default = "default_min_sanity")]
    pub min_sanity: i32,
}

impl Default for FallbackPolicy {
    fn default() -> Self {
        Self {
            min_alive_allies: default_min_allies(),
            min_avg_hp_pct: default_min_hp_pct(),
            min_sanity: default_min_sanity(),
        }
    }
}

fn default_min_allies() -> usize {
    4
}

fn default_min_hp_pct() -> f32 {
    0.35
}

fn default_min_sanity() -> i32 {
    -25
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnDirective {
    pub turn: u32,
    #[serde(default)]
    pub wave: Option<u8>,
    #[serde(default)]
    pub priority_parts: Vec<String>,
    #[serde(default)]
    pub ego_triggers: Vec<String>,
    #[serde(default)]
    pub preserve_sin: SinPoolSpec,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RailwayPlaybook {
    pub name: String,
    #[serde(default)]
    pub line: u8,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub fallback: FallbackPolicy,
    #[serde(default)]
    pub turns: Vec<TurnDirective>,
}
