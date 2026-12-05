use serde::{Deserialize, Serialize};

use crate::types::Archetype;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GiftEntry {
    pub id: i64,
    pub name: String,
    #[serde(default = "default_tier")]
    pub tier: u8,
    #[serde(default = "default_universal")]
    pub archetype: Archetype,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default = "default_price")]
    pub price: u32,
    #[serde(default = "default_true")]
    pub enhanceable: bool,
    #[serde(default)]
    pub clash_power_bonus: f64,
    #[serde(default)]
    pub damage_bonus: f64,
    #[serde(default)]
    pub summary: String,
}

fn default_tier() -> u8 {
    1
}

fn default_universal() -> Archetype {
    Archetype::Universal
}

fn default_price() -> u32 {
    150
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesisRecipe {
    pub id: String,
    pub result_name: String,
    #[serde(default)]
    pub result_id: Option<i64>,
    #[serde(default = "default_four")]
    pub result_tier: u8,
    #[serde(default = "default_universal")]
    pub archetype: Archetype,
    #[serde(default)]
    pub ingredients: Vec<String>,
    #[serde(default = "default_priority")]
    pub priority: u32,
    #[serde(default = "default_min_floor")]
    pub min_floor: u8,
}

fn default_four() -> u8 {
    4
}

fn default_priority() -> u32 {
    50
}

fn default_min_floor() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackMeta {
    pub keyword: String,
    pub display_name: String,
    #[serde(default)]
    pub base_danger: f64,
    #[serde(default)]
    pub lethal_unbreakable: bool,
    #[serde(default = "default_min_floor")]
    pub min_safe_floor: u8,
    #[serde(default = "default_max_floor")]
    pub max_safe_floor: u8,
    #[serde(default)]
    pub notes: String,
}

fn default_max_floor() -> u8 {
    15
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KnowledgeBase {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub gifts: Vec<GiftEntry>,
    #[serde(default)]
    pub recipes: Vec<SynthesisRecipe>,
    #[serde(default)]
    pub dangerous_packs: Vec<PackMeta>,
}

impl KnowledgeBase {
    pub fn from_json_str(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }

    pub fn find_gift(&self, name_or_id: &str) -> Option<&GiftEntry> {
        let trimmed = name_or_id.trim();
        if let Ok(parsed_id) = trimmed.parse::<i64>() {
            if let Some(found) = self.gifts.iter().find(|g| g.id == parsed_id) {
                return Some(found);
            }
        }
        let lower = trimmed.to_ascii_lowercase();
        self.gifts
            .iter()
            .find(|g| g.name.eq_ignore_ascii_case(trimmed) || g.name.to_ascii_lowercase().contains(&lower))
    }

    pub fn recipes_for_archetype(&self, archetype: Archetype) -> Vec<&SynthesisRecipe> {
        let mut matched: Vec<&SynthesisRecipe> = self
            .recipes
            .iter()
            .filter(|r| r.archetype == archetype || r.archetype == Archetype::Universal)
            .collect();
        matched.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.result_name.cmp(&b.result_name)));
        matched
    }

    pub fn pack_meta(&self, pack_name: &str) -> Option<&PackMeta> {
        let lower = pack_name.trim().to_ascii_lowercase();
        if lower.is_empty() || lower == "unknown" || lower == "未知" {
            return None;
        }
        let lower_chars = lower.chars().count();
        self.dangerous_packs.iter().find(|meta| {
            let match_field = |field: &str| {
                field
                    .split(['/', ',', '|', '、'])
                    .map(|tok| tok.trim().to_ascii_lowercase())
                    .filter(|tok| !tok.is_empty())
                    .any(|tok| {
                        lower.contains(&tok) || (lower_chars >= 2 && tok.contains(&lower))
                    })
            };
            match_field(&meta.keyword) || match_field(&meta.display_name)
        })
    }
}
