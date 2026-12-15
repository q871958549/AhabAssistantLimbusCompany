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

/// An upgraded ingredient keeps its identity. A fragment of a different name never does.
pub fn same_gift(a: &str, b: &str) -> bool {
    let plain = |s: &str| s.trim().trim_end_matches('+').trim_end().to_ascii_lowercase();
    let name = plain(a);
    !name.is_empty() && name == plain(b)
}

impl SynthesisRecipe {
    pub fn needs(&self, gift: &str, owned: &[String]) -> bool {
        self.ingredients.iter().any(|ing| same_gift(ing, gift))
            && !owned.iter().any(|g| same_gift(g, gift) || same_gift(g, &self.result_name))
    }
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
        if trimmed.is_empty() {
            return None;
        }
        if let Some(gift) = self.gifts.iter().find(|g| g.name.eq_ignore_ascii_case(trimmed)) {
            return Some(gift);
        }
        let lower = trimmed.to_ascii_lowercase();
        self.gifts
            .iter()
            .find(|g| g.name.eq_ignore_ascii_case(trimmed) || g.name.to_ascii_lowercase().contains(&lower))
    }

    pub fn recipes_for_archetype(&self, archetype: Archetype) -> Vec<&SynthesisRecipe> {
        self.recipes_for_team(archetype, None)
    }

    pub fn recipes_for_team(&self, primary: Archetype, secondary: Option<Archetype>) -> Vec<&SynthesisRecipe> {
        let mut matched: Vec<&SynthesisRecipe> = self
            .recipes
            .iter()
            .filter(|r| r.archetype == primary || Some(r.archetype) == secondary || r.archetype == Archetype::Universal)
            .collect();
        matched.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.result_name.cmp(&b.result_name)));
        matched
    }

    /// Keep an intermediate only while at least one unfinished recipe still uses it.
    pub fn pending_recipes(
        &self,
        primary: Archetype,
        secondary: Option<Archetype>,
        owned: &[String],
    ) -> Vec<&SynthesisRecipe> {
        let all = self.recipes_for_team(primary, secondary);
        let mut pending: Vec<_> = all.iter().copied().filter(|recipe| {
            !owned.iter().any(|name| same_gift(name, &recipe.result_name))
        }).collect();
        if pending.len() == all.len() {
            return pending;
        }
        // Removing a finished parent can also retire a chain of lower-tier recipes.
        let inputs: Vec<_> = all.iter().flat_map(|r| &r.ingredients).collect();
        loop {
            let before = pending.len();
            let needed: Vec<_> = pending.iter().flat_map(|r| &r.ingredients).collect();
            pending.retain(|r| {
                !inputs.iter().any(|n| same_gift(n, &r.result_name))
                    || needed.iter().any(|n| same_gift(n, &r.result_name))
            });
            if pending.len() == before {
                return pending;
            }
        }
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

#[cfg(test)]
mod recipe_tests {
    use super::*;

    #[test]
    fn distinguishes_components_from_upgrades_and_similar_names() {
        assert!(same_gift("护腕++", "护腕"));
        assert!(!same_gift("追忆吊坠", "追忆"));
        assert!(!same_gift("第一类永动机", "第五类永动机"));
        assert!(!same_gift("++", ""));
    }

    #[test]
    fn stops_at_owned_products_but_keeps_a_shared_intermediate() {
        let kb = KnowledgeBase::from_json_str(
            r#"{"recipes":[
            {"id":"a","result_name":"base","archetype":"charge","ingredients":["component"]},
            {"id":"b","result_name":"middle","archetype":"charge","ingredients":["base"]},
            {"id":"c","result_name":"core","archetype":"charge","ingredients":["middle"]},
            {"id":"d","result_name":"second","archetype":"charge","ingredients":["middle"]}]}"#,
        ).unwrap();
        let pending = |seen: &[String]| kb.pending_recipes(Archetype::Bleed, Some(Archetype::Charge), seen);
        let first = pending(&["core++".into()]);
        assert_eq!(first.len(), 3);
        assert!(first.iter().any(|r| r.result_name == "middle"));
        assert!(pending(&["core".into(), "second".into()]).is_empty());
        assert_eq!(pending(&["middle+".into()]).len(), 2);
    }

    #[test]
    fn matching_a_second_keyword_never_repeats_universal_recipes() {
        let kb = KnowledgeBase::from_json_str(
            r#"{"recipes":[
            {"id":"a","result_name":"common","archetype":"universal"},
            {"id":"b","result_name":"mist","archetype":"bleed"},
            {"id":"c","result_name":"t1","archetype":"charge","ingredients":["bolt"]}]}"#,
        )
        .unwrap();
        let both = kb.recipes_for_team(Archetype::Bleed, Some(Archetype::Charge));
        assert_eq!(both.len(), 3);
        assert_eq!(kb.recipes_for_team(Archetype::Bleed, Some(Archetype::Bleed)).len(), 2);
        let t1 = both.iter().find(|r| r.id == "c").unwrap();
        assert!(t1.needs("bolt", &[]));
        assert!(!t1.needs("bolt", &["T1".into()]));
        assert!(!t1.needs("bolt", &["bolt+".into()]));
    }
}
