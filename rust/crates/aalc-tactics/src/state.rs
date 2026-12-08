use aalc_knowledge::{ActionKind, ClashOutcome, CoinKind, DamageType, Sin, SinPoolSpec};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BattleMode {
    Normal,
    #[default]
    Focused,
    EndlessHighFloor,
    Railway,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinPool {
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

impl From<&SinPoolSpec> for SinPool {
    fn from(spec: &SinPoolSpec) -> Self {
        Self {
            wrath: spec.wrath,
            lust: spec.lust,
            sloth: spec.sloth,
            gluttony: spec.gluttony,
            gloom: spec.gloom,
            pride: spec.pride,
            envy: spec.envy,
        }
    }
}

impl SinPool {
    pub fn can_afford(&self, cost: &Self) -> bool {
        self.wrath >= cost.wrath
            && self.lust >= cost.lust
            && self.sloth >= cost.sloth
            && self.gluttony >= cost.gluttony
            && self.gloom >= cost.gloom
            && self.pride >= cost.pride
            && self.envy >= cost.envy
    }

    pub fn add_pool(&self, other: &Self) -> Self {
        Self {
            wrath: self.wrath.saturating_add(other.wrath),
            lust: self.lust.saturating_add(other.lust),
            sloth: self.sloth.saturating_add(other.sloth),
            gluttony: self.gluttony.saturating_add(other.gluttony),
            gloom: self.gloom.saturating_add(other.gloom),
            pride: self.pride.saturating_add(other.pride),
            envy: self.envy.saturating_add(other.envy),
        }
    }

    pub fn try_spend(&mut self, cost: &Self) -> bool {
        if !self.can_afford(cost) {
            return false;
        }
        self.wrath -= cost.wrath;
        self.lust -= cost.lust;
        self.sloth -= cost.sloth;
        self.gluttony -= cost.gluttony;
        self.gloom -= cost.gloom;
        self.pride -= cost.pride;
        self.envy -= cost.envy;
        true
    }

    pub fn count_for(&self, sin: Sin) -> u16 {
        match sin {
            Sin::Wrath => self.wrath,
            Sin::Lust => self.lust,
            Sin::Sloth => self.sloth,
            Sin::Gluttony => self.gluttony,
            Sin::Gloom => self.gloom,
            Sin::Pride => self.pride,
            Sin::Envy => self.envy,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillOption {
    #[serde(default)]
    pub slot_row: u8,
    pub kind: ActionKind,
    pub sin: Sin,
    #[serde(default = "default_slash")]
    pub damage_type: DamageType,
    #[serde(default)]
    pub clash_estimate: Option<ClashOutcome>,
    #[serde(default = "default_damage")]
    pub expected_damage: f64,
    #[serde(default)]
    pub power_rating: i32,
    #[serde(default = "default_attack_weight")]
    pub attack_weight: u8,
}

fn default_attack_weight() -> u8 {
    1
}

fn default_slash() -> DamageType {
    DamageType::Slash
}

fn default_damage() -> f64 {
    25.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgoOption {
    pub name: String,
    pub sin: Sin,
    #[serde(default)]
    pub cost: SinPool,
    #[serde(default = "default_ego_sanity")]
    pub sanity_cost: i32,
    #[serde(default = "default_dominating")]
    pub clash_estimate: ClashOutcome,
    #[serde(default = "default_ego_damage")]
    pub expected_damage: f64,
    #[serde(default)]
    pub is_healing: bool,
    #[serde(default = "default_attack_weight")]
    pub attack_weight: u8,
}

fn default_ego_sanity() -> i32 {
    20
}

fn default_dominating() -> ClashOutcome {
    ClashOutcome::Dominating
}

fn default_ego_damage() -> f64 {
    55.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllySlot {
    pub slot_id: usize,
    pub sinner_name: String,
    pub speed: i32,
    #[serde(default = "default_full_hp")]
    pub hp_pct: f32,
    #[serde(default)]
    pub sanity: i32,
    #[serde(default)]
    pub is_staggered: bool,
    #[serde(default)]
    pub skills: Vec<SkillOption>,
    #[serde(default)]
    pub defense: Option<SkillOption>,
    #[serde(default)]
    pub egos: Vec<EgoOption>,
}

fn default_full_hp() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemySlot {
    pub slot_id: usize,
    #[serde(default)]
    pub enemy_name: String,
    #[serde(default)]
    pub part_name: String,
    pub speed: i32,
    #[serde(default = "default_full_hp")]
    pub hp_pct: f32,
    #[serde(default = "default_full_hp")]
    pub stagger_distance: f32,
    #[serde(default)]
    pub is_staggered: bool,
    #[serde(default = "default_incoming")]
    pub incoming_damage: f64,
    #[serde(default)]
    pub coin_kind: CoinKind,
    #[serde(default)]
    pub unbreakable_coins: u8,
    #[serde(default)]
    pub target_ally_slot: Option<usize>,
    #[serde(default = "default_weight")]
    pub priority_weight: f64,
    #[serde(default)]
    pub weak_damage_types: Vec<DamageType>,
    #[serde(default)]
    pub resist_damage_types: Vec<DamageType>,
}

fn default_incoming() -> f64 {
    20.0
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattleState {
    #[serde(default = "default_turn")]
    pub turn: u32,
    #[serde(default = "default_turn_u8")]
    pub wave: u8,
    #[serde(default = "default_turn_u8")]
    pub floor: u8,
    #[serde(default)]
    pub mode: BattleMode,
    #[serde(default)]
    pub sin_pool: SinPool,
    pub allies: Vec<AllySlot>,
    pub enemies: Vec<EnemySlot>,
    #[serde(default)]
    pub priority_parts: Vec<String>,
    #[serde(default)]
    pub preserve_sin: SinPool,
    #[serde(default)]
    pub preferred_sins: Vec<Sin>,
    #[serde(default = "default_true")]
    pub use_playbook: bool,
}

fn default_turn() -> u32 {
    1
}

fn default_turn_u8() -> u8 {
    1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedAssignment {
    pub ally_slot_id: usize,
    pub sinner_name: String,
    pub action: ActionKind,
    #[serde(default)]
    pub ego_name: Option<String>,
    pub target_enemy_slot: usize,
    pub sin: Sin,
    pub score: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnPlan {
    pub used_playbook: bool,
    pub fallback_triggered: bool,
    pub total_score: f64,
    pub resonance_bonus: f64,
    pub solve_time_us: u64,
    pub assignments: Vec<PlannedAssignment>,
}
