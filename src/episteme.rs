//! Episteme - Cognitive Ontology Framework (Refactored)
//!
//! ## Design Philosophy: From Rules to Learning
//!
//! This refactored module replaces static rules with emergent patterns:
//! - Style profiles EMERGE from decisions, not preset archetypes
//! - Heuristics are DISCOVERED via clustering, not manually defined
//! - Confidence is a DISTRIBUTION (Beta), not a point estimate
//! - Matching uses SEMANTIC SIMILARITY, not keyword lists
//!
//! ## Architecture (Three Layers)
//!
//! 1. **Representation Layer** - Everything is a vector in semantic space
//! 2. **Inference Layer** - Bayesian updates, uncertainty as information
//! 3. **Evolution Layer** - Prototype drift, learning as adaptation

use crate::belief::Belief;
use crate::discovery::DiscoveredHeuristic;
use crate::embedding::{cosine_similarity, EmbeddingService};
use crate::meta::{FeedbackCollector, MetaParameters};
use crate::prototype::{CognitivePrototype, MultiPrototype};
use crate::types::{
    ContextSummary, HeuristicInfo,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn default_mid() -> f32 {
    0.5
}

// ============================================================================
// META-HEURISTICS
// ============================================================================

/// A meta-heuristic is a pattern-triggered methodological response.
/// "When I see X, I tend to do Y because Z"
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaHeuristic {
    /// Unique identifier
    pub id: String,

    /// Human-readable name
    pub name: String,

    /// The trigger pattern (what situation activates this heuristic)
    pub trigger: TriggerPattern,

    /// The response pattern (what action/approach is taken)
    pub response: ResponsePattern,

    /// Confidence as Beta distribution (replaces simple f32)
    /// 
    /// This captures both the expected value AND uncertainty.
    /// Beta(7,3) and Beta(70,30) both have mean 0.7 but different certainty.
    #[serde(default)]
    pub confidence: Belief,

    /// Evidence supporting this heuristic (references to decision traces)
    #[serde(default)]
    pub evidence: Vec<String>,

    /// Counter-evidence (cases where this heuristic was not followed or failed)
    #[serde(default)]
    pub counter_evidence: Vec<String>,

    /// When this heuristic was first identified
    pub created_at: DateTime<Utc>,

    /// When this heuristic was last updated
    pub updated_at: DateTime<Utc>,

    /// Embedding for semantic search (trigger prototype)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// Pattern that triggers a heuristic
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerPattern {
    /// Natural language description of the trigger
    pub description: String,

    /// Keywords that may indicate this trigger
    #[serde(default)]
    pub keywords: Vec<String>,

    /// Problem categories this trigger applies to
    #[serde(default)]
    pub categories: Vec<String>,
}

/// Response pattern when a heuristic is triggered
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsePattern {
    /// Natural language description of the response
    pub description: String,

    /// Concrete action steps
    #[serde(default)]
    pub steps: Vec<String>,

    /// The reasoning behind this response
    #[serde(default)]
    pub rationale: Option<String>,
}

impl MetaHeuristic {
    /// Create a new meta-heuristic
    pub fn new(
        name: String,
        trigger_description: String,
        response_description: String,
    ) -> Self {
        let now = Utc::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name,
            trigger: TriggerPattern {
                description: trigger_description,
                keywords: Vec::new(),
                categories: Vec::new(),
            },
            response: ResponsePattern {
                description: response_description,
                steps: Vec::new(),
                rationale: None,
            },
            confidence: Belief::uninformed(), // Start with no information
            evidence: Vec::new(),
            counter_evidence: Vec::new(),
            created_at: now,
            updated_at: now,
            embedding: None,
        }
    }

    /// Get the full text for embedding generation
    pub fn text_for_embedding(&self) -> String {
        format!(
            "When: {} Then: {} Because: {}",
            self.trigger.description,
            self.response.description,
            self.response.rationale.as_deref().unwrap_or("(no rationale)")
        )
    }

    /// Check if we're confident enough to rely on this heuristic
    pub fn is_reliable(&self) -> bool {
        self.confidence.mean() > 0.6 && self.confidence.std_dev() < 0.15
    }

    /// Get match strength against an embedding
    pub fn match_strength(&self, query_embedding: &[f32]) -> f32 {
        if let Some(ref emb) = self.embedding {
            crate::embedding::cosine_similarity(emb, query_embedding)
        } else {
            0.0
        }
    }
}

// ============================================================================
// ANTI-PATTERNS
// ============================================================================

/// An anti-pattern is a recognized problematic tendency to avoid
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AntiPattern {
    /// Unique identifier
    pub id: String,

    /// Name of the anti-pattern
    pub name: String,

    /// Description of the problematic behavior
    pub description: String,

    /// Signals that indicate this anti-pattern is occurring
    #[serde(default)]
    pub detection_signals: Vec<String>,

    /// Suggested correction when detected
    #[serde(default)]
    pub corrections: Vec<String>,

    /// How many times this anti-pattern has been detected
    #[serde(default)]
    pub occurrence_count: u32,

    /// References to decision traces where this occurred
    #[serde(default)]
    pub occurrences: Vec<String>,

    /// When first identified
    pub created_at: DateTime<Utc>,

    /// Embedding for detection
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

impl AntiPattern {
    /// Create a new anti-pattern
    pub fn new(name: String, description: String) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name,
            description,
            detection_signals: Vec::new(),
            corrections: Vec::new(),
            occurrence_count: 0,
            occurrences: Vec::new(),
            created_at: Utc::now(),
            embedding: None,
        }
    }

    /// Get text for embedding
    pub fn text_for_embedding(&self) -> String {
        format!(
            "Anti-pattern: {} - {} Signals: {}",
            self.name,
            self.description,
            self.detection_signals.join(", ")
        )
    }

    /// Record an occurrence
    pub fn record_occurrence(&mut self, trace_id: &str) {
        self.occurrence_count += 1;
        self.occurrences.push(trace_id.to_string());
    }
}

// ============================================================================
// ERROR PATTERNS (Failure → Fix)
// ============================================================================

/// A recurring failure pattern with a suggested fix strategy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorPattern {
    pub id: String,
    pub name: String,
    pub signature: String,
    pub root_cause: String,
    #[serde(default)]
    pub fix_strategies: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub projects: Vec<String>,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(default)]
    pub occurrence_count: usize,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub confidence: Belief,
}

impl ErrorPattern {
    pub fn new(
        signature: String,
        root_cause: String,
        fix_strategy: String,
        embedding: Option<Vec<f32>>,
        project: Option<&str>,
        domain: Option<&str>,
        trace_id: &str,
    ) -> Self {
        let now = Utc::now();
        let mut pattern = Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: signature
                .split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" "),
            signature,
            root_cause,
            fix_strategies: vec![fix_strategy],
            embedding,
            evidence_ids: vec![trace_id.to_string()],
            projects: Vec::new(),
            domains: Vec::new(),
            occurrence_count: 1,
            created_at: now,
            updated_at: now,
            confidence: Belief::weak_prior(0.6),
        };

        if let Some(p) = project {
            pattern.projects.push(p.to_string());
        }
        if let Some(d) = domain {
            pattern.domains.push(d.to_string());
        }

        pattern
    }

    pub fn record_occurrence(
        &mut self,
        trace_id: Option<&str>,
        project: Option<&str>,
        domain: Option<&str>,
        fix_strategy: Option<&str>,
    ) {
        self.occurrence_count += 1;
        if let Some(id) = trace_id {
            if !id.is_empty() {
                self.evidence_ids.push(id.to_string());
            }
        }
        self.confidence.observe_positive();
        if let Some(p) = project {
            if !self.projects.contains(&p.to_string()) {
                self.projects.push(p.to_string());
            }
        }
        if let Some(d) = domain {
            if !self.domains.contains(&d.to_string()) {
                self.domains.push(d.to_string());
            }
        }
        if let Some(fix) = fix_strategy {
            if !self.fix_strategies.iter().any(|s| s == fix) {
                self.fix_strategies.push(fix.to_string());
            }
        }
        self.updated_at = Utc::now();
    }
}

// ============================================================================
// DECISION TRACES
// ============================================================================

/// A decision trace records a single decision for later analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionTrace {
    /// Unique identifier
    pub id: String,

    /// The context in which the decision was made
    pub context: DecisionContext,

    /// The decision that was made
    pub decision: String,

    /// The alternatives that were considered
    #[serde(default)]
    pub alternatives: Vec<String>,

    /// The rationale for the decision
    #[serde(default)]
    pub rationale: Option<String>,

    /// The outcome of the decision (if known)
    #[serde(default)]
    pub outcome: Option<DecisionOutcome>,

    /// When the decision was made
    pub timestamp: DateTime<Utc>,

    /// Project this decision belongs to (if project-specific)
    #[serde(default)]
    pub project_path: Option<String>,

    /// Embedding for semantic search
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// Context in which a decision was made
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionContext {
    /// Type of problem being solved
    pub problem_type: String,

    /// Domain or category
    #[serde(default)]
    pub domain: Option<String>,

    /// Project path (for project-scoped principles)
    #[serde(default)]
    pub project_path: Option<String>,

    /// Constraints that applied
    #[serde(default)]
    pub constraints: Vec<String>,

    /// Available resources/time
    #[serde(default)]
    pub resources: Option<String>,
}

/// Outcome of a decision
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionOutcome {
    /// Was the outcome successful?
    pub success: bool,

    /// Description of the outcome
    pub description: String,

    /// Lessons learned
    #[serde(default)]
    pub lessons: Vec<String>,

    /// When the outcome was recorded
    pub recorded_at: DateTime<Utc>,
}

impl DecisionTrace {
    /// Create a new decision trace
    pub fn new(
        context: DecisionContext,
        decision: String,
        rationale: Option<String>,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            context,
            decision,
            alternatives: Vec::new(),
            rationale,
            outcome: None,
            timestamp: Utc::now(),
            project_path: None,
            embedding: None,
        }
    }

    /// Get text for embedding
    pub fn text_for_embedding(&self) -> String {
        format!(
            "Problem: {} Decision: {} Rationale: {}",
            self.context.problem_type,
            self.decision,
            self.rationale.as_deref().unwrap_or("(none)")
        )
    }

    /// Record the outcome of this decision
    pub fn record_outcome(&mut self, success: bool, description: String, lessons: Vec<String>) {
        self.outcome = Some(DecisionOutcome {
            success,
            description,
            lessons,
            recorded_at: Utc::now(),
        });
    }
}

// ============================================================================
// LEARNING CANDIDATES & PRINCIPLES (Promotion Pipeline)
// ============================================================================

/// Status for a learned rule as it moves through the promotion pipeline
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LearningStatus {
    Candidate,
    Shadow,
    Promoted,
    Rejected,
}

/// Candidate rule discovered from observations (not yet promoted)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningCandidate {
    pub id: String,
    pub name: String,
    pub statement: String,
    pub trigger: String,
    pub response: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub support_count: usize,
    #[serde(default)]
    pub conflict_count: usize,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub conflict_ids: Vec<String>,
    #[serde(default)]
    pub projects: Vec<String>,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(default)]
    pub belief: Belief,
    #[serde(default = "default_learning_status")]
    pub status: LearningStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub shadow_since: Option<DateTime<Utc>>,
    #[serde(default)]
    pub last_promotion_attempt: Option<DateTime<Utc>>,
    #[serde(default)]
    pub conflict_timestamps: Vec<DateTime<Utc>>,
    #[serde(default = "default_max_conflict_records")]
    pub max_conflict_records: usize,
}

fn default_learning_status() -> LearningStatus {
    LearningStatus::Candidate
}

fn default_max_conflict_records() -> usize {
    100
}

impl LearningCandidate {
    pub fn new(statement: String, trigger: String, response: String, embedding: Option<Vec<f32>>) -> Self {
        let now = Utc::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: statement
                .split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" "),
            statement,
            trigger,
            response,
            embedding,
            support_count: 0,
            conflict_count: 0,
            evidence_ids: Vec::new(),
            conflict_ids: Vec::new(),
            projects: Vec::new(),
            domains: Vec::new(),
            belief: Belief::uninformed(),
            status: LearningStatus::Candidate,
            created_at: now,
            updated_at: now,
            shadow_since: None,
            last_promotion_attempt: None,
            conflict_timestamps: Vec::new(),
            max_conflict_records: default_max_conflict_records(),
        }
    }

    pub fn record_evidence(
        &mut self,
        trace_id: &str,
        project: Option<&str>,
        domain: Option<&str>,
        success: bool,
    ) {
        if success {
            self.support_count += 1;
            self.evidence_ids.push(trace_id.to_string());
            self.belief.observe_positive();
        } else {
            self.conflict_count += 1;
            self.conflict_ids.push(trace_id.to_string());
            self.belief.observe_negative();
            self.conflict_timestamps.push(Utc::now());
            if self.conflict_timestamps.len() > self.max_conflict_records {
                self.conflict_timestamps.remove(0);
            }
        }

        if let Some(p) = project {
            if !self.projects.contains(&p.to_string()) {
                self.projects.push(p.to_string());
            }
        }
        if let Some(d) = domain {
            if !self.domains.contains(&d.to_string()) {
                self.domains.push(d.to_string());
            }
        }

        self.updated_at = Utc::now();
    }

    pub fn record_soft_evidence(
        &mut self,
        trace_id: Option<&str>,
        project: Option<&str>,
        domain: Option<&str>,
        weight: f32,
    ) {
        self.support_count += 1;
        if let Some(id) = trace_id {
            if !id.is_empty() {
                self.evidence_ids.push(id.to_string());
            }
        }
        self.belief.observe_positive_weighted(weight.max(0.1));

        if let Some(p) = project {
            if !self.projects.contains(&p.to_string()) {
                self.projects.push(p.to_string());
            }
        }
        if let Some(d) = domain {
            if !self.domains.contains(&d.to_string()) {
                self.domains.push(d.to_string());
            }
        }

        self.updated_at = Utc::now();
    }

    pub fn recent_conflicts(&self, window_days: i64) -> usize {
        let cutoff = Utc::now() - chrono::Duration::days(window_days);
        self.conflict_timestamps
            .iter()
            .filter(|t| **t >= cutoff)
            .count()
    }
}

/// Scope for a promoted principle
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PrincipleScope {
    Global,
    Domain,
    Project,
}

/// A promoted principle (stable, validated)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Principle {
    pub id: String,
    pub statement: String,
    #[serde(default)]
    pub trigger: String,
    #[serde(default)]
    pub response: String,
    pub scope: PrincipleScope,
    #[serde(default)]
    pub projects: Vec<String>,
    #[serde(default)]
    pub domains: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger_embedding: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub enforcement: PrincipleEnforcement,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub belief: Belief,
    #[serde(default)]
    pub source_candidate_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub strike_count: u32,
    #[serde(default)]
    pub last_strike_at: Option<DateTime<Utc>>,
}

/// How strictly a principle is enforced during decision validation
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PrincipleEnforcement {
    Advisory,
    Warn,
    Block,
}

impl Default for PrincipleEnforcement {
    fn default() -> Self {
        PrincipleEnforcement::Advisory
    }
}

/// Promotion policy (guardrails)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionPolicy {
    pub min_support: usize,
    pub min_projects: usize,
    pub min_domains: usize,
    pub min_confidence_lower_bound: f32,
    pub max_recent_conflicts: usize,
    pub recent_conflict_window_days: i64,
    pub min_shadow_days: i64,
    pub min_eval_pass_rate: f32,
    pub max_principle_strikes: u32,
    pub candidate_match_threshold: f32,
    pub principle_match_threshold: f32,
    pub principle_response_threshold: f32,
    pub principle_warn_confidence: f32,
    pub principle_block_confidence: f32,
    pub max_candidates: usize,
}

impl Default for PromotionPolicy {
    fn default() -> Self {
        Self {
            min_support: 5,
            min_projects: 2,
            min_domains: 1,
            min_confidence_lower_bound: 0.55,
            max_recent_conflicts: 1,
            recent_conflict_window_days: 30,
            min_shadow_days: 3,
            min_eval_pass_rate: 0.9,
            max_principle_strikes: 3,
            candidate_match_threshold: 0.6,
            principle_match_threshold: 0.6,
            principle_response_threshold: 0.45,
            principle_warn_confidence: 0.6,
            principle_block_confidence: 0.75,
            max_candidates: 50,
        }
    }
}

/// Promotion log entry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionDecision {
    pub candidate_id: String,
    pub action: String,
    pub reason: String,
    pub timestamp: DateTime<Utc>,
}

// ============================================================================
// STRUCTURED CONTEXT LAYERS
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ContextLayerKind {
    Heuristics,
    Principles,
    AntiPatterns,
    ErrorPatterns,
    LearningCandidates,
    RuntimeContext,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEntry {
    pub id: String,
    pub text: String,
    pub score: f32,
    pub kind: ContextLayerKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextLayer {
    pub kind: ContextLayerKind,
    pub entries: Vec<ContextEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContextBundle {
    pub layers: Vec<ContextLayer>,
}

// ============================================================================
// META PROMOTION POLICY & STATE (Shadow → Active)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaPromotionPolicy {
    pub min_observations: usize,
    pub min_confidence: f32,
    pub min_success_rate: f32,
    pub outcome_window: usize,
    pub cooldown_hours: i64,
    pub max_delta: f32,
}

impl Default for MetaPromotionPolicy {
    fn default() -> Self {
        Self {
            min_observations: 20,
            min_confidence: 0.6,
            min_success_rate: 0.6,
            outcome_window: 20,
            cooldown_hours: 24,
            max_delta: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaPromotionState {
    #[serde(default)]
    pub recent_outcomes: Vec<(DateTime<Utc>, bool)>,
    #[serde(default)]
    pub last_promotion_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub frozen_until: Option<DateTime<Utc>>,
    #[serde(default)]
    pub total_promotions: usize,
}

impl Default for MetaPromotionState {
    fn default() -> Self {
        Self {
            recent_outcomes: Vec::new(),
            last_promotion_at: None,
            frozen_until: None,
            total_promotions: 0,
        }
    }
}

// ============================================================================
// INFLUENCE (思想来源)
// ============================================================================

/// An influence represents a source of methodological ideas
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Influence {
    /// Unique identifier
    pub id: String,

    /// Name of the influence (person, book, framework, etc.)
    pub name: String,

    /// Type of influence
    pub influence_type: InfluenceType,

    /// Specific aspects adopted from this influence
    #[serde(default)]
    pub adopted_aspects: Vec<String>,

    /// How strongly this influence affects the style (0.0 - 1.0)
    #[serde(default = "default_mid")]
    pub strength: f32,

    /// Notes about this influence
    #[serde(default)]
    pub notes: Option<String>,
}

/// Types of influences
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum InfluenceType {
    /// A person (mentor, author, etc.)
    Person,
    /// A book or paper
    Publication,
    /// A programming paradigm or philosophy
    Philosophy,
    /// A framework or methodology
    Framework,
    /// Personal experience
    Experience,
    /// Other
    Other,
}

impl Influence {
    /// Create a new influence
    pub fn new(name: String, influence_type: InfluenceType) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name,
            influence_type,
            adopted_aspects: Vec::new(),
            strength: 0.5,
            notes: None,
        }
    }
}

// ============================================================================
// EPISTEME (顶层容器)
// ============================================================================

/// The complete epistemic profile - the "soul" of thinking methodology
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episteme {
    /// Version of the episteme format
    #[serde(default = "default_episteme_version")]
    pub version: String,

    /// When this episteme was created
    pub created_at: DateTime<Utc>,

    /// When this episteme was last updated
    pub updated_at: DateTime<Utc>,

    /// Cognitive prototype - the LEARNED style from decisions
    /// This replaces hard-coded archetypes with emergent patterns
    #[serde(default)]
    pub cognitive_prototype: CognitivePrototype,

    /// Multi-domain prototypes for domain-specific styles
    #[serde(default)]
    pub domain_prototypes: MultiPrototype,

    /// Meta-heuristics (pattern-response pairs)
    #[serde(default)]
    pub meta_heuristics: Vec<MetaHeuristic>,

    /// Anti-patterns to avoid
    #[serde(default)]
    pub anti_patterns: Vec<AntiPattern>,

    /// Decision traces for abductive inference
    #[serde(default)]
    pub decision_traces: Vec<DecisionTrace>,

    /// Influences that shape the methodology
    #[serde(default)]
    pub influences: Vec<Influence>,

    /// Core beliefs/axioms about good practice
    #[serde(default)]
    pub core_beliefs: Vec<CoreBelief>,

    /// Output verbosity preference
    #[serde(default)]
    pub output_verbosity: OutputVerbosity,

    /// Meta-learning parameters (ACTIVE)
    /// Used for inference and decision-making
    #[serde(default)]
    pub meta_parameters: MetaParameters,
    
    /// Meta-learning parameters (SHADOW)
    /// Updated from feedback, promoted into active after validation
    #[serde(default)]
    pub meta_shadow: MetaParameters,
    
    /// Meta promotion policy and state (guardrails)
    #[serde(default)]
    pub meta_promotion_policy: MetaPromotionPolicy,
    #[serde(default)]
    pub meta_promotion_state: MetaPromotionState,
    
    /// Feedback collector for implicit/explicit feedback
    #[serde(default)]
    pub feedback_collector: FeedbackCollector,

    /// Learning candidates (shadow rules)
    #[serde(default)]
    pub learning_candidates: Vec<LearningCandidate>,
    
    /// Promoted principles (stable rules)
    #[serde(default)]
    pub principles: Vec<Principle>,
    
    /// Learned error patterns with fixes (failure → correction)
    #[serde(default)]
    pub error_patterns: Vec<ErrorPattern>,
    
    /// Promotion policy and log
    #[serde(default)]
    pub promotion_policy: PromotionPolicy,
    #[serde(default)]
    pub promotion_log: Vec<PromotionDecision>,

    /// Additional metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Output verbosity level
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OutputVerbosity {
    /// Only return structured data
    Silent,
    /// One-line summary
    Minimal,
    /// Default level
    #[default]
    Normal,
    /// Detailed explanations
    Verbose,
}

fn default_episteme_version() -> String {
    "1.0".to_string()
}

/// A core belief or axiom about good practice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreBelief {
    /// Unique identifier
    pub id: String,

    /// The belief statement
    pub statement: String,

    /// Confidence as Beta distribution
    #[serde(default)]
    pub confidence: Belief,

    /// Evidence supporting this belief
    #[serde(default)]
    pub evidence: Vec<String>,

    /// Counter-evidence against this belief
    #[serde(default)]
    pub counter_evidence: Vec<String>,

    /// When this belief was formed
    pub created_at: DateTime<Utc>,

    /// When this belief was last examined/updated
    pub updated_at: DateTime<Utc>,

    /// Embedding for semantic search
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

impl CoreBelief {
    /// Create a new core belief
    pub fn new(statement: String, initial_confidence: f32) -> Self {
        let now = Utc::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            statement,
            confidence: Belief::weak_prior(initial_confidence),
            evidence: Vec::new(),
            counter_evidence: Vec::new(),
            created_at: now,
            updated_at: now,
            embedding: None,
        }
    }

    /// Add evidence for this belief
    pub fn add_evidence(&mut self, evidence: String) {
        self.evidence.push(evidence);
        self.confidence.observe_positive();
        self.updated_at = Utc::now();
    }

    /// Add counter-evidence against this belief
    pub fn add_counter_evidence(&mut self, evidence: String) {
        self.counter_evidence.push(evidence);
        self.confidence.observe_negative();
        self.updated_at = Utc::now();
    }

}

impl Episteme {
    /// Create a new empty episteme
    pub fn new() -> Self {
        let now = Utc::now();
        Self {
            version: default_episteme_version(),
            created_at: now,
            updated_at: now,
            cognitive_prototype: CognitivePrototype::new(),
            domain_prototypes: MultiPrototype::new(),
            meta_heuristics: Vec::new(),
            anti_patterns: Vec::new(),
            decision_traces: Vec::new(),
            influences: Vec::new(),
            core_beliefs: Vec::new(),
            output_verbosity: OutputVerbosity::default(),
            meta_parameters: MetaParameters::new(),
            meta_shadow: MetaParameters::new(),
            meta_promotion_policy: MetaPromotionPolicy::default(),
            meta_promotion_state: MetaPromotionState::default(),
            feedback_collector: FeedbackCollector::new(),
            learning_candidates: Vec::new(),
            principles: Vec::new(),
            error_patterns: Vec::new(),
            promotion_policy: PromotionPolicy::default(),
            promotion_log: Vec::new(),
            metadata: HashMap::new(),
        }
    }
    
    /// Process any pending feedback
    pub fn process_feedback(&mut self) {
        self.feedback_collector.process(&mut self.meta_shadow);
        self.try_promote_meta();
    }

    // =====================================================================
    // META PROMOTION (Shadow → Active)
    // =====================================================================

    /// Record an outcome signal for meta-promotion health checks
    pub fn record_meta_outcome(&mut self, success: bool) {
        let now = Utc::now();
        self.meta_promotion_state
            .recent_outcomes
            .push((now, success));
        let window = self.meta_promotion_policy.outcome_window;
        if self.meta_promotion_state.recent_outcomes.len() > window {
            let excess = self.meta_promotion_state.recent_outcomes.len() - window;
            self.meta_promotion_state.recent_outcomes.drain(0..excess);
        }
    }

    /// Observe semantic match feedback into shadow meta parameters
    pub fn observe_semantic_match(&mut self, similarity: f32, was_correct: bool, context: Option<&str>) {
        self.meta_shadow
            .observe_semantic_match(similarity, was_correct, context);
        self.try_promote_meta();
    }

    /// If shadow meta is empty, bootstrap from active (for backward compatibility)
    pub fn ensure_shadow_initialized(&mut self) {
        let shadow_empty = self.meta_shadow.semantic_match_threshold.observations.is_empty()
            && self.meta_shadow.high_similarity_threshold.observations.is_empty()
            && self.meta_shadow.anomaly_threshold.observations.is_empty()
            && self.meta_shadow.prototype_anomaly_sigma.observations.is_empty();
        if shadow_empty {
            self.meta_shadow = self.meta_parameters.clone();
        }
    }

    fn meta_success_rate(&self) -> f32 {
        let outcomes = &self.meta_promotion_state.recent_outcomes;
        if outcomes.is_empty() {
            return 1.0;
        }
        let success = outcomes.iter().filter(|(_, s)| *s).count();
        success as f32 / outcomes.len() as f32
    }

    /// Promote shadow meta-parameters into active if guardrails allow
    pub fn try_promote_meta(&mut self) {
        let now = Utc::now();
        if let Some(until) = self.meta_promotion_state.frozen_until {
            if now < until {
                return;
            }
        }

        if let Some(last) = self.meta_promotion_state.last_promotion_at {
            let elapsed = now - last;
            if elapsed < chrono::Duration::hours(self.meta_promotion_policy.cooldown_hours) {
                return;
            }
        }

        if self.meta_success_rate() < self.meta_promotion_policy.min_success_rate {
            return;
        }

        let mut promoted_any = false;

        // Helper to promote a single threshold with guardrails
        let promote_threshold = |active: &mut crate::meta::AdaptiveThreshold,
                                 shadow: &crate::meta::AdaptiveThreshold,
                                 policy: &MetaPromotionPolicy|
         -> bool {
            let observations = shadow.observations.len();
            if observations < policy.min_observations {
                return false;
            }
            if shadow.confidence() < policy.min_confidence {
                return false;
            }
            let current = active.threshold();
            let target = shadow.threshold();
            let delta = (target - current).clamp(-policy.max_delta, policy.max_delta);
            if delta.abs() < 0.0001 {
                return false;
            }
            active.retarget_mean(current + delta);
            true
        };

        promoted_any |= promote_threshold(
            &mut self.meta_parameters.semantic_match_threshold,
            &self.meta_shadow.semantic_match_threshold,
            &self.meta_promotion_policy,
        );
        promoted_any |= promote_threshold(
            &mut self.meta_parameters.high_similarity_threshold,
            &self.meta_shadow.high_similarity_threshold,
            &self.meta_promotion_policy,
        );
        promoted_any |= promote_threshold(
            &mut self.meta_parameters.anomaly_threshold,
            &self.meta_shadow.anomaly_threshold,
            &self.meta_promotion_policy,
        );
        promoted_any |= promote_threshold(
            &mut self.meta_parameters.prototype_anomaly_sigma,
            &self.meta_shadow.prototype_anomaly_sigma,
            &self.meta_promotion_policy,
        );

        // Context thresholds
        let contexts: Vec<String> = self.meta_shadow.context_thresholds.keys().cloned().collect();
        for key in contexts {
            let shadow = match self.meta_shadow.context_thresholds.get(&key) {
                Some(t) => t,
                None => continue,
            };
            let active = self
                .meta_parameters
                .context_thresholds
                .entry(key.clone())
                .or_insert_with(|| crate::meta::AdaptiveThreshold::uninformed(&key, shadow.threshold()));
            if promote_threshold(active, shadow, &self.meta_promotion_policy) {
                promoted_any = true;
            }
        }

        if promoted_any {
            self.meta_promotion_state.last_promotion_at = Some(now);
            self.meta_promotion_state.total_promotions += 1;
        }
    }

    // =====================================================================
    // LEARNING → PRINCIPLE PROMOTION PIPELINE
    // =====================================================================

    /// Update candidates/principles from a decision trace with outcome
    pub fn update_learning_from_trace(&mut self, trace: &DecisionTrace) {
        let Some(outcome) = &trace.outcome else { return; };
        let Some(embedding) = &trace.embedding else { return; };

        let project = trace.project_path.as_deref().unwrap_or("global");
        let domain = trace
            .context
            .domain
            .as_deref()
            .unwrap_or(trace.context.problem_type.as_str());
        let success = outcome.success;

        // Update candidate (or create new)
        let threshold = self.promotion_policy.candidate_match_threshold;
        if let Some(idx) = self.match_candidate_index(embedding, threshold) {
            let candidate = &mut self.learning_candidates[idx];
            candidate.record_evidence(&trace.id, Some(project), Some(domain), success);
        } else if success {
            let trigger = format!("When solving {}", trace.context.problem_type);
            let response = trace.decision.clone();
            let statement = if let Some(r) = trace.rationale.as_ref() {
                format!("{} → {} (because {})", trigger, response, r)
            } else {
                format!("{} → {}", trigger, response)
            };
            let mut candidate = LearningCandidate::new(
                statement,
                trigger,
                response,
                Some(embedding.clone()),
            );
            candidate.record_evidence(&trace.id, Some(project), Some(domain), success);
            self.learning_candidates.push(candidate);
            self.enforce_candidate_cap();
        }

        // Update principles (evidence + possible demotion)
        self.apply_principle_feedback(trace, embedding, success);

        // Attempt promotion
        self.try_promote_candidates();
    }

    /// Apply an outcome to a decision trace and update learning signals.
    ///
    /// Returns a snapshot of the updated trace if found.
    pub fn apply_outcome_to_trace(
        &mut self,
        trace_id: &str,
        success: bool,
        description: String,
        lessons: Vec<String>,
    ) -> Option<DecisionTrace> {
        self.ensure_shadow_initialized();

        // Find and update the trace
        let trace = self
            .decision_traces
            .iter_mut()
            .find(|t| t.id == trace_id)?;

        if trace.embedding.is_none() {
            if let Ok(embedding) = EmbeddingService::embed(&trace.text_for_embedding()) {
                trace.embedding = Some(embedding);
            }
        }

        trace.record_outcome(success, description.clone(), lessons.clone());
        let trace_snapshot = trace.clone();

        // Observe prototype anomaly sigma from outcomes
        if let Some(ref decision_embedding) = trace_snapshot.embedding {
            if let Some(sigma_ratio) = self.deviation_sigma(
                decision_embedding,
                trace_snapshot.context.domain.as_deref(),
            ) {
                self.observe_prototype_anomaly(sigma_ratio, !success, Some("outcome"));
            }

            // Feed anomaly threshold learning: failure validates anomaly detection
            if let Some(anomaly) = self.detect_anomaly(
                decision_embedding,
                trace_snapshot.context.domain.as_deref(),
            ) {
                self.meta_shadow.observe_anomaly(anomaly.severity, !success, Some("outcome_validation"));
                self.try_promote_meta();
            }
        }

        // Update heuristic confidence using semantic similarity
        let mut semantic_feedback: Vec<(f32, bool)> = Vec::new();
        if let Some(ref decision_embedding) = trace_snapshot.embedding {
            let match_threshold = self.meta_parameters.semantic_match_threshold.threshold();
            for heuristic in &mut self.meta_heuristics {
                let trigger_embedding = if let Some(ref emb) = heuristic.embedding {
                    emb.clone()
                } else {
                    match EmbeddingService::embed(&heuristic.trigger.description) {
                        Ok(emb) => {
                            heuristic.embedding = Some(emb.clone());
                            emb
                        }
                        Err(_) => continue,
                    }
                };
                let similarity = cosine_similarity(decision_embedding, &trigger_embedding);
                if similarity > match_threshold {
                    if success {
                        heuristic
                            .evidence
                            .push(format!("{}[{:.2}]", trace_id, similarity));
                        heuristic.confidence = heuristic.confidence.with_positive(similarity);
                        semantic_feedback.push((similarity, true));
                    } else {
                        heuristic
                            .counter_evidence
                            .push(format!("{}[{:.2}]", trace_id, similarity));
                        heuristic.confidence = heuristic.confidence.with_negative(similarity);
                        semantic_feedback.push((similarity, false));
                    }
                    heuristic.updated_at = Utc::now();
                }
            }
        }

        // Update core belief confidence using semantic similarity
        if let Some(ref decision_embedding) = trace_snapshot.embedding {
            let match_threshold = self.meta_parameters.semantic_match_threshold.threshold();
            for belief in &mut self.core_beliefs {
                let belief_embedding = if let Some(ref emb) = belief.embedding {
                    emb.clone()
                } else {
                    match EmbeddingService::embed(&belief.statement) {
                        Ok(emb) => {
                            belief.embedding = Some(emb.clone());
                            emb
                        }
                        Err(_) => continue,
                    }
                };
                let similarity = cosine_similarity(decision_embedding, &belief_embedding);
                if similarity > match_threshold {
                    let evidence_text = format!("{}[{:.2}]", trace_id, similarity);
                    if success {
                        belief.add_evidence(evidence_text);
                    } else {
                        belief.add_counter_evidence(evidence_text);
                    }
                }
            }
        }

        for (similarity, was_correct) in semantic_feedback {
            self.observe_semantic_match(similarity, was_correct, Some("outcome"));
        }

        // Update learning candidates/principles from this trace
        self.update_learning_from_trace(&trace_snapshot);

        // Auto-generate error patterns from failures
        if !success {
            let root_cause = lessons
                .first()
                .cloned()
                .unwrap_or_else(|| description.clone());
            let fix_strategy = if lessons.is_empty() {
                format!("Add guardrails for: {}", root_cause)
            } else {
                lessons.join("; ")
            };
            let signature = format!("{}: {}", trace_snapshot.context.problem_type, root_cause);
            let embedding = EmbeddingService::embed(&format!(
                "{} | {}",
                signature, fix_strategy
            ))
            .ok();

            let pattern = ErrorPattern::new(
                signature,
                root_cause,
                fix_strategy,
                embedding,
                trace_snapshot.project_path.as_deref(),
                trace_snapshot.context.domain.as_deref(),
                &trace_snapshot.id,
            );

            let threshold = self.meta_parameters.high_similarity_threshold.threshold();
            let idx = self.record_error_pattern(pattern, threshold);
            if idx < self.error_patterns.len() {
                let pattern_ref = self.error_patterns[idx].clone();
                self.reinforce_fix_candidate_from_pattern(&pattern_ref);
            }
        }

        // Auto-generate anti-pattern from repeated failures
        if !success {
            if let Some(ref emb) = trace_snapshot.embedding {
                let ap_threshold = self.meta_parameters.high_similarity_threshold.threshold();
                let matches_existing = self.anti_patterns.iter().any(|ap| {
                    ap.embedding
                        .as_ref()
                        .map(|ae| cosine_similarity(emb, ae) > ap_threshold)
                        .unwrap_or(false)
                });

                // Count similar past failures
                let similar_failures = self
                    .decision_traces
                    .iter()
                    .filter(|t| {
                        t.outcome
                            .as_ref()
                            .map(|o| !o.success)
                            .unwrap_or(false)
                    })
                    .filter(|t| {
                        t.embedding
                            .as_ref()
                            .map(|e| cosine_similarity(e, emb) > ap_threshold)
                            .unwrap_or(false)
                    })
                    .count();

                if !matches_existing && similar_failures >= 2 {
                    let mut ap = AntiPattern::new(
                        format!(
                            "Repeated failure: {}",
                            trace_snapshot.context.problem_type
                        ),
                        description.clone(),
                    );
                    ap.detection_signals
                        .push(trace_snapshot.context.problem_type.clone());
                    ap.corrections.extend(lessons.iter().cloned());
                    ap.embedding =
                        EmbeddingService::embed(&ap.text_for_embedding()).ok();
                    self.anti_patterns.push(ap);
                }
            }
        }

        // Record outcome signal for meta promotion guardrails
        self.record_meta_outcome(success);

        // Batch-process any accumulated feedback from this outcome cycle
        self.process_feedback();

        // Merge similar heuristics if count exceeds max
        if self.meta_heuristics.len() > crate::config::discovery_max_heuristics() {
            self.merge_similar_heuristics();
        }

        Some(trace_snapshot)
    }

    fn match_candidate_index(&self, embedding: &[f32], threshold: f32) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, candidate) in self.learning_candidates.iter().enumerate() {
            let Some(ref c_emb) = candidate.embedding else { continue; };
            let sim = cosine_similarity(c_emb, embedding);
            if sim >= threshold {
                match best {
                    Some((_, best_sim)) if best_sim >= sim => {}
                    _ => best = Some((idx, sim)),
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn match_error_pattern_index(&self, embedding: &[f32], threshold: f32) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, pattern) in self.error_patterns.iter().enumerate() {
            let Some(ref p_emb) = pattern.embedding else { continue; };
            let sim = cosine_similarity(p_emb, embedding);
            if sim >= threshold {
                match best {
                    Some((_, best_sim)) if best_sim >= sim => {}
                    _ => best = Some((idx, sim)),
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    pub fn record_error_pattern(&mut self, pattern: ErrorPattern, threshold: f32) -> usize {
        if let Some(ref emb) = pattern.embedding {
            if let Some(idx) = self.match_error_pattern_index(emb, threshold) {
                if idx < self.error_patterns.len() {
                    let existing = &mut self.error_patterns[idx];
                    existing.record_occurrence(
                        pattern.evidence_ids.first().map(|s| s.as_str()),
                        pattern.projects.first().map(|s| s.as_str()),
                        pattern.domains.first().map(|s| s.as_str()),
                        pattern.fix_strategies.first().map(|s| s.as_str()),
                    );
                    return idx;
                }
            }
        }

        self.error_patterns.push(pattern);
        self.error_patterns.len().saturating_sub(1)
    }

    pub fn reinforce_fix_candidate_from_pattern(&mut self, pattern: &ErrorPattern) {
        let Some(fix) = pattern.fix_strategies.first() else {
            return;
        };

        let trigger = pattern.signature.clone();
        let response = fix.clone();
        let statement = format!("When {} then {}", trigger, response);
        let candidate_text = format!("{} -> {}", trigger, response);
        let embedding = EmbeddingService::embed(&candidate_text)
            .ok()
            .or_else(|| pattern.embedding.clone());
        let embedding_for_principles = embedding.clone();

        let threshold = self.promotion_policy.candidate_match_threshold;
        if let Some(ref emb) = embedding {
            if let Some(idx) = self.match_candidate_index(emb, threshold) {
                if idx < self.learning_candidates.len() {
                    let candidate = &mut self.learning_candidates[idx];
                    candidate.record_soft_evidence(
                        pattern.evidence_ids.first().map(|s| s.as_str()),
                        pattern.projects.first().map(|s| s.as_str()),
                        pattern.domains.first().map(|s| s.as_str()),
                        0.5,
                    );
                    self.reinforce_principles_from_fix(emb, pattern);
                    return;
                }
            }
        }

        let mut candidate = LearningCandidate::new(statement, trigger, response, embedding);
        candidate.record_soft_evidence(
            pattern.evidence_ids.first().map(|s| s.as_str()),
            pattern.projects.first().map(|s| s.as_str()),
            pattern.domains.first().map(|s| s.as_str()),
            0.5,
        );
        self.learning_candidates.push(candidate);
        self.enforce_candidate_cap();
        self.try_promote_candidates();

        if let Some(ref emb) = embedding_for_principles {
            self.reinforce_principles_from_fix(emb, pattern);
        }
    }

    fn reinforce_principles_from_fix(&mut self, embedding: &[f32], pattern: &ErrorPattern) {
        let p_threshold = self.promotion_policy.principle_match_threshold;
        for principle in &mut self.principles {
            let Some(ref p_emb) = principle.embedding else { continue; };
            let sim = cosine_similarity(p_emb, embedding);
            if sim >= p_threshold {
                principle.belief.observe_positive_weighted(0.3);
                if let Some(id) = pattern.evidence_ids.first() {
                    principle.evidence_ids.push(id.clone());
                }
                principle.updated_at = Utc::now();
            }
        }
    }

    /// Observe prototype anomaly feedback into shadow meta parameters
    pub fn observe_prototype_anomaly(&mut self, sigma_ratio: f32, was_anomaly: bool, context: Option<&str>) {
        self.meta_shadow
            .observe_prototype_anomaly(sigma_ratio, was_anomaly, context);
        self.try_promote_meta();
    }

    /// Compute deviation in sigma units from the prototype
    pub fn deviation_sigma(
        &self,
        decision_embedding: &[f32],
        domain: Option<&str>,
    ) -> Option<f32> {
        if let Some(d) = domain {
            self.domain_prototypes.deviation_sigma(d, decision_embedding)
        } else {
            self.cognitive_prototype.deviation_sigma(decision_embedding)
        }
    }

    /// Build structured context layers for a query
    pub fn build_context_bundle(
        &self,
        query_embedding: &[f32],
        context: &DecisionContext,
        max_per_layer: usize,
    ) -> ContextBundle {
        let mut layers: Vec<ContextLayer> = Vec::new();

        // Heuristics layer
        let heuristic_threshold = self.meta_parameters.semantic_match_threshold.threshold();
        let mut heuristics: Vec<ContextEntry> = self
            .meta_heuristics
            .iter()
            .filter_map(|h| {
                h.embedding.as_ref().map(|emb| {
                    let sim = cosine_similarity(emb, query_embedding);
                    (h, sim)
                })
            })
            .filter(|(_, sim)| *sim >= heuristic_threshold)
            .map(|(h, sim)| ContextEntry {
                id: h.name.clone(),
                text: format!("{} → {}", h.trigger.description, h.response.description),
                score: sim,
                kind: ContextLayerKind::Heuristics,
            })
            .collect();
        heuristics.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        heuristics.truncate(max_per_layer);
        layers.push(ContextLayer {
            kind: ContextLayerKind::Heuristics,
            entries: heuristics,
        });

        // Principles layer
        let principle_threshold = self.promotion_policy.principle_match_threshold;
        let mut principles: Vec<ContextEntry> = self
            .principles
            .iter()
            .filter(|p| match p.scope {
                PrincipleScope::Global => true,
                PrincipleScope::Domain => context
                    .domain
                    .as_ref()
                    .map(|d| p.domains.contains(d))
                    .unwrap_or(false),
                PrincipleScope::Project => context
                    .project_path
                    .as_ref()
                    .map(|p_path| p.projects.contains(p_path))
                    .unwrap_or(false),
            })
            .filter_map(|p| {
                p.embedding.as_ref().map(|emb| {
                    let sim = cosine_similarity(emb, query_embedding);
                    (p, sim)
                })
            })
            .filter(|(_, sim)| *sim >= principle_threshold)
            .map(|(p, sim)| ContextEntry {
                id: p.id.clone(),
                text: p.statement.clone(),
                score: sim,
                kind: ContextLayerKind::Principles,
            })
            .collect();
        principles.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        principles.truncate(max_per_layer);
        layers.push(ContextLayer {
            kind: ContextLayerKind::Principles,
            entries: principles,
        });

        // Anti-patterns layer
        let anomaly_threshold = self.meta_parameters.anomaly_threshold.threshold();
        let mut anti_patterns: Vec<ContextEntry> = self
            .anti_patterns
            .iter()
            .filter_map(|ap| {
                ap.embedding.as_ref().map(|emb| {
                    let sim = cosine_similarity(emb, query_embedding);
                    (ap, sim)
                })
            })
            .filter(|(_, sim)| *sim >= anomaly_threshold)
            .map(|(ap, sim)| ContextEntry {
                id: ap.name.clone(),
                text: ap.description.clone(),
                score: sim,
                kind: ContextLayerKind::AntiPatterns,
            })
            .collect();
        anti_patterns.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        anti_patterns.truncate(max_per_layer);
        layers.push(ContextLayer {
            kind: ContextLayerKind::AntiPatterns,
            entries: anti_patterns,
        });

        // Error patterns layer
        let mut error_patterns: Vec<ContextEntry> = self
            .error_patterns
            .iter()
            .filter_map(|p| {
                p.embedding.as_ref().map(|emb| {
                    let sim = cosine_similarity(emb, query_embedding);
                    (p, sim)
                })
            })
            .filter(|(_, sim)| *sim >= anomaly_threshold)
            .map(|(p, sim)| ContextEntry {
                id: p.id.clone(),
                text: format!("{} | fix: {}", p.signature, p.fix_strategies.join("; ")),
                score: sim,
                kind: ContextLayerKind::ErrorPatterns,
            })
            .collect();
        error_patterns.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        error_patterns.truncate(max_per_layer);
        layers.push(ContextLayer {
            kind: ContextLayerKind::ErrorPatterns,
            entries: error_patterns,
        });

        // Learning candidates (shadow) layer
        let candidate_threshold = self.promotion_policy.candidate_match_threshold;
        let mut candidates: Vec<ContextEntry> = self
            .learning_candidates
            .iter()
            .filter(|c| c.status == LearningStatus::Shadow || c.status == LearningStatus::Candidate)
            .filter_map(|c| {
                c.embedding.as_ref().map(|emb| {
                    let sim = cosine_similarity(emb, query_embedding);
                    (c, sim)
                })
            })
            .filter(|(_, sim)| *sim >= candidate_threshold)
            .map(|(c, sim)| ContextEntry {
                id: c.id.clone(),
                text: c.statement.clone(),
                score: sim,
                kind: ContextLayerKind::LearningCandidates,
            })
            .collect();
        candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        candidates.truncate(max_per_layer);
        layers.push(ContextLayer {
            kind: ContextLayerKind::LearningCandidates,
            entries: candidates,
        });

        // Runtime context layer (always included)
        let mut runtime_entries = Vec::new();
        runtime_entries.push(ContextEntry {
            id: "problem_type".to_string(),
            text: format!("problem_type: {}", context.problem_type),
            score: 1.0,
            kind: ContextLayerKind::RuntimeContext,
        });
        if let Some(ref domain) = context.domain {
            runtime_entries.push(ContextEntry {
                id: "domain".to_string(),
                text: format!("domain: {}", domain),
                score: 1.0,
                kind: ContextLayerKind::RuntimeContext,
            });
        }
        if let Some(ref project_path) = context.project_path {
            runtime_entries.push(ContextEntry {
                id: "project_path".to_string(),
                text: format!("project_path: {}", project_path),
                score: 1.0,
                kind: ContextLayerKind::RuntimeContext,
            });
        }
        for constraint in &context.constraints {
            runtime_entries.push(ContextEntry {
                id: "constraint".to_string(),
                text: format!("constraint: {}", constraint),
                score: 1.0,
                kind: ContextLayerKind::RuntimeContext,
            });
        }
        if let Some(ref resources) = context.resources {
            runtime_entries.push(ContextEntry {
                id: "resources".to_string(),
                text: format!("resources: {}", resources),
                score: 1.0,
                kind: ContextLayerKind::RuntimeContext,
            });
        }
        layers.push(ContextLayer {
            kind: ContextLayerKind::RuntimeContext,
            entries: runtime_entries,
        });

        ContextBundle { layers }
    }

    /// Inject discovered heuristics as learning candidates (shared logic for extract_patterns).
    /// Returns the number of newly added candidates.
    pub fn inject_discovered_heuristics(&mut self, discovered: &[DiscoveredHeuristic]) -> usize {
        let dedup_threshold = self.meta_parameters.high_similarity_threshold.sample();
        let mut added = 0;

        for h in discovered {
            let mut matched = false;
            for candidate in &mut self.learning_candidates {
                if let Some(ref c_emb) = candidate.embedding {
                    let sim = cosine_similarity(&h.trigger_prototype, c_emb);
                    if sim >= dedup_threshold {
                        candidate.support_count += h.evidence_count;
                        candidate
                            .belief
                            .observe_positive_weighted(h.evidence_count as f32);
                        matched = true;
                        break;
                    }
                }
            }

            if !matched {
                let trigger = h
                    .example_triggers
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "pattern".to_string());
                let response = h.response_pattern.clone();
                let statement = format!("When {} → {}", trigger, response);
                let mut candidate = LearningCandidate::new(
                    statement,
                    trigger,
                    response,
                    Some(h.trigger_prototype.clone()),
                );
                candidate.support_count = h.evidence_count;
                candidate
                    .belief
                    .observe_positive_weighted(h.evidence_count as f32);
                self.learning_candidates.push(candidate);
                added += 1;
            }
        }

        self.enforce_candidate_cap();
        self.try_promote_candidates();
        added
    }

    pub fn enforce_candidate_cap(&mut self) {
        let max = self.promotion_policy.max_candidates;
        if self.learning_candidates.len() <= max {
            return;
        }
        self.learning_candidates.sort_by(|a, b| {
            b.belief
                .mean()
                .partial_cmp(&a.belief.mean())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.learning_candidates.truncate(max);
    }

    fn apply_principle_feedback(&mut self, trace: &DecisionTrace, embedding: &[f32], success: bool) {
        let threshold = self.promotion_policy.principle_match_threshold;
        let mut demotions: Vec<usize> = Vec::new();
        for (idx, principle) in self.principles.iter_mut().enumerate() {
            let Some(ref p_emb) = principle.embedding else { continue; };
            if cosine_similarity(p_emb, embedding) < threshold {
                continue;
            }
            if success {
                principle.belief.observe_positive();
            } else {
                principle.belief.observe_negative();
                principle.strike_count += 1;
                principle.last_strike_at = Some(Utc::now());
                if principle.strike_count >= self.promotion_policy.max_principle_strikes {
                    demotions.push(idx);
                }
            }
            principle.updated_at = Utc::now();
            principle.evidence_ids.push(trace.id.clone());
        }

        // Demote if needed (from high to low indices to avoid shifting)
        demotions.sort_unstable_by(|a, b| b.cmp(a));
        for idx in demotions {
            self.demote_principle(idx, "exceeded strike limit");
        }
    }

    fn demote_principle(&mut self, idx: usize, reason: &str) {
        if idx >= self.principles.len() {
            return;
        }
        let principle = self.principles.swap_remove(idx);
        let now = Utc::now();
        let mut candidate = LearningCandidate::new(
            principle.statement.clone(),
            if principle.trigger.is_empty() {
                principle.statement.clone()
            } else {
                principle.trigger.clone()
            },
            if principle.response.is_empty() {
                principle.statement.clone()
            } else {
                principle.response.clone()
            },
            principle.embedding.clone(),
        );
        candidate.status = LearningStatus::Shadow;
        candidate.shadow_since = Some(now);
        candidate.belief = principle.belief.clone();
        candidate.evidence_ids = principle.evidence_ids.clone();
        candidate.projects = principle.projects.clone();
        candidate.domains = principle.domains.clone();
        self.learning_candidates.push(candidate);

        // Remove matching heuristics (avoid stale suggestions)
        if let Some(ref emb) = principle.embedding {
            let dedup = self.meta_parameters.high_similarity_threshold.threshold();
            self.meta_heuristics.retain(|h| {
                h.embedding
                    .as_ref()
                    .map(|e| cosine_similarity(e, emb) < dedup)
                    .unwrap_or(true)
            });
        }

        self.promotion_log.push(PromotionDecision {
            candidate_id: principle.id,
            action: "demoted".to_string(),
            reason: reason.to_string(),
            timestamp: now,
        });
    }

    /// Attempt to promote candidates to principles (guarded)
    pub fn try_promote_candidates(&mut self) {
        let now = Utc::now();
        let policy = self.promotion_policy.clone();
        let mut promote: Vec<usize> = Vec::new();
        let mut reject: Vec<usize> = Vec::new();

        for idx in 0..self.learning_candidates.len() {
            let candidate = &mut self.learning_candidates[idx];

            // Move to shadow once enough evidence exists
            if candidate.status == LearningStatus::Candidate && candidate.support_count >= policy.min_support {
                candidate.status = LearningStatus::Shadow;
                candidate.shadow_since = Some(now);
            }

            if candidate.status != LearningStatus::Shadow {
                continue;
            }

            let shadow_since = candidate.shadow_since.unwrap_or(candidate.created_at);
            let shadow_age = now - shadow_since;
            if shadow_age < chrono::Duration::days(policy.min_shadow_days) {
                continue;
            }

            let projects = candidate.projects.len();
            let domains = candidate.domains.len();
            let (low, _) = candidate.belief.credible_interval_95();
            let recent_conflicts = candidate.recent_conflicts(policy.recent_conflict_window_days);
            let total = candidate.support_count + candidate.conflict_count;
            let pass_rate = if total == 0 {
                0.0
            } else {
                candidate.support_count as f32 / total as f32
            };

            if candidate.support_count >= policy.min_support
                && projects >= policy.min_projects
                && domains >= policy.min_domains
                && low >= policy.min_confidence_lower_bound
                && recent_conflicts <= policy.max_recent_conflicts
                && pass_rate >= policy.min_eval_pass_rate
            {
                promote.push(idx);
            } else if candidate.conflict_count > candidate.support_count.saturating_add(3) {
                reject.push(idx);
            }
        }

        for idx in promote {
            self.promote_candidate(idx, "passed promotion guardrails");
        }

        for idx in reject {
            if idx < self.learning_candidates.len() {
                let id = self.learning_candidates[idx].id.clone();
                self.learning_candidates[idx].status = LearningStatus::Rejected;
                self.promotion_log.push(PromotionDecision {
                    candidate_id: id,
                    action: "rejected".to_string(),
                    reason: "conflicts exceeded support".to_string(),
                    timestamp: now,
                });
            }
        }
    }

    fn promote_candidate(&mut self, idx: usize, reason: &str) {
        if idx >= self.learning_candidates.len() {
            return;
        }
        let now = Utc::now();
        let candidate = self.learning_candidates[idx].clone();

        let scope = if candidate.projects.len() > 1 {
            PrincipleScope::Global
        } else if candidate.domains.len() > 1 {
            PrincipleScope::Domain
        } else {
            PrincipleScope::Project
        };

        let trigger_embedding = EmbeddingService::embed(&candidate.trigger).ok();
        let response_embedding = EmbeddingService::embed(&candidate.response).ok();
        let enforcement = if candidate.belief.mean() >= self.promotion_policy.principle_block_confidence {
            PrincipleEnforcement::Block
        } else if candidate.belief.mean() >= self.promotion_policy.principle_warn_confidence {
            PrincipleEnforcement::Warn
        } else {
            PrincipleEnforcement::Advisory
        };

        let principle = Principle {
            id: uuid::Uuid::new_v4().to_string(),
            statement: candidate.statement.clone(),
            trigger: candidate.trigger.clone(),
            response: candidate.response.clone(),
            scope,
            projects: candidate.projects.clone(),
            domains: candidate.domains.clone(),
            embedding: candidate.embedding.clone(),
            trigger_embedding,
            response_embedding,
            enforcement,
            evidence_ids: candidate.evidence_ids.clone(),
            belief: candidate.belief.clone(),
            source_candidate_id: Some(candidate.id.clone()),
            created_at: now,
            updated_at: now,
            version: 1,
            strike_count: 0,
            last_strike_at: None,
        };
        self.principles.push(principle);

        self.learning_candidates[idx].status = LearningStatus::Promoted;
        self.learning_candidates[idx].last_promotion_attempt = Some(now);

        // Promote into meta-heuristics for suggestion usage (dedup)
        let dedup = self.meta_parameters.high_similarity_threshold.threshold();
        let exists = self.meta_heuristics.iter().any(|h| {
            h.embedding
                .as_ref()
                .and_then(|e| candidate.embedding.as_ref().map(|c| cosine_similarity(e, c)))
                .map(|sim| sim > dedup)
                .unwrap_or(false)
        });

        if !exists {
            let mut h = MetaHeuristic::new(
                candidate.name.clone(),
                candidate.trigger.clone(),
                candidate.response.clone(),
            );
            h.embedding = candidate.embedding.clone();
            h.confidence = candidate.belief.clone();
            h.evidence = candidate.evidence_ids.clone();
            h.counter_evidence = candidate.conflict_ids.clone();
            self.meta_heuristics.push(h);
        }

        self.promotion_log.push(PromotionDecision {
            candidate_id: candidate.id,
            action: "promoted".to_string(),
            reason: reason.to_string(),
            timestamp: now,
        });
    }

    /// Assign a decision to an emergent domain and learn from it.
    ///
    /// Combines domain discovery with prototype learning:
    /// - If `explicit_domain` is provided, uses it directly
    /// - Otherwise, uses nearest-prototype assignment (emergent discovery)
    ///
    /// Returns the DomainAssignment describing which domain was used.
    pub fn assign_and_learn(
        &mut self,
        decision: &str,
        embedding: Vec<f32>,
        explicit_domain: Option<&str>,
    ) -> crate::prototype::DomainAssignment {
        // Update global prototype always
        self.cognitive_prototype.learn(decision, embedding.clone());

        // If caller explicitly provided a domain, honor it
        if let Some(d) = explicit_domain {
            let is_new = !self.domain_prototypes.prototypes.contains_key(d);
            self.domain_prototypes.learn(d, decision, embedding);
            self.updated_at = Utc::now();
            return crate::prototype::DomainAssignment {
                domain: d.to_string(),
                similarity: 1.0,
                is_new,
            };
        }

        // Emergent domain assignment
        let threshold = self.meta_parameters.semantic_threshold();
        let domain_threshold = threshold.max(0.45).min(0.70);
        let assignment = self.domain_prototypes.assign_domain(
            &embedding,
            decision,
            domain_threshold,
        );

        // Learn into the assigned domain
        self.domain_prototypes.learn(&assignment.domain, decision, embedding);

        self.updated_at = Utc::now();
        assignment
    }

    /// Detect anomaly in a decision
    pub fn detect_anomaly(&self, decision_embedding: &[f32], domain: Option<&str>) -> Option<crate::prototype::Anomaly> {
        let sigma_multiplier = self.meta_parameters.prototype_anomaly_sigma();
        if let Some(d) = domain {
            self.domain_prototypes
                .detect_anomaly(d, decision_embedding, sigma_multiplier)
        } else {
            self.cognitive_prototype
                .detect_anomaly(decision_embedding, sigma_multiplier)
        }
    }

    /// Update heuristic evidence based on semantic similarity to a decision.
    ///
    /// Uses learned thresholds from meta-parameters. Strong matches get full
    /// evidence weight, weak matches get half.
    pub fn update_heuristic_evidence(&mut self, decision: &str, embedding: &[f32]) {
        let match_threshold = self.meta_parameters.semantic_match_threshold.threshold();
        let strong_threshold = self.meta_parameters.high_similarity_threshold.threshold();
        let mut strong_hits: Vec<f32> = Vec::new();

        for heuristic in &mut self.meta_heuristics {
            let trigger_embedding = if let Some(ref emb) = heuristic.embedding {
                emb.clone()
            } else {
                match EmbeddingService::embed(&heuristic.trigger.description) {
                    Ok(emb) => {
                        heuristic.embedding = Some(emb.clone());
                        emb
                    }
                    Err(_) => continue,
                }
            };

            let similarity = cosine_similarity(embedding, &trigger_embedding);
            if similarity > match_threshold {
                heuristic.evidence.push(format!(
                    "decision[{:.2}]:{}",
                    similarity,
                    &decision[..decision.len().min(40)]
                ));
                if similarity > strong_threshold {
                    heuristic.confidence = heuristic.confidence.with_positive(similarity);
                    strong_hits.push(similarity);
                } else {
                    heuristic.confidence = heuristic.confidence.with_positive(similarity * 0.5);
                }
                heuristic.updated_at = Utc::now();
            }
        }

        // Feed back strong similarity observations after the mutable borrow ends
        for sim in strong_hits {
            self.meta_shadow.observe_high_similarity(sim, true, Some("strong_evidence"));
        }
        if !self.meta_heuristics.is_empty() {
            self.try_promote_meta();
        }
    }

    /// Merge similar heuristics to consolidate learned patterns.
    ///
    /// When heuristic count exceeds max, merges the most similar pairs:
    /// - Combines evidence and counter-evidence
    /// - Merges confidence via Belief::merge()
    /// - Recomputes trigger embedding as average
    pub fn merge_similar_heuristics(&mut self) {
        let threshold = self.meta_parameters.high_similarity_threshold.threshold();
        let mut to_remove = Vec::new();

        for i in 0..self.meta_heuristics.len() {
            if to_remove.contains(&i) {
                continue;
            }
            for j in (i + 1)..self.meta_heuristics.len() {
                if to_remove.contains(&j) {
                    continue;
                }
                let sim = match (&self.meta_heuristics[i].embedding, &self.meta_heuristics[j].embedding) {
                    (Some(a), Some(b)) => cosine_similarity(a, b),
                    _ => continue,
                };
                if sim >= threshold {
                    // Collect data from j
                    let j_confidence = self.meta_heuristics[j].confidence.clone();
                    let j_evidence: Vec<String> = self.meta_heuristics[j].evidence.clone();
                    let j_counter: Vec<String> = self.meta_heuristics[j].counter_evidence.clone();
                    let j_emb = self.meta_heuristics[j].embedding.clone();

                    // Merge into i
                    self.meta_heuristics[i].confidence =
                        self.meta_heuristics[i].confidence.merge(&j_confidence);
                    self.meta_heuristics[i].evidence.extend(j_evidence);
                    self.meta_heuristics[i].counter_evidence.extend(j_counter);
                    self.meta_heuristics[i].updated_at = Utc::now();

                    // Average embeddings
                    if let (Some(ref mut a_emb), Some(ref b_emb)) =
                        (&mut self.meta_heuristics[i].embedding, &j_emb)
                    {
                        for (a, b) in a_emb.iter_mut().zip(b_emb.iter()) {
                            *a = (*a + b) / 2.0;
                        }
                    }

                    // Feed back to high_similarity_threshold learning
                    self.meta_shadow.observe_high_similarity(sim, true, Some("heuristic_merge"));

                    to_remove.push(j);
                }
            }
        }

        self.try_promote_meta();

        // Remove merged heuristics in reverse order
        to_remove.sort_unstable();
        for idx in to_remove.into_iter().rev() {
            self.meta_heuristics.remove(idx);
        }
    }

    /// Add a meta-heuristic
    pub fn add_meta_heuristic(&mut self, heuristic: MetaHeuristic) {
        self.meta_heuristics.push(heuristic);
        self.updated_at = Utc::now();
    }

    /// Add an anti-pattern
    pub fn add_anti_pattern(&mut self, anti_pattern: AntiPattern) {
        self.anti_patterns.push(anti_pattern);
        self.updated_at = Utc::now();
    }

    /// Add a decision trace
    pub fn add_decision_trace(&mut self, trace: DecisionTrace) {
        self.decision_traces.push(trace);
        self.updated_at = Utc::now();
    }

    /// Add an influence
    pub fn add_influence(&mut self, influence: Influence) {
        self.influences.push(influence);
        self.updated_at = Utc::now();
    }

    /// Add a core belief
    pub fn add_core_belief(&mut self, belief: CoreBelief) {
        self.core_beliefs.push(belief);
        self.updated_at = Utc::now();
    }

    /// Get the most confident meta-heuristics
    pub fn top_heuristics(&self, limit: usize) -> Vec<&MetaHeuristic> {
        let mut heuristics: Vec<_> = self.meta_heuristics.iter().collect();
        heuristics.sort_by(|a, b| {
            b.confidence.mean().partial_cmp(&a.confidence.mean()).unwrap()
        });
        heuristics.into_iter().take(limit).collect()
    }

    /// Get heuristics relevant to a query embedding (semantic matching)
    pub fn relevant_heuristics_semantic(&self, query_embedding: &[f32], threshold: f32) -> Vec<(&MetaHeuristic, f32)> {
        let mut matches: Vec<_> = self.meta_heuristics
            .iter()
            .filter_map(|h| {
                let strength = h.match_strength(query_embedding);
                if strength >= threshold {
                    Some((h, strength))
                } else {
                    None
                }
            })
            .collect();
        
        matches.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        matches
    }

    /// Get heuristics relevant to a given context (by keyword matching)
    /// 
    /// DEPRECATED: 不再使用。请使用 relevant_heuristics_semantic
    /// 保留此函数仅为向后兼容，但标记为 dead_code
    #[allow(dead_code)]
    #[deprecated(note = "Use relevant_heuristics_semantic instead")]
    pub fn relevant_heuristics(&self, keywords: &[&str]) -> Vec<&MetaHeuristic> {
        self.meta_heuristics
            .iter()
            .filter(|h| {
                keywords.iter().any(|kw| {
                    h.trigger.description.to_lowercase().contains(&kw.to_lowercase())
                        || h.trigger.keywords.iter().any(|tk| tk.to_lowercase() == kw.to_lowercase())
                })
            })
            .collect()
    }

    /// Generate structured context summary (no hardcoded strings)
    /// 
    /// Returns structured data that the calling LLM can use to generate
    /// appropriate summaries in any language.
    pub fn generate_context_summary_structured(&self) -> ContextSummary {
        let prototype = &self.cognitive_prototype;
        
        // Get top reliable heuristics as structured data
        let top_heuristics: Vec<HeuristicInfo> = self.top_heuristics(5)
            .into_iter()
            .filter(|h| h.is_reliable())
            .map(|h| HeuristicInfo {
                name: h.name.clone(),
                trigger: h.trigger.description.clone(),
                response: h.response.description.clone(),
                confidence: h.confidence.mean(),
            })
            .collect();

        ContextSummary {
            prototype_initialized: prototype.is_initialized(),
            decision_count: prototype.decision_count(),
            coherence: (1.0 - prototype.uncertainty).clamp(0.0, 1.0),
            cognitive_prototype: Some(prototype.describe_structured()),
            top_heuristics,
            days_since_last_session: None, // Caller should set this
        }
    }

}

impl Default for Episteme {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// ABDUCTIVE INFERENCE
// ============================================================================

/// Engine for inferring cognitive style from decision traces
pub struct AbductiveEngine;

impl AbductiveEngine {
    /// Check if a proposed decision aligns with the epistemic profile
    /// 
    /// REFACTORED: Now uses semantic similarity and prototype-based anomaly detection
    /// instead of keyword matching and hardcoded penalties.
    pub fn validate_alignment(
        episteme: &Episteme,
        proposed_decision: &str,
        context: &DecisionContext,
        decision_embedding: Option<&[f32]>,
    ) -> AlignmentResult {
        let mut warnings = Vec::new();
        let mut suggestions = Vec::new();
        let mut alignment_score = 1.0f32;
        let mut triggered_ap_ids: Vec<String> = Vec::new();
        // Conservative for anomaly: reduce false positives (higher threshold)
        let ap_threshold = episteme.meta_parameters.anomaly_threshold.conservative();
        let heuristic_threshold = episteme.meta_parameters.semantic_match_threshold.threshold();
        let principle_threshold = episteme.promotion_policy.principle_match_threshold;
        let principle_response_threshold = episteme.promotion_policy.principle_response_threshold;

        let mut check_with_embedding = |emb: &[f32]| {
            // Check for anomaly
            if let Some(anomaly) = episteme.detect_anomaly(emb, context.domain.as_deref()) {
                let penalty = (anomaly.severity * 0.1).min(0.3);
                alignment_score -= penalty;
                warnings.push(format!(
                    "{}. Severity: {:.1}\u{03c3} from your prototype.",
                    anomaly.describe(),
                    anomaly.severity
                ));

                // Use direction vector to find which anti-pattern the deviation heads toward
                if !anomaly.direction.is_empty() {
                    let mut closest_ap: Option<(&AntiPattern, f32)> = None;
                    for ap in &episteme.anti_patterns {
                        if let Some(ref ap_emb) = ap.embedding {
                            let direction_sim =
                                crate::embedding::cosine_similarity(&anomaly.direction, ap_emb);
                            if direction_sim > ap_threshold {
                                match closest_ap {
                                    Some((_, best_sim)) if best_sim >= direction_sim => {}
                                    _ => closest_ap = Some((ap, direction_sim)),
                                }
                            }
                        }
                    }
                    if let Some((ap, sim)) = closest_ap {
                        triggered_ap_ids.push(ap.id.clone());
                        warnings.push(format!(
                            "Deviation direction matches anti-pattern '{}' ({:.0}% match): {}",
                            ap.name,
                            sim * 100.0,
                            ap.description
                        ));
                    }
                }
            }

            // Anti-patterns with graded membership penalties
            let query_point = crate::semantic::SemanticPoint::new(emb.to_vec());
            let ap_radius = 1.0 - ap_threshold;
            for ap in &episteme.anti_patterns {
                if let Some(ref ap_emb) = ap.embedding {
                    let ap_center = crate::semantic::SemanticPoint::new(ap_emb.clone());
                    let region = crate::semantic::SemanticRegion::new(&ap.name, ap_center, ap_radius);
                    let membership = region.membership(&query_point);
                    if membership > 0.0 {
                        // Graded penalty: deeper into anti-pattern region = larger penalty
                        let penalty = membership * 0.3;
                        alignment_score -= penalty;
                        triggered_ap_ids.push(ap.id.clone());
                        warnings.push(format!(
                            "Anti-pattern '{}' ({:.0}% overlap): {}",
                            ap.name,
                            membership * 100.0,
                            ap.corrections.first().cloned().unwrap_or_default()
                        ));
                    }
                }
            }

            // Error patterns
            for pattern in &episteme.error_patterns {
                if let Some(ref p_emb) = pattern.embedding {
                    let similarity = crate::embedding::cosine_similarity(emb, p_emb);
                    if similarity > ap_threshold {
                        let penalty = (similarity - ap_threshold).max(0.0) * 0.4;
                        alignment_score -= penalty;
                        let fix = pattern
                            .fix_strategies
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "Review past fixes".to_string());
                        warnings.push(format!(
                            "Matches prior failure pattern '{}' (similarity: {:.0}%). Suggested fix: {}",
                            pattern.signature,
                            similarity * 100.0,
                            fix
                        ));
                    }
                }
            }

            // Principle enforcement
            for principle in &episteme.principles {
                let scope_ok = match principle.scope {
                    PrincipleScope::Global => true,
                    PrincipleScope::Domain => context
                        .domain
                        .as_ref()
                        .map(|d| principle.domains.contains(d))
                        .unwrap_or(false),
                    PrincipleScope::Project => context
                        .project_path
                        .as_ref()
                        .map(|p_path| principle.projects.contains(p_path))
                        .unwrap_or(false),
                };
                if !scope_ok {
                    continue;
                }

                let trigger_emb = principle
                    .trigger_embedding
                    .as_ref()
                    .or(principle.embedding.as_ref());
                let response_emb = principle
                    .response_embedding
                    .as_ref()
                    .or(principle.embedding.as_ref());

                let Some(t_emb) = trigger_emb else { continue; };
                let trigger_sim = crate::embedding::cosine_similarity(emb, t_emb);
                if trigger_sim < principle_threshold {
                    continue;
                }

                let response_sim = response_emb
                    .map(|r| crate::embedding::cosine_similarity(emb, r))
                    .unwrap_or(trigger_sim);

                if response_sim < principle_response_threshold {
                    let penalty = (principle_response_threshold - response_sim).max(0.0) * 0.6;
                    alignment_score -= penalty;

                    let detail = if principle.response.is_empty() {
                        principle.statement.clone()
                    } else {
                        format!("{} → {}", principle.trigger, principle.response)
                    };

                    match principle.enforcement {
                        PrincipleEnforcement::Advisory => {
                            suggestions.push(format!(
                                "Principle to consider: {} (expected alignment)",
                                detail
                            ));
                        }
                        PrincipleEnforcement::Warn => {
                            warnings.push(format!(
                                "Principle at risk: {} (trigger {:.0}%, response {:.0}%)",
                                detail,
                                trigger_sim * 100.0,
                                response_sim * 100.0
                            ));
                        }
                        PrincipleEnforcement::Block => {
                            warnings.push(format!(
                                "Blocked by principle: {} (trigger {:.0}%, response {:.0}%)",
                                detail,
                                trigger_sim * 100.0,
                                response_sim * 100.0
                            ));
                            alignment_score = alignment_score.min(0.2);
                        }
                    }
                }
            }

            // Heuristics
            let relevant = episteme.relevant_heuristics_semantic(emb, heuristic_threshold);
            for (h, strength) in relevant.iter().take(3) {
                suggestions.push(format!(
                    "Consider '{}': {} (relevance: {:.0}%)",
                    h.name, h.response.description, strength * 100.0
                ));
            }
        };

        if let Some(emb) = decision_embedding {
            check_with_embedding(emb);
        } else if let Ok(generated_emb) = crate::embedding::EmbeddingService::embed(proposed_decision) {
            check_with_embedding(&generated_emb);
        }

        let proto = &episteme.cognitive_prototype;
        let prototype_confidence = if proto.is_initialized() {
            Some(proto.describe())
        } else {
            None
        };

        // Dedup anti-pattern IDs (same AP can trigger from both anomaly direction and membership)
        triggered_ap_ids.sort();
        triggered_ap_ids.dedup();

        AlignmentResult {
            aligned: alignment_score > 0.7,
            score: alignment_score.max(0.0),
            warnings,
            suggestions,
            prototype_confidence,
            prototype_decision_count: proto.decision_count(),
            triggered_anti_pattern_ids: triggered_ap_ids,
        }
    }
}

/// Result of alignment validation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignmentResult {
    /// Whether the decision is aligned with the epistemic profile
    pub aligned: bool,
    /// Alignment score (0.0 - 1.0)
    pub score: f32,
    /// Warnings about potential issues
    pub warnings: Vec<String>,
    /// Suggestions based on heuristics
    pub suggestions: Vec<String>,
    /// Human-readable prototype confidence description
    pub prototype_confidence: Option<String>,
    /// Number of decisions the prototype has learned from
    pub prototype_decision_count: usize,
    /// IDs of anti-patterns that were triggered during validation
    pub triggered_anti_pattern_ids: Vec<String>,
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_episteme_creation() {
        let episteme = Episteme::new();
        assert!(episteme.meta_heuristics.is_empty());
    }

    #[test]
    fn test_heuristic_confidence_update() {
        let mut h = MetaHeuristic::new(
            "test".to_string(),
            "when testing".to_string(),
            "do this".to_string(),
        );

        // Add evidence and observe positive outcomes
        h.evidence.push("trace1".to_string());
        h.confidence.observe_positive();
        h.evidence.push("trace2".to_string());
        h.confidence.observe_positive();

        assert!(h.confidence.mean() > 0.5); // With positive evidence, confidence should increase
    }

    #[test]
    fn test_decision_trace() {
        let context = DecisionContext {
            problem_type: "API design".to_string(),
            domain: Some("web".to_string()),
            project_path: None,
            constraints: vec!["backward compatibility".to_string()],
            resources: None,
        };

        let mut trace = DecisionTrace::new(
            context,
            "Use REST with versioning".to_string(),
            Some("Industry standard".to_string()),
        );

        trace.record_outcome(
            true,
            "API was well received".to_string(),
            vec!["Versioning was crucial".to_string()],
        );

        assert!(trace.outcome.is_some());
        assert!(trace.outcome.as_ref().unwrap().success);
    }
}
