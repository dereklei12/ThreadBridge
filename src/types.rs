//! Core types for ThreadBridge
//!
//! This module defines all the data structures used throughout the application.
//!
//! ## Type Philosophy (大道至简)
//!
//! Types are minimal but expressive:
//! - Facts carry meaning, embeddings carry relationships
//! - Confidence is a Belief (Beta distribution), not f32
//! - Categories emerge from usage, not from enum variants
//!
//! ## Related Modules
//!
//! - `belief`: Bayesian confidence with uncertainty
//! - `semantic`: Vector space operations
//! - `prototype`: Emergent cognitive style
//! - `discovery`: Automatic pattern finding

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

// Re-export learning primitives for convenience
// Note: These are used in other modules via crate:: paths
// pub use crate::belief::Belief;
// pub use crate::semantic::SemanticPoint;

/// A single fact extracted from conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    /// Unique identifier
    pub id: String,
    /// The fact content
    pub content: String,
    /// Category: architecture, decision, state, summary
    pub category: FactCategory,
    /// Confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// When this fact was created
    pub created_at: DateTime<Utc>,
    /// When this fact was last updated
    pub updated_at: DateTime<Utc>,
    /// Embedding vector (lazily computed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

/// Category of facts
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FactCategory {
    /// Core architecture and design philosophy
    Architecture,
    /// Key decisions and their reasoning
    Decision,
    /// Current project state (completed, in_progress, pending)
    State,
    /// Session summaries
    Summary,
    /// General facts
    General,
}

/// Current state of the project
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProjectState {
    /// Completed features/tasks
    #[serde(default)]
    pub completed: Vec<String>,
    /// Work in progress
    #[serde(default)]
    pub in_progress: Vec<String>,
    /// Pending issues/tasks
    #[serde(default)]
    pub pending: Vec<String>,
}

/// A thread representing conversation context for a project
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Thread {
    /// Project path (used as identifier)
    pub project_path: String,
    /// Hash of project path for storage
    pub project_hash: String,
    /// When this thread was created
    pub created_at: DateTime<Utc>,
    /// When this thread was last updated
    pub updated_at: DateTime<Utc>,
    /// Core architecture description
    #[serde(default)]
    pub architecture: Option<String>,
    /// Current project state
    #[serde(default)]
    pub state: ProjectState,
    /// All facts stored for this thread
    #[serde(default)]
    pub facts: Vec<Fact>,
    /// Additional metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl Thread {
    /// Create a new thread for a project
    pub fn new(project_path: String) -> Self {
        let project_hash = format!("{:x}", md5::compute(&project_path));
        let now = Utc::now();
        Self {
            project_path,
            project_hash,
            created_at: now,
            updated_at: now,
            architecture: None,
            state: ProjectState::default(),
            facts: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    /// Add a fact to the thread
    pub fn add_fact(&mut self, content: String, category: FactCategory, confidence: f32) -> &Fact {
        let now = Utc::now();
        let id = uuid::Uuid::new_v4().to_string();
        let fact = Fact {
            id,
            content,
            category,
            confidence,
            created_at: now,
            updated_at: now,
            embedding: None,
        };
        self.facts.push(fact);
        self.updated_at = now;
        self.facts.last().unwrap()
    }

}

/// Search result with relevance score
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// The matching fact
    pub fact: Fact,
    /// Similarity score (0.0 - 1.0)
    pub score: f32,
}

/// Statistics about the storage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageStats {
    /// Total number of projects
    pub total_projects: usize,
    /// Total number of facts
    pub total_facts: usize,
    /// Total storage size in bytes
    pub storage_size: u64,
    /// Storage size formatted
    pub storage_size_formatted: String,
}

/// Project metadata stored locally in .threadbridge/meta.json
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectMeta {
    /// Unique project ID (UUID, does not change even if project moves)
    pub project_id: String,
    /// Human-readable project name
    pub project_name: String,
    /// When this project was first registered
    pub created_at: DateTime<Utc>,
}

impl ProjectMeta {
    /// Create a new project meta
    pub fn new(project_name: String) -> Self {
        Self {
            project_id: uuid::Uuid::new_v4().to_string(),
            project_name,
            created_at: Utc::now(),
        }
    }
}

/// Registry entry for a project in the global registry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryEntry {
    /// Human-readable project name
    pub name: String,
    /// Last known filesystem path
    pub last_known_path: String,
    /// When this entry was last seen/updated
    pub last_seen: DateTime<Utc>,
}

/// Global registry mapping project_id -> RegistryEntry
/// Stored at ~/.threadbridge/registry.json
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Registry {
    /// Version of the registry format
    #[serde(default = "default_registry_version")]
    pub version: u32,
    /// Map of project_id to registry entry
    #[serde(default)]
    pub projects: HashMap<String, RegistryEntry>,
}

fn default_registry_version() -> u32 {
    1
}

impl Registry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self {
            version: 1,
            projects: HashMap::new(),
        }
    }

    /// Register or update a project
    pub fn register(&mut self, project_id: &str, name: &str, path: &str) {
        self.projects.insert(
            project_id.to_string(),
            RegistryEntry {
                name: name.to_string(),
                last_known_path: path.to_string(),
                last_seen: Utc::now(),
            },
        );
    }

    /// Update the path for a project (when project is moved)
    pub fn update_path(&mut self, project_id: &str, new_path: &str) {
        if let Some(entry) = self.projects.get_mut(project_id) {
            entry.last_known_path = new_path.to_string();
            entry.last_seen = Utc::now();
        }
    }
}

// ============================================================================
// Structured Output Types (Language-Agnostic)
// ============================================================================
// These types replace hardcoded string messages with structured data.
// The calling LLM (e.g., Claude Code) should generate user-friendly messages.

/// Pattern type enum for structured output
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PatternType {
    SimplicityPreference,
    ComprehensivenessPreference,
    AbstractFirst,
    ConcreteFirst,
    IterativeApproach,
    PlanFirst,
    Exploratory,
    Emergent,
}

/// Structured pattern detection result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedPatternData {
    pub pattern_type: PatternType,
    pub confidence: f32,
    pub evidence_count: usize,
    pub is_emergent: bool,
}

/// Structured heuristic update
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeuristicUpdateData {
    pub heuristic_name: String,
    pub similarity_score: f32,
    pub new_confidence: f32,
}

/// Summary data returned by save_thread (structured, no hardcoded messages)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSummary {
    pub decisions_saved: usize,
    pub facts_updated: usize,
    pub new_heuristics_discovered: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detected_pattern: Option<DetectedPatternData>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub heuristic_updates: Vec<HeuristicUpdateData>,
}

/// Context summary for load operations (structured)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextSummary {
    pub prototype_initialized: bool,
    pub decision_count: usize,
    pub coherence: f32,
    /// CognitivePrototype structured description (primary style source)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cognitive_prototype: Option<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub top_heuristics: Vec<HeuristicInfo>,
    pub days_since_last_session: Option<i64>,
}

/// Minimal heuristic info for context summary
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeuristicInfo {
    pub name: String,
    pub trigger: String,
    pub response: String,
    pub confidence: f32,
}

// ============================================================================
// Project Status Types
// ============================================================================

/// Project status in list_threads result
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ProjectStatus {
    /// Path is valid and accessible
    Valid,
    /// Path is invalid (project may have been moved or deleted)
    Invalid,
}

/// Thread info with path status for list_threads
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadInfo {
    /// Project ID (from meta.json)
    pub project_id: String,
    /// Project name
    pub project_name: String,
    /// Last known path
    pub project_path: String,
    /// Path status
    pub status: ProjectStatus,
    /// Number of facts
    pub facts_count: usize,
    /// When created
    pub created_at: DateTime<Utc>,
    /// When last updated
    pub updated_at: DateTime<Utc>,
    /// Whether has architecture description
    pub has_architecture: bool,
}
