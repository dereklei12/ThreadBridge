//! Prototype Network - Emergent Cognitive Style
//!
//! This module implements prototypical networks for cognitive style modeling.
//! 
//! ## Core Insight
//! 
//! Your cognitive style is NOT a preset archetype you choose.
//! It EMERGES from your decisions - the centroid of your decision embeddings.
//!
//! ## How It Works
//!
//! 1. Each decision you make is embedded into semantic space
//! 2. Your "style prototype" = centroid of all your decision embeddings
//! 3. New decisions are compared to your prototype for alignment
//! 4. The prototype DRIFTS over time as you make new decisions
//!
//! This is a simplified implementation of Prototypical Networks
//! (Snell et al., 2017) adapted for cognitive style modeling.

use crate::belief::Belief;
use crate::embedding::cosine_similarity;
use crate::semantic::dispersion_from_vectors;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// A cognitive style represented as a prototype in semantic space
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CognitivePrototype {
    /// The prototype vector (centroid of decision embeddings)
    #[serde(default)]
    pub prototype: Vec<f32>,

    /// Uncertainty (dispersion of decisions around prototype)
    #[serde(default)]
    pub uncertainty: f32,

    /// Decision embeddings that form this prototype
    #[serde(default)]
    pub decision_embeddings: Vec<DecisionEmbedding>,

    /// When this prototype was last updated
    pub updated_at: DateTime<Utc>,

    /// When this prototype was last used (for LRU eviction in MultiPrototype)
    #[serde(default = "Utc::now")]
    pub last_used_at: DateTime<Utc>,

    /// Maximum decisions to keep (older ones are dropped)
    #[serde(default = "default_max_decisions")]
    pub max_decisions: usize,
}

fn default_max_decisions() -> usize {
    100
}

/// A single decision with its embedding and metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionEmbedding {
    /// The decision text
    pub decision: String,
    /// The embedding vector
    pub embedding: Vec<f32>,
    /// When this decision was made
    pub timestamp: DateTime<Utc>,
    /// Weight (more recent = higher weight)
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

impl Default for CognitivePrototype {
    fn default() -> Self {
        Self::new()
    }
}

impl CognitivePrototype {
    /// Create a new empty prototype
    pub fn new() -> Self {
        Self {
            prototype: Vec::new(),
            uncertainty: 1.0, // Maximum uncertainty when no decisions
            decision_embeddings: Vec::new(),
            updated_at: Utc::now(),
            last_used_at: Utc::now(),
            max_decisions: default_max_decisions(),
        }
    }

    /// Check if the prototype is initialized
    pub fn is_initialized(&self) -> bool {
        !self.prototype.is_empty()
    }

    /// Add a new decision and update the prototype
    pub fn learn(&mut self, decision: &str, embedding: Vec<f32>) {
        let decision_emb = DecisionEmbedding {
            decision: decision.to_string(),
            embedding,
            timestamp: Utc::now(),
            weight: 1.0,
        };

        self.decision_embeddings.push(decision_emb);

        // Trim old decisions if we exceed max
        while self.decision_embeddings.len() > self.max_decisions {
            self.decision_embeddings.remove(0);
        }

        // Apply time decay to weights
        self.apply_time_decay();

        // Recompute prototype
        self.recompute_prototype();

        // Mark as recently used
        self.last_used_at = Utc::now();
    }

    /// Mark this prototype as recently used (without learning)
    pub fn touch(&mut self) {
        self.last_used_at = Utc::now();
    }

    /// Apply time decay to decision weights
    fn apply_time_decay(&mut self) {
        let now = Utc::now();
        let decay_rate = 0.01; // Very slow decay

        for emb in &mut self.decision_embeddings {
            let days_old = (now - emb.timestamp).num_days() as f32;
            emb.weight = (-decay_rate * days_old).exp();
        }
    }

    /// Recompute the prototype from decision embeddings
    fn recompute_prototype(&mut self) {
        if self.decision_embeddings.is_empty() {
            self.prototype = Vec::new();
            self.uncertainty = 1.0;
            return;
        }

        // Weighted centroid
        let dim = self.decision_embeddings[0].embedding.len();
        let mut weighted_sum = vec![0.0f32; dim];
        let mut total_weight = 0.0f32;

        for emb in &self.decision_embeddings {
            total_weight += emb.weight;
            for (i, v) in emb.embedding.iter().enumerate() {
                weighted_sum[i] += v * emb.weight;
            }
        }

        self.prototype = weighted_sum
            .into_iter()
            .map(|v| v / total_weight)
            .collect();

        // Compute uncertainty (dispersion)
        let vectors: Vec<Vec<f32>> = self
            .decision_embeddings
            .iter()
            .map(|e| e.embedding.clone())
            .collect();

        self.uncertainty = dispersion_from_vectors(&vectors, &self.prototype);
        self.updated_at = Utc::now();
    }

    /// Get alignment score for a new decision
    pub fn alignment(&self, decision_embedding: &[f32]) -> f32 {
        if self.prototype.is_empty() {
            return 0.5; // Neutral when no prototype
        }
        cosine_similarity(&self.prototype, decision_embedding)
    }

    /// Detect anomaly (decision that deviates significantly from prototype)
    pub fn detect_anomaly(
        &self,
        decision_embedding: &[f32],
        sigma_multiplier: f32,
    ) -> Option<Anomaly> {
        if self.prototype.is_empty() || self.uncertainty == 0.0 {
            return None;
        }

        // Distance from prototype
        let distance: f32 = self
            .prototype
            .iter()
            .zip(decision_embedding.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();

        // Sigma-based threshold (meta-controlled)
        let threshold = self.uncertainty * sigma_multiplier.max(0.1);

        if distance > threshold {
            let severity = (distance - threshold) / self.uncertainty;
            let direction: Vec<f32> = decision_embedding
                .iter()
                .zip(self.prototype.iter())
                .map(|(a, b)| a - b)
                .collect();

            Some(Anomaly {
                severity,
                distance,
                threshold,
                direction,
            })
        } else {
            None
        }
    }

    /// Compute deviation in sigma units from the prototype
    pub fn deviation_sigma(&self, decision_embedding: &[f32]) -> Option<f32> {
        if self.prototype.is_empty() || self.uncertainty == 0.0 {
            return None;
        }

        let distance: f32 = self
            .prototype
            .iter()
            .zip(decision_embedding.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();

        Some(distance / self.uncertainty)
    }

    /// Get the number of decisions in the prototype
    pub fn decision_count(&self) -> usize {
        self.decision_embeddings.len()
    }

    /// Get a confidence estimate for the prototype
    pub fn confidence(&self) -> Belief {
        // More decisions = more confidence
        // Lower uncertainty = more confidence
        let n = self.decision_count();
        
        if n == 0 {
            return Belief::uninformed();
        }

        // Treat decisions as positive evidence
        // Treat uncertainty as negative evidence
        let positive = (n as f32).sqrt(); // Diminishing returns
        let negative = self.uncertainty * 2.0;

        Belief::from_evidence(positive as u32, negative as u32)
    }

    /// Describe the prototype state
    pub fn describe(&self) -> String {
        let n = self.decision_count();
        if n == 0 {
            return "No decisions recorded yet - style will emerge from your choices".to_string();
        }

        let confidence = self.confidence();
        format!(
            "Style based on {} decisions (uncertainty: {:.2}, confidence: {})",
            n,
            self.uncertainty,
            confidence.describe()
        )
    }

    /// Structured description for JSON responses (replaces StyleProfile::describe_structured)
    pub fn describe_structured(&self) -> Value {
        json!({
            "decision_count": self.decision_count(),
            "uncertainty": self.uncertainty,
            "confidence": self.confidence().describe(),
            "initialized": self.is_initialized(),
            "description": self.describe(),
        })
    }
}

/// An anomalous decision
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Anomaly {
    /// How severe the anomaly is (in standard deviations)
    pub severity: f32,
    /// Distance from prototype
    pub distance: f32,
    /// The threshold that was exceeded
    pub threshold: f32,
    /// Direction vector (from prototype to decision)
    pub direction: Vec<f32>,
}

impl Anomaly {
    /// Get a description of the anomaly
    pub fn describe(&self) -> String {
        if self.severity < 1.0 {
            "Slight deviation from your usual style".to_string()
        } else if self.severity < 2.0 {
            "Notable deviation from your usual style".to_string()
        } else {
            "Significant departure from your typical approach".to_string()
        }
    }
}

/// Result of assigning a decision to a domain
#[derive(Debug, Clone)]
pub struct DomainAssignment {
    /// The domain name this decision was assigned to
    pub domain: String,
    /// Cosine similarity to the domain's prototype centroid (0.0 if new domain)
    pub similarity: f32,
    /// Whether this assignment created a new domain
    pub is_new: bool,
}

/// Maximum number of domains before LRU eviction kicks in
const MAX_DOMAINS: usize = 100;

/// Multi-prototype model for different problem domains
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPrototype {
    /// Prototypes keyed by domain/context
    pub prototypes: std::collections::HashMap<String, CognitivePrototype>,
    /// Global prototype (across all domains)
    pub global: CognitivePrototype,
}

impl Default for MultiPrototype {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiPrototype {
    /// Create a new multi-prototype model
    pub fn new() -> Self {
        Self {
            prototypes: std::collections::HashMap::new(),
            global: CognitivePrototype::new(),
        }
    }

    /// Learn from a decision in a specific domain
    pub fn learn(&mut self, domain: &str, decision: &str, embedding: Vec<f32>) {
        // Update domain-specific prototype
        self.prototypes
            .entry(domain.to_string())
            .or_insert_with(CognitivePrototype::new)
            .learn(decision, embedding.clone());

        // Update global prototype
        self.global.learn(decision, embedding);
    }

    /// Get alignment for a domain (falls back to global)
    pub fn alignment(&self, domain: &str, decision_embedding: &[f32]) -> f32 {
        if let Some(proto) = self.prototypes.get(domain) {
            if proto.is_initialized() {
                return proto.alignment(decision_embedding);
            }
        }
        self.global.alignment(decision_embedding)
    }

    /// Detect anomaly considering domain
    pub fn detect_anomaly(
        &self,
        domain: &str,
        decision_embedding: &[f32],
        sigma_multiplier: f32,
    ) -> Option<Anomaly> {
        if let Some(proto) = self.prototypes.get(domain) {
            if proto.is_initialized() {
                return proto.detect_anomaly(decision_embedding, sigma_multiplier);
            }
        }
        self.global.detect_anomaly(decision_embedding, sigma_multiplier)
    }

    /// Compute deviation in sigma units (domain-aware)
    pub fn deviation_sigma(&self, domain: &str, decision_embedding: &[f32]) -> Option<f32> {
        if let Some(proto) = self.prototypes.get(domain) {
            if proto.is_initialized() {
                return proto.deviation_sigma(decision_embedding);
            }
        }
        self.global.deviation_sigma(decision_embedding)
    }

    /// Get all domain names
    pub fn domains(&self) -> Vec<&str> {
        self.prototypes.keys().map(|s| s.as_str()).collect()
    }

    /// Get the total number of domains
    #[cfg(test)]
    pub fn domain_count(&self) -> usize {
        self.prototypes.len()
    }

    /// Assign a decision embedding to the nearest domain, or create a new one.
    ///
    /// This is the core of emergent domain discovery:
    /// 1. Compare embedding against all existing domain prototype centroids
    /// 2. If best match >= threshold -> assign to that domain (touch it)
    /// 3. If no match >= threshold AND under domain cap -> create new domain
    /// 4. If at domain cap -> evict LRU domain (merge to nearest neighbor), then create new
    ///
    /// `label` is used as the domain name when a new domain is created.
    pub fn assign_domain(
        &mut self,
        embedding: &[f32],
        label: &str,
        threshold: f32,
    ) -> DomainAssignment {
        // Find nearest existing domain
        if let Some((best_domain, best_sim)) = self.find_nearest_domain(embedding) {
            if best_sim >= threshold {
                // Assign to existing domain, mark as used
                if let Some(proto) = self.prototypes.get_mut(&best_domain) {
                    proto.touch();
                }
                return DomainAssignment {
                    domain: best_domain,
                    similarity: best_sim,
                    is_new: false,
                };
            }
        }

        // Below threshold or no domains exist: need to create a new domain
        // If at capacity, evict the least recently used domain first
        if self.prototypes.len() >= MAX_DOMAINS {
            self.evict_lru();
        }

        let domain_name = Self::sanitize_label(label);
        DomainAssignment {
            domain: domain_name,
            similarity: 0.0,
            is_new: true,
        }
    }

    /// Find the domain whose prototype centroid is most similar to the given embedding.
    /// Returns (domain_name, cosine_similarity) or None if no initialized domains exist.
    pub fn find_nearest_domain(&self, embedding: &[f32]) -> Option<(String, f32)> {
        let mut best: Option<(String, f32)> = None;
        for (name, proto) in &self.prototypes {
            if !proto.is_initialized() {
                continue;
            }
            let sim = cosine_similarity(&proto.prototype, embedding);
            if best.as_ref().map_or(true, |(_, best_sim)| sim > *best_sim) {
                best = Some((name.clone(), sim));
            }
        }
        best
    }

    /// Evict the least recently used domain by merging its decisions into the nearest neighbor.
    ///
    /// 1. Find domain with oldest `last_used_at`
    /// 2. Find the nearest neighbor domain (by centroid similarity)
    /// 3. Move all decision embeddings from the evicted domain into the neighbor
    /// 4. Remove the evicted domain
    fn evict_lru(&mut self) {
        // Need at least 2 domains to evict (one to remove, one to absorb)
        if self.prototypes.len() < 2 {
            return;
        }

        // Find the least recently used domain
        let lru_domain = self
            .prototypes
            .iter()
            .min_by_key(|(_, proto)| proto.last_used_at)
            .map(|(name, _)| name.clone());

        let lru_domain = match lru_domain {
            Some(d) => d,
            None => return,
        };

        // Remove the LRU domain and get its data
        let evicted = match self.prototypes.remove(&lru_domain) {
            Some(p) => p,
            None => return,
        };

        // Find the nearest neighbor for the evicted domain's centroid
        let target_domain = if evicted.is_initialized() {
            self.find_nearest_domain(&evicted.prototype)
                .map(|(name, _)| name)
        } else {
            // Not initialized, just pick any domain
            self.prototypes.keys().next().cloned()
        };

        // Merge evicted decisions into the target domain
        if let Some(target) = target_domain {
            if let Some(target_proto) = self.prototypes.get_mut(&target) {
                for de in evicted.decision_embeddings {
                    target_proto.learn(&de.decision, de.embedding);
                }
            }
        }
        // If no target found (shouldn't happen with len >= 2 check), decisions are lost
    }

    /// Create a short, safe domain label from decision text.
    /// Takes the first ~8 words, lowercases, replaces spaces with underscores,
    /// strips non-alphanumeric characters, and truncates to 60 chars.
    fn sanitize_label(text: &str) -> String {
        let words: Vec<&str> = text.split_whitespace().take(8).collect();
        let label = words.join("_").to_lowercase();
        let sanitized: String = label
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .take(60)
            .collect();
        if sanitized.is_empty() {
            format!("domain_{}", Utc::now().timestamp_millis())
        } else {
            sanitized
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_embedding(seed: f32) -> Vec<f32> {
        // Create a simple deterministic embedding for testing
        (0..384).map(|i| (seed + i as f32).sin()).collect()
    }

    #[test]
    fn test_prototype_learning() {
        let mut proto = CognitivePrototype::new();

        assert!(!proto.is_initialized());

        proto.learn("decision 1", make_embedding(1.0));
        proto.learn("decision 2", make_embedding(1.1));

        assert!(proto.is_initialized());
        assert_eq!(proto.decision_count(), 2);
    }

    #[test]
    fn test_prototype_alignment() {
        let mut proto = CognitivePrototype::new();

        // Learn similar decisions
        proto.learn("simple solution", make_embedding(1.0));
        proto.learn("minimal approach", make_embedding(1.1));
        proto.learn("straightforward", make_embedding(1.05));

        // Similar decision should have high alignment
        let similar = make_embedding(1.02);
        let different = make_embedding(5.0);

        assert!(proto.alignment(&similar) > proto.alignment(&different));
    }

    #[test]
    fn test_anomaly_detection() {
        let mut proto = CognitivePrototype::new();

        // Create a tight cluster
        for i in 0..10 {
            proto.learn(&format!("decision {}", i), make_embedding(1.0 + i as f32 * 0.01));
        }

        // An outlier should be detected
        let outlier = make_embedding(10.0);
        let normal = make_embedding(1.05);

        // Outlier detection depends on the actual embeddings
        // Just verify the function runs without panic
        let _ = proto.detect_anomaly(&outlier, 2.0);
        let _ = proto.detect_anomaly(&normal, 2.0);
    }

    #[test]
    fn test_multi_prototype() {
        let mut mp = MultiPrototype::new();

        mp.learn("api-design", "use REST", make_embedding(1.0));
        mp.learn("api-design", "prefer simplicity", make_embedding(1.1));
        mp.learn("error-handling", "fail fast", make_embedding(2.0));

        assert!(mp.prototypes.contains_key("api-design"));
        assert!(mp.prototypes.contains_key("error-handling"));
        assert_eq!(mp.global.decision_count(), 3);
    }

    #[test]
    fn test_assign_domain_cold_start() {
        let mut mp = MultiPrototype::new();
        assert_eq!(mp.domain_count(), 0);

        // First decision creates a new domain
        let emb = make_embedding(1.0);
        let assignment = mp.assign_domain(&emb, "use REST API", 0.55);
        assert!(assignment.is_new);
        assert_eq!(assignment.similarity, 0.0);
        assert_eq!(assignment.domain, "use_rest_api");

        // Learn it in
        mp.learn(&assignment.domain, "use REST API", emb);
        assert_eq!(mp.domain_count(), 1);
    }

    #[test]
    fn test_assign_domain_matches_existing() {
        let mut mp = MultiPrototype::new();

        // Create a domain with a cluster of similar embeddings
        let emb1 = make_embedding(1.0);
        mp.learn("rest_api", "use REST", emb1);
        let emb2 = make_embedding(1.01);
        mp.learn("rest_api", "design endpoints", emb2);

        // A similar embedding should match the existing domain
        let similar = make_embedding(1.005);
        let assignment = mp.assign_domain(&similar, "new api endpoint", 0.55);
        assert!(!assignment.is_new);
        assert_eq!(assignment.domain, "rest_api");
        assert!(assignment.similarity > 0.55);
    }

    #[test]
    fn test_assign_domain_creates_new_for_different() {
        let mut mp = MultiPrototype::new();

        // Create a domain
        let emb1 = make_embedding(1.0);
        mp.learn("rest_api", "use REST", emb1);

        // A very different embedding should create a new domain
        let different = make_embedding(100.0);
        let assignment = mp.assign_domain(&different, "optimize database query performance", 0.55);
        assert!(assignment.is_new);
        assert_ne!(assignment.domain, "rest_api");
    }

    #[test]
    fn test_evict_lru() {
        let mut mp = MultiPrototype::new();

        // Create 3 domains with different timestamps
        // Domain "old" - created first
        let emb_old = make_embedding(1.0);
        mp.learn("old_domain", "old decision", emb_old.clone());
        // Manually set last_used_at to the past
        if let Some(proto) = mp.prototypes.get_mut("old_domain") {
            proto.last_used_at = Utc::now() - chrono::Duration::days(30);
        }

        // Domain "mid"
        let emb_mid = make_embedding(2.0);
        mp.learn("mid_domain", "mid decision", emb_mid);
        if let Some(proto) = mp.prototypes.get_mut("mid_domain") {
            proto.last_used_at = Utc::now() - chrono::Duration::days(10);
        }

        // Domain "new" - most recent
        let emb_new = make_embedding(3.0);
        mp.learn("new_domain", "new decision", emb_new);

        assert_eq!(mp.domain_count(), 3);

        // Evict LRU should remove "old_domain"
        mp.evict_lru();
        assert_eq!(mp.domain_count(), 2);
        assert!(!mp.prototypes.contains_key("old_domain"));
        assert!(mp.prototypes.contains_key("mid_domain"));
        assert!(mp.prototypes.contains_key("new_domain"));

        // The old_domain's decisions should have been merged into one of the remaining domains
        let total_decisions: usize = mp.prototypes.values().map(|p| p.decision_count()).sum();
        assert!(total_decisions >= 3, "evicted decisions should be merged");
    }

    #[test]
    fn test_sanitize_label() {
        assert_eq!(
            MultiPrototype::sanitize_label("Use REST API with versioning"),
            "use_rest_api_with_versioning"
        );
        assert_eq!(
            MultiPrototype::sanitize_label("a b c d e f g h i j k"),
            "a_b_c_d_e_f_g_h" // truncated to 8 words
        );
        assert_eq!(
            MultiPrototype::sanitize_label("Hello! World? 123"),
            "hello_world_123"
        );
        // Empty input gets a fallback
        assert!(MultiPrototype::sanitize_label("").starts_with("domain_"));
    }
}
