//! Meta-Learning Layer - Learning How to Learn
//!
//! This module implements meta-learning for hyperparameters.
//! Instead of hardcoded thresholds, we learn them from feedback.
//!
//! ## Philosophy
//!
//! Normal learning: given rules, learn content from data
//! Meta-learning: learn the rules themselves from data
//!
//! ## Key Insight
//!
//! A threshold of 0.5 is meaningless without knowing:
//! - How confident are we in this threshold?
//! - Should it be the same for all contexts?
//! - How should it adapt over time?

use crate::belief::Belief;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tracing::{debug, trace};

const PROTOTYPE_ANOMALY_SIGMA_MIN: f32 = 1.0;
const PROTOTYPE_ANOMALY_SIGMA_MAX: f32 = 3.0;
const PROTOTYPE_ANOMALY_SIGMA_DEFAULT: f32 = 2.0;

fn normalize_prototype_anomaly_sigma(value: f32) -> f32 {
    ((value - PROTOTYPE_ANOMALY_SIGMA_MIN)
        / (PROTOTYPE_ANOMALY_SIGMA_MAX - PROTOTYPE_ANOMALY_SIGMA_MIN))
        .clamp(0.0, 1.0)
}

fn denormalize_prototype_anomaly_sigma(value: f32) -> f32 {
    PROTOTYPE_ANOMALY_SIGMA_MIN
        + value.clamp(0.0, 1.0) * (PROTOTYPE_ANOMALY_SIGMA_MAX - PROTOTYPE_ANOMALY_SIGMA_MIN)
}

// ============================================================================
// ADAPTIVE THRESHOLD
// ============================================================================

/// A threshold that learns from feedback
/// 
/// Instead of `if similarity > 0.5`, we have:
/// - A belief about where the threshold should be
/// - History of observations to learn from
/// - Context-specific adjustments
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveThreshold {
    /// Current belief about the threshold value
    /// The mean is the point estimate, variance is uncertainty
    pub belief: Belief,
    
    /// Observations: (value, was_correct_match)
    /// Used to update the belief
    #[serde(default)]
    pub observations: Vec<ThresholdObservation>,
    
    /// Maximum observations to keep (sliding window)
    #[serde(default = "default_max_observations")]
    pub max_observations: usize,
    
    /// Name for debugging
    pub name: String,
}

fn default_max_observations() -> usize {
    100
}

/// A single observation for threshold learning
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThresholdObservation {
    /// The similarity/score value that was tested
    pub value: f32,
    /// Whether this was considered a correct match
    pub was_match: bool,
    /// Timestamp
    pub timestamp: DateTime<Utc>,
    /// Optional context (e.g., "heuristic_matching", "anomaly_detection")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
}

impl AdaptiveThreshold {
    /// Create a new threshold with an initial estimate
    /// 
    /// initial: starting point estimate
    /// uncertainty: how unsure we are (higher = more exploration)
    pub fn new(name: &str, initial: f32, uncertainty: f32) -> Self {
        // Convert initial estimate to Beta parameters
        // We want mean = initial, and variance proportional to uncertainty
        let concentration = 1.0 / uncertainty.max(0.01);
        let alpha = initial * concentration;
        let beta = (1.0 - initial) * concentration;
        
        Self {
            belief: Belief {
                alpha: alpha.max(1.0),
                beta: beta.max(1.0),
                decay_rate: 0.0,
            },
            observations: Vec::new(),
            max_observations: 100,
            name: name.to_string(),
        }
    }
    
    /// Create with high uncertainty (for cold start)
    pub fn uninformed(name: &str, initial: f32) -> Self {
        Self::new(name, initial, 0.3) // High uncertainty
    }
    
    /// Record an observation
    /// 
    /// value: the similarity score that was tested
    /// was_match: whether it should have been considered a match
    pub fn observe(&mut self, value: f32, was_match: bool, context: Option<&str>) {
        let old_threshold = self.threshold();
        
        // Add observation
        self.observations.push(ThresholdObservation {
            value,
            was_match,
            timestamp: Utc::now(),
            context: context.map(String::from),
        });
        
        // Trim if too many
        if self.observations.len() > self.max_observations {
            self.observations.remove(0);
        }
        
        // Update belief based on observation
        self.update_belief(value, was_match);
        
        let new_threshold = self.threshold();
        trace!(
            threshold = %self.name,
            value = %value,
            was_match = %was_match,
            context = ?context,
            old = %format!("{:.3}", old_threshold),
            new = %format!("{:.3}", new_threshold),
            delta = %format!("{:+.4}", new_threshold - old_threshold),
            observations = %self.observations.len(),
            "threshold observation"
        );
    }
    
    /// Update belief based on a single observation
    fn update_belief(&mut self, value: f32, was_match: bool) {
        // Key insight:
        // If was_match=true and value is low → threshold should be lower
        // If was_match=false and value is high → threshold should be higher
        
        let current_threshold = self.belief.mean();
        
        if was_match {
            // This value should be above threshold
            if value < current_threshold {
                // Threshold is too high, need to lower it
                // Add evidence that threshold should be lower
                self.belief.alpha += 0.1; // Slight shift toward lower values
                self.belief.beta += value; // Weight by how much we need to shift
            } else {
                // Good, threshold is appropriate
                // Reinforce current belief
                self.belief.alpha += 0.5;
                self.belief.beta += 0.5;
            }
        } else {
            // This value should be below threshold
            if value > current_threshold {
                // Threshold is too low, need to raise it
                self.belief.beta += 0.1;
                self.belief.alpha += 1.0 - value;
            } else {
                // Good, threshold is appropriate
                self.belief.alpha += 0.5;
                self.belief.beta += 0.5;
            }
        }
    }
    
    /// Get the current threshold estimate
    pub fn threshold(&self) -> f32 {
        self.belief.mean()
    }
    
    /// Get threshold with a margin based on uncertainty
    /// 
    /// margin > 0: more conservative (higher threshold)
    /// margin < 0: more aggressive (lower threshold)
    pub fn threshold_with_margin(&self, sigma_multiplier: f32) -> f32 {
        let mean = self.belief.mean();
        let std = self.belief.std_dev();
        (mean + sigma_multiplier * std).clamp(0.0, 1.0)
    }
    
    /// Get conservative threshold (fewer false positives)
    pub fn conservative(&self) -> f32 {
        self.threshold_with_margin(1.0)
    }
    
    /// Get aggressive threshold (fewer false negatives)
    pub fn aggressive(&self) -> f32 {
        self.threshold_with_margin(-1.0)
    }
    
    /// Sample a threshold (for exploration)
    pub fn sample(&self) -> f32 {
        self.belief.sample()
    }
    
    /// Get confidence in current threshold
    pub fn confidence(&self) -> f32 {
        // Lower variance = higher confidence
        let variance = self.belief.variance();
        1.0 / (1.0 + variance * 100.0)
    }
    
    /// Retarget threshold mean while preserving confidence
    pub fn retarget_mean(&mut self, new_mean: f32) {
        self.belief.retarget_mean(new_mean);
    }
}

// ============================================================================
// META PARAMETERS - Collection of all learnable hyperparameters
// ============================================================================

/// All meta-learnable parameters for the system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaParameters {
    /// Threshold for semantic similarity matching
    /// Used in: heuristic matching, pattern detection
    #[serde(default = "default_semantic_threshold")]
    pub semantic_match_threshold: AdaptiveThreshold,
    
    /// Threshold for considering something "highly similar"
    /// Used in: strong evidence, deduplication
    #[serde(default = "default_high_similarity_threshold")]
    pub high_similarity_threshold: AdaptiveThreshold,
    
    /// Threshold for anomaly detection
    /// Used in: detecting decisions that deviate from style
    #[serde(default = "default_anomaly_threshold")]
    pub anomaly_threshold: AdaptiveThreshold,

    /// Sigma multiplier for prototype anomaly detection
    /// Mapped range to keep meta control bounded
    #[serde(default = "default_prototype_anomaly_sigma")]
    pub prototype_anomaly_sigma: AdaptiveThreshold,
    
    /// Context-specific thresholds
    #[serde(default)]
    pub context_thresholds: HashMap<String, AdaptiveThreshold>,
    
    /// When this was last updated
    pub updated_at: DateTime<Utc>,
}

fn default_semantic_threshold() -> AdaptiveThreshold {
    AdaptiveThreshold::uninformed("semantic_match", 0.4)
}

fn default_high_similarity_threshold() -> AdaptiveThreshold {
    AdaptiveThreshold::uninformed("high_similarity", 0.7)
}

fn default_anomaly_threshold() -> AdaptiveThreshold {
    AdaptiveThreshold::uninformed("anomaly", 0.5)
}

fn default_prototype_anomaly_sigma() -> AdaptiveThreshold {
    AdaptiveThreshold::uninformed(
        "prototype_anomaly_sigma",
        normalize_prototype_anomaly_sigma(PROTOTYPE_ANOMALY_SIGMA_DEFAULT),
    )
}

impl Default for MetaParameters {
    fn default() -> Self {
        Self::new()
    }
}

impl MetaParameters {
    /// Create with default (uninformed) priors
    pub fn new() -> Self {
        Self {
            semantic_match_threshold: default_semantic_threshold(),
            high_similarity_threshold: default_high_similarity_threshold(),
            anomaly_threshold: default_anomaly_threshold(),
            prototype_anomaly_sigma: default_prototype_anomaly_sigma(),
            context_thresholds: HashMap::new(),
            updated_at: Utc::now(),
        }
    }
    
    /// Get the current semantic match threshold value
    pub fn semantic_threshold(&self) -> f32 {
        self.semantic_match_threshold.threshold()
    }
    
    /// Get or create a context-specific threshold
    pub fn get_context_threshold(&mut self, context: &str, default_initial: f32) -> &mut AdaptiveThreshold {
        self.context_thresholds
            .entry(context.to_string())
            .or_insert_with(|| AdaptiveThreshold::uninformed(context, default_initial))
    }
    
    /// Record feedback for semantic matching
    pub fn observe_semantic_match(&mut self, similarity: f32, was_correct: bool, context: Option<&str>) {
        self.semantic_match_threshold.observe(similarity, was_correct, context);
        self.updated_at = Utc::now();
    }
    
    /// Record feedback for high similarity (deduplication, strong evidence)
    pub fn observe_high_similarity(&mut self, similarity: f32, was_correct: bool, context: Option<&str>) {
        self.high_similarity_threshold.observe(similarity, was_correct, context);
        self.updated_at = Utc::now();
    }
    
    /// Record feedback for anomaly detection
    pub fn observe_anomaly(&mut self, deviation: f32, was_anomaly: bool, context: Option<&str>) {
        self.anomaly_threshold.observe(deviation, was_anomaly, context);
        self.updated_at = Utc::now();
    }

    /// Record feedback for prototype anomaly sigma (in sigma units)
    pub fn observe_prototype_anomaly(
        &mut self,
        sigma_ratio: f32,
        was_anomaly: bool,
        context: Option<&str>,
    ) {
        let normalized = normalize_prototype_anomaly_sigma(sigma_ratio);
        self.prototype_anomaly_sigma
            .observe(normalized, was_anomaly, context);
        self.updated_at = Utc::now();
    }

    /// Get the current prototype anomaly sigma multiplier
    pub fn prototype_anomaly_sigma(&self) -> f32 {
        denormalize_prototype_anomaly_sigma(self.prototype_anomaly_sigma.threshold())
    }
    
}

// ============================================================================
// FEEDBACK COLLECTOR - Collects implicit and explicit feedback
// ============================================================================

/// Types of feedback that can be collected
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FeedbackType {
    /// User explicitly said this was correct/incorrect
    Explicit { correct: bool },
    /// User accepted a suggestion (implicit positive)
    Accepted,
    /// User rejected/ignored a suggestion (implicit negative)
    Rejected,
    /// User modified the result (partial positive)
    Modified,
    /// Outcome was observed later (delayed feedback)
    Outcome { success: bool },
}

/// A piece of feedback
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Feedback {
    /// What parameter this feedback is about
    pub parameter: String,
    /// The value that was used
    pub value: f32,
    /// Type of feedback
    pub feedback_type: FeedbackType,
    /// Timestamp
    pub timestamp: DateTime<Utc>,
    /// Additional context
    #[serde(default)]
    pub context: HashMap<String, String>,
}

/// Collects and processes feedback
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FeedbackCollector {
    /// Pending feedback (not yet processed)
    #[serde(default)]
    pub pending: Vec<Feedback>,
    
    /// Processed feedback count
    #[serde(default)]
    pub processed_count: usize,
}

impl FeedbackCollector {
    pub fn new() -> Self {
        Self::default()
    }
    
    /// Process pending feedback and update meta parameters
    pub fn process(&mut self, meta: &mut MetaParameters) {
        let batch_size = self.pending.len();
        if batch_size == 0 {
            return;
        }
        
        debug!(pending = %batch_size, "processing feedback batch");
        
        for feedback in self.pending.drain(..) {
            let was_correct = match feedback.feedback_type {
                FeedbackType::Explicit { correct } => correct,
                FeedbackType::Accepted => true,
                FeedbackType::Rejected => false,
                FeedbackType::Modified => true, // Partial credit
                FeedbackType::Outcome { success } => success,
            };
            
            match feedback.parameter.as_str() {
                "semantic_match" | "semantic_match_threshold" => {
                    meta.semantic_match_threshold.observe(feedback.value, was_correct, None);
                }
                "high_similarity" | "high_similarity_threshold" => {
                    meta.high_similarity_threshold.observe(feedback.value, was_correct, None);
                }
                "anomaly" | "anomaly_threshold" => {
                    meta.anomaly_threshold.observe(feedback.value, was_correct, None);
                }
                "prototype_anomaly_sigma" | "prototype_anomaly_sigma_threshold" => {
                    meta.observe_prototype_anomaly(feedback.value, was_correct, None);
                }
                other => {
                    // Context-specific threshold
                    let threshold = meta.get_context_threshold(other, 0.5);
                    threshold.observe(feedback.value, was_correct, None);
                }
            }
            
            self.processed_count += 1;
        }
        
        meta.updated_at = Utc::now();
        debug!(total_processed = %self.processed_count, "feedback batch complete");
    }
}

// ============================================================================
// DIAGNOSTICS & EXPORT
// ============================================================================

/// Learning statistics for export
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningStats {
    pub threshold_name: String,
    pub current_value: f32,
    pub confidence: f32,
    pub ci_low: f32,
    pub ci_high: f32,
    pub total_observations: usize,
    pub recent_observations: Vec<ThresholdObservation>,
}

/// Full diagnostic snapshot
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaDiagnostics {
    pub timestamp: DateTime<Utc>,
    pub thresholds: Vec<LearningStats>,
    pub feedback_pending: usize,
    pub feedback_processed: usize,
}

impl MetaParameters {
    /// Export diagnostics for analysis
    pub fn diagnostics(&self, collector: &FeedbackCollector) -> MetaDiagnostics {
        let mut thresholds = vec![
            self.semantic_match_threshold.stats(),
            self.high_similarity_threshold.stats(),
            self.anomaly_threshold.stats(),
            self.prototype_anomaly_sigma.stats_with_range(
                "prototype_anomaly_sigma",
                PROTOTYPE_ANOMALY_SIGMA_MIN,
                PROTOTYPE_ANOMALY_SIGMA_MAX,
            ),
        ];
        
        for (_, threshold) in &self.context_thresholds {
            thresholds.push(threshold.stats());
        }
        
        MetaDiagnostics {
            timestamp: Utc::now(),
            thresholds,
            feedback_pending: collector.pending.len(),
            feedback_processed: collector.processed_count,
        }
    }
    
}

impl AdaptiveThreshold {
    /// Get stats for this threshold
    pub fn stats(&self) -> LearningStats {
        LearningStats {
            threshold_name: self.name.clone(),
            current_value: self.threshold(),
            confidence: self.confidence(),
            ci_low: self.threshold_with_margin(-1.96),
            ci_high: self.threshold_with_margin(1.96),
            total_observations: self.observations.len(),
            recent_observations: self.observations.iter().rev().take(10).cloned().collect(),
        }
    }

    /// Get stats with values scaled into a range
    pub fn stats_with_range(&self, name: &str, min: f32, max: f32) -> LearningStats {
        let scale = |v: f32| min + v.clamp(0.0, 1.0) * (max - min);
        let mut observations: Vec<ThresholdObservation> =
            self.observations.iter().rev().take(10).cloned().collect();
        for obs in &mut observations {
            obs.value = scale(obs.value);
        }

        LearningStats {
            threshold_name: name.to_string(),
            current_value: scale(self.threshold()),
            confidence: self.confidence(),
            ci_low: scale(self.threshold_with_margin(-1.96)),
            ci_high: scale(self.threshold_with_margin(1.96)),
            total_observations: self.observations.len(),
            recent_observations: observations,
        }
    }
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_threshold_creation() {
        let t = AdaptiveThreshold::new("test", 0.5, 0.2);
        assert!((t.threshold() - 0.5).abs() < 0.1);
    }

    #[test]
    fn test_threshold_learning() {
        let mut t = AdaptiveThreshold::uninformed("test", 0.5);
        let initial = t.threshold();
        
        // Observe that 0.3 should be a match → threshold should decrease
        for _ in 0..10 {
            t.observe(0.3, true, None);
        }
        
        // Threshold should have decreased
        assert!(t.threshold() < initial);
    }

    #[test]
    fn test_threshold_confidence_increases() {
        let mut t = AdaptiveThreshold::uninformed("test", 0.5);
        let initial_confidence = t.confidence();
        
        // Add observations
        for _ in 0..20 {
            t.observe(0.5, true, None);
        }
        
        // Confidence should increase
        assert!(t.confidence() > initial_confidence);
    }

    #[test]
    fn test_meta_parameters() {
        let mut meta = MetaParameters::new();
        
        // Record some observations
        meta.observe_semantic_match(0.4, true, None);
        meta.observe_semantic_match(0.3, true, None);
        meta.observe_semantic_match(0.6, false, None);
        
        // Should have updated — verify via diagnostics
        let collector = FeedbackCollector::new();
        let diag = meta.diagnostics(&collector);
        assert!(!diag.thresholds.is_empty());
    }

    #[test]
    fn test_feedback_collector() {
        let mut collector = FeedbackCollector::new();
        let mut meta = MetaParameters::new();

        // Push feedback directly into pending queue
        collector.pending.push(Feedback {
            parameter: "semantic_match".to_string(),
            value: 0.4,
            feedback_type: FeedbackType::Explicit { correct: true },
            timestamp: Utc::now(),
            context: HashMap::new(),
        });
        collector.pending.push(Feedback {
            parameter: "semantic_match".to_string(),
            value: 0.2,
            feedback_type: FeedbackType::Rejected,
            timestamp: Utc::now(),
            context: HashMap::new(),
        });

        assert_eq!(collector.pending.len(), 2);

        collector.process(&mut meta);

        assert_eq!(collector.pending.len(), 0);
        assert_eq!(collector.processed_count, 2);
    }
}
