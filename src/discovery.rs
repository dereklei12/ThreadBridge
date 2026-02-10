//! Discovery - Automatic Heuristic Discovery via Clustering
//!
//! This module automatically discovers meta-heuristics from decision patterns.
//!
//! ## Core Insight
//!
//! Heuristics are not what you tell the system.
//! They are patterns the system DISCOVERS from your behavior.
//!
//! "When I see X, I do Y" emerges naturally from clustering similar decisions.

use crate::belief::Belief;
use crate::embedding::cosine_similarity;
use crate::semantic::centroid_from_vectors;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A discovered heuristic pattern
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredHeuristic {
    /// Unique identifier
    pub id: String,

    /// Auto-generated name based on cluster content
    pub name: String,

    /// The trigger pattern (centroid of cluster)
    pub trigger_prototype: Vec<f32>,

    /// Example triggers from the cluster
    pub example_triggers: Vec<String>,

    /// The response pattern
    pub response_pattern: String,

    /// Example responses from the cluster
    pub example_responses: Vec<String>,

    /// Confidence in this heuristic
    pub confidence: Belief,

    /// Number of decisions in this cluster
    pub evidence_count: usize,

    /// Cluster coherence (tightness)
    pub coherence: f32,

    /// When this heuristic was discovered
    pub discovered_at: DateTime<Utc>,

    /// When this heuristic was last reinforced
    pub last_reinforced: DateTime<Utc>,
}

/// A decision record for clustering
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DecisionRecord {
    pub id: String,
    pub problem_type: String,
    pub decision: String,
    pub rationale: Option<String>,
    pub embedding: Vec<f32>,
    pub outcome_success: Option<bool>,
    pub timestamp: DateTime<Utc>,
}

/// Heuristic discovery engine using clustering
pub struct HeuristicDiscovery {
    /// Minimum cluster size to form a heuristic
    pub min_cluster_size: usize,
    /// Similarity threshold for clustering
    pub similarity_threshold: f32,
    /// Maximum heuristics to discover
    pub max_heuristics: usize,
}

impl Default for HeuristicDiscovery {
    fn default() -> Self {
        Self {
            min_cluster_size: 3,
            similarity_threshold: 0.7,
            max_heuristics: 20,
        }
    }
}

impl HeuristicDiscovery {
    /// Create with custom parameters
    pub fn new(min_cluster_size: usize, similarity_threshold: f32) -> Self {
        Self {
            min_cluster_size,
            similarity_threshold,
            max_heuristics: 20,
        }
    }

    /// Discover heuristics from decision records
    ///
    /// Uses a simple greedy clustering approach:
    /// 1. Sort decisions by timestamp (recent first)
    /// 2. For each decision, find similar decisions
    /// 3. If cluster is large enough, extract as heuristic
    pub fn discover(&self, decisions: &[DecisionRecord]) -> Vec<DiscoveredHeuristic> {
        if decisions.len() < self.min_cluster_size {
            return Vec::new();
        }

        // Group by problem type first
        let mut by_problem_type: HashMap<String, Vec<&DecisionRecord>> = HashMap::new();
        for decision in decisions {
            by_problem_type
                .entry(decision.problem_type.clone())
                .or_default()
                .push(decision);
        }

        let mut heuristics = Vec::new();

        // Find clusters within each problem type
        for (problem_type, type_decisions) in by_problem_type {
            if type_decisions.len() < self.min_cluster_size {
                continue;
            }

            // Simple greedy clustering
            let clusters = self.cluster_decisions(&type_decisions);

            for cluster in clusters {
                if cluster.len() >= self.min_cluster_size {
                    if let Some(heuristic) = self.extract_heuristic(&problem_type, &cluster) {
                        heuristics.push(heuristic);

                        if heuristics.len() >= self.max_heuristics {
                            break;
                        }
                    }
                }
            }

            if heuristics.len() >= self.max_heuristics {
                break;
            }
        }

        // Sort by confidence
        heuristics.sort_by(|a, b| {
            b.confidence
                .mean()
                .partial_cmp(&a.confidence.mean())
                .unwrap()
        });

        heuristics
    }

    /// Simple greedy clustering
    fn cluster_decisions<'a>(
        &self,
        decisions: &[&'a DecisionRecord],
    ) -> Vec<Vec<&'a DecisionRecord>> {
        let mut clusters: Vec<Vec<&DecisionRecord>> = Vec::new();
        let mut assigned: Vec<bool> = vec![false; decisions.len()];

        for i in 0..decisions.len() {
            if assigned[i] {
                continue;
            }

            let mut cluster = vec![decisions[i]];
            assigned[i] = true;

            // Find similar decisions
            for j in (i + 1)..decisions.len() {
                if assigned[j] {
                    continue;
                }

                let similarity =
                    cosine_similarity(&decisions[i].embedding, &decisions[j].embedding);

                if similarity >= self.similarity_threshold {
                    cluster.push(decisions[j]);
                    assigned[j] = true;
                }
            }

            if cluster.len() >= self.min_cluster_size {
                clusters.push(cluster);
            }
        }

        clusters
    }

    /// Extract a heuristic from a cluster
    fn extract_heuristic(
        &self,
        problem_type: &str,
        cluster: &[&DecisionRecord],
    ) -> Option<DiscoveredHeuristic> {
        if cluster.is_empty() {
            return None;
        }

        // Compute centroid
        let embeddings: Vec<Vec<f32>> = cluster.iter().map(|d| d.embedding.clone()).collect();
        let centroid = centroid_from_vectors(&embeddings)?;

        // Compute coherence (average pairwise similarity)
        let coherence = self.compute_coherence(&embeddings, &centroid);

        // Extract examples
        let example_triggers: Vec<String> = cluster
            .iter()
            .take(3)
            .map(|d| d.decision.clone())
            .collect();

        // Find common response pattern (most common rationale)
        let response_pattern = self.extract_common_pattern(cluster);

        // Count successful outcomes
        let successful = cluster
            .iter()
            .filter(|d| d.outcome_success == Some(true))
            .count();
        let failed = cluster
            .iter()
            .filter(|d| d.outcome_success == Some(false))
            .count();

        let confidence = Belief::from_evidence(successful as u32, failed as u32);

        let now = Utc::now();

        Some(DiscoveredHeuristic {
            id: uuid::Uuid::new_v4().to_string(),
            name: format!("{} pattern", problem_type),
            trigger_prototype: centroid,
            example_triggers,
            response_pattern,
            example_responses: cluster
                .iter()
                .filter_map(|d| d.rationale.clone())
                .take(3)
                .collect(),
            confidence,
            evidence_count: cluster.len(),
            coherence,
            discovered_at: now,
            last_reinforced: now,
        })
    }

    /// Compute cluster coherence
    fn compute_coherence(&self, embeddings: &[Vec<f32>], centroid: &[f32]) -> f32 {
        if embeddings.is_empty() {
            return 0.0;
        }

        let total_sim: f32 = embeddings
            .iter()
            .map(|e| cosine_similarity(e, centroid))
            .sum();

        total_sim / embeddings.len() as f32
    }

    /// Extract common pattern from rationales
    fn extract_common_pattern(&self, cluster: &[&DecisionRecord]) -> String {
        // Collect rationales
        let rationales: Vec<&str> = cluster
            .iter()
            .filter_map(|d| d.rationale.as_deref())
            .collect();

        if rationales.is_empty() {
            // Fall back to using decision text
            return cluster
                .first()
                .map(|d| d.decision.clone())
                .unwrap_or_else(|| "Pattern detected".to_string());
        }

        // For now, just return the shortest rationale as representative
        // A more sophisticated approach would use LLM summarization
        rationales
            .into_iter()
            .min_by_key(|r| r.len())
            .map(String::from)
            .unwrap_or_else(|| "Pattern detected".to_string())
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    fn make_decision(id: &str, problem_type: &str, decision: &str, seed: f32) -> DecisionRecord {
        let embedding: Vec<f32> = (0..384).map(|i| (seed + i as f32 * 0.01).sin()).collect();
        DecisionRecord {
            id: id.to_string(),
            problem_type: problem_type.to_string(),
            decision: decision.to_string(),
            rationale: Some(format!("Rationale for {}", decision)),
            embedding,
            outcome_success: Some(true),
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn test_discover_heuristics() {
        let discovery = HeuristicDiscovery::new(2, 0.9);

        // Create similar decisions
        let decisions = vec![
            make_decision("1", "api-design", "use REST", 1.0),
            make_decision("2", "api-design", "prefer REST", 1.01),
            make_decision("3", "api-design", "REST is good", 1.02),
            make_decision("4", "error-handling", "fail fast", 2.0),
        ];

        let heuristics = discovery.discover(&decisions);

        // Should find at least one heuristic for api-design
        assert!(!heuristics.is_empty() || decisions.len() < 3);
    }


}
