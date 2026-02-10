//! Insight Engine - Structured Cognitive Insights
//!
//! ## Design Philosophy
//!
//! This module returns **structured data only**, not human-readable messages.
//! The calling LLM (e.g., Claude Code) should generate appropriate messages
//! based on the user's language and context.
//!
//! ## Key Principles
//!
//! - All output is structured (enums, numbers, booleans)
//! - No hardcoded strings in any language
//! - Pattern detection uses semantic similarity, not keywords
//! - Style emerges from decision history, not presets

use crate::embedding::EmbeddingService;
use crate::episteme::{Episteme, OutputVerbosity};
use crate::types::{
    DetectedPatternData, HeuristicUpdateData, PatternType,
    SaveSummary,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Session insight - structured data returned by save_thread
/// 
/// NOTE: This struct contains NO human-readable messages.
/// The calling LLM should generate appropriate messages based on this data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInsight {
    /// Statistics about this save operation
    pub summary: SaveSummary,
    
    /// Whether the insight contains meaningful data worth displaying
    pub has_meaningful_data: bool,
}

/// Insight engine - generates structured insights
pub struct InsightEngine;

impl InsightEngine {
    /// Generate session insight with structured data only
    ///
    /// Returns pure data that the calling LLM can use to generate messages.
    pub fn generate_session_insight(
        decisions: &[(String, Option<String>)], // (decision, reason)
        episteme: &Episteme,
        facts_count: usize,
    ) -> SessionInsight {
        let verbosity = &episteme.output_verbosity;
        
        // For Silent mode, return minimal data
        if *verbosity == OutputVerbosity::Silent {
            return SessionInsight {
                summary: SaveSummary {
                    decisions_saved: decisions.len(),
                    facts_updated: facts_count,
                    new_heuristics_discovered: 0,
                    detected_pattern: None,
                    heuristic_updates: vec![],
                },
                has_meaningful_data: false,
            };
        }

        // Detect pattern (structured)
        let detected_pattern = Self::detect_pattern_structured(episteme);

        // Check heuristic updates (structured)
        let heuristic_updates = Self::check_heuristic_updates_structured(decisions, episteme);

        // Determine if there's meaningful data
        let has_meaningful_data = !decisions.is_empty() 
            || detected_pattern.is_some() 
            || !heuristic_updates.is_empty();

        SessionInsight {
            summary: SaveSummary {
                decisions_saved: decisions.len(),
                facts_updated: facts_count,
                new_heuristics_discovered: 0, // Will be set by caller if applicable
                detected_pattern,
                heuristic_updates,
            },
            has_meaningful_data,
        }
    }

    /// Detect thinking pattern - returns structured data only
    fn detect_pattern_structured(episteme: &Episteme) -> Option<DetectedPatternData> {
        let prototype = &episteme.cognitive_prototype;
        
        if !prototype.is_initialized() {
            return None;
        }
        
        let decision_count = prototype.decision_count();
        let uncertainty = prototype.uncertainty;
        
        // Need at least 10 decisions to detect patterns
        if decision_count < 10 {
            return None;
        }
        
        let coherence = (1.0 - uncertainty).clamp(0.0, 1.0);
        
        if coherence < 0.5 {
            // Still in exploratory phase
            Some(DetectedPatternData {
                pattern_type: PatternType::Exploratory,
                confidence: coherence,
                evidence_count: decision_count,
                is_emergent: true,
            })
        } else {
            // Emergent style detected
            Some(DetectedPatternData {
                pattern_type: PatternType::Emergent,
                confidence: coherence,
                evidence_count: decision_count,
                is_emergent: true,
            })
        }
    }

    /// Check heuristic updates - returns structured data only
    fn check_heuristic_updates_structured(
        decisions: &[(String, Option<String>)],
        episteme: &Episteme,
    ) -> Vec<HeuristicUpdateData> {
        let mut updates = Vec::new();
        
        let semantic_threshold = episteme.meta_parameters.semantic_threshold();

        for heuristic in &episteme.meta_heuristics {
            let heuristic_embedding = match &heuristic.embedding {
                Some(emb) => emb,
                None => continue,
            };
            
            for (decision, _) in decisions {
                let decision_embedding = match EmbeddingService::embed(decision) {
                    Ok(emb) => emb,
                    Err(_) => continue,
                };
                
                let similarity = crate::embedding::cosine_similarity(&decision_embedding, heuristic_embedding);
                
                if similarity > semantic_threshold && heuristic.confidence.mean() > 0.5 {
                    updates.push(HeuristicUpdateData {
                        heuristic_name: heuristic.name.clone(),
                        similarity_score: similarity,
                        new_confidence: heuristic.confidence.mean(),
                    });
                    break;
                }
            }
        }

        updates.truncate(3);
        updates
    }

}

/// Load context helper - returns structured data
pub struct LoadContext;

impl LoadContext {
    /// Generate structured load context data
    /// 
    /// Returns structured data instead of human-readable messages.
    pub fn generate_context_data(
        episteme: Option<&Episteme>,
        last_session: Option<DateTime<Utc>>,
    ) -> LoadContextData {
        let days_since_last = last_session.map(|last| {
            Utc::now().signed_duration_since(last).num_days()
        });
        
        let is_long_gap = days_since_last.map_or(false, |days| days > 7);
        
        let high_confidence_heuristics = episteme
            .map(|ep| {
                ep.meta_heuristics
                    .iter()
                    .filter(|h| h.confidence.mean() > 0.85)
                    .count()
            })
            .unwrap_or(0);

        LoadContextData {
            days_since_last_session: days_since_last,
            is_long_gap,
            high_confidence_heuristics,
        }
    }
}

/// Structured load context data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadContextData {
    pub days_since_last_session: Option<i64>,
    pub is_long_gap: bool,
    pub high_confidence_heuristics: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_context_data() {
        let data = LoadContext::generate_context_data(None, None);
        assert!(data.days_since_last_session.is_none());
        assert!(!data.is_long_gap);
        assert_eq!(data.high_confidence_heuristics, 0);
    }
}
