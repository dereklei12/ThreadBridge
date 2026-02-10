//! Vector Store for semantic search
//!
//! This module provides in-memory vector storage with cosine similarity search.
//! Vectors are persisted to disk as part of the thread data.

use crate::embedding::cosine_similarity;
use crate::types::{Fact, SearchResult};
use tracing::debug;

/// In-memory vector store for a thread
pub struct VectorStore {
    /// Facts with their embeddings
    facts: Vec<Fact>,
}

impl VectorStore {
    /// Create a new empty vector store
    pub fn new() -> Self {
        Self { facts: Vec::new() }
    }

    /// Create a vector store from existing facts
    pub fn from_facts(facts: Vec<Fact>) -> Self {
        Self { facts }
    }

    /// Search for similar facts using cosine similarity
    ///
    /// Returns facts sorted by similarity score (highest first)
    pub fn search(&self, query_embedding: &[f32], limit: usize, threshold: f32) -> Vec<SearchResult> {
        let mut results: Vec<SearchResult> = self.facts
            .iter()
            .filter_map(|fact| {
                let embedding = fact.embedding.as_ref()?;
                let score = cosine_similarity(query_embedding, embedding);

                if score >= threshold {
                    Some(SearchResult {
                        fact: fact.clone(),
                        score,
                    })
                } else {
                    None
                }
            })
            .collect();

        // Sort by score descending
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        // Take top N results
        results.truncate(limit);

        debug!("Search found {} results (limit: {}, threshold: {})", results.len(), limit, threshold);

        results
    }

}

impl Default for VectorStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::FactCategory;
    use chrono::Utc;

    fn create_test_fact(id: &str, content: &str, embedding: Vec<f32>) -> Fact {
        Fact {
            id: id.to_string(),
            content: content.to_string(),
            category: FactCategory::General,
            confidence: 1.0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            embedding: Some(embedding),
        }
    }

    #[test]
    fn test_from_facts_and_search() {
        let facts = vec![
            create_test_fact("1", "rust programming", vec![1.0, 0.0, 0.0]),
            create_test_fact("2", "python programming", vec![0.9, 0.1, 0.0]),
            create_test_fact("3", "cooking recipes", vec![0.0, 0.0, 1.0]),
        ];

        let store = VectorStore::from_facts(facts);

        // Search with query similar to rust/python
        let query = vec![1.0, 0.0, 0.0];
        let results = store.search(&query, 2, 0.5);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].fact.id, "1"); // Most similar
        assert_eq!(results[1].fact.id, "2"); // Second most similar
    }

    #[test]
    fn test_empty_store() {
        let store = VectorStore::new();
        let results = store.search(&[1.0, 0.0, 0.0], 10, 0.0);
        assert!(results.is_empty());
    }
}
