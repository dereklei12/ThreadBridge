//! Semantic Space - Vector-based Semantic Understanding
//!
//! This module replaces all keyword matching with semantic similarity.
//! 
//! ## Core Insight
//! 
//! Everything is a vector. Semantic distance = cognitive distance.
//! 
//! Instead of:
//! ```rust
//! if text.contains("simple") || text.contains("minimal") { ... }
//! ```
//! 
//! We use:
//! ```rust
//! let similarity = semantic.similarity(text_embedding, minimalism_prototype);
//! if similarity > threshold { ... }
//! ```

use crate::embedding::cosine_similarity;
use serde::{Deserialize, Serialize};

/// A point in semantic space
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticPoint {
    /// The embedding vector
    pub vector: Vec<f32>,
    /// Original text (for debugging)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_text: Option<String>,
}

impl SemanticPoint {
    /// Create from an embedding vector (alias for from_vector)
    pub fn new(vector: Vec<f32>) -> Self {
        Self::from_vector(vector)
    }
    
    /// Create from an embedding vector
    pub fn from_vector(vector: Vec<f32>) -> Self {
        Self {
            vector,
            source_text: None,
        }
    }

    /// Similarity to another point
    pub fn similarity(&self, other: &SemanticPoint) -> f32 {
        cosine_similarity(&self.vector, &other.vector)
    }
}

/// Compute the centroid from raw vectors
pub fn centroid_from_vectors(vectors: &[Vec<f32>]) -> Option<Vec<f32>> {
    if vectors.is_empty() {
        return None;
    }

    let dim = vectors[0].len();
    let n = vectors.len() as f32;

    let mut sum = vec![0.0f32; dim];
    for v in vectors {
        for (i, val) in v.iter().enumerate() {
            sum[i] += val;
        }
    }

    Some(sum.into_iter().map(|v| v / n).collect())
}

/// Compute dispersion from raw vectors
pub fn dispersion_from_vectors(vectors: &[Vec<f32>], center: &[f32]) -> f32 {
    if vectors.is_empty() {
        return 0.0;
    }

    let total_dist: f32 = vectors
        .iter()
        .map(|v| {
            v.iter()
                .zip(center.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt()
        })
        .sum();

    total_dist / vectors.len() as f32
}

/// A semantic region defined by a center and radius
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRegion {
    /// Center of the region
    pub center: SemanticPoint,
    /// Radius (in similarity space, 1.0 - similarity_threshold)
    pub radius: f32,
    /// Label for this region
    pub label: String,
}

impl SemanticRegion {
    /// Create a new region from a center point
    pub fn new(label: &str, center: SemanticPoint, radius: f32) -> Self {
        Self {
            center,
            radius,
            label: label.to_string(),
        }
    }

    /// Get the membership strength (0.0 = outside, 1.0 = at center)
    pub fn membership(&self, point: &SemanticPoint) -> f32 {
        let sim = self.center.similarity(point);
        let threshold = 1.0 - self.radius;
        if sim < threshold {
            0.0
        } else {
            (sim - threshold) / self.radius
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semantic_point_similarity() {
        let p1 = SemanticPoint::from_vector(vec![1.0, 0.0, 0.0]);
        let p2 = SemanticPoint::from_vector(vec![1.0, 0.0, 0.0]);
        let p3 = SemanticPoint::from_vector(vec![0.0, 1.0, 0.0]);

        assert!((p1.similarity(&p2) - 1.0).abs() < 0.01);
        assert!(p1.similarity(&p3).abs() < 0.01);
    }

    #[test]
    fn test_centroid() {
        let vectors = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ];

        let center = centroid_from_vectors(&vectors).unwrap();
        assert!((center[0] - 0.5).abs() < 0.01);
        assert!((center[1] - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_semantic_region() {
        let center = SemanticPoint::from_vector(vec![1.0, 0.0, 0.0]);
        let region = SemanticRegion::new("test", center, 0.3);

        let inside = SemanticPoint::from_vector(vec![0.95, 0.1, 0.0]);
        let outside = SemanticPoint::from_vector(vec![0.0, 1.0, 0.0]);

        assert!(region.membership(&inside) > 0.0);
        assert!(region.membership(&outside) == 0.0);
    }
}
