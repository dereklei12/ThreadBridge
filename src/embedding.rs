//! Local Embedding using fastembed
//!
//! This module provides vector embeddings using the fastembed library,
//! which runs entirely locally without any API calls.

use anyhow::{Context, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use tracing::info;

/// Global embedding model instance (lazy loaded)
static EMBEDDING_MODEL: OnceLock<Mutex<Option<TextEmbedding>>> = OnceLock::new();

/// Get global cache directory for embedding models
/// Uses ~/.threadbridge/fastembed_cache so all projects share the same model files
fn get_global_cache_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".threadbridge")
        .join("fastembed_cache")
}

/// Get or initialize the embedding model
fn get_model() -> Result<&'static Mutex<Option<TextEmbedding>>> {
    let mutex = EMBEDDING_MODEL.get_or_init(|| Mutex::new(None));
    
    // Check if model is initialized
    {
        let guard = mutex.lock().unwrap();
        if guard.is_some() {
            return Ok(mutex);
        }
    }
    
    // Initialize the model with global cache directory
    let cache_dir = get_global_cache_dir();
    info!("Initializing embedding model (cache: {:?})...", cache_dir);
    
    let model = TextEmbedding::try_new(
        InitOptions::new(EmbeddingModel::AllMiniLML6V2)
            .with_cache_dir(cache_dir)
            .with_show_download_progress(true)
    ).context("Failed to initialize embedding model")?;
    
    info!("Embedding model initialized successfully");
    
    {
        let mut guard = mutex.lock().unwrap();
        *guard = Some(model);
    }
    
    Ok(mutex)
}

/// Embedding service for generating vector representations of text
pub struct EmbeddingService;

impl EmbeddingService {
    /// Generate embedding for a single text
    pub fn embed(text: &str) -> Result<Vec<f32>> {
        let mutex = get_model()?;
        let guard = mutex.lock().unwrap();
        let model = guard.as_ref().context("Model not initialized")?;
        
        let embeddings = model.embed(vec![text], None)
            .context("Failed to generate embedding")?;
        
        embeddings.into_iter().next()
            .context("No embedding generated")
    }

    /// Generate embeddings for multiple texts
    pub fn embed_batch(texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let mutex = get_model()?;
        let guard = mutex.lock().unwrap();
        let model = guard.as_ref().context("Model not initialized")?;
        
        model.embed(texts.to_vec(), None)
            .context("Failed to generate embeddings")
    }

}

/// Compute cosine similarity between two vectors
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot_product / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical() {
        let v = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![-1.0, -2.0, -3.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim + 1.0).abs() < 1e-6);
    }
}
