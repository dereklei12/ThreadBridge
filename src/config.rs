//! Configuration System for ThreadBridge
//!
//! Provides a TOML-based configuration system that allows users to customize
//! various parameters without modifying code.
//!
//! ## Configuration File Location
//!
//! The configuration file is loaded from `~/.threadbridge/config.toml`.
//! If the file doesn't exist, default values are used.
//!
//! ## Example Configuration
//!
//! ```toml
//! [embedding]
//! model = "all-MiniLM-L6-v2"
//!
//! [prototype]
//! max_decisions = 100
//! decay_rate = 0.01
//!
//! [discovery]
//! similarity_threshold = 0.7
//! min_cluster_size = 3
//! max_heuristics = 20
//!
//! [auto_scheduler]
//! enable_on_save = true
//! enable_on_load = true
//! extract_every_saves = 6
//! extract_min_traces = 12
//! extract_min_new_traces = 5
//! load_gap_days = 7
//! outcome_sim_floor = 0.55
//!
//! [output]
//! verbosity = "normal"
//! ```

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use tracing::{debug, info, warn};

/// Global configuration instance
static CONFIG: OnceLock<Config> = OnceLock::new();

/// Main configuration structure
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Embedding model configuration
    pub embedding: EmbeddingConfig,

    /// Cognitive prototype configuration
    pub prototype: PrototypeConfig,

    /// Heuristic discovery configuration
    pub discovery: DiscoveryConfig,

    /// Auto scheduler configuration
    pub auto_scheduler: AutoSchedulerConfig,

    /// Output configuration
    pub output: OutputConfig,

    /// Search configuration
    pub search: SearchConfig,
}

/// Embedding model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddingConfig {
    /// Model name for fastembed
    /// Options: "all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2", etc.
    pub model: String,

    /// Vector dimension (usually 384 for MiniLM models)
    pub dimension: usize,
}

/// Cognitive prototype configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PrototypeConfig {
    /// Maximum number of decisions to keep in the rolling window
    pub max_decisions: usize,

    /// Time decay rate per day (e.g., 0.01 means 1% decay per day)
    pub decay_rate: f32,

    /// Anomaly detection threshold in sigma units
    pub anomaly_sigma: f32,
}

/// Heuristic discovery configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscoveryConfig {
    /// Similarity threshold for clustering (0.0-1.0)
    pub similarity_threshold: f32,

    /// Minimum cluster size to form a heuristic
    pub min_cluster_size: usize,

    /// Maximum number of heuristics to discover
    pub max_heuristics: usize,

    /// Minimum coherence score for a discovered heuristic
    pub min_coherence: f32,
}

/// Auto scheduler configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoSchedulerConfig {
    /// Enable background scheduling on save_thread
    pub enable_on_save: bool,
    /// Enable background scheduling on load_thread
    pub enable_on_load: bool,
    /// Run pattern extraction every N saves
    pub extract_every_saves: u64,
    /// Minimum decision traces required to extract patterns
    pub extract_min_traces: usize,
    /// Minimum new traces since last extraction
    pub extract_min_new_traces: usize,
    /// Minimum idle days before running on load
    pub load_gap_days: i64,
    /// Minimum similarity floor for auto outcome matching
    pub outcome_sim_floor: f32,
}

/// Output configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    /// Default verbosity level: "silent", "minimal", "normal", "verbose"
    pub verbosity: String,
}

/// Search configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    /// Default search result limit
    pub default_limit: usize,

    /// Minimum similarity threshold for search results
    pub min_similarity: f32,
}

// ============================================================================
// Default implementations
// ============================================================================

impl Default for Config {
    fn default() -> Self {
        Self {
            embedding: EmbeddingConfig::default(),
            prototype: PrototypeConfig::default(),
            discovery: DiscoveryConfig::default(),
            auto_scheduler: AutoSchedulerConfig::default(),
            output: OutputConfig::default(),
            search: SearchConfig::default(),
        }
    }
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model: "all-MiniLM-L6-v2".to_string(),
            dimension: 384,
        }
    }
}

impl Default for PrototypeConfig {
    fn default() -> Self {
        Self {
            max_decisions: 100,
            decay_rate: 0.01,
            anomaly_sigma: 2.0,
        }
    }
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: 0.7,
            min_cluster_size: 3,
            max_heuristics: 20,
            min_coherence: 0.5,
        }
    }
}

impl Default for AutoSchedulerConfig {
    fn default() -> Self {
        Self {
            enable_on_save: true,
            enable_on_load: true,
            extract_every_saves: 6,
            extract_min_traces: 12,
            extract_min_new_traces: 5,
            load_gap_days: 7,
            outcome_sim_floor: 0.55,
        }
    }
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            verbosity: "normal".to_string(),
        }
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            default_limit: 5,
            min_similarity: 0.3,
        }
    }
}

// ============================================================================
// Configuration loading
// ============================================================================

impl Config {
    /// Get the configuration file path
    pub fn config_path() -> Option<PathBuf> {
        dirs::home_dir().map(|home| home.join(".threadbridge").join("config.toml"))
    }

    /// Load configuration from file or return defaults
    pub fn load() -> Self {
        if let Some(path) = Self::config_path() {
            if path.exists() {
                match fs::read_to_string(&path) {
                    Ok(content) => {
                        match toml::from_str(&content) {
                            Ok(config) => {
                                info!("Loaded configuration from {:?}", path);
                                return config;
                            }
                            Err(e) => {
                                warn!("Failed to parse config file {:?}: {}. Using defaults.", path, e);
                            }
                        }
                    }
                    Err(e) => {
                        warn!("Failed to read config file {:?}: {}. Using defaults.", path, e);
                    }
                }
            } else {
                debug!("No config file found at {:?}. Using defaults.", path);
            }
        }

        Self::default()
    }

    /// Get the global configuration instance (loads on first access)
    pub fn global() -> &'static Config {
        CONFIG.get_or_init(Self::load)
    }

    /// Save current configuration to file
    pub fn save(&self) -> anyhow::Result<()> {
        if let Some(path) = Self::config_path() {
            // Ensure directory exists
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }

            let content = toml::to_string_pretty(self)?;
            fs::write(&path, content)?;
            info!("Saved configuration to {:?}", path);
        }
        Ok(())
    }

    /// Create a default config file if it doesn't exist
    pub fn create_default_if_missing() -> anyhow::Result<bool> {
        if let Some(path) = Self::config_path() {
            if !path.exists() {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, Self::default_toml())?;
                info!("Created default configuration at {:?}", path);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Hand-crafted default config with clean formatting
    fn default_toml() -> &'static str {
        r#"[embedding]
model = "all-MiniLM-L6-v2"
dimension = 384

[prototype]
max_decisions = 100
decay_rate = 0.01
anomaly_sigma = 2.0

[discovery]
similarity_threshold = 0.7
min_cluster_size = 3
max_heuristics = 20
min_coherence = 0.5

[auto_scheduler]
enable_on_save = true
enable_on_load = true
extract_every_saves = 6
extract_min_traces = 12
extract_min_new_traces = 5
load_gap_days = 7
outcome_sim_floor = 0.55

[output]
verbosity = "normal"

[search]
default_limit = 5
min_similarity = 0.3
"#
    }
}

/// Get the maximum heuristics to discover
pub fn discovery_max_heuristics() -> usize {
    Config::global().discovery.max_heuristics
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.embedding.model, "all-MiniLM-L6-v2");
        assert_eq!(config.embedding.dimension, 384);
        assert_eq!(config.prototype.max_decisions, 100);
        assert_eq!(config.discovery.similarity_threshold, 0.7);
    }

    #[test]
    fn test_config_serialization() {
        let config = Config::default();
        let toml_str = toml::to_string_pretty(&config).unwrap();
        assert!(toml_str.contains("all-MiniLM-L6-v2"));

        let parsed: Config = toml::from_str(&toml_str).unwrap();
        assert_eq!(parsed.embedding.model, config.embedding.model);
    }

    #[test]
    fn test_default_toml_parses_to_defaults() {
        let from_toml: Config = toml::from_str(Config::default_toml()).unwrap();
        let defaults = Config::default();
        assert_eq!(from_toml.embedding.model, defaults.embedding.model);
        assert_eq!(from_toml.embedding.dimension, defaults.embedding.dimension);
        assert_eq!(from_toml.prototype.max_decisions, defaults.prototype.max_decisions);
        assert!((from_toml.prototype.decay_rate - defaults.prototype.decay_rate).abs() < 1e-6);
        assert!((from_toml.prototype.anomaly_sigma - defaults.prototype.anomaly_sigma).abs() < 1e-6);
        assert!((from_toml.discovery.similarity_threshold - defaults.discovery.similarity_threshold).abs() < 1e-6);
        assert_eq!(from_toml.discovery.min_cluster_size, defaults.discovery.min_cluster_size);
        assert_eq!(from_toml.discovery.max_heuristics, defaults.discovery.max_heuristics);
        assert!((from_toml.discovery.min_coherence - defaults.discovery.min_coherence).abs() < 1e-6);
        assert_eq!(from_toml.auto_scheduler.enable_on_save, defaults.auto_scheduler.enable_on_save);
        assert_eq!(from_toml.auto_scheduler.enable_on_load, defaults.auto_scheduler.enable_on_load);
        assert_eq!(from_toml.auto_scheduler.extract_every_saves, defaults.auto_scheduler.extract_every_saves);
        assert_eq!(from_toml.auto_scheduler.extract_min_traces, defaults.auto_scheduler.extract_min_traces);
        assert_eq!(from_toml.auto_scheduler.extract_min_new_traces, defaults.auto_scheduler.extract_min_new_traces);
        assert_eq!(from_toml.auto_scheduler.load_gap_days, defaults.auto_scheduler.load_gap_days);
        assert!((from_toml.auto_scheduler.outcome_sim_floor - defaults.auto_scheduler.outcome_sim_floor).abs() < 1e-6);
        assert_eq!(from_toml.output.verbosity, defaults.output.verbosity);
        assert_eq!(from_toml.search.default_limit, defaults.search.default_limit);
        assert!((from_toml.search.min_similarity - defaults.search.min_similarity).abs() < 1e-6);
    }

    #[test]
    fn test_partial_config() {
        // Test that partial TOML still works with defaults
        let partial = r#"
[embedding]
model = "custom-model"
"#;
        let config: Config = toml::from_str(partial).unwrap();
        assert_eq!(config.embedding.model, "custom-model");
        // Other values should be defaults
        assert_eq!(config.prototype.max_decisions, 100);
    }
}
