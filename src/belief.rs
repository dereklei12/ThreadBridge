//! Belief - Bayesian Confidence with Beta Distribution
//!
//! This module replaces the fake Bayesian confidence with real probability distributions.
//! 
//! ## Core Insight
//! 
//! A confidence of 0.7 is meaningless without knowing the uncertainty.
//! Beta(7, 3) and Beta(70, 30) both have mean 0.7, but vastly different certainty.
//!
//! ## Usage
//!
//! ```rust
//! let mut belief = Belief::uninformed();  // Beta(1,1) = uniform
//! belief.observe_positive();              // saw evidence in favor
//! belief.observe_negative();              // saw evidence against
//! let confidence = belief.mean();         // point estimate
//! let uncertainty = belief.variance();    // how sure are we?
//! let sample = belief.sample();           // Thompson sampling
//! ```

use rand::thread_rng;
use rand_distr::{Beta, Distribution};
use serde::{Deserialize, Serialize};

/// A belief represented as a Beta distribution
/// 
/// Beta(alpha, beta) where:
/// - alpha = 1 + positive_evidence
/// - beta = 1 + negative_evidence
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Belief {
    /// Positive evidence count + 1 (prior)
    pub alpha: f32,
    /// Negative evidence count + 1 (prior)
    pub beta: f32,
    /// Optional time decay factor (0.0 = no decay, 1.0 = fast decay)
    #[serde(default)]
    pub decay_rate: f32,
}

impl Default for Belief {
    fn default() -> Self {
        Self::uninformed()
    }
}

impl PartialEq<f32> for Belief {
    fn eq(&self, other: &f32) -> bool {
        (self.mean() - other).abs() < 0.0001
    }
}

impl PartialOrd<f32> for Belief {
    fn partial_cmp(&self, other: &f32) -> Option<std::cmp::Ordering> {
        self.mean().partial_cmp(other)
    }
}

impl Belief {
    /// Create an uninformed belief (uniform distribution)
    /// 
    /// Beta(1, 1) = uniform distribution over [0, 1]
    /// Represents "I have no idea"
    pub fn uninformed() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            decay_rate: 0.0,
        }
    }

    /// Create a belief with a weak prior
    /// 
    /// Beta(2, 2) = slightly peaked at 0.5
    /// Represents "I think it's roughly 50/50"
    pub fn weak_prior(prior_mean: f32) -> Self {
        // For a weak prior, use small sample size (n=4)
        let n = 4.0;
        Self {
            alpha: prior_mean * n,
            beta: (1.0 - prior_mean) * n,
            decay_rate: 0.0,
        }
    }

    /// Create from existing evidence counts
    pub fn from_evidence(positive: u32, negative: u32) -> Self {
        Self {
            alpha: 1.0 + positive as f32,
            beta: 1.0 + negative as f32,
            decay_rate: 0.0,
        }
    }

    /// Observe a positive outcome (evidence in favor)
    pub fn observe_positive(&mut self) {
        self.alpha += 1.0;
    }

    /// Observe a positive outcome with weight
    pub fn observe_positive_weighted(&mut self, weight: f32) {
        self.alpha += weight.max(0.0);
    }

    /// Observe a negative outcome (evidence against)
    pub fn observe_negative(&mut self) {
        self.beta += 1.0;
    }

    /// Observe a negative outcome with weight
    pub fn observe_negative_weighted(&mut self, weight: f32) {
        self.beta += weight.max(0.0);
    }
    
    /// Return a new belief with positive evidence added (functional style)
    pub fn with_positive(&self, weight: f32) -> Self {
        Self {
            alpha: self.alpha + weight.max(0.0),
            beta: self.beta,
            decay_rate: self.decay_rate,
        }
    }
    
    /// Return a new belief with negative evidence added (functional style)
    pub fn with_negative(&self, weight: f32) -> Self {
        Self {
            alpha: self.alpha,
            beta: self.beta + weight.max(0.0),
            decay_rate: self.decay_rate,
        }
    }

    /// Apply time decay to evidence
    /// 
    /// Older evidence should count less than recent evidence
    pub fn apply_decay(&mut self, time_factor: f32) {
        if self.decay_rate > 0.0 {
            let decay = (-self.decay_rate * time_factor).exp();
            // Move alpha and beta towards 1.0 (uninformed)
            self.alpha = 1.0 + (self.alpha - 1.0) * decay;
            self.beta = 1.0 + (self.beta - 1.0) * decay;
        }
    }

    /// Get the mean (expected value) of the belief
    /// 
    /// This is the point estimate of the probability
    pub fn mean(&self) -> f32 {
        self.alpha / (self.alpha + self.beta)
    }

    /// Get the variance of the belief
    /// 
    /// Low variance = high certainty
    /// High variance = low certainty
    pub fn variance(&self) -> f32 {
        let n = self.alpha + self.beta;
        (self.alpha * self.beta) / (n * n * (n + 1.0))
    }

    /// Get the standard deviation
    pub fn std_dev(&self) -> f32 {
        self.variance().sqrt()
    }

    /// Get the total evidence count
    pub fn evidence_count(&self) -> f32 {
        (self.alpha - 1.0) + (self.beta - 1.0)
    }

    /// Sample from the belief distribution (Thompson Sampling)
    /// 
    /// Used for exploration-exploitation balance:
    /// - Uncertain beliefs produce varied samples
    /// - Certain beliefs produce consistent samples
    pub fn sample(&self) -> f32 {
        let dist = Beta::new(self.alpha as f64, self.beta as f64)
            .unwrap_or_else(|_| Beta::new(1.0, 1.0).unwrap());
        dist.sample(&mut thread_rng()) as f32
    }

    /// Get the 95% credible interval
    pub fn credible_interval_95(&self) -> (f32, f32) {
        // Approximation using normal distribution for large n
        let mean = self.mean();
        let std = self.std_dev();
        (
            (mean - 1.96 * std).max(0.0),
            (mean + 1.96 * std).min(1.0),
        )
    }

    /// Retarget the belief to a new mean while preserving total evidence strength
    /// 
    /// This is useful for gently updating thresholds without discarding confidence.
    pub fn retarget_mean(&mut self, new_mean: f32) {
        let total = self.alpha + self.beta;
        let clamped = new_mean.clamp(0.01, 0.99);
        self.alpha = clamped * total;
        self.beta = (1.0 - clamped) * total;
    }

    /// Check if we have strong evidence (low uncertainty)
    pub fn is_confident(&self, threshold: f32) -> bool {
        self.std_dev() < threshold
    }

    /// Merge two beliefs (combine evidence)
    pub fn merge(&self, other: &Belief) -> Belief {
        Belief {
            // Combine evidence, subtracting shared prior
            alpha: self.alpha + other.alpha - 1.0,
            beta: self.beta + other.beta - 1.0,
            decay_rate: (self.decay_rate + other.decay_rate) / 2.0,
        }
    }

    /// Human-readable description
    pub fn describe(&self) -> String {
        let mean = self.mean();
        let (low, high) = self.credible_interval_95();
        let evidence = self.evidence_count() as u32;
        
        let certainty = if self.std_dev() < 0.05 {
            "very certain"
        } else if self.std_dev() < 0.10 {
            "fairly certain"
        } else if self.std_dev() < 0.15 {
            "somewhat uncertain"
        } else {
            "highly uncertain"
        };

        format!(
            "{:.0}% ({} - based on {} observations, 95% CI: [{:.0}%, {:.0}%])",
            mean * 100.0,
            certainty,
            evidence,
            low * 100.0,
            high * 100.0
        )
    }
}

/// Thompson Sampling for multi-armed bandit problems
/// 
/// Use this for exploration-exploitation in strategy selection
pub struct ThompsonSampler {
    beliefs: Vec<Belief>,
}

impl ThompsonSampler {
    /// Create a new sampler with n arms
    pub fn new(n_arms: usize) -> Self {
        Self {
            beliefs: vec![Belief::uninformed(); n_arms],
        }
    }

    /// Select an arm using Thompson Sampling
    pub fn select_arm(&self) -> usize {
        self.beliefs
            .iter()
            .enumerate()
            .map(|(i, b)| (i, b.sample()))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Get mutable access to beliefs for external initialization
    pub fn beliefs_mut(&mut self) -> &mut [Belief] {
        &mut self.beliefs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uninformed_belief() {
        let b = Belief::uninformed();
        assert!((b.mean() - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_evidence_updates() {
        let mut b = Belief::uninformed();
        
        // Add positive evidence
        for _ in 0..10 {
            b.observe_positive();
        }
        
        // Mean should be around 11/12 ≈ 0.917
        assert!(b.mean() > 0.9);
        assert!(b.evidence_count() as u32 == 10);
    }

    #[test]
    fn test_variance_decreases_with_evidence() {
        // With Beta distribution: mean = alpha / (alpha + beta)
        // For b1: (1+7) / (1+7 + 1+3) = 8/12 = 0.667
        // For b2: (1+70) / (1+70 + 1+30) = 71/102 = 0.696
        // They're close but not exactly equal due to the +1 prior
        let b1 = Belief::from_evidence(7, 3);
        let b2 = Belief::from_evidence(70, 30);
        
        // Both have similar mean (around 0.7)
        assert!((b1.mean() - b2.mean()).abs() < 0.05);
        
        // But b2 has much lower variance (more certain)
        assert!(b2.variance() < b1.variance());
    }

    #[test]
    fn test_thompson_sampling() {
        let sampler = ThompsonSampler::new(3);
        
        // Should be able to select an arm
        let arm = sampler.select_arm();
        assert!(arm < 3);
    }

    #[test]
    fn test_belief_merge() {
        let b1 = Belief::from_evidence(5, 2);
        let b2 = Belief::from_evidence(3, 1);
        let merged = b1.merge(&b2);
        
        // Merged should have combined evidence
        assert!((merged.evidence_count() - 11.0).abs() < 0.01);
    }
}
