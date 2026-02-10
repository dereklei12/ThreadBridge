//! Auto Scheduler - background orchestration for minimal workflows
//!
//! Goals:
//! - Keep user-facing workflow simple (load/save)
//! - Run learning tools opportunistically in the background
//! - Avoid heavy work unless signal quality is high

use crate::config::Config;
use crate::discovery::{DecisionRecord, HeuristicDiscovery};
use crate::embedding::{cosine_similarity, EmbeddingService};
use crate::episteme::Episteme;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use tracing::{debug, info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AutoSchedulerState {
    save_runs: u64,
    last_extract_patterns_at: Option<DateTime<Utc>>,
    last_extract_trace_count: usize,
}

impl Default for AutoSchedulerState {
    fn default() -> Self {
        Self {
            save_runs: 0,
            last_extract_patterns_at: None,
            last_extract_trace_count: 0,
        }
    }
}

#[derive(Debug, Default)]
pub struct AutoRunResult {
    pub modified: bool,
    pub outcomes_applied: usize,
    pub patterns_extracted: bool,
}

pub struct AutoScheduler;

impl AutoScheduler {
    pub fn run_on_save(
        episteme: &mut Episteme,
        project_path: &str,
        summary: Option<&str>,
        pending_items: &[String],
        completed_items: &[String],
    ) -> AutoRunResult {
        let mut result = AutoRunResult::default();
        let config = Config::global();
        if !config.auto_scheduler.enable_on_save {
            return result;
        }
        episteme.ensure_shadow_initialized();

        let mut state = load_state(episteme);
        state.save_runs = state.save_runs.saturating_add(1);

        // Auto outcomes (best-effort, high precision)
        let signals = collect_outcome_signals(summary, pending_items, completed_items);
        if !signals.is_empty() {
            let applied = apply_outcome_signals(episteme, project_path, &signals);
            if applied > 0 {
                result.modified = true;
                result.outcomes_applied = applied;
            }
        }

        // Periodic heuristic discovery (shadow only)
        if should_extract_on_save(episteme, &state, config) {
            let extracted = extract_patterns(episteme);
            if extracted {
                state.last_extract_patterns_at = Some(Utc::now());
                state.last_extract_trace_count = episteme.decision_traces.len();
                result.modified = true;
                result.patterns_extracted = true;
            }
        }

        save_state(episteme, &state);
        result
    }

    pub fn run_on_load(
        episteme: &mut Episteme,
        last_updated_at: Option<DateTime<Utc>>,
    ) -> AutoRunResult {
        let mut result = AutoRunResult::default();
        let config = Config::global();
        if !config.auto_scheduler.enable_on_load {
            return result;
        }
        let Some(last_updated) = last_updated_at else {
            return result;
        };

        let days_since = (Utc::now() - last_updated).num_days();
        if days_since < config.auto_scheduler.load_gap_days {
            return result;
        }

        episteme.ensure_shadow_initialized();

        // Apply temporal decay to heuristics not reinforced in >30 days
        let now = Utc::now();
        for heuristic in &mut episteme.meta_heuristics {
            let days_since = (now - heuristic.updated_at).num_days() as f32;
            if days_since > 30.0 {
                heuristic.confidence.apply_decay(days_since);
                result.modified = true;
            }
        }

        let mut state = load_state(episteme);

        if should_extract_on_load(episteme, &state, config) {
            let extracted = extract_patterns(episteme);
            if extracted {
                state.last_extract_patterns_at = Some(Utc::now());
                state.last_extract_trace_count = episteme.decision_traces.len();
                result.modified = true;
                result.patterns_extracted = true;
            }
        }

        if result.modified {
            save_state(episteme, &state);
        }

        result
    }
}

pub(crate) fn extract_tagged_decisions(text: &str) -> Vec<String> {
    let mut decisions = Vec::new();
    for line in text.lines() {
        let cleaned = strip_list_prefix(line);
        if let Some(decision) = parse_decision_tag(cleaned) {
            if !decision.is_empty() {
                decisions.push(decision);
            }
        }
    }
    decisions
}

fn load_state(episteme: &Episteme) -> AutoSchedulerState {
    episteme
        .metadata
        .get("auto_scheduler_state")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default()
}

fn save_state(episteme: &mut Episteme, state: &AutoSchedulerState) {
    if let Ok(value) = serde_json::to_value(state) {
        episteme
            .metadata
            .insert("auto_scheduler_state".to_string(), value);
    }
}

#[derive(Debug, Clone)]
struct OutcomeSignal {
    text: String,
    success: bool,
}

fn collect_outcome_signals(
    summary: Option<&str>,
    pending_items: &[String],
    completed_items: &[String],
) -> Vec<OutcomeSignal> {
    let mut signals = Vec::new();

    if let Some(summary) = summary {
        for line in summary.lines() {
            let cleaned = strip_list_prefix(line);
            if parse_decision_tag(cleaned).is_some() {
                continue;
            }
            if let Some(signal) = parse_outcome_tag(cleaned) {
                signals.push(signal);
                continue;
            }
            if looks_like_failure(cleaned) {
                signals.push(OutcomeSignal {
                    text: cleaned.to_string(),
                    success: false,
                });
            } else if looks_like_success(cleaned) {
                signals.push(OutcomeSignal {
                    text: cleaned.to_string(),
                    success: true,
                });
            }
        }
    }

    for item in completed_items {
        let cleaned = strip_list_prefix(item);
        if cleaned.is_empty() {
            continue;
        }
        if let Some(signal) = parse_outcome_tag(cleaned) {
            signals.push(signal);
        } else if looks_like_failure(cleaned) {
            signals.push(OutcomeSignal {
                text: cleaned.to_string(),
                success: false,
            });
        } else {
            signals.push(OutcomeSignal {
                text: cleaned.to_string(),
                success: true,
            });
        }
    }

    for item in pending_items {
        let cleaned = strip_list_prefix(item);
        if cleaned.is_empty() {
            continue;
        }
        if let Some(signal) = parse_outcome_tag(cleaned) {
            signals.push(signal);
        } else if looks_like_failure(cleaned) {
            signals.push(OutcomeSignal {
                text: cleaned.to_string(),
                success: false,
            });
        }
    }

    signals
}

fn parse_decision_tag(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();
    let prefixes = [
        "decision:",
        "decision：",
        "dec:",
        "dec：",
        "决策:",
        "决策：",
        "决定:",
        "决定：",
    ];
    for prefix in prefixes {
        if lower.starts_with(prefix) {
            let content = trimmed.get(prefix.len()..)?.trim();
            return Some(content.to_string());
        }
    }
    None
}

fn parse_outcome_tag(line: &str) -> Option<OutcomeSignal> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();

    let success_prefixes = [
        "outcome_success:",
        "outcome_success：",
        "outcome-success:",
        "outcome-success：",
    ];
    for prefix in success_prefixes {
        if lower.starts_with(prefix) {
            let content = trimmed.get(prefix.len()..)?.trim();
            return Some(OutcomeSignal {
                text: content.to_string(),
                success: true,
            });
        }
    }

    let fail_prefixes = [
        "outcome_fail:",
        "outcome_fail：",
        "outcome-fail:",
        "outcome-fail：",
        "outcome_failure:",
        "outcome_failure：",
        "outcome-failure:",
        "outcome-failure：",
    ];
    for prefix in fail_prefixes {
        if lower.starts_with(prefix) {
            let content = trimmed.get(prefix.len()..)?.trim();
            return Some(OutcomeSignal {
                text: content.to_string(),
                success: false,
            });
        }
    }

    if let Some((qualifier, content)) = parse_bracketed_outcome(trimmed) {
        let qualifier_lower = qualifier.to_lowercase();
        if is_success_word(&qualifier_lower) {
            return Some(OutcomeSignal {
                text: content.to_string(),
                success: true,
            });
        }
        if is_failure_word(&qualifier_lower) {
            return Some(OutcomeSignal {
                text: content.to_string(),
                success: false,
            });
        }
    }

    let prefixes = ["outcome:", "outcome：", "结果:", "结果："];
    for prefix in prefixes {
        if lower.starts_with(prefix) {
            let content = trimmed.get(prefix.len()..)?.trim();
            if content.is_empty() {
                return None;
            }
            if looks_like_failure(content) {
                return Some(OutcomeSignal {
                    text: content.to_string(),
                    success: false,
                });
            }
            if looks_like_success(content) {
                return Some(OutcomeSignal {
                    text: content.to_string(),
                    success: true,
                });
            }
            return None;
        }
    }

    None
}

fn parse_bracketed_outcome(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim();
    let lower = trimmed.to_lowercase();
    if !lower.starts_with("outcome") {
        return None;
    }
    let rest = trimmed.get("outcome".len()..)?.trim_start();
    let close = match rest.chars().next()? {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        _ => return None,
    };
    let start = rest.find(close)?;
    let qualifier = rest.get(1..start)?.trim().to_string();
    let after = rest.get(start + 1..)?.trim_start();
    let content = if let Some(stripped) = after.strip_prefix(':') {
        stripped.trim()
    } else if let Some(stripped) = after.strip_prefix('：') {
        stripped.trim()
    } else {
        after
    };
    Some((qualifier, content.to_string()))
}

fn is_success_word(word: &str) -> bool {
    let words = [
        "success",
        "succeeded",
        "passed",
        "ok",
        "done",
        "successes",
        "成功",
        "完成",
        "通过",
    ];
    words.iter().any(|w| word.contains(w))
}

fn is_failure_word(word: &str) -> bool {
    let words = [
        "fail",
        "failed",
        "failure",
        "error",
        "bug",
        "failed",
        "失败",
        "错误",
        "异常",
    ];
    words.iter().any(|w| word.contains(w))
}

fn strip_list_prefix(line: &str) -> &str {
    let trimmed = line.trim_start();
    if trimmed.starts_with("- ") || trimmed.starts_with("* ") || trimmed.starts_with("• ") {
        return trimmed[2..].trim_start();
    }
    if let Some(pos) = trimmed.find('.') {
        if pos > 0 && pos <= 3 && trimmed[..pos].chars().all(|c| c.is_ascii_digit()) {
            return trimmed[pos + 1..].trim_start();
        }
    }
    if let Some(pos) = trimmed.find(')') {
        if pos > 0 && pos <= 3 && trimmed[..pos].chars().all(|c| c.is_ascii_digit()) {
            return trimmed[pos + 1..].trim_start();
        }
    }
    trimmed
}

fn apply_outcome_signals(
    episteme: &mut Episteme,
    project_path: &str,
    signals: &[OutcomeSignal],
) -> usize {
    if signals.is_empty() {
        return 0;
    }

    let base = episteme.meta_parameters.semantic_match_threshold.threshold();
    let min_similarity = base.max(Config::global().auto_scheduler.outcome_sim_floor);
    let mut applied = 0;
    let mut used_traces: HashSet<String> = HashSet::new();

    // Phase 1: Find eligible traces (no outcome yet + same project)
    let eligible_indices: Vec<usize> = episteme
        .decision_traces
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.outcome.is_none() && t.project_path.as_deref() == Some(project_path)
        })
        .map(|(idx, _)| idx)
        .collect();

    if eligible_indices.is_empty() {
        return 0;
    }

    // Phase 2: Backfill missing stored embeddings (needed by other subsystems)
    for &idx in &eligible_indices {
        let trace = &mut episteme.decision_traces[idx];
        if trace.embedding.is_none() {
            if let Ok(emb) = EmbeddingService::embed(&trace.text_for_embedding()) {
                trace.embedding = Some(emb);
            }
        }
    }

    // Phase 3: Batch-embed decision-only text for outcome matching.
    // Outcome signals are short descriptions like "重构了并发模块" which match
    // much better against the raw decision text than against the full structured
    // "Problem: X Decision: Y Rationale: Z" format stored in trace.embedding.
    let decision_texts: Vec<&str> = eligible_indices
        .iter()
        .map(|&idx| episteme.decision_traces[idx].decision.as_str())
        .collect();

    let decision_embeddings = match EmbeddingService::embed_batch(&decision_texts) {
        Ok(embs) => embs,
        Err(e) => {
            warn!("Failed to batch-embed decisions for outcome matching: {}", e);
            return 0;
        }
    };

    // Phase 4: Match signals against decision-only embeddings
    for signal in signals {
        let Ok(signal_embedding) = EmbeddingService::embed(&signal.text) else {
            continue;
        };

        let mut best: Option<(usize, f32)> = None;
        for (i, &idx) in eligible_indices.iter().enumerate() {
            if used_traces.contains(&episteme.decision_traces[idx].id) {
                continue;
            }

            let similarity = cosine_similarity(&decision_embeddings[i], &signal_embedding);
            if similarity >= min_similarity {
                match best {
                    Some((_, best_sim)) if best_sim >= similarity => {}
                    _ => best = Some((idx, similarity)),
                }
            }
        }

        let Some((idx, similarity)) = best else {
            continue;
        };

        let decision_id = episteme.decision_traces[idx].id.clone();
        if used_traces.contains(&decision_id) {
            continue;
        }

        let applied_trace = episteme.apply_outcome_to_trace(
            &decision_id,
            signal.success,
            signal.text.clone(),
            Vec::new(),
        );

        if applied_trace.is_some() {
            used_traces.insert(decision_id);
            applied += 1;
            debug!(
                "Auto-applied outcome (success={}, similarity={:.2})",
                signal.success, similarity
            );
        }
    }

    if applied > 0 {
        info!("Auto outcomes applied: {}", applied);
    }

    applied
}

fn should_extract_on_save(
    episteme: &Episteme,
    state: &AutoSchedulerState,
    config: &Config,
) -> bool {
    let total_traces = episteme.decision_traces.len();
    if total_traces < config.auto_scheduler.extract_min_traces {
        return false;
    }
    if state.save_runs % config.auto_scheduler.extract_every_saves != 0 {
        return false;
    }
    let new_traces = total_traces.saturating_sub(state.last_extract_trace_count);
    new_traces >= config.auto_scheduler.extract_min_new_traces
}

fn should_extract_on_load(
    episteme: &Episteme,
    state: &AutoSchedulerState,
    config: &Config,
) -> bool {
    let total_traces = episteme.decision_traces.len();
    if total_traces < config.auto_scheduler.extract_min_traces {
        return false;
    }
    let new_traces = total_traces.saturating_sub(state.last_extract_trace_count);
    new_traces >= config.auto_scheduler.extract_min_new_traces
}

fn extract_patterns(episteme: &mut Episteme) -> bool {
    let decision_records: Vec<DecisionRecord> = episteme
        .decision_traces
        .iter()
        .filter_map(|trace| {
            trace.embedding.as_ref().map(|emb| DecisionRecord {
                id: trace.id.clone(),
                problem_type: trace.context.problem_type.clone(),
                decision: trace.decision.clone(),
                rationale: trace.rationale.clone(),
                embedding: emb.clone(),
                outcome_success: trace.outcome.as_ref().map(|o| o.success),
                timestamp: trace.timestamp,
            })
        })
        .collect();

    let config = Config::global();
    if decision_records.len() < config.auto_scheduler.extract_min_traces {
        return false;
    }

    let discovery = HeuristicDiscovery::new(
        config.discovery.min_cluster_size,
        config.discovery.similarity_threshold,
    );
    let mut discovered = discovery.discover(&decision_records);
    discovered.retain(|h| h.coherence >= config.discovery.min_coherence);

    if discovered.is_empty() {
        return false;
    }

    let added = episteme.inject_discovered_heuristics(&discovered);

    // Consolidate overlapping heuristics after discovery
    if added > 0 {
        episteme.merge_similar_heuristics();
    }

    added > 0
}

pub(crate) fn looks_like_failure(text: &str) -> bool {
    let lowered = text.to_lowercase();
    let keywords = [
        "fail",
        "failed",
        "failure",
        "error",
        "bug",
        "exception",
        "panic",
        "crash",
        "regression",
        "timeout",
        "broken",
        "hang",
    ];
    let zh_keywords = ["失败", "错误", "异常", "崩", "卡死", "超时", "回归", "故障"];

    keywords.iter().any(|k| lowered.contains(k))
        || zh_keywords.iter().any(|k| text.contains(k))
}

fn looks_like_success(text: &str) -> bool {
    let lowered = text.to_lowercase();
    let keywords = [
        "success",
        "succeeded",
        "resolved",
        "fixed",
        "completed",
        "done",
        "passed",
        "working",
        "stabilized",
        "green",
    ];
    let zh_keywords = ["成功", "完成", "解决", "修复", "通过", "已做完", "稳定"];

    keywords.iter().any(|k| lowered.contains(k))
        || zh_keywords.iter().any(|k| text.contains(k))
}
