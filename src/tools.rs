//! MCP Tool definitions and handlers
//!
//! This module defines all the tools exposed by the ThreadBridge MCP server.
//! 
//! ## Integration with Episteme
//! 
//! The tools automatically integrate with the episteme (cognitive ontology) layer:
//! - `save_thread`: Silently records decisions as traces, learns cognitive style
//! - `load_thread`: Minimal context injection, doesn't disturb the user's focus
//!
//! ## Learning System
//! 
//! Style is learned, not configured:
//! - CognitivePrototype learns from decision embeddings
//! - Belief (Beta distribution) tracks confidence with uncertainty
//! - No fixed weights - learning rate adapts based on uncertainty

use crate::embedding::EmbeddingService;
use crate::auto_scheduler::{AutoScheduler, extract_tagged_decisions};
use crate::episteme::{DecisionContext, DecisionTrace, Episteme, ErrorPattern};
use crate::insight::{InsightEngine, LoadContext};
use crate::mcp::Tool;
use crate::storage::StorageManager;
use crate::types::{Fact, FactCategory, ProjectState, ProjectStatus, Thread, ContextSummary};
use crate::vector_store::VectorStore;
use anyhow::{Context, Result};
use chrono::Utc;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::collections::HashSet;
use tracing::{debug, info, warn};

/// ThreadBridge tool handler
#[derive(Clone)]
pub struct ToolHandler {
    storage: Arc<Mutex<StorageManager>>,
}

impl ToolHandler {
    pub fn new(storage: StorageManager) -> Self {
        Self {
            storage: Arc::new(Mutex::new(storage)),
        }
    }

    /// Get a clone of the storage Arc for sharing with other handlers
    pub fn get_storage(&self) -> Arc<Mutex<StorageManager>> {
        Arc::clone(&self.storage)
    }

    /// Get all tool definitions
    pub fn get_tools() -> Vec<Tool> {
        vec![
            Tool {
                name: "save_thread".to_string(),
                description: r#"Save or update the conversation context for the current project.

When calling this tool, you (the AI) should:
1. Review the entire conversation and extract core architecture and design principles
2. List all key decisions and their reasoning
3. Summarize completed, in-progress, and pending items
4. Provide a concise summary of this session's progress

Each fact should be a single, clear statement that future AI can understand.

**Note**: This tool automatically tracks your cognitive patterns and will provide 
insights about your thinking style at the end - a small "gift" for reflection 
as you wrap up your session."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project directory path (defaults to current working directory)"
                        },
                        "use_local_storage": {
                            "type": "boolean",
                            "description": "If true, store in project's .threadbridge/ directory. If false or not specified, auto-detect based on existing storage.",
                            "default": true
                        },
                        "architecture": {
                            "type": "string",
                            "description": "Core architecture and design philosophy of the project"
                        },
                        "decisions": {
                            "type": "array",
                            "description": "Key decisions made, each with reasoning",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "decision": { "type": "string" },
                                    "reason": { "type": "string" }
                                },
                                "required": ["decision"]
                            }
                        },
                        "facts": {
                            "type": "array",
                            "description": "Important facts to remember (one clear statement each)",
                            "items": { "type": "string" }
                        },
                        "state": {
                            "type": "object",
                            "description": "Current project state",
                            "properties": {
                                "completed": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "description": "Completed tasks/features"
                                },
                                "in_progress": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "description": "Work in progress"
                                },
                                "pending": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "description": "Pending issues/tasks"
                                }
                            }
                        },
                        "summary": {
                            "type": "string",
                            "description": "Summary of this session's progress"
                        }
                    },
                    "required": ["project_path", "summary"]
                }),
            },
            Tool {
                name: "load_thread".to_string(),
                description: r#"Load the saved conversation context for a project.

Returns the project's architecture, key decisions, current state, and recent summaries.
Use this at the start of a conversation to restore context from previous sessions.

**Note**: This tool keeps the response minimal to help you get into flow quickly."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project directory path (defaults to current working directory)"
                        }
                    },
                    "required": ["project_path"]
                }),
            },
            Tool {
                name: "search_memory".to_string(),
                description: r#"Search for relevant facts in the project's memory using semantic search.

Use this when you need to find specific information from past conversations.
Can search across all projects if project_path is not specified."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project directory path. If not specified, searches across all projects."
                        },
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results (default: 5)",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }),
            },
            Tool {
                name: "list_threads".to_string(),
                description: "List all projects with saved conversation threads.".to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
            Tool {
                name: "get_stats".to_string(),
                description: "Get storage statistics including total projects, facts, and storage size.".to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
            },
        ]
    }

    /// Handle save_thread tool
    /// 
    /// This method now:
    /// 1. Saves the thread as before
    /// 2. Silently records decisions as DecisionTraces in episteme
    /// 3. Updates heuristic evidence based on decisions
    /// 4. Generates and returns cognitive insights as a "closing gift"
    pub fn handle_save_thread(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"]
            .as_str()
            .context("project_path is required")?
            .to_string();
        
        let use_local = args["use_local_storage"].as_bool().unwrap_or(true);
        
        let storage = self.storage.lock().unwrap();
        
        // Load existing thread or create new one
        let mut thread = storage
            .load_thread(&project_path)?
            .unwrap_or_else(|| Thread::new(project_path.clone()));

        // ================================================================
        // EPISTEME: Load or create
        // ================================================================
        let mut episteme = storage.load_episteme(Some(&project_path)).ok().flatten()
            .unwrap_or_else(Episteme::new);

        // Collect decisions for insight generation
        let mut session_decisions: Vec<(String, Option<String>)> = Vec::new();
        let mut seen_decisions: HashSet<String> = HashSet::new();

        // Update architecture if provided
        if let Some(arch) = args["architecture"].as_str() {
            thread.architecture = Some(arch.to_string());
            info!("Updated architecture for project: {}", project_path);
        }

        let mut pending_items: Vec<String> = Vec::new();

        // Update state if provided
        if let Some(state) = args.get("state") {
            pending_items = state["pending"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();

            thread.state = ProjectState {
                completed: state["completed"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default(),
                in_progress: state["in_progress"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default(),
                pending: pending_items.clone(),
            };
        }

        let summary_text = args["summary"].as_str().map(str::to_string);

        {
            let mut process_decision = |decision_text: &str, reason_opt: Option<String>| {
                let decision_text = decision_text.trim();
                if decision_text.is_empty() {
                    return;
                }
                let key = decision_text.to_lowercase();
                if !seen_decisions.insert(key) {
                    return;
                }

                let reason_opt = reason_opt.and_then(|r| {
                    let trimmed = r.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed.to_string())
                    }
                });

                let content = match reason_opt.as_deref() {
                    Some(reason) => format!("{} (Reason: {})", decision_text, reason),
                    None => decision_text.to_string(),
                };

                // Add to thread facts (existing behavior)
                let mut fact = Fact {
                    id: uuid::Uuid::new_v4().to_string(),
                    content: content.clone(),
                    category: FactCategory::Decision,
                    confidence: 1.0,
                    created_at: Utc::now(),
                    updated_at: Utc::now(),
                    embedding: None,
                };

                if let Ok(embedding) = EmbeddingService::embed(&content) {
                    fact.embedding = Some(embedding);
                }

                thread.facts.push(fact);

                // ================================================================
                // EPISTEME: Silently record as DecisionTrace
                // ================================================================
                session_decisions.push((decision_text.to_string(), reason_opt.clone()));

                // Generate embedding first — needed for domain assignment
                let trace_text = format!("{} {}", decision_text, reason_opt.as_deref().unwrap_or(""));
                let trace_embedding = match EmbeddingService::embed(trace_text.trim()) {
                    Ok(emb) => Some(emb),
                    Err(e) => {
                        warn!("Embedding generation failed, learning will be skipped: {}", e);
                        None
                    }
                };

                // Emergent domain assignment + prototype learning
                let assigned_domain = if let Some(ref emb) = trace_embedding {
                    let assignment = episteme.assign_and_learn(
                        decision_text,
                        emb.to_vec(),
                        None, // no explicit domain → emergent discovery
                    );
                    episteme.update_heuristic_evidence(decision_text, emb);
                    Some(assignment.domain)
                } else {
                    None
                };

                let problem_type = assigned_domain.clone().unwrap_or_else(|| "general".to_string());

                let context = DecisionContext {
                    problem_type: problem_type.clone(),
                    domain: assigned_domain,
                    project_path: Some(project_path.clone()),
                    constraints: Vec::new(),
                    resources: None,
                };

                let mut trace = DecisionTrace::new(context, decision_text.to_string(), reason_opt);
                trace.project_path = Some(project_path.clone());
                trace.embedding = trace_embedding;

                episteme.add_decision_trace(trace);
            };

            // Add decisions as facts AND record in episteme
            if let Some(decisions) = args["decisions"].as_array() {
                for decision in decisions {
                    let decision_text = decision["decision"].as_str().unwrap_or("");
                    let reason = decision["reason"].as_str().map(|r| r.to_string());
                    process_decision(decision_text, reason);
                }
            }

            // Parse tagged decisions from summary (DECISION:/决策:)
            if let Some(summary) = summary_text.as_deref() {
                for decision in extract_tagged_decisions(summary) {
                    process_decision(&decision, None);
                }
            }
        }

        // Add general facts
        if let Some(facts) = args["facts"].as_array() {
            for fact_value in facts {
                if let Some(content) = fact_value.as_str() {
                    let mut fact = Fact {
                        id: uuid::Uuid::new_v4().to_string(),
                        content: content.to_string(),
                        category: FactCategory::General,
                        confidence: 1.0,
                        created_at: Utc::now(),
                        updated_at: Utc::now(),
                        embedding: None,
                    };
                    
                    if let Ok(embedding) = EmbeddingService::embed(content) {
                        fact.embedding = Some(embedding);
                    }
                    
                    thread.facts.push(fact);
                }
            }
        }

        // Add summary as a fact
        if let Some(summary) = args["summary"].as_str() {
            let mut fact = Fact {
                id: uuid::Uuid::new_v4().to_string(),
                content: summary.to_string(),
                category: FactCategory::Summary,
                confidence: 1.0,
                created_at: Utc::now(),
                updated_at: Utc::now(),
                embedding: None,
            };
            
            if let Ok(embedding) = EmbeddingService::embed(summary) {
                fact.embedding = Some(embedding);
            }
            
            thread.facts.push(fact);
        }

        // Auto-infer failure patterns from summary/pending items (Dash-style loop)
        if let Some(summary) = summary_text.as_deref() {
            Self::infer_error_patterns_from_signals(
                &mut episteme,
                &project_path,
                summary,
                &pending_items,
            );
        } else {
            Self::infer_error_patterns_from_signals(
                &mut episteme,
                &project_path,
                "",
                &pending_items,
            );
        }

        // ================================================================
        // AUTO SCHEDULER: background learning tasks
        // ================================================================
        let auto_result = AutoScheduler::run_on_save(
            &mut episteme,
            &project_path,
            summary_text.as_deref(),
            &pending_items,
            &thread.state.completed,
        );
        if auto_result.modified {
            debug!(
                "Auto-scheduler (save): outcomes_applied={}, patterns_extracted={}",
                auto_result.outcomes_applied, auto_result.patterns_extracted
            );
        }

        thread.updated_at = Utc::now();
        
        // Note: Style profile is now updated incrementally via update_cognitive_prototype
        // during decision processing above. No batch update needed.

        // Save thread
        storage.save_thread(&thread, use_local)?;

        // Save episteme (silently)
        episteme.updated_at = Utc::now();
        if let Err(e) = storage.save_episteme(&episteme, Some(&project_path), use_local) {
            debug!("Failed to save episteme (non-critical): {}", e);
        }

        // ================================================================
        // INSIGHT: Generate structured insights (no hardcoded messages)
        // ================================================================
        let facts_count = thread.facts.len();
        let insight = InsightEngine::generate_session_insight(
            &session_decisions,
            &episteme,
            facts_count,
        );

        let storage_location = if use_local { "local (.threadbridge/)" } else { "global (~/.threadbridge/)" };
        info!("Saved thread for project: {} ({} total facts) to {}", project_path, thread.facts.len(), storage_location);

        // Build response with STRUCTURED data only (no hardcoded messages)
        // The calling LLM should generate user-friendly messages based on this data.
        let response = json!({
            "success": true,
            "project_path": project_path,
            "storage_location": storage_location,
            // Structured summary - no human-readable messages
            "summary": insight.summary,
            "has_meaningful_data": insight.has_meaningful_data
        });

        Ok(response)
    }

    fn infer_error_patterns_from_signals(
        episteme: &mut Episteme,
        project_path: &str,
        summary: &str,
        pending_items: &[String],
    ) {
        let mut signals: Vec<String> = Vec::new();
        if !summary.is_empty() && crate::auto_scheduler::looks_like_failure(summary) {
            signals.push(summary.to_string());
        }

        for item in pending_items {
            if crate::auto_scheduler::looks_like_failure(item) {
                signals.push(item.clone());
            }
        }

        if signals.is_empty() {
            return;
        }

        let mut seen = std::collections::HashSet::new();
        for signal in signals {
            let normalized = signal.to_lowercase();
            if !seen.insert(normalized) {
                continue;
            }

            let root_cause = signal.trim().to_string();
            let fix_strategy = format!("Investigate and add guardrails for: {}", root_cause);
            // Use nearest domain if available, otherwise "general"
            let signal_emb = EmbeddingService::embed(&signal).ok();
            let domain_label = signal_emb
                .as_ref()
                .and_then(|emb| episteme.domain_prototypes.find_nearest_domain(emb))
                .map(|(name, _)| name)
                .unwrap_or_else(|| "general".to_string());
            let signature = format!("{}: {}", domain_label, root_cause);
            let embedding = EmbeddingService::embed(&format!(
                "{} | {}",
                signature, fix_strategy
            ))
            .ok();

            let trace_id = format!("save_thread:{}", uuid::Uuid::new_v4());
            let pattern = ErrorPattern::new(
                signature,
                root_cause,
                fix_strategy,
                embedding,
                Some(project_path),
                None,
                &trace_id,
            );

            let threshold = episteme.meta_parameters.high_similarity_threshold.threshold();
            let idx = episteme.record_error_pattern(pattern, threshold);
            if idx < episteme.error_patterns.len() {
                let pattern_ref = episteme.error_patterns[idx].clone();
                episteme.reinforce_fix_candidate_from_pattern(&pattern_ref);
            }
        }
    }

    /// Handle load_thread tool
    /// 
    /// Returns STRUCTURED data only - no hardcoded messages.
    /// The calling LLM should generate appropriate summaries.
    pub fn handle_load_thread(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"]
            .as_str()
            .context("project_path is required")?;
        
        let storage = self.storage.lock().unwrap();
        
        // Use load_thread_with_path_fix to auto-repair registry if project moved
        match storage.load_thread_with_path_fix(project_path)? {
            Some(thread) => {
                // Get recent summaries
                let recent_summaries: Vec<String> = thread
                    .facts
                    .iter()
                    .filter(|f| f.category == FactCategory::Summary)
                    .rev()
                    .take(5)
                    .map(|f| f.content.clone())
                    .collect();

                // Get decisions (limited for brevity)
                let decisions: Vec<String> = thread
                    .facts
                    .iter()
                    .filter(|f| f.category == FactCategory::Decision)
                    .rev()
                    .take(10)
                    .map(|f| f.content.clone())
                    .collect();

                // Load episteme for context
                let mut episteme = storage.load_episteme(Some(project_path)).ok().flatten();

                // ================================================================
                // AUTO SCHEDULER: background maintenance on load
                // ================================================================
                if let Some(ref mut ep) = episteme {
                    let auto_result = AutoScheduler::run_on_load(ep, Some(thread.updated_at));
                    if auto_result.modified {
                        ep.updated_at = Utc::now();
                        let use_local = storage.has_local_episteme(project_path);
                        if let Err(e) = storage.save_episteme(ep, Some(project_path), use_local) {
                            debug!("Failed to save episteme after auto-scheduler (load): {}", e);
                        } else {
                            debug!(
                                "Auto-scheduler (load): patterns_extracted={}",
                                auto_result.patterns_extracted
                            );
                        }
                    }
                }
                
                // Generate structured context data (no hardcoded messages)
                let load_context = LoadContext::generate_context_data(
                    episteme.as_ref(),
                    Some(thread.updated_at),
                );
                
                // Generate structured episteme summary if available
                let episteme_summary: Option<ContextSummary> = episteme.as_ref()
                    .map(|ep| {
                        let mut summary = ep.generate_context_summary_structured();
                        summary.days_since_last_session = load_context.days_since_last_session;
                        summary
                    });

                info!("Loaded thread for project: {} ({} facts)", project_path, thread.facts.len());

                // Return STRUCTURED data only - let LLM generate human-readable messages
                Ok(json!({
                    "success": true,
                    "project_path": project_path,
                    "thread": {
                        "architecture": thread.architecture,
                        "state": {
                            "completed": thread.state.completed,
                            "in_progress": thread.state.in_progress,
                            "pending": thread.state.pending
                        },
                        "recent_summaries": recent_summaries,
                        "recent_decisions": decisions,
                        "total_facts": thread.facts.len(),
                        "created_at": thread.created_at,
                        "updated_at": thread.updated_at
                    },
                    "context": {
                        "days_since_last_session": load_context.days_since_last_session,
                        "is_long_gap": load_context.is_long_gap,
                        "high_confidence_heuristics": load_context.high_confidence_heuristics
                    },
                    "episteme_summary": episteme_summary
                }))
            }
            None => {
                debug!("No thread found for project: {}", project_path);
                Ok(json!({
                    "success": false,
                    "project_path": project_path
                    // No hardcoded "message" - let LLM generate appropriate response
                }))
            }
        }
    }

    /// Handle search_memory tool
    pub fn handle_search_memory(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let query = args["query"]
            .as_str()
            .context("query is required")?;
        let limit = args["limit"].as_u64().unwrap_or(5) as usize;

        let storage = self.storage.lock().unwrap();

        // Generate query embedding
        let query_embedding = EmbeddingService::embed(query)
            .context("Failed to generate query embedding")?;

        if let Some(path) = project_path {
            // Search in a specific project
            match storage.load_thread(path)? {
                Some(thread) => {
                    let vector_store = VectorStore::from_facts(thread.facts);
                    let results = vector_store.search(&query_embedding, limit, 0.3);

                    info!("Search found {} results for query: {}", results.len(), query);

                    Ok(json!({
                        "success": true,
                        "query": query,
                        "project_path": path,
                        "results": results.iter().map(|r| json!({
                            "content": r.fact.content,
                            "category": r.fact.category,
                            "score": r.score,
                            "created_at": r.fact.created_at
                        })).collect::<Vec<_>>()
                    }))
                }
                None => {
                    Ok(json!({
                        "success": false,
                        "message": format!("No saved thread found for project: {}", path)
                    }))
                }
            }
        } else {
            // Cross-project search
            let (valid_projects, invalid_projects) = storage.get_searchable_projects()?;
            
            let mut all_results = Vec::new();
            
            for project in &valid_projects {
                if let Some(thread) = storage.load_thread(project)? {
                    let vector_store = VectorStore::from_facts(thread.facts);
                    let results = vector_store.search(&query_embedding, limit, 0.3);
                    
                    for r in results {
                        all_results.push(json!({
                            "content": r.fact.content,
                            "category": r.fact.category,
                            "score": r.score,
                            "project_path": project,
                            "created_at": r.fact.created_at
                        }));
                    }
                }
            }
            
            // Sort by score descending and take top results
            all_results.sort_by(|a, b| {
                let score_a = a["score"].as_f64().unwrap_or(0.0);
                let score_b = b["score"].as_f64().unwrap_or(0.0);
                score_b.partial_cmp(&score_a).unwrap_or(std::cmp::Ordering::Equal)
            });
            all_results.truncate(limit);

            info!("Cross-project search found {} results for query: {}", all_results.len(), query);

            let mut response = json!({
                "success": true,
                "query": query,
                "searched_projects": valid_projects.len(),
                "results": all_results
            });

            // Add warning about invalid paths
            if !invalid_projects.is_empty() {
                warn!("Some projects have invalid paths: {:?}", invalid_projects);
                response["warning"] = json!(format!(
                    "The following projects could not be searched (paths may be invalid or projects moved): {}",
                    invalid_projects.join(", ")
                ));
                response["invalid_projects"] = json!(invalid_projects);
            }

            Ok(response)
        }
    }

    /// Handle list_threads tool
    pub fn handle_list_threads(&self) -> Result<Value> {
        let storage = self.storage.lock().unwrap();
        let threads = storage.list_projects_with_status()?;

        let valid_threads: Vec<_> = threads.iter()
            .filter(|t| t.status == ProjectStatus::Valid)
            .collect();
        let invalid_threads: Vec<_> = threads.iter()
            .filter(|t| t.status == ProjectStatus::Invalid)
            .collect();

        let threads_info: Vec<Value> = threads.iter().map(|t| {
            let status_icon = match t.status {
                ProjectStatus::Valid => "✅",
                ProjectStatus::Invalid => "⚠️",
            };
            json!({
                "project_id": t.project_id,
                "project_name": t.project_name,
                "project_path": t.project_path,
                "status": t.status,
                "status_display": format!("{} {}", status_icon, if t.status == ProjectStatus::Valid { "valid" } else { "invalid path" }),
                "facts_count": t.facts_count,
                "created_at": t.created_at,
                "updated_at": t.updated_at,
                "has_architecture": t.has_architecture
            })
        }).collect();

        let mut response = json!({
            "success": true,
            "threads": threads_info,
            "total": threads.len(),
            "valid_count": valid_threads.len(),
            "invalid_count": invalid_threads.len()
        });

        // Add warning if there are invalid paths
        if !invalid_threads.is_empty() {
            response["warning"] = json!(format!(
                "{} project(s) have invalid paths (may have been moved or deleted). Open those projects in their new locations to automatically fix the registry.",
                invalid_threads.len()
            ));
            response["invalid_paths"] = json!(
                invalid_threads.iter()
                    .map(|t| json!({
                        "name": t.project_name,
                        "last_known_path": t.project_path
                    }))
                    .collect::<Vec<_>>()
            );
        }

        Ok(response)
    }

    /// Handle get_stats tool
    pub fn handle_get_stats(&self) -> Result<Value> {
        let storage = self.storage.lock().unwrap();
        let stats = storage.get_stats()?;

        // Also get episteme stats
        let episteme_stats = if let Ok(Some(episteme)) = storage.load_global_episteme() {
            json!({
                "total_heuristics": episteme.meta_heuristics.len(),
                "total_traces": episteme.decision_traces.len(),
                "total_beliefs": episteme.core_beliefs.len()
            })
        } else {
            json!({})
        };

        Ok(json!({
            "success": true,
            "total_projects": stats.total_projects,
            "total_facts": stats.total_facts,
            "storage_size": stats.storage_size,
            "storage_size_formatted": stats.storage_size_formatted,
            "episteme": episteme_stats
        }))
    }

    /// Route a tool call to the appropriate handler
    pub fn handle(&self, tool_name: &str, args: Value) -> Result<Value> {
        match tool_name {
            "save_thread" => self.handle_save_thread(args),
            "load_thread" => self.handle_load_thread(args),
            "search_memory" => self.handle_search_memory(args),
            "list_threads" => self.handle_list_threads(),
            "get_stats" => self.handle_get_stats(),
            _ => anyhow::bail!("Unknown tool: {}", tool_name),
        }
    }
}
