//! MCP Tools for Episteme (Cognitive Ontology)
//!
//! This module provides MCP tools for managing the epistemic profile:
//! - save_episteme: Save cognitive style and heuristics
//! - load_episteme: Load epistemic profile
//! - record_decision: Record a decision for pattern analysis
//! - validate_decision: Check if a decision aligns with style
//! - suggest_approach: Get suggestions based on heuristics
//! - extract_patterns: Analyze traces to identify patterns
//!
//! ## Learning Architecture
//!
//! Style is emergent, not configured:
//! - CognitivePrototype learns from decisions
//! - Belief (Beta distribution) tracks uncertainty
//! - No fixed thresholds - confidence emerges from evidence

use crate::belief::ThompsonSampler;
use crate::discovery::{DecisionRecord, HeuristicDiscovery};
use crate::embedding::EmbeddingService;
use crate::episteme::{
    AbductiveEngine, AntiPattern, CoreBelief, DecisionContext,
    DecisionTrace, Episteme, Influence, InfluenceType, MetaHeuristic,
};
use crate::mcp::Tool;
use crate::semantic::SemanticPoint;
use crate::storage::StorageManager;
use anyhow::{Context, Result};
use chrono::Utc;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tracing::{info, warn};

/// Episteme tool handler
#[derive(Clone)]
pub struct EpistemeToolHandler {
    storage: Arc<Mutex<StorageManager>>,
}

impl EpistemeToolHandler {
    pub fn new(storage: Arc<Mutex<StorageManager>>) -> Self {
        Self { storage }
    }

    /// Get all episteme-related tool definitions
    pub fn get_tools() -> Vec<Tool> {
        vec![
            // ================================================================
            // SAVE EPISTEME
            // ================================================================
            Tool {
                name: "save_episteme".to_string(),
                description: r#"Save or update the cognitive ontology (episteme) for the current user.

The episteme captures your thinking methodology at a meta-level:
- Style Profile: Your cognitive tendencies (abstraction level, complexity tolerance, etc.)
- Meta-Heuristics: Your pattern-response pairs ("When I see X, I do Y")
- Anti-Patterns: Problematic patterns you want to avoid
- Core Beliefs: Axioms about good practice
- Influences: Sources that shape your methodology

Use this to build up a "soul" of your design philosophy that persists across projects."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Optional project path. If provided with use_local=true, saves project-specific episteme. Otherwise saves to global."
                        },
                        "use_local": {
                            "type": "boolean",
                            "description": "If true and project_path provided, save to project's .threadbridge/. Default: false (global)",
                            "default": false
                        },
                        "meta_heuristics": {
                            "type": "array",
                            "description": "Meta-heuristics to add/update",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "trigger": { "type": "string", "description": "When this situation occurs..." },
                                    "response": { "type": "string", "description": "I do this..." },
                                    "rationale": { "type": "string", "description": "Because..." },
                                    "keywords": { "type": "array", "items": { "type": "string" } }
                                },
                                "required": ["name", "trigger", "response"]
                            }
                        },
                        "anti_patterns": {
                            "type": "array",
                            "description": "Anti-patterns to avoid",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "description": { "type": "string" },
                                    "detection_signals": { "type": "array", "items": { "type": "string" } },
                                    "corrections": { "type": "array", "items": { "type": "string" } }
                                },
                                "required": ["name", "description"]
                            }
                        },
                        "core_beliefs": {
                            "type": "array",
                            "description": "Core beliefs/axioms about good practice",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "statement": { "type": "string" },
                                    "confidence": { "type": "number", "description": "0.0-1.0" }
                                },
                                "required": ["statement"]
                            }
                        },
                        "influences": {
                            "type": "array",
                            "description": "Influences that shape methodology",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" },
                                    "type": { "type": "string", "enum": ["person", "publication", "philosophy", "framework", "experience", "other"] },
                                    "adopted_aspects": { "type": "array", "items": { "type": "string" } },
                                    "strength": { "type": "number", "description": "0.0-1.0" }
                                },
                                "required": ["name", "type"]
                            }
                        }
                    }
                }),
            },

            // ================================================================
            // LOAD EPISTEME
            // ================================================================
            Tool {
                name: "load_episteme".to_string(),
                description: r#"Load the cognitive ontology (episteme) to understand the user's thinking methodology.

Returns:
- Style profile with human-readable descriptions
- Top meta-heuristics by confidence
- Anti-patterns to watch for
- Core beliefs
- A context summary suitable for injection into prompts

Use this at the start of a conversation to align with the user's cognitive style."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Optional project path. If provided, tries project-specific episteme first, then falls back to global."
                        },
                        "include_traces": {
                            "type": "boolean",
                            "description": "Include recent decision traces in response",
                            "default": false
                        }
                    }
                }),
            },

            // ================================================================
            // RECORD DECISION
            // ================================================================
            Tool {
                name: "record_decision".to_string(),
                description: r#"Record a design/implementation decision for pattern analysis.

Over time, recorded decisions allow the system to:
1. Infer your cognitive style through abductive reasoning
2. Identify recurring meta-heuristics
3. Detect anti-patterns
4. Build evidence for or against existing heuristics

Record decisions that reflect meaningful choices, not trivial implementation details."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project this decision belongs to"
                        },
                        "problem_type": {
                            "type": "string",
                            "description": "Type of problem (e.g., 'API design', 'error handling', 'state management')"
                        },
                        "domain": {
                            "type": "string",
                            "description": "Domain or category (e.g., 'web', 'systems', 'data')"
                        },
                        "decision": {
                            "type": "string",
                            "description": "The decision that was made"
                        },
                        "alternatives": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Alternatives that were considered"
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Why this decision was made"
                        },
                        "constraints": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Constraints that applied"
                        },
                    },
                    "required": ["decision"]
                }),
            },

            // ================================================================
            // RECORD OUTCOME
            // ================================================================
            Tool {
                name: "record_outcome".to_string(),
                description: r#"Record the outcome of a previously recorded decision.

This closes the feedback loop:
- Successful outcomes strengthen the heuristics that led to the decision
- Failed outcomes provide counter-evidence
- Lessons learned are captured for future reference"#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "decision_id": {
                            "type": "string",
                            "description": "ID of the decision trace to update"
                        },
                        "project_path": {
                            "type": "string",
                            "description": "Project path (to locate the decision)"
                        },
                        "success": {
                            "type": "boolean",
                            "description": "Whether the outcome was successful"
                        },
                        "description": {
                            "type": "string",
                            "description": "Description of the outcome"
                        },
                        "lessons": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Lessons learned"
                        }
                    },
                    "required": ["decision_id", "success", "description"]
                }),
            },

            // ================================================================
            // VALIDATE DECISION
            // ================================================================
            Tool {
                name: "validate_decision".to_string(),
                description: r#"Check if a proposed decision aligns with the epistemic profile.

Returns:
- Alignment score (0.0-1.0)
- Warnings about potential anti-patterns
- Suggestions from relevant heuristics

Use this before committing to a significant design decision."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project context"
                        },
                        "proposed_decision": {
                            "type": "string",
                            "description": "The decision being considered"
                        },
                        "problem_type": {
                            "type": "string",
                            "description": "Type of problem being solved"
                        },
                        "domain": {
                            "type": "string",
                            "description": "Domain or category"
                        },
                        "constraints": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Applicable constraints"
                        }
                    },
                    "required": ["proposed_decision", "problem_type"]
                }),
            },

            // ================================================================
            // SUGGEST APPROACH
            // ================================================================
            Tool {
                name: "suggest_approach".to_string(),
                description: r#"Get suggestions for approaching a problem based on the epistemic profile.

Analyzes:
- Relevant meta-heuristics for the problem type
- Style profile implications
- Similar past decisions

Returns actionable suggestions aligned with the user's thinking methodology."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project context"
                        },
                        "problem_description": {
                            "type": "string",
                            "description": "Description of the problem to solve"
                        },
                        "problem_type": {
                            "type": "string",
                            "description": "Type of problem"
                        },
                        "domain": {
                            "type": "string",
                            "description": "Domain or category"
                        },
                        "constraints": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Known constraints"
                        }
                    },
                    "required": ["problem_description"]
                }),
            },

            // ================================================================
            // EXTRACT PATTERNS
            // ================================================================
            Tool {
                name: "extract_patterns".to_string(),
                description: r#"Analyze decision traces to extract patterns and update the epistemic profile.

Performs abductive inference to:
1. Update the inferred style profile based on decisions
2. Identify potential new meta-heuristics
3. Detect recurring anti-patterns
4. Update confidence scores based on outcomes

Run this periodically to evolve the epistemic profile based on actual behavior."#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Analyze traces from a specific project"
                        },
                        "analyze_global": {
                            "type": "boolean",
                            "description": "Also analyze global traces",
                            "default": true
                        },
                        "update_profile": {
                            "type": "boolean",
                            "description": "Actually update the episteme with findings",
                            "default": false
                        }
                    }
                }),
            },

            // ================================================================
            // MERGE TO GLOBAL
            // ================================================================
            Tool {
                name: "merge_episteme_to_global".to_string(),
                description: r#"Merge a project-specific episteme into the global episteme.

Use this to:
- Aggregate learnings from a completed project
- Share patterns discovered in one project across all projects
- Build up a comprehensive cross-project cognitive profile"#.to_string(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "project_path": {
                            "type": "string",
                            "description": "Project whose episteme to merge"
                        }
                    },
                    "required": ["project_path"]
                }),
            },
        ]
    }

    // ========================================================================
    // TOOL HANDLERS
    // ========================================================================

    /// Handle save_episteme
    pub fn handle_save_episteme(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let use_local = args["use_local"].as_bool().unwrap_or(false);

        let storage = self.storage.lock().unwrap();

        // Load existing or create new
        let mut episteme = storage
            .load_episteme(project_path)?
            .unwrap_or_else(Episteme::new);
        episteme.ensure_shadow_initialized();

        // Archetype entrypoint removed: style should emerge from decisions.

        // Handle meta-heuristics
        if let Some(heuristics) = args["meta_heuristics"].as_array() {
            for h in heuristics {
                let name = h["name"].as_str().unwrap_or("unnamed").to_string();
                let trigger = h["trigger"].as_str().unwrap_or("").to_string();
                let response = h["response"].as_str().unwrap_or("").to_string();
                let rationale = h["rationale"].as_str().map(String::from);
                let keywords: Vec<String> = h["keywords"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default();

                let mut heuristic = MetaHeuristic::new(name, trigger.clone(), response.clone());
                heuristic.trigger.keywords = keywords;
                heuristic.response.rationale = rationale;

                // Generate embedding
                let text = heuristic.text_for_embedding();
                if let Ok(embedding) = EmbeddingService::embed(&text) {
                    heuristic.embedding = Some(embedding);
                }

                episteme.add_meta_heuristic(heuristic);
            }
        }

        // Handle anti-patterns
        if let Some(patterns) = args["anti_patterns"].as_array() {
            for p in patterns {
                let name = p["name"].as_str().unwrap_or("unnamed").to_string();
                let description = p["description"].as_str().unwrap_or("").to_string();

                let mut anti_pattern = AntiPattern::new(name, description);
                
                if let Some(signals) = p["detection_signals"].as_array() {
                    anti_pattern.detection_signals = signals
                        .iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect();
                }
                if let Some(corrections) = p["corrections"].as_array() {
                    anti_pattern.corrections = corrections
                        .iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect();
                }

                // Generate embedding
                let text = anti_pattern.text_for_embedding();
                if let Ok(embedding) = EmbeddingService::embed(&text) {
                    anti_pattern.embedding = Some(embedding);
                }

                episteme.add_anti_pattern(anti_pattern);
            }
        }

        // Handle core beliefs
        if let Some(beliefs) = args["core_beliefs"].as_array() {
            for b in beliefs {
                let statement = b["statement"].as_str().unwrap_or("").to_string();
                let confidence = b["confidence"].as_f64().unwrap_or(0.5) as f32;

                let mut belief = CoreBelief::new(statement.clone(), confidence);

                // Generate embedding
                if let Ok(embedding) = EmbeddingService::embed(&statement) {
                    belief.embedding = Some(embedding);
                }

                episteme.add_core_belief(belief);
            }
        }

        // Handle influences
        if let Some(influences) = args["influences"].as_array() {
            for i in influences {
                let name = i["name"].as_str().unwrap_or("unnamed").to_string();
                let inf_type = match i["type"].as_str().unwrap_or("other") {
                    "person" => InfluenceType::Person,
                    "publication" => InfluenceType::Publication,
                    "philosophy" => InfluenceType::Philosophy,
                    "framework" => InfluenceType::Framework,
                    "experience" => InfluenceType::Experience,
                    _ => InfluenceType::Other,
                };

                let mut influence = Influence::new(name, inf_type);
                
                if let Some(aspects) = i["adopted_aspects"].as_array() {
                    influence.adopted_aspects = aspects
                        .iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect();
                }
                if let Some(strength) = i["strength"].as_f64() {
                    influence.strength = strength as f32;
                }

                episteme.add_influence(influence);
            }
        }

        episteme.updated_at = Utc::now();

        // Save
        storage.save_episteme(&episteme, project_path, use_local)?;

        let location = if use_local && project_path.is_some() {
            format!("local ({}/)", project_path.unwrap())
        } else {
            "global (~/.threadbridge/)".to_string()
        };

        // Return structured data only - no hardcoded messages
        Ok(json!({
            "success": true,
            "location": location,
            "stats": {
                "meta_heuristics": episteme.meta_heuristics.len(),
                "anti_patterns": episteme.anti_patterns.len(),
                "core_beliefs": episteme.core_beliefs.len(),
                "influences": episteme.influences.len(),
                "decision_traces": episteme.decision_traces.len()
            }
        }))
    }

    /// Handle load_episteme
    pub fn handle_load_episteme(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let include_traces = args["include_traces"].as_bool().unwrap_or(false);

        let storage = self.storage.lock().unwrap();

        match storage.load_episteme(project_path)? {
            Some(episteme) => {
                let top_heuristics: Vec<Value> = episteme
                    .top_heuristics(5)
                    .iter()
                    .map(|h| json!({
                        "name": h.name,
                        "trigger": h.trigger.description,
                        "response": h.response.description,
                        "confidence": h.confidence,
                        "evidence_count": h.evidence.len()
                    }))
                    .collect();

                let anti_patterns: Vec<Value> = episteme
                    .anti_patterns
                    .iter()
                    .map(|ap| json!({
                        "name": ap.name,
                        "description": ap.description,
                        "detection_signals": ap.detection_signals,
                        "occurrence_count": ap.occurrence_count
                    }))
                    .collect();

                let core_beliefs: Vec<Value> = episteme
                    .core_beliefs
                    .iter()
                    .filter(|b| b.confidence > 0.5)
                    .map(|b| json!({
                        "statement": b.statement,
                        "confidence": b.confidence
                    }))
                    .collect();

                let influences: Vec<Value> = episteme
                    .influences
                    .iter()
                    .map(|i| json!({
                        "name": i.name,
                        "type": format!("{:?}", i.influence_type).to_lowercase(),
                        "adopted_aspects": i.adopted_aspects,
                        "strength": i.strength
                    }))
                    .collect();

                let principles: Vec<Value> = episteme
                    .principles
                    .iter()
                    .map(|p| json!({
                        "statement": p.statement,
                        "scope": format!("{:?}", p.scope).to_lowercase(),
                        "confidence": p.belief.mean(),
                        "version": p.version
                    }))
                    .collect();

                // Return STRUCTURED data only - no hardcoded messages
                let mut response = json!({
                    "success": true,
                    // CognitivePrototype is the primary style source
                    "cognitive_prototype": episteme.cognitive_prototype.describe_structured(),
                    "multi_prototype": {
                        "global": episteme.domain_prototypes.global.describe_structured(),
                        "domains": episteme.domain_prototypes.domains().iter().map(|d| {
                            let proto = &episteme.domain_prototypes.prototypes[*d];
                            json!({
                                "domain": d,
                                "decision_count": proto.decision_count(),
                                "confidence": proto.confidence().describe(),
                            })
                        }).collect::<Vec<_>>()
                    },
                    "top_heuristics": top_heuristics,
                    "anti_patterns": anti_patterns,
                    "core_beliefs": core_beliefs,
                    "principles": principles,
                    "influences": influences,
                    // Use structured context summary
                    "context_summary": episteme.generate_context_summary_structured(),
                    "stats": {
                        "total_heuristics": episteme.meta_heuristics.len(),
                        "total_candidates": episteme.learning_candidates.len(),
                        "total_principles": episteme.principles.len(),
                        "total_traces": episteme.decision_traces.len(),
                        "meta_promotions": episteme.meta_promotion_state.total_promotions,
                        "created_at": episteme.created_at,
                        "updated_at": episteme.updated_at
                    },
                    "meta_learning": episteme.meta_parameters.diagnostics(&episteme.feedback_collector)
                });

                if include_traces {
                    let recent_traces: Vec<Value> = episteme
                        .decision_traces
                        .iter()
                        .rev()
                        .take(10)
                        .map(|t| json!({
                            "id": t.id,
                            "problem_type": t.context.problem_type,
                            "decision": t.decision,
                            "rationale": t.rationale,
                            "timestamp": t.timestamp,
                            "has_outcome": t.outcome.is_some()
                        }))
                        .collect();
                    response["recent_traces"] = json!(recent_traces);
                }

                Ok(response)
            }
            None => Ok(json!({
                "success": false
                // No hardcoded message - let LLM generate appropriate response
            })),
        }
    }

    /// Handle record_decision
    pub fn handle_record_decision(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let problem_type = args["problem_type"].as_str().map(String::from);
        let decision = args["decision"]
            .as_str()
            .context("decision is required")?
            .to_string();
        let explicit_domain = args["domain"].as_str().map(String::from);
        let rationale = args["rationale"].as_str().map(String::from);
        let alternatives: Vec<String> = args["alternatives"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let constraints: Vec<String> = args["constraints"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();

        // Generate embedding first for domain assignment
        let embed_text = format!("{} {}", decision, rationale.as_deref().unwrap_or(""));
        let trace_embedding = EmbeddingService::embed(embed_text.trim()).ok();

        // Load and update episteme
        let storage = self.storage.lock().unwrap();
        let mut episteme = storage
            .load_episteme(project_path)?
            .unwrap_or_else(Episteme::new);

        // Emergent domain assignment + prototype learning
        let mut prototype_updated = false;
        let domain_assignment = if let Some(ref emb) = trace_embedding {
            let assignment = episteme.assign_and_learn(
                &decision,
                emb.to_vec(),
                explicit_domain.as_deref(),
            );
            episteme.update_heuristic_evidence(&decision, emb);
            prototype_updated = true;
            Some(assignment)
        } else {
            None
        };

        let assigned_domain = domain_assignment.as_ref().map(|a| a.domain.clone());
        let final_problem_type = problem_type
            .or_else(|| assigned_domain.clone())
            .unwrap_or_else(|| "general".to_string());

        let context = DecisionContext {
            problem_type: final_problem_type.clone(),
            domain: assigned_domain.clone(),
            project_path: project_path.map(String::from),
            constraints,
            resources: None,
        };

        let mut trace = DecisionTrace::new(context, decision.clone(), rationale);
        trace.alternatives = alternatives;
        trace.project_path = project_path.map(String::from);
        trace.embedding = trace_embedding.clone();


        let trace_id = trace.id.clone();

        episteme.add_decision_trace(trace);

        // Detect anomaly against learned prototype
        let anomaly_info = trace_embedding
            .as_ref()
            .and_then(|emb| episteme.detect_anomaly(emb, assigned_domain.as_deref()))
            .map(|a| json!({
                "severity": a.severity,
                "description": a.describe(),
                "distance": a.distance,
                "threshold": a.threshold
            }));

        // Batch-process accumulated feedback before saving
        episteme.process_feedback();

        // Save - prefer project-local if project_path is provided
        let use_local = project_path.is_some();
        storage.save_episteme(&episteme, project_path, use_local)?;

        info!(
            "Recorded decision trace: {} for {}",
            trace_id,
            final_problem_type
        );

        let mut response = json!({
            "success": true,
            "trace_id": trace_id,
            "total_traces": episteme.decision_traces.len(),
            "prototype_updated": prototype_updated,
            "anomaly_detected": anomaly_info
        });

        if let Some(ref assignment) = domain_assignment {
            response["domain_assignment"] = json!({
                "domain": assignment.domain,
                "similarity": assignment.similarity,
                "is_new_domain": assignment.is_new,
            });
        }

        Ok(response)
    }

    /// Handle record_outcome
    pub fn handle_record_outcome(&self, args: Value) -> Result<Value> {
        let decision_id = args["decision_id"]
            .as_str()
            .context("decision_id is required")?;
        let project_path = args["project_path"].as_str();
        let success = args["success"]
            .as_bool()
            .context("success is required")?;
        let description = args["description"]
            .as_str()
            .context("description is required")?
            .to_string();
        let lessons: Vec<String> = args["lessons"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();

        let storage = self.storage.lock().unwrap();

        let mut episteme = storage
            .load_episteme(project_path)?
            .context("No episteme found")?;
        episteme
            .apply_outcome_to_trace(decision_id, success, description.clone(), lessons.clone())
            .context("Decision trace not found")?;

        let use_local = project_path.is_some();
        storage.save_episteme(&episteme, project_path, use_local)?;

        // Return structured data only - no hardcoded messages
        Ok(json!({
            "success": true,
            "decision_id": decision_id,
            "outcome_recorded": {
                "success": success,
                "description": description,
                "lessons": lessons
            }
        }))
    }

    /// Handle validate_decision
    pub fn handle_validate_decision(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let proposed_decision = args["proposed_decision"]
            .as_str()
            .context("proposed_decision is required")?;
        let problem_type = args["problem_type"]
            .as_str()
            .context("problem_type is required")?
            .to_string();
        let domain = args["domain"].as_str().map(String::from);
        let constraints: Vec<String> = args["constraints"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();

        let storage = self.storage.lock().unwrap();

        let mut episteme = storage
            .load_episteme(project_path)?
            .unwrap_or_else(Episteme::new);

        let context = DecisionContext {
            problem_type,
            domain,
            project_path: project_path.map(String::from),
            constraints,
            resources: None,
        };

        // Generate embedding for the proposed decision
        let decision_embedding = match EmbeddingService::embed(proposed_decision) {
            Ok(emb) => Some(emb),
            Err(e) => {
                warn!("Embedding generation failed for validate_decision, alignment check will be limited: {}", e);
                None
            }
        };
        
        let result = AbductiveEngine::validate_alignment(
            &episteme, 
            proposed_decision, 
            &context,
            decision_embedding.as_deref(),
        );

        let context_layers = decision_embedding
            .as_ref()
            .map(|emb| episteme.build_context_bundle(emb, &context, 3));

        // Record anti-pattern occurrences
        if !result.triggered_anti_pattern_ids.is_empty() {
            let occurrence_marker = format!("validate:{}", chrono::Utc::now().timestamp());
            for ap_id in &result.triggered_anti_pattern_ids {
                if let Some(ap) = episteme.anti_patterns.iter_mut().find(|a| a.id == *ap_id) {
                    ap.record_occurrence(&occurrence_marker);
                }
            }
            storage.save_episteme(&episteme, project_path, true)?;
        }

        Ok(json!({
            "success": true,
            "aligned": result.aligned,
            "alignment_score": result.score,
            "warnings": result.warnings,
            "suggestions": result.suggestions,
            "prototype_confidence": result.prototype_confidence,
            "prototype_decision_count": result.prototype_decision_count,
            "context_layers": context_layers
        }))
    }

    /// Handle suggest_approach
    pub fn handle_suggest_approach(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let problem_description = args["problem_description"]
            .as_str()
            .context("problem_description is required")?;
        let problem_type = args["problem_type"]
            .as_str()
            .unwrap_or("general")
            .to_string();
        let domain = args["domain"].as_str().map(String::from);

        let storage = self.storage.lock().unwrap();

        let episteme = storage
            .load_episteme(project_path)?
            .unwrap_or_else(Episteme::new);

        let mut suggestions = Vec::new();

        // Prototype-based style context
        let proto = &episteme.cognitive_prototype;
        if proto.is_initialized() {
            // Domain-aware alignment check
            let domain_proto = &episteme.domain_prototypes;
            let query_for_alignment = EmbeddingService::embed(problem_description).ok();
            if let Some(ref query_emb) = query_for_alignment {
                let alignment = if let Some(ref d) = domain {
                    domain_proto.alignment(d, query_emb)
                } else {
                    proto.alignment(query_emb)
                };
                if alignment < 0.3 {
                    suggestions.push(format!(
                        "This problem is outside your typical domain (alignment: {:.0}%). Consider applying extra caution.",
                        alignment * 100.0
                    ));
                }
            }
        }

        // Find relevant heuristics using semantic similarity
        // Thresholds are LEARNED via meta-learning
        let query_embedding = match EmbeddingService::embed(problem_description) {
            Ok(emb) => Some(emb),
            Err(e) => {
                warn!("Embedding generation failed for suggest_approach, suggestions will be limited: {}", e);
                None
            }
        };
        // Aggressive for suggestions: reduce false negatives (lower threshold)
        let match_threshold = episteme.meta_parameters.semantic_match_threshold.aggressive();
        let anomaly_threshold = episteme.meta_parameters.anomaly_threshold.threshold();

        if let Some(ref query_emb) = query_embedding {
            let query_point = SemanticPoint::new(query_emb.clone());
            
            // Rank heuristics by semantic relevance
            // Use learned threshold instead of hardcoded 0.3
            let candidates: Vec<_> = episteme.meta_heuristics.iter()
                .filter_map(|h| {
                    h.embedding.as_ref().map(|emb| {
                        let h_point = SemanticPoint::new(emb.clone());
                        let similarity = query_point.similarity(&h_point);
                        (h, similarity)
                    })
                })
                .filter(|(_, sim)| *sim > match_threshold)
                .collect();
            
            if !candidates.is_empty() {
                // Use Thompson Sampling for exploration-exploitation balance
                let mut sampler = ThompsonSampler::new(candidates.len());
                for (i, (h, _sim)) in candidates.iter().enumerate() {
                    sampler.beliefs_mut()[i] = h.confidence.clone();
                }
                
                // Select top-k arms via sampling (unique selections)
                let k = candidates.len().min(3);
                let mut selected = Vec::new();
                for _ in 0..(k * 3) {
                    let arm = sampler.select_arm();
                    if !selected.contains(&arm) {
                        selected.push(arm);
                    }
                    if selected.len() >= k {
                        break;
                    }
                }
                
                for &arm_idx in &selected {
                    let (h, similarity) = &candidates[arm_idx];
                    let selection_type = if h.confidence.evidence_count() < 5.0 {
                        "explore"
                    } else {
                        "exploit"
                    };
                    suggestions.push(format!(
                        "Heuristic '{}' [{:.0}%] ({}|{}): {} → {}",
                        h.name, similarity * 100.0, selection_type,
                        h.confidence.describe(),
                        h.trigger.description, h.response.description
                    ));
                }
            }

            // Error pattern warnings with fix strategies
            let mut ranked_errors: Vec<_> = episteme
                .error_patterns
                .iter()
                .filter_map(|p| {
                    p.embedding.as_ref().map(|emb| {
                        let p_point = SemanticPoint::new(emb.clone());
                        let similarity = query_point.similarity(&p_point);
                        (p, similarity)
                    })
                })
                .filter(|(_, sim)| *sim > anomaly_threshold)
                .collect();

            ranked_errors.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            for (p, similarity) in ranked_errors.iter().take(2) {
                let fix = p
                    .fix_strategies
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "Review past fixes".to_string());
                suggestions.push(format!(
                    "Past failure pattern '{}' [{:.0}%]: fix → {}",
                    p.signature,
                    similarity * 100.0,
                    fix
                ));
            }
        }

        // Include promoted principles (stable rules)
        if let Some(ref query_emb) = query_embedding {
            let query_point = SemanticPoint::new(query_emb.clone());
            let mut ranked_principles: Vec<_> = episteme.principles.iter()
                .filter(|p| match p.scope {
                    crate::episteme::PrincipleScope::Global => true,
                    crate::episteme::PrincipleScope::Domain => {
                        domain.as_ref().map(|d| p.domains.contains(d)).unwrap_or(false)
                    }
                    crate::episteme::PrincipleScope::Project => {
                        project_path
                            .as_ref()
                            .map(|p_path| p.projects.iter().any(|proj| proj == p_path))
                            .unwrap_or(false)
                    }
                })
                .filter_map(|p| {
                    p.embedding.as_ref().map(|emb| {
                        let p_point = SemanticPoint::new(emb.clone());
                        let similarity = query_point.similarity(&p_point);
                        (p, similarity)
                    })
                })
                .filter(|(_, sim)| *sim > match_threshold)
                .collect();
            
            ranked_principles.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            
            for (p, similarity) in ranked_principles.iter().take(3) {
                suggestions.push(format!(
                    "Principle [{:.0}%]: {}",
                    similarity * 100.0, p.statement
                ));
            }
        }

        // Find similar past decisions using embeddings
        // Use learned threshold instead of hardcoded 0.4
        if let Some(ref query_emb) = query_embedding {
            let query_point = SemanticPoint::new(query_emb.clone());
            
            let mut similar_decisions: Vec<(&DecisionTrace, f32)> = episteme
                .decision_traces
                .iter()
                .filter_map(|t| {
                    t.embedding.as_ref().map(|e| {
                        let t_point = SemanticPoint::new(e.clone());
                        let score = query_point.similarity(&t_point);
                        (t, score)
                    })
                })
                .filter(|(_, score)| *score > match_threshold)
                .collect();
            
            similar_decisions.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            for (trace, score) in similar_decisions.iter().take(2) {
                let outcome_info = trace.outcome.as_ref()
                    .map(|o| if o.success { " (successful)" } else { " (failed)" })
                    .unwrap_or("");
                suggestions.push(format!(
                    "Similar past decision{}: '{}' for problem '{}' (similarity: {:.0}%)",
                    outcome_info,
                    trace.decision,
                    trace.context.problem_type,
                    score * 100.0
                ));
            }
        }

        // Add anti-pattern warnings using semantic matching
        // Use learned anomaly threshold instead of hardcoded 0.5
        if let Some(ref query_emb) = query_embedding {
            let query_point = SemanticPoint::new(query_emb.clone());
            
            for ap in &episteme.anti_patterns {
                if let Some(ref ap_emb) = ap.embedding {
                    let ap_point = SemanticPoint::new(ap_emb.clone());
                    let similarity = query_point.similarity(&ap_point);
                    
                    if similarity > anomaly_threshold {
                        suggestions.push(format!(
                            "⚠️ Watch out for anti-pattern '{}' [{:.0}% match]: {}",
                            ap.name, similarity * 100.0, ap.description
                        ));
                    }
                }
            }
        }

        // Structured context layers (Dash-style)
        let context_layers = query_embedding.as_ref().map(|emb| {
            let context = DecisionContext {
                problem_type: problem_type.clone(),
                domain: domain.clone(),
                project_path: project_path.map(String::from),
                constraints: Vec::new(),
                resources: None,
            };
            episteme.build_context_bundle(emb, &context, 3)
        });

        // Return structured data - suggestions still contain strings because
        // they describe specific heuristics and past decisions found
        Ok(json!({
            "success": true,
            "suggestions": suggestions,
            "context_summary": episteme.generate_context_summary_structured(),
            "context_layers": context_layers
        }))
    }

    /// Handle extract_patterns
    /// 
    /// 使用 HeuristicDiscovery 通过聚类自动发现启发式模式
    /// 这是真正的学习，而非简单的规则匹配
    pub fn handle_extract_patterns(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"].as_str();
        let analyze_global = args["analyze_global"].as_bool().unwrap_or(true);
        let update_profile = args["update_profile"].as_bool().unwrap_or(false);

        let storage = self.storage.lock().unwrap();

        // Collect traces
        let mut all_traces: Vec<DecisionTrace> = Vec::new();

        if let Some(path) = project_path {
            if let Some(episteme) = storage.load_episteme(Some(path))? {
                all_traces.extend(episteme.decision_traces);
            }
        }

        if analyze_global {
            if let Some(global) = storage.load_global_episteme()? {
                all_traces.extend(global.decision_traces);
            }
        }

        if all_traces.is_empty() {
            return Ok(json!({
                "success": false,
                "trace_count": 0
                // No hardcoded message - let LLM generate appropriate response
            }));
        }

        // ================================================================
        // 使用 HeuristicDiscovery 进行真正的聚类发现
        // ================================================================
        
        // 将 DecisionTrace 转换为 DecisionRecord（用于聚类）
        let decision_records: Vec<DecisionRecord> = all_traces
            .iter()
            .filter_map(|trace| {
                // 只使用有嵌入向量的记录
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

        // 使用 HeuristicDiscovery 进行聚类发现
        let discovery = HeuristicDiscovery::default();
        let discovered_heuristics = discovery.discover(&decision_records);

        // Count successful vs failed decisions
        let successful = all_traces.iter()
            .filter(|t| t.outcome.as_ref().map(|o| o.success).unwrap_or(false))
            .count();
        let failed = all_traces.iter()
            .filter(|t| t.outcome.as_ref().map(|o| !o.success).unwrap_or(false))
            .count();

        let mut result = json!({
            "success": true,
            "analysis": {
                "total_traces": all_traces.len(),
                "traces_with_embeddings": decision_records.len(),
                "successful_outcomes": successful,
                "failed_outcomes": failed,
                "unknown_outcomes": all_traces.len() - successful - failed
            },
            // 使用聚类发现的启发式（真正的学习）
            "discovered_heuristics": discovered_heuristics.iter().map(|h| json!({
                "id": h.id,
                "name": h.name,
                "pattern": h.response_pattern,
                "examples": h.example_triggers,
                "confidence": h.confidence.mean(),
                "confidence_description": h.confidence.describe(),
                "evidence_count": h.evidence_count,
                "coherence": h.coherence,
                "is_emergent": true  // 标记这是学习来的
            })).collect::<Vec<_>>(),
            "discovery_method": "clustering"  // 明确标记使用了聚类
        });

        // Update profile if requested
        if update_profile {
            drop(storage); // Release lock before re-acquiring
            let storage = self.storage.lock().unwrap();
            
            let mut episteme = if let Some(path) = project_path {
                storage.load_episteme(Some(path))?.unwrap_or_else(Episteme::new)
            } else {
                storage.load_global_episteme()?.unwrap_or_else(Episteme::new)
            };
            episteme.ensure_shadow_initialized();

            // 将发现的启发式注入为候选 Learnings（进入 shadow 轨道）
            let added_count = episteme.inject_discovered_heuristics(&discovered_heuristics);

            // Merge similar heuristics after discovery to consolidate overlapping patterns
            let pre_merge_count = episteme.meta_heuristics.len();
            episteme.merge_similar_heuristics();
            let merged_count = pre_merge_count - episteme.meta_heuristics.len();

            let use_local = project_path.is_some();
            storage.save_episteme(&episteme, project_path, use_local)?;

            result["profile_updated"] = json!(true);
            result["candidates_added"] = json!(added_count);
            result["heuristics_merged"] = json!(merged_count);
            result["total_candidates"] = json!(episteme.learning_candidates.len());
            result["total_principles"] = json!(episteme.principles.len());
            result["total_heuristics"] = json!(episteme.meta_heuristics.len());
        }

        Ok(result)
    }

    /// Handle merge_episteme_to_global
    pub fn handle_merge_to_global(&self, args: Value) -> Result<Value> {
        let project_path = args["project_path"]
            .as_str()
            .context("project_path is required")?;

        let storage = self.storage.lock().unwrap();

        // Return structured data only - no hardcoded messages
        match storage.merge_episteme_to_global(project_path)? {
            Some(merged) => Ok(json!({
                "success": true,
                "project_path": project_path,
                "global_stats": {
                    "total_heuristics": merged.meta_heuristics.len(),
                    "total_traces": merged.decision_traces.len(),
                    "total_beliefs": merged.core_beliefs.len()
                }
            })),
            None => Ok(json!({
                "success": false,
                "project_path": project_path
            })),
        }
    }

    /// Route a tool call to the appropriate handler
    pub fn handle(&self, tool_name: &str, args: Value) -> Result<Value> {
        match tool_name {
            "save_episteme" => self.handle_save_episteme(args),
            "load_episteme" => self.handle_load_episteme(args),
            "record_decision" => self.handle_record_decision(args),
            "record_outcome" => self.handle_record_outcome(args),
            "validate_decision" => self.handle_validate_decision(args),
            "suggest_approach" => self.handle_suggest_approach(args),
            "extract_patterns" => self.handle_extract_patterns(args),
            "merge_episteme_to_global" => self.handle_merge_to_global(args),
            _ => anyhow::bail!("Unknown episteme tool: {}", tool_name),
        }
    }
}
