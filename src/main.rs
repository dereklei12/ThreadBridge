//! ThreadBridge - A lightweight MCP server for AI conversation memory
//!
//! ThreadBridge provides persistent memory for AI coding assistants like Claude Code,
//! using local embeddings for semantic search without requiring external APIs.
//!
//! ## Features
//!
//! - **Thread Memory**: Save and load conversation context across sessions
//! - **Semantic Search**: Find relevant information using local embeddings
//! - **Epistemic Layer**: Capture and evolve cognitive style and methodology
//!
//! ## Learning Architecture (大道至简)
//!
//! Style is learned, not configured:
//! - **Belief**: Beta distribution for real Bayesian confidence
//! - **Semantic**: Vector space for meaning, not keywords
//! - **Prototype**: Cognitive style emerges from decisions
//! - **Discovery**: Heuristics found through clustering
//!
//! ## Human-Centered Design
//!
//! The integration follows a natural workflow:
//! - **load_thread**: Minimal, gets you into flow quickly
//! - **save_thread**: Rich insights as a "closing gift" for reflection

mod belief;
mod config;
mod discovery;
mod embedding;
mod auto_scheduler;
mod episteme;
mod episteme_tools;
mod insight;
mod mcp;
mod meta;
mod prototype;
mod semantic;
mod storage;
mod tools;
mod types;
mod vector_store;

use anyhow::Result;
use config::Config;
use mcp::McpServer;
use storage::StorageManager;
use tools::ToolHandler;
use episteme_tools::EpistemeToolHandler;
use tracing::{debug, info};
use tracing_subscriber::EnvFilter;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> Result<()> {
    // Initialize logging (to stderr so it doesn't interfere with stdio communication)
    // Only enable logging if RUST_LOG or THREADBRIDGE_LOG is set
    if std::env::var("RUST_LOG").is_ok() || std::env::var("THREADBRIDGE_LOG").is_ok() {
        tracing_subscriber::fmt()
            .with_env_filter(
                EnvFilter::from_default_env()
                    .add_directive("threadbridge=info".parse().unwrap())
            )
            .with_writer(std::io::stderr)
            .with_target(false)
            .init();
        
        info!("Starting ThreadBridge MCP Server v{}", VERSION);
    }

    // Ensure default config exists
    Config::create_default_if_missing()?;

    // Load configuration (from ~/.threadbridge/config.toml if exists)
    let config = Config::global();
    debug!("Configuration loaded: embedding model = {}", config.embedding.model);

    // Initialize storage
    let storage = StorageManager::new()?;
    
    // Create tool handler (owns a clone of storage)
    let tool_handler = ToolHandler::new(storage.clone());
    
    // Create episteme handler (shares storage with tool handler)
    let episteme_handler = EpistemeToolHandler::new(tool_handler.get_storage());

    // Create MCP server
    let mut server = McpServer::new("threadbridge", VERSION);

    // Register thread tools (5 tools)
    for tool in ToolHandler::get_tools() {
        let handler = tool_handler.clone();
        let tool_name = tool.name.clone();
        
        server.register_tool(tool, move |args| {
            handler.handle(&tool_name, args)
        });
    }

    // Register episteme tools (8 tools) - for explicit cognitive exploration
    for tool in EpistemeToolHandler::get_tools() {
        let handler = episteme_handler.clone();
        let tool_name = tool.name.clone();
        
        server.register_tool(tool, move |args| {
            handler.handle(&tool_name, args)
        });
    }

    info!(
        "Registered {} tools ({} thread + {} episteme)",
        ToolHandler::get_tools().len() + EpistemeToolHandler::get_tools().len(),
        ToolHandler::get_tools().len(),
        EpistemeToolHandler::get_tools().len()
    );

    // Run the server
    server.run()?;

    Ok(())
}
