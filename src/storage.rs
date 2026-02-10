//! Storage Manager for persisting threads to disk
//!
//! This module handles loading and saving thread data to JSON files.
//! Supports both local storage (in project's .threadbridge/) and global storage.
//! 
//! ## Storage Structure
//! 
//! ```
//! .threadbridge/
//! ├── meta.json        # Project metadata
//! ├── thread.json      # Conversation context and facts
//! └── episteme.json    # Cognitive ontology (style profile, heuristics, traces)
//! ```

use crate::episteme::Episteme;
use crate::types::{ProjectMeta, ProjectStatus, Registry, StorageStats, Thread, ThreadInfo};
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

/// Storage manager for threads
pub struct StorageManager {
    /// Base directory for global storage (~/.threadbridge/)
    base_dir: PathBuf,
}

impl StorageManager {
    /// Create a new storage manager
    ///
    /// Default location: ~/.threadbridge/
    pub fn new() -> Result<Self> {
        let base_dir = dirs::home_dir()
            .context("Could not find home directory")?
            .join(".threadbridge");
        
        Self::with_base_dir(base_dir)
    }

    /// Create a storage manager with a custom base directory
    pub fn with_base_dir(base_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&base_dir)
            .context("Failed to create storage directory")?;
        
        info!("Storage initialized at: {:?}", base_dir);
        
        Ok(Self { base_dir })
    }

    /// Get the local .threadbridge directory for a project
    fn local_threadbridge_dir(project_path: &str) -> PathBuf {
        Path::new(project_path).join(".threadbridge")
    }

    /// Get the local thread.json path
    fn local_thread_path(project_path: &str) -> PathBuf {
        Self::local_threadbridge_dir(project_path).join("thread.json")
    }

    /// Get the local meta.json path
    fn local_meta_path(project_path: &str) -> PathBuf {
        Self::local_threadbridge_dir(project_path).join("meta.json")
    }

    /// Get the local episteme.json path
    fn local_episteme_path(project_path: &str) -> PathBuf {
        Self::local_threadbridge_dir(project_path).join("episteme.json")
    }

    /// Get the global episteme.json path
    fn global_episteme_path(&self) -> PathBuf {
        self.base_dir.join("episteme.json")
    }

    /// Get the global registry.json path
    fn registry_path(&self) -> PathBuf {
        self.base_dir.join("registry.json")
    }

    /// Get the global storage path for a project (fallback)
    fn global_thread_path(&self, project_path: &str) -> PathBuf {
        let hash = format!("{:x}", md5::compute(project_path));
        self.base_dir.join("projects").join(&hash).join("thread.json")
    }

    /// Get the global project directory
    fn global_project_dir(&self, project_path: &str) -> PathBuf {
        let hash = format!("{:x}", md5::compute(project_path));
        self.base_dir.join("projects").join(&hash)
    }

    /// Load the global registry
    pub fn load_registry(&self) -> Result<Registry> {
        let path = self.registry_path();
        
        if !path.exists() {
            return Ok(Registry::new());
        }

        let content = fs::read_to_string(&path)
            .context("Failed to read registry file")?;
        
        let registry: Registry = serde_json::from_str(&content)
            .context("Failed to parse registry file")?;
        
        Ok(registry)
    }

    /// Save the global registry
    pub fn save_registry(&self, registry: &Registry) -> Result<()> {
        let path = self.registry_path();
        let content = serde_json::to_string_pretty(registry)
            .context("Failed to serialize registry")?;
        
        fs::write(&path, content)
            .context("Failed to write registry file")?;
        
        debug!("Saved registry with {} projects", registry.projects.len());
        Ok(())
    }

    /// Load project meta from local .threadbridge/meta.json
    pub fn load_meta(project_path: &str) -> Result<Option<ProjectMeta>> {
        let path = Self::local_meta_path(project_path);
        
        if !path.exists() {
            return Ok(None);
        }

        let content = fs::read_to_string(&path)
            .context("Failed to read meta file")?;
        
        let meta: ProjectMeta = serde_json::from_str(&content)
            .context("Failed to parse meta file")?;
        
        Ok(Some(meta))
    }

    /// Save project meta to local .threadbridge/meta.json
    pub fn save_meta(project_path: &str, meta: &ProjectMeta) -> Result<()> {
        let dir = Self::local_threadbridge_dir(project_path);
        fs::create_dir_all(&dir)
            .context("Failed to create local .threadbridge directory")?;
        
        let path = Self::local_meta_path(project_path);
        let content = serde_json::to_string_pretty(meta)
            .context("Failed to serialize meta")?;
        
        fs::write(&path, content)
            .context("Failed to write meta file")?;
        
        debug!("Saved meta for project: {}", project_path);
        Ok(())
    }

    // ========================================================================
    // EPISTEME STORAGE
    // ========================================================================

    /// Load episteme for a project (local first, then global fallback)
    /// 
    /// The episteme can be:
    /// 1. Project-specific: stored in project's .threadbridge/episteme.json
    /// 2. Global: stored in ~/.threadbridge/episteme.json (shared across projects)
    pub fn load_episteme(&self, project_path: Option<&str>) -> Result<Option<Episteme>> {
        // Try project-specific episteme first
        if let Some(path) = project_path {
            let local_path = Self::local_episteme_path(path);
            if local_path.exists() {
                let content = fs::read_to_string(&local_path)
                    .context("Failed to read local episteme file")?;
                
                let episteme: Episteme = serde_json::from_str(&content)
                    .context("Failed to parse local episteme file")?;
                
                debug!("Loaded episteme from local storage: {}", path);
                return Ok(Some(episteme));
            }
        }

        // Fall back to global episteme
        let global_path = self.global_episteme_path();
        if global_path.exists() {
            let content = fs::read_to_string(&global_path)
                .context("Failed to read global episteme file")?;
            
            let episteme: Episteme = serde_json::from_str(&content)
                .context("Failed to parse global episteme file")?;
            
            debug!("Loaded episteme from global storage");
            return Ok(Some(episteme));
        }

        debug!("No episteme found");
        Ok(None)
    }

    /// Check if a project has a local episteme file
    pub fn has_local_episteme(&self, project_path: &str) -> bool {
        Self::local_episteme_path(project_path).exists()
    }

    /// Save episteme
    /// 
    /// If project_path is provided and use_local is true, saves to project's .threadbridge/
    /// Otherwise saves to global ~/.threadbridge/episteme.json
    pub fn save_episteme(
        &self,
        episteme: &Episteme,
        project_path: Option<&str>,
        use_local: bool,
    ) -> Result<()> {
        let content = serde_json::to_string_pretty(episteme)
            .context("Failed to serialize episteme")?;

        if let Some(path) = project_path {
            if use_local {
                let dir = Self::local_threadbridge_dir(path);
                fs::create_dir_all(&dir)
                    .context("Failed to create local .threadbridge directory")?;
                
                let episteme_path = Self::local_episteme_path(path);
                fs::write(&episteme_path, &content)
                    .context("Failed to write local episteme file")?;
                
                info!(
                    "Saved episteme locally for project: {} ({} heuristics, {} traces)",
                    path,
                    episteme.meta_heuristics.len(),
                    episteme.decision_traces.len()
                );
                return Ok(());
            }
        }

        // Save to global
        let global_path = self.global_episteme_path();
        fs::write(&global_path, &content)
            .context("Failed to write global episteme file")?;
        
        info!(
            "Saved episteme globally ({} heuristics, {} traces)",
            episteme.meta_heuristics.len(),
            episteme.decision_traces.len()
        );
        Ok(())
    }

    /// Load the global episteme (cross-project cognitive profile)
    pub fn load_global_episteme(&self) -> Result<Option<Episteme>> {
        self.load_episteme(None)
    }

    /// Save to the global episteme
    pub fn save_global_episteme(&self, episteme: &Episteme) -> Result<()> {
        self.save_episteme(episteme, None, false)
    }

    /// Merge project-specific episteme into global episteme
    /// 
    /// This is useful for aggregating learnings from multiple projects
    pub fn merge_episteme_to_global(&self, project_path: &str) -> Result<Option<Episteme>> {
        let project_episteme = match self.load_episteme(Some(project_path))? {
            Some(e) => e,
            None => return Ok(None),
        };

        let mut global = self.load_global_episteme()?.unwrap_or_else(Episteme::new);

        // Merge decision traces (avoid duplicates by ID)
        for trace in project_episteme.decision_traces {
            if !global.decision_traces.iter().any(|t| t.id == trace.id) {
                global.decision_traces.push(trace);
            }
        }

        // Merge heuristics (avoid duplicates by ID)
        for heuristic in project_episteme.meta_heuristics {
            if !global.meta_heuristics.iter().any(|h| h.id == heuristic.id) {
                global.meta_heuristics.push(heuristic);
            }
        }

        // Merge anti-patterns
        for ap in project_episteme.anti_patterns {
            if !global.anti_patterns.iter().any(|a| a.id == ap.id) {
                global.anti_patterns.push(ap);
            }
        }

        // Merge core beliefs
        for belief in project_episteme.core_beliefs {
            if !global.core_beliefs.iter().any(|b| b.id == belief.id) {
                global.core_beliefs.push(belief);
            }
        }

        // Merge influences
        for influence in project_episteme.influences {
            if !global.influences.iter().any(|i| i.id == influence.id) {
                global.influences.push(influence);
            }
        }

        global.updated_at = chrono::Utc::now();
        self.save_global_episteme(&global)?;

        info!("Merged episteme from {} into global", project_path);
        Ok(Some(global))
    }

    /// Check if a path exists and is a directory
    fn path_is_valid(path: &str) -> bool {
        Path::new(path).is_dir()
    }

    /// Load a thread for a project
    /// 
    /// Priority:
    /// 1. Local .threadbridge/thread.json (if exists)
    /// 2. Global ~/.threadbridge/projects/<hash>/thread.json (fallback)
    pub fn load_thread(&self, project_path: &str) -> Result<Option<Thread>> {
        // Try local first
        let local_path = Self::local_thread_path(project_path);
        if local_path.exists() {
            let content = fs::read_to_string(&local_path)
                .context("Failed to read local thread file")?;
            
            let thread: Thread = serde_json::from_str(&content)
                .context("Failed to parse local thread file")?;
            
            debug!("Loaded thread from local storage: {} ({} facts)", project_path, thread.facts.len());
            return Ok(Some(thread));
        }

        // Fall back to global
        let global_path = self.global_thread_path(project_path);
        if global_path.exists() {
            let content = fs::read_to_string(&global_path)
                .context("Failed to read global thread file")?;
            
            let thread: Thread = serde_json::from_str(&content)
                .context("Failed to parse global thread file")?;
            
            debug!("Loaded thread from global storage: {} ({} facts)", project_path, thread.facts.len());
            return Ok(Some(thread));
        }

        debug!("No thread found for project: {}", project_path);
        Ok(None)
    }

    /// Save a thread
    /// 
    /// Storage location:
    /// - If project has local .threadbridge/ directory: save locally
    /// - Otherwise: save to global storage
    /// 
    /// Also updates the global registry
    pub fn save_thread(&self, thread: &Thread, use_local: bool) -> Result<()> {
        let project_path = &thread.project_path;
        
        // Determine storage location
        let local_dir = Self::local_threadbridge_dir(project_path);
        let should_use_local = use_local || local_dir.exists();

        if should_use_local {
            // Save to local .threadbridge/
            fs::create_dir_all(&local_dir)
                .context("Failed to create local .threadbridge directory")?;
            
            let path = Self::local_thread_path(project_path);
            let content = serde_json::to_string_pretty(thread)
                .context("Failed to serialize thread")?;
            
            fs::write(&path, content)
                .context("Failed to write local thread file")?;
            
            // Ensure meta.json exists
            let meta = Self::load_meta(project_path)?
                .unwrap_or_else(|| {
                    let name = Path::new(project_path)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("unknown")
                        .to_string();
                    ProjectMeta::new(name)
                });
            
            Self::save_meta(project_path, &meta)?;
            
            // Update registry
            let mut registry = self.load_registry()?;
            registry.register(&meta.project_id, &meta.project_name, project_path);
            self.save_registry(&registry)?;
            
            info!("Saved thread locally for project: {} ({} facts)", project_path, thread.facts.len());
        } else {
            // Save to global storage
            let project_dir = self.global_project_dir(project_path);
            fs::create_dir_all(&project_dir)
                .context("Failed to create global project directory")?;
            
            let path = self.global_thread_path(project_path);
            let content = serde_json::to_string_pretty(thread)
                .context("Failed to serialize thread")?;
            
            fs::write(&path, content)
                .context("Failed to write global thread file")?;
            
            info!("Saved thread globally for project: {} ({} facts)", project_path, thread.facts.len());
        }

        Ok(())
    }

    /// Load thread and auto-fix path if project was moved
    /// 
    /// This is called when user opens a project. If local meta.json exists,
    /// we update the registry with the current path.
    pub fn load_thread_with_path_fix(&self, project_path: &str) -> Result<Option<Thread>> {
        // Check if local meta exists
        if let Some(meta) = Self::load_meta(project_path)? {
            // Update registry with current path
            let mut registry = self.load_registry()?;
            
            if let Some(entry) = registry.projects.get(&meta.project_id) {
                if entry.last_known_path != project_path {
                    info!(
                        "Project moved: {} -> {}",
                        entry.last_known_path, project_path
                    );
                    registry.update_path(&meta.project_id, project_path);
                    self.save_registry(&registry)?;
                }
            } else {
                // Project not in registry, add it
                registry.register(&meta.project_id, &meta.project_name, project_path);
                self.save_registry(&registry)?;
            }
        }

        self.load_thread(project_path)
    }

    /// Delete a thread
    pub fn delete_thread(&self, project_path: &str) -> Result<bool> {
        let mut deleted = false;

        // Delete local
        let local_dir = Self::local_threadbridge_dir(project_path);
        if local_dir.exists() {
            // Remove from registry first
            if let Some(meta) = Self::load_meta(project_path)? {
                let mut registry = self.load_registry()?;
                registry.projects.remove(&meta.project_id);
                self.save_registry(&registry)?;
            }
            
            fs::remove_dir_all(&local_dir)
                .context("Failed to delete local .threadbridge directory")?;
            deleted = true;
            info!("Deleted local thread for project: {}", project_path);
        }

        // Delete global
        let global_dir = self.global_project_dir(project_path);
        if global_dir.exists() {
            fs::remove_dir_all(&global_dir)
                .context("Failed to delete global thread directory")?;
            deleted = true;
            info!("Deleted global thread for project: {}", project_path);
        }

        if !deleted {
            debug!("No thread found to delete for project: {}", project_path);
        }

        Ok(deleted)
    }

    /// List all projects with threads, including path validity status
    pub fn list_projects_with_status(&self) -> Result<Vec<ThreadInfo>> {
        let mut threads_info = Vec::new();
        let registry = self.load_registry()?;

        // First, collect from registry (these have project_id)
        for (project_id, entry) in &registry.projects {
            let status = if Self::path_is_valid(&entry.last_known_path) {
                ProjectStatus::Valid
            } else {
                ProjectStatus::Invalid
            };

            // Try to load thread data if path is valid
            let (facts_count, created_at, updated_at, has_architecture) = 
                if status == ProjectStatus::Valid {
                    if let Ok(Some(thread)) = self.load_thread(&entry.last_known_path) {
                        (
                            thread.facts.len(),
                            thread.created_at,
                            thread.updated_at,
                            thread.architecture.is_some(),
                        )
                    } else {
                        (0, chrono::Utc::now(), chrono::Utc::now(), false)
                    }
                } else {
                    // For invalid paths, we can't load the thread
                    (0, entry.last_seen, entry.last_seen, false)
                };

            threads_info.push(ThreadInfo {
                project_id: project_id.clone(),
                project_name: entry.name.clone(),
                project_path: entry.last_known_path.clone(),
                status,
                facts_count,
                created_at,
                updated_at,
                has_architecture,
            });
        }

        // Also check global storage for projects not in registry
        let projects_dir = self.base_dir.join("projects");
        if projects_dir.exists() {
            for entry in fs::read_dir(&projects_dir)? {
                let entry = entry?;
                let thread_path = entry.path().join("thread.json");
                
                if thread_path.exists() {
                    if let Ok(content) = fs::read_to_string(&thread_path) {
                        if let Ok(thread) = serde_json::from_str::<Thread>(&content) {
                            // Check if already in list (by project_path)
                            let already_listed = threads_info.iter()
                                .any(|t| t.project_path == thread.project_path);
                            
                            if !already_listed {
                                let status = if Self::path_is_valid(&thread.project_path) {
                                    ProjectStatus::Valid
                                } else {
                                    ProjectStatus::Invalid
                                };

                                threads_info.push(ThreadInfo {
                                    project_id: thread.project_hash.clone(),
                                    project_name: Path::new(&thread.project_path)
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("unknown")
                                        .to_string(),
                                    project_path: thread.project_path,
                                    status,
                                    facts_count: thread.facts.len(),
                                    created_at: thread.created_at,
                                    updated_at: thread.updated_at,
                                    has_architecture: thread.architecture.is_some(),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Sort by updated_at descending
        threads_info.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));

        Ok(threads_info)
    }

    /// Get all valid project paths for cross-project search
    /// Also returns list of invalid paths for warning
    pub fn get_searchable_projects(&self) -> Result<(Vec<String>, Vec<String>)> {
        let threads = self.list_projects_with_status()?;
        
        let valid: Vec<String> = threads.iter()
            .filter(|t| t.status == ProjectStatus::Valid)
            .map(|t| t.project_path.clone())
            .collect();
        
        let invalid: Vec<String> = threads.iter()
            .filter(|t| t.status == ProjectStatus::Invalid)
            .map(|t| t.project_path.clone())
            .collect();

        Ok((valid, invalid))
    }

    /// Get storage statistics
    pub fn get_stats(&self) -> Result<StorageStats> {
        let projects = self.list_projects_with_status()?;
        let valid_projects: Vec<_> = projects.iter()
            .filter(|p| p.status == ProjectStatus::Valid)
            .collect();
        
        let mut total_facts = 0;
        let mut storage_size: u64 = 0;

        for project in &valid_projects {
            if let Some(thread) = self.load_thread(&project.project_path)? {
                total_facts += thread.facts.len();
            }
            
            // Count local storage
            let local_path = Self::local_thread_path(&project.project_path);
            if let Ok(metadata) = fs::metadata(&local_path) {
                storage_size += metadata.len();
            }
            
            // Count global storage
            let global_path = self.global_thread_path(&project.project_path);
            if let Ok(metadata) = fs::metadata(&global_path) {
                storage_size += metadata.len();
            }
        }

        Ok(StorageStats {
            total_projects: projects.len(),
            total_facts,
            storage_size,
            storage_size_formatted: format_bytes(storage_size),
        })
    }
}

impl Default for StorageManager {
    fn default() -> Self {
        Self::new().expect("Failed to create default storage manager")
    }
}

impl Clone for StorageManager {
    fn clone(&self) -> Self {
        Self {
            base_dir: self.base_dir.clone(),
        }
    }
}

/// Format bytes to human-readable string
fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} Bytes", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_save_and_load_thread_global() {
        let temp_dir = tempdir().unwrap();
        let storage = StorageManager::with_base_dir(temp_dir.path().to_path_buf()).unwrap();
        
        let thread = Thread::new("/test/project".to_string());
        storage.save_thread(&thread, false).unwrap();
        
        let loaded = storage.load_thread("/test/project").unwrap();
        assert!(loaded.is_some());
        
        let loaded = loaded.unwrap();
        assert_eq!(loaded.project_path, "/test/project");
    }

    #[test]
    fn test_save_and_load_thread_local() {
        let temp_dir = tempdir().unwrap();
        let project_dir = temp_dir.path().join("my_project");
        fs::create_dir_all(&project_dir).unwrap();
        
        let storage = StorageManager::with_base_dir(temp_dir.path().join(".threadbridge")).unwrap();
        
        let project_path = project_dir.to_str().unwrap();
        let thread = Thread::new(project_path.to_string());
        storage.save_thread(&thread, true).unwrap();
        
        // Verify local storage
        let local_thread_path = project_dir.join(".threadbridge").join("thread.json");
        assert!(local_thread_path.exists());
        
        let local_meta_path = project_dir.join(".threadbridge").join("meta.json");
        assert!(local_meta_path.exists());
        
        // Verify registry updated
        let registry = storage.load_registry().unwrap();
        assert_eq!(registry.projects.len(), 1);
    }

    #[test]
    fn test_delete_thread() {
        let temp_dir = tempdir().unwrap();
        let storage = StorageManager::with_base_dir(temp_dir.path().to_path_buf()).unwrap();
        
        let thread = Thread::new("/test/project".to_string());
        storage.save_thread(&thread, false).unwrap();
        
        assert!(storage.delete_thread("/test/project").unwrap());
        assert!(!storage.delete_thread("/test/project").unwrap()); // Already deleted
        
        assert!(storage.load_thread("/test/project").unwrap().is_none());
    }

    #[test]
    fn test_registry() {
        let temp_dir = tempdir().unwrap();
        let storage = StorageManager::with_base_dir(temp_dir.path().to_path_buf()).unwrap();
        
        let mut registry = Registry::new();
        registry.register("id1", "Project 1", "/path/to/project1");
        registry.register("id2", "Project 2", "/path/to/project2");
        
        storage.save_registry(&registry).unwrap();
        
        let loaded = storage.load_registry().unwrap();
        assert_eq!(loaded.projects.len(), 2);
        assert_eq!(loaded.projects.get("id1").unwrap().name, "Project 1");
    }

    #[test]
    fn test_list_projects_with_status() {
        let temp_dir = tempdir().unwrap();
        let storage = StorageManager::with_base_dir(temp_dir.path().to_path_buf()).unwrap();
        
        // Create a valid project directory
        let valid_project = temp_dir.path().join("valid_project");
        fs::create_dir_all(&valid_project).unwrap();
        
        let thread1 = Thread::new(valid_project.to_str().unwrap().to_string());
        storage.save_thread(&thread1, true).unwrap();
        
        // Create a thread for invalid path (directory doesn't exist)
        let thread2 = Thread::new("/nonexistent/project".to_string());
        storage.save_thread(&thread2, false).unwrap();
        
        let projects = storage.list_projects_with_status().unwrap();
        
        // Find the valid project
        let valid = projects.iter().find(|p| p.project_path == valid_project.to_str().unwrap());
        assert!(valid.is_some());
        assert_eq!(valid.unwrap().status, ProjectStatus::Valid);
        
        // Find the invalid project
        let invalid = projects.iter().find(|p| p.project_path == "/nonexistent/project");
        assert!(invalid.is_some());
        assert_eq!(invalid.unwrap().status, ProjectStatus::Invalid);
    }
}
