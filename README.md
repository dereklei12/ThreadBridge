# ThreadBridge (Rust)

A lightweight MCP server for AI conversation memory with local embeddings. No external API calls required.

## Features

- **Local Embeddings**: Uses `fastembed` with `all-MiniLM-L6-v2` model (~86MB, runs entirely locally)
- **Semantic Search**: Find relevant memories using cosine similarity
- **Zero External Dependencies**: No Docker, no database services, no API keys
- **Fast**: Rust implementation with ~1-5ms embedding generation
- **Persistent Storage**: JSON files stored in `~/.threadbridge/`

## Installation

### Build from source

```bash
cd threadbridge-rs
cargo build --release
```

The binary will be at `target/release/threadbridge`.

### First run

On first run, the embedding model (~86MB) will be downloaded automatically.

## MCP Configuration

### For Zed

Add to your Zed settings (`~/.config/zed/settings.json`):

```json
{
  "context_servers": {
    "threadbridge": {
      "command": "/path/to/threadbridge-rs/target/release/threadbridge",
      "args": []
    }
  }
}
```

### For Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "threadbridge": {
      "command": "/path/to/threadbridge-rs/target/release/threadbridge",
      "args": []
    }
  }
}
```

## Tools

### `save_thread`

Save or update the conversation context for a project.

Parameters:
- `project_path` (required): Project directory path
- `summary` (required): Summary of this session's progress
- `architecture`: Core architecture and design philosophy
- `decisions`: Array of `{decision, reason}` objects
- `facts`: Array of important facts to remember
- `state`: Object with `completed`, `in_progress`, `pending` arrays

### `load_thread`

Load saved conversation context for a project.

Parameters:
- `project_path` (required): Project directory path

Returns: Architecture, decisions, state, recent summaries, and a resume prompt.

### `search_memory`

Search for relevant facts using semantic search.

Parameters:
- `project_path` (required): Project directory path
- `query` (required): Search query
- `limit`: Maximum results (default: 5)

### `list_threads`

List all projects with saved threads.

### `get_stats`

Get storage statistics.

## Usage Example

At the end of a coding session, ask Claude to save the context:

```
Please save our conversation context using save_thread.
```

When starting a new session:

```
Please load the thread for this project so you know what we were working on.
```

To find specific information:

```
Search our conversation history for anything about database design.
```

## Storage

Data is stored in `~/.threadbridge/projects/[hash]/thread.json`.

Each thread contains:
- Architecture description
- Key decisions with reasoning
- Project state (completed/in_progress/pending)
- Facts with embeddings for semantic search
- Session summaries

## Performance

- Model loading: ~1-3 seconds (first time only, then cached in memory)
- Embedding generation: ~10-50ms per text
- Search: <1ms for typical workloads
- Memory: ~200-300MB when model is loaded

## License

MIT
