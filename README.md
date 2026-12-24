# ple-harness-v1: Enhanced tool-calling harness for PLE

An upgraded version of the `minimal` starter harness with MCP support, advanced
file tools, and context management. Built for the Physical-Engineering's Last
Exam (PLE) competition.

## Features

### Core Tools
- **bash** — Run shell commands in the task container (with timeout control)
- **read_file** — Read text files, with binary file detection
- **write_file** — Create/overwrite files, with `append` support for large files
- **edit_file** — Precise text replacement (requires unique match or `replace_all`)

### MCP Support
- **mcp_find** — Discover task-specific tools by name or description
- **mcp_call** — Invoke MCP tools (documents, spreadsheets, email, CAD, etc.)
- Automatic catalog of available MCP servers in the system prompt

### Context Management
- **Context compaction** — When the conversation exceeds `COMPACT_AT_TOKENS`
  (default 120K), old tool results are truncated, then older turns are
  summarized by the model into concise notes
- **Intelligent truncation** — Tool results are middle-truncated at 20K chars
  to preserve both beginning and end
- **Unread result protection** — Compaction never truncates tool results the
  model hasn't seen yet

### Reliability
- **Deadline awareness** — Wrap-up starts 4 minutes before task timeout
- **Retry with backoff** — Transient errors (429, 5xx, timeouts) retried with
  exponential backoff (5s → 120s)
- **Context-full recovery** — On context-length errors, automatically compacts
  and retries
- **Token usage reporting** — All usage reported to the evaluator
- ** Claude prompt caching** — Automatic cache markers for Claude models

### Engineering Workflow
The system prompt guides the model to:
- Read the full task and explore files before acting
- Compute with code (python3), not by hand
- Write deliverables early, then improve
- Produce real binary formats (docx, xlsx, pdf) via code
- Verify deliverables before finishing
- Provide a clear final summary with file paths

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per call |
| `COMPACT_AT_TOKENS` | `120000` | Prompt token threshold for compaction |
| `REASONING_EFFORT` | `max`/`high` | Reasoning level (auto-detected per model) |

## Files

| File | Purpose |
|------|---------|
| `serve.py` | Agent loop, tools, MCP, context management |
| `taskbridge.py` | Serve protocol implementation |
| `requirements.txt` | Pinned `openai` and `websockets` dependencies |
| `submission.yaml` | Model declaration and build configuration |

## Model

Configured for `google-cloud/gemini-3.8-flash`. Can be switched to any
Google-sponsored model by updating `model_api` in `submission.yaml`.
