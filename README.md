# PLE Harness — Plan-Verify Engineering Agent

An advanced agent harness for the Physical-Engineering's Last Exam (PLE)
competition. Built on the `minimal` starter with plan-verify architecture,
comprehensive engineering tools, and reliability features.

## Architecture

Three-role plan-verify loop:

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│ PLANNER  │────▶│  WORKER  │────▶│ VERIFIER │
│(read-only)│     │(all tools)│     │(read-only)│
└──────────┘     └──────────┘     └──────────┘
      │                │                │
      │                │                ▼
      │                │         PASS? ──Yes──▶ Done
      │                │                │
      │                │                No
      │                │                │
      │                ◀── Fix gaps ────┘ (up to 2 rounds)
      │
      └──── Time budget: Plan 10%, Check 25% reserved ────┘
```

## Tools

### Core
| Tool | Description |
|------|-------------|
| `bash` | Run shell commands in task container (timeout-controlled) |
| `read_file` | Read text files with binary detection |
| `write_file` | Create/overwrite files with append support |
| `edit_file` | Precise text replacement |

### Documents
| Tool | Description |
|------|-------------|
| `read_pdf` | Extract text from PDF (via pypdf in task container) |
| `read_docx` | Extract paragraphs/tables from Word docs |
| `read_xlsx` | Extract formulas + computed values from Excel |
| `view_image` | Load images/PDF pages for multimodal models |
| `read_image_ocr` | OCR scanned images/PDFs (Tesseract) |

### Validation
| Tool | Description |
|------|-------------|
| `check_deliverables` | Verify files exist, non-empty, and match expected format |
| `validate_cad` | DXF/IFC geometry validation |
| `verify_calc` | Safe AST-based expression evaluation (no arbitrary code execution) |

### Engineering
| Tool | Description |
|------|-------------|
| `facts_ledger` | Record/retrieve facts with provenance |
| `register_deliverable` | Register expected deliverables in checklist |

### MCP
| Tool | Description |
|------|-------------|
| Direct exposure | Small catalogs exposed as native functions |
| `mcp_find` | Search MCP tools by intent (synonym-aware) |
| `mcp_call` | Invoke MCP tools (handles text, images, resources) |

## Reliability Features

- **Streaming** with deadline-aware cutoff
- **Parallel tool execution** (max 8 concurrent, semaphore-limited)
- **Write dependency serialization** — same-file writes run sequentially
- **Context compaction** with protected engineering facts and image-aware truncation
- **Model-adaptive threshold** based on learned context window
- **Emergency mode** for oversized unread results and image payloads
- **Retry with backoff** (5s → 120s)
- **Fail-closed verification** (empty/timeout ≠ PASS)
- **Verifier integrity checking** — md5 checksums of all files are
  snapshotted before verification and verified unchanged afterward;
  any modification triggers an INTEGRITY_VIOLATION status
- **MCP readOnlyHint enforcement** — only tools explicitly marked
  read-only by the server are allowed in read-only roles
- **Adaptive time budgeting** based on weighted task-complexity analysis
- **MCP image passthrough** — images from MCP servers reach the model

## Facts Ledger

Structured engineering facts with provenance:

```json
{
  "category": "measurement",
  "fact": "beam depth = 450mm",
  "source_file": "project/S-201.dxf",
  "page": "S-201",
  "confidence": "high",
  "fact_type": "input",
  "status": "unverified"
}
```

Facts are preserved across context compaction and included in summaries.

## Deliverables Checklist

The planner can register expected deliverables:

```json
{
  "path": "out/report.md",
  "format": "md"
}
```

The verifier checks ALL registered deliverables, not just those the
model mentions. Validation includes:
- File existence and non-emptiness
- Format integrity (PDF opens, Office files are valid ZIP, etc.)

Content correctness is assessed by the verifier model, not by
keyword matching.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per call |
| `COMPACT_AT_TOKENS` | `120000` | Prompt token threshold for compaction |
| `REASONING_EFFORT` | `max`/`high` | Reasoning level (auto-detected) |

## Model

Configured for `google-cloud/gemini-4-hydrogen`. Can be switched to any
Google-sponsored model by updating `model_api` in `submission.yaml`.

## Files

| File | Purpose |
|------|---------|
| `serve.py` | Agent loop, tools, MCP, context management |
| `harness.py` | Entry point alias |
| `taskbridge.py` | Serve protocol implementation |
| `requirements.txt` | Pinned dependencies (openai, websockets) |
| `submission.yaml` | Model declaration and build configuration |
| `tests/` | Unit test suite (65 tests) + integration tests (3 tests) |
| `experiments/` | Experiment tracking |

## Testing

```bash
python -m pytest tests/ -v
# Or:
python tests/test_harness.py
```

## License

Apache-2.0. See [LICENSE](LICENSE).
