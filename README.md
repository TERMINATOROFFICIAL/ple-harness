# PLE Harness — Plan-Verify Engineering Agent

An advanced agent harness for the Physical-Engineering's Last Exam (PLE)
competition. Built on the `minimal` starter with plan-verify architecture,
comprehensive engineering tools, and reliability features.

## Architecture

Three-role plan-verify loop:

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│ PLANNER  │────▶│  WORKER  │────▶│ VERIFIER │
│(inspect) │     │(all tools)│     │(inspect) │
└──────────┘     └──────────┘     └──────────┘
      │                │                │
      │                │                ▼
      │                │         PASS? ──Yes──▶ Done
      │                │                │
      │                │                No
      │                │                │
      │                ◀── Fix gaps ────┘ (up to 2 rounds)
      │
      └──── Fixed time budget: Plan 10%, Check 25% (pending calibration) ────┘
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
| `read_xlsx` | Extract formulas and saved calculation results by sheet or inclusive row range |
| `view_image` | Load images/PDF pages with DPI, crop, and size controls |
| `read_image_ocr` | OCR scanned images/PDFs with bounded regions and truncation detection |

### Validation
| Tool | Description |
|------|-------------|
| `check_deliverables` | Check file existence, size, supported format signatures, and archive integrity |
| `validate_cad` | Offline DXF and IFC structure and entity checks, with geometry bounds when CAD libraries are installed |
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
- **Original-order scheduling** — same-file writes run sequentially;
  independent reads or independent writes can run in parallel
- **Context compaction** with protected engineering facts and image-aware truncation
- **Model-adaptive threshold** based on learned context window
- **Emergency mode** for oversized unread results and image payloads
- **Retry with backoff** (5s → 120s)
- **Fail-closed verification** (empty/timeout ≠ PASS)
- **Planner fallback** sends the original task to the worker if planning
  times out or the model API fails.
- **Post-repair verification** reviews the updated deliverables when time
  remains, including after the second repair. An unavailable verifier
  preserves the worker's answer.
- **Deliverable integrity warnings** — one aggregate SHA-256 digest per
  registered deliverable is compared before/after verification; snapshot or
  modification warnings do not abort the task or skip fix rounds
- **MCP readOnlyHint enforcement** — only tools explicitly marked
  read-only by the server run as reads; mutating and unknown MCP calls are barriers
- **Fixed time budgeting** (10% planning, 25% checking) pending benchmark calibration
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
  "element": "Beam A",
  "location": "Level 2",
  "revision": "Rev C",
  "status": "extracted"
}
```

Facts are preserved across context compaction and included in summaries.
Revision-based supersession requires matching document, element, location,
and quantity plus a newer parseable revision. Marking a fact `verified`
requires an evidence reference.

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
- Format checks, including PDF headers, Office package structure, ZIP
  integrity, and the expected image MIME type

Content correctness is assessed by the verifier model, not by
keyword matching.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_OUTPUT_TOKENS` | `32000` | Max completion tokens per call |
| `COMPACT_AT_TOKENS` | `120000` | Prompt token threshold for compaction |
| `REASONING_EFFORT` | `max`/`high` | Reasoning level (auto-detected) |
| `VERIFIER_MODEL` | `MODEL_NAME` | Optional separate verifier model where the model gateway permits it |

## Model

Configured for `google-cloud/gemini-4-hydrogen`. Can be switched to any
Google-sponsored model by updating `model_api` in `submission.yaml`.
The verifier is a separate role but uses the same model by default; setting
`VERIFIER_MODEL` selects a different model only where the gateway permits it.
Verification status is logged and is not appended to the graded final answer.

## Files

| File | Purpose |
|------|---------|
| `serve.py` | Agent loop, tools, MCP, context management |
| `cad_checks.py` | Standard-library structural checks run inside the task container |
| `harness.py` | Entry point alias |
| `taskbridge.py` | Serve protocol implementation |
| `requirements.txt` | Pinned dependencies (openai, websockets) |
| `submission.yaml` | Model declaration and build configuration |
| `tests/` | Unit and integration tests |
| `experiments/` | Experiment tracking |

## Testing

Run the local suite with Python 3.12 and the pinned harness dependencies:

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt --with pytest python -m pytest -q
```

To smoke-test a Docker serve image built by `kit build`, run this from the
harness repo. Set `PLE_SERVE_IMAGE` to the tag printed by the kit. The test
runs with networking disabled and uses a model stub on the container's
loopback interface.

```bash
docker run --rm --network none \
  --mount "type=bind,src=$PWD/tests/container_smoke.py,dst=/tmp/container_smoke.py,readonly" \
  "$PLE_SERVE_IMAGE" /opt/harness/venv/bin/python /tmp/container_smoke.py
```

## Development log

| Change | Local evidence |
|--------|----------------|
| Baseline at `5345377` | 115 tests passed. |
| Bounded planner and fallback | 117 tests passed, including a stalled planner and a planner API failure. Planning wrap-up now fits within its allocation, and completed checklist registrations survive the fallback. |
| Verifier recovery and post-repair checks | 119 tests passed. An interrupted verifier stream cannot reuse the worker's answer as its verdict. A provider failure preserves the worker's answer, and the final repair can receive a fresh check. |
| Official kit validation | Kit revision `40357c9` validated the manifest and built the 115 MiB bundle and Docker serve image for `3cf98cb`. A scratch copy of the kit mounted the Cloud CA for downloads and moved the cache into a writable directory. |
| Docker protocol smoke test | The serve image accepted a WebSocket task, handled a streamed model tool call, wrote the expected bytes through the evaluator protocol, and sent a verified final response. The model and evaluator were local stubs. The official `kit check` stops at the model stage until `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` are configured. Dev-set grading also requires gated dataset access. |
| Model stream cleanup | 120 tests passed. A cancellation regression test confirms that a stalled model stream closes when its task is cancelled, releasing the HTTP response before the next role runs. |
| Missing deliverable check | 121 tests passed. A missing registered path detected by the integrity snapshot blocks a verifier `PASS` and gives the worker the exact path to repair. A second review confirms the repaired output. |
| Repeatable container test | Checked in the Docker smoke test and reran it successfully against the image built from `e8ad9df`. The official kit also revalidated the manifest. |
| Official evaluation preflight | Harbor 0.20.0 and Docker passed the kit preflight. The kit downloaded and validated four pilot task folders at dataset revision `a10b6d1b56534e2b029615b9df903e13d0a20ad7`. The full snapshot download was interrupted by an HTTP 503. The official live check still stops at missing model proxy settings. |
| Official task container | Built and started the `data-center-site-model` task container from the pinned pilot download. Its six project input files were visible under `/app/files` with the expected `/filesystem` alias. This check exercised task setup before any model call or grading. |
| File format validation | 123 tests passed. PDF, Office, and ZIP checks use Python's standard library without requiring `file`. Corrupt ZIP submissions and mismatched image formats are reported to the agent. |
| Context-window recovery | 125 tests passed. When the provider reports a smaller context window, the harness can retry with a reduced completion budget. If the reported prompt itself is too large, the harness compacts history. Tool schemas and prior tool calls contribute to the local estimate. |
| Spreadsheet fallback | 126 tests passed. A reordered workbook fixture verifies that the standard-library reader follows worksheet relationships, distinguishes an absent cached result, and reports an unknown sheet. The fallback also returned all 21 expected worksheet names from three official pilot templates with `openpyxl` disabled. |
| Snapshot error recovery | 127 tests passed. An evaluator error during an integrity snapshot now becomes a warning, allowing the verifier and repair flow to continue. The verifier receives the original task instruction once. |
| Reliability build | The official kit validated the manifest and built the Docker image for `ffe4a09`. The checked-in WebSocket smoke test passed against that image with a stub model. |
| Offline PDF extraction | 129 tests passed. Page selections are validated before extraction, and the Poppler fallback reports a failed page instead of silently returning a partial result. Empty text and missing local tools have separate messages. |
| Offline workbook and drawing inspection | 130 tests passed. Both Excel readers returned only rows 1–2 across 11 tabs of an official pilot workbook. The standard-library reader passed with Docker networking disabled. PyMuPDF and Poppler each rendered more than 250,000 PNG bytes from a pilot PDF, transferred the image outside the 100,000-byte text cap, and removed the temporary image. |
| Offline task input checks | The Poppler text fallback extracted page 1 of an official pilot PDF and reported an out-of-range page. The harness also loaded all seven PNG drawings from the mechanical pilot. The official kit validated and rebuilt `4a5fdeb`, and its serve image passed the WebSocket smoke test with Docker networking disabled. |
| Offline CAD checks | 131 tests passed. In Docker with networking disabled and optional CAD libraries unavailable, all three IFCs and nine DXFs under the official pilot's project inputs passed the structural checks and returned entity counts. With the optional libraries installed in a separate local environment, nine DXF drawings and two IFCs returned bounds. The third IFC contained no represented geometry and reported that explicitly. |
| CAD build verification | The official kit validated and rebuilt `e270493`. The packaged serve image passed the WebSocket smoke test and repeated the checks on all 12 pilot CAD files with Docker networking disabled. |
| Pilot integration audit | 135 tests passed. Streamed calls with missing IDs now get matching result IDs, and malformed write paths return a tool error without aborting the round. Checklist and facts updates run before dependent reads. Empty or symlinked deliverables block a verifier pass, and a workspace directory alias remains usable. |
| Official grader controls | All four pilot `test.sh` scripts passed shell syntax checks. In isolated Docker containers with networking disabled, all four original grader entry points returned zero for missing submissions. The civil grader also returned a numeric reward for the dataset-provided example IFC. These were control inputs. |
| Audit build | The kit validated and rebuilt `7d2f365`. The offline WebSocket smoke test passed against that image and verified that an omitted tool-call ID was consistent in the next streamed request. |
| Complete official dev set | Staged all 29 task folders and 33,410 files from dataset revision `a10b6d1b56534e2b029615b9df903e13d0a20ad7`. All 513 large-file payloads matched their pinned sizes and hashes. The kit's task-directory hash matched the release manifest for each task, and all 29 verifier entry points passed shell syntax checks. |
| Tool deadlines | 137 tests passed. The harness caps shell commands at the active role's remaining work time. Queued tools that reach wrap-up get an explicit skipped result, while completed tools keep their results. In-flight non-shell operations can still finish after wrap-up starts. |
| Full dev-set verifier preflight | All 29 task digests matched the release manifest on recheck. Shell syntax checks passed for all 29 verifier entry points, and Python syntax checks passed for 38 top-level verifier files. All 12 checks-only graders returned the expected zero for missing submissions in isolated Docker controls. The remaining 17 tasks use a judge. |
| Harbor offline control | After reclaiming Docker disk space, a Harbor 0.20.0 `nop` trial for `data-center-site-model` completed with zero trial errors and returned a zero reward. A local adapter used Docker's `network_mode: none` for both task and verifier containers. The separate `frame-extension-method` control also completed, bringing the direct checks-only controls to 12 of 12. |

## Working in an offline task container

The task container provides the project files and, where the task declares
them, local MCP apps. The model connection runs through the evaluator's
separate model gateway. Task work uses installed tools, the Python standard
library, and supplied inputs.

- Inventory the drawings, schedules, templates, and local checks first.
  Cross-reference revisions and keep source paths and units with each fact.
- Read text PDFs by page. Render drawings for visual inspection or use local
  OCR when a page has no text layer. Rendering needs PyMuPDF or Poppler, and
  OCR needs Tesseract. Use a smaller crop if a render exceeds the binary
  file limit.
- Use `read_xlsx` with a sheet name and `rows: [first, last]` for large
  workbooks. Row numbers start at 1 and both bounds are included. The
  standard-library reader works without openpyxl. Saved calculation values
  can be missing or stale, so recompute key results.
- Write the requested deliverables to the task paths and reopen them before
  finishing. Archive, image, and CAD checks cover file structure. Engineering
  correctness still requires task-specific calculations and verification.

### CAD and IFC checks

Use `validate_cad` with `info`, `entities`, or `validate` to inspect a local
file. Without CAD libraries, the checker reads IFC STEP records and checks
section boundaries, duplicate instance IDs, and unresolved references.
For ASCII DXF it checks group-code pairs and section boundaries, and reports the
version, drawing units code, and entity counts from the `ENTITIES` section.
The deliverable checklist uses the same structural checks. Binary DXF and
compressed IFC require their respective CAD libraries.

Use `bounds` where the task already has `ezdxf` or IfcOpenShell. IFC bounds
are in world coordinates in meters. The report identifies geometry
extraction failures that can make bounds incomplete. Without those libraries,
the tool reports bounds as `NOT_VERIFIED`. The basic checks do not establish
schema conformance, geometry validity, or engineering compliance.

## Run the official benchmark

Use the [Google PLE evaluation kit](https://github.com/google-research/ple) from a separate checkout. The evaluator requires Docker, Harbor 0.20.0 with `websockets`, a Hugging Face read token with access to the [gated task dataset](https://huggingface.co/datasets/google/physical-engineerings-last-exam), and a configured Google model proxy. Keep credentials in the environment or a local env file outside this repository. The official [evaluation guide](https://github.com/google-research/ple/blob/main/eval/README.md) describes judge configuration and resource requirements.

From the PLE kit checkout, with `../ple-harness` pointing at this repo and `local.env` supplying the evaluation credentials:

```bash
uv tool install harbor==0.20.0 --with websockets
uv run python -m kit check ../ple-harness --env-file local.env
uv run python eval/run.py ../ple-harness --env-file local.env --tasks data-center-site-model,engineers-estimate-check --no-export
uv run python eval/run.py ../ple-harness --env-file local.env
uv run python -m kit check ../ple-harness --env-file local.env
```

For a baseline comparison, run the same tasks with the same model, judge, and concurrency on `5345377` and the candidate. Record the harness and dataset revisions, per-task scores, missing measurements, runtime, and token usage in `experiments/`. The local tests exercise harness behavior. Dev-set scores and the 29 submission artifacts are pending an official run.

For a first comparison, use four tasks with automated checks, one per
discipline. Use the same pinned dataset files and one trial at a time for
both harnesses. Write each run to a separate directory so the results can
be paired by task ID.

```bash
PLE_PILOT_TASKS=wind-diaphragm-shear,data-center-site-model,mv-conveyance-study,data-hall-mep-routing
uv run python eval/run.py ../ple-baseline --env-file local.env \
  --tasks-dir "$PLE_TASKS_DIR" --tasks "$PLE_PILOT_TASKS" --trials 1 \
  --no-export --out runs/ple-pilot-baseline
uv run python eval/run.py ../ple-harness --env-file local.env \
  --tasks-dir "$PLE_TASKS_DIR" --tasks "$PLE_PILOT_TASKS" --trials 1 \
  --no-export --out runs/ple-pilot-candidate
```

Here `../ple-baseline` is a checkout of `5345377`, and `PLE_TASKS_DIR`
points to the pinned snapshot's `tasks/` directory. With `--tasks-dir`,
record the dataset revision alongside the results because the evaluator
records the local directory path.

The Cloud workspace now has the full verified snapshot outside the harness
repository. To reuse it for the full run, set `PLE_TASKS_DIR` to
`/workspace/scratch/ple-dataset-git/a10b6d1b56534e2b029615b9df903e13d0a20ad7/tasks`
and run the evaluator without a task filter:

```bash
uv run python eval/run.py ../ple-harness --env-file local.env --tasks-dir "$PLE_TASKS_DIR"
```

### Remaining evaluation checks

The standard Harbor job hit Cloud Docker setup errors before grading.
Dependency downloads needed the Cloud CA, and the Harbor sidecar's
`nftables` rules failed to install on this runtime. The completed Harbor
control used a scratch copy of the civil task with Docker networking
disabled for both containers and a verifier image based on the task image.
The official dataset snapshot and live evaluator configuration were
unchanged. The direct grader controls also ran with Docker networking
disabled. Live scoring still needs model access and runtime support for
the official Harbor network policy.

`kit artifacts` currently finds zero usable dev-task artifacts out of 29.
Export the harness's own outputs from the official evaluation before
submission. The grader controls are kept outside the submission tree.

## License

Apache-2.0. See [LICENSE](LICENSE).
