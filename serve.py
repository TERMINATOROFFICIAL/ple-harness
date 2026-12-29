"""Plan-verify harness for PLE engineering tasks.

Architecture:
1. PLANNER (read-only): Inspects files, writes a plan with deliverables,
   paths, formats, and verification methods.
2. WORKER (all tools): Executes the plan, creates deliverables.
3. VERIFIER (read-only): Checks deliverables against the task, returns
   PASS or lists specific gaps.
4. FIX ROUNDS: Worker fixes gaps (up to MAX_FIX_ROUNDS).

Features:
- Streaming model calls with deadline-aware cutoff
- MCP tool support: direct exposure for small catalogs, mcp_find/mcp_call for large
- edit_file tool for precise text replacements
- write_file with append support for large files
- Context compaction via model-based summarization
- Context window learning from API errors
- Binary file detection in read_file
- Fixed time budgeting pending benchmark calibration
- Write dependency serialization (same-file writes run sequentially)
- Verifier integrity checking via SHA-256 checksum snapshots
- Facts ledger with lifecycle management (extracted/verified/disputed/superseded)
- Multimodal support: PDF rendering, OCR, MCP image passthrough
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import posixpath
import re
import shlex
from pathlib import Path

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# Optional separate model for the verifier role. When set, the verifier
# uses this model instead of the default MODEL, providing independent
# verification (reduces correlated errors between worker and verifier).
VERIFIER_MODEL = os.environ.get("VERIFIER_MODEL", MODEL)
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "120000"))
KEEP_RECENT_RESULTS = 8
SUMMARY_KEEP_TURNS = 6
MIN_OUTPUT = 1024
CONTEXT_MARGIN = 1024
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

# Plan-verify time shares
PLAN_SHARE = 0.1
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2

client = openai.AsyncOpenAI(max_retries=0, timeout=900)

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. Then reply with the plan: each deliverable with its exact path and format, what it must contain, the data and method to use, and how to check it. Use the register_deliverable tool to declare each expected output file so the verifier can check for it."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools act inside it: bash (it starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

You also have engineering tools: facts_ledger (record measurements, dimensions, and findings with source references) and register_deliverable (declare the files you are producing so they can be verified). Use facts_ledger to record key engineering values as you find them, and register_deliverable early to declare each output file.

A plan for the task follows the task; use it, and correct it where the files show it is wrong.

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Locate the supplied project inputs, templates, and local checks before writing deliverables. Check which tools are already installed. If an optional package is absent, use the built-in document fallbacks, local MCP tools, or the Python standard library.
- Use page, crop, and row selections when drawings or spreadsheets exceed the output limit. A workbook's saved calculation result may be missing or stale. Recompute values needed for the deliverable.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- Distinguish given information, derived values, and your assumptions. Record units for every quantity.
- Satisfy all hard constraints (safety, feasibility) before optimizing any objective.
- Cross-reference between drawings, specifications, and schedules. Check for inconsistencies.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) and the key results. That answer is graded together with your files."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task, the plan, the deliverables checklist, and the engineer's summary of what was delivered. Open every deliverable with your tools (bash starts in {workdir}) and check it against the task and checklist:
- Each expected deliverable exists at the correct path with the correct format
- Every part the task asks for is present
- Key numbers are recomputed and match
- Units are consistent
- Hard constraints are satisfied
- Cross-references between documents are consistent
Do not create or change any file. For each deliverable, report its status: PASS, FAIL, or NOT_VERIFIED. If ALL deliverables and constraints PASS, reply with the single word PASS and nothing else. Otherwise reply with a numbered list of the gaps, each specific enough to fix."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you continue without them. You MUST preserve these categories of information exactly:

1. DELIVERABLES: every file path created or modified, its format, and its current state
2. ENGINEERING FACTS: all measurements, dimensions, quantities, and their units (e.g., 'beam depth = 450mm', 'load = 12.5 kN/m')
3. CONSTRAINTS: all hard constraints, safety requirements, and code references mentioned
4. COMPUTED RESULTS: all calculated values with units and the formulas used
5. ASSUMPTIONS: any assumptions made and their justification
6. FINDINGS: key discoveries from files, drawings, or documents
7. REMAINING WORK: what still needs to be done

Be specific and preserve exact numbers and units. Do not generalize or round values."""


def tool(name, description, required, **properties):
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


BASE_TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and output. Each call starts a new shell in the working directory: only files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": "Stop the command after this many seconds (default 120).",
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": "Add to the end of the file instead (write a large file in parts).",
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]

READ_ONLY_TOOLS = BASE_TOOLS[:2]  # bash + read_file

MCP_FIND_TOOL = tool(
    "mcp_find",
    "Show the description and parameters of the task's own tools that match a query.",
    ["query"],
    query={
        "type": "string",
        "description": "A tool name, or words describing what you need.",
    },
)

MCP_CALL_TOOL = tool(
    "mcp_call",
    "Run one of the task's own tools.",
    ["tool", "arguments"],
    tool={"type": "string", "description": "The tool's name as listed."},
    arguments={"type": "object"},
)

DOC_TOOLS = [
    tool(
        "read_pdf",
        "Extract text from a PDF file using python3 in the task container. Optionally specify page numbers (1-indexed).",
        ["path"],
        path={"type": "string", "description": "Path to the PDF file"},
        pages={"type": "array", "items": {"type": "integer"}, "description": "Optional: specific page numbers to extract (1-indexed)"},
    ),
    tool(
        "read_docx",
        "Extract text from a Word document (.docx) using python3 in the task container. Returns paragraphs and tables.",
        ["path"],
        path={"type": "string", "description": "Path to the .docx file"},
    ),
    tool(
        "read_xlsx",
        "Extract data from an Excel spreadsheet (.xlsx) using python3 in the task container. Returns cell values and formulas.",
        ["path"],
        path={"type": "string", "description": "Path to the .xlsx file"},
        sheet={"type": "string", "description": "Optional: specific sheet name to read"},
        rows={"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
              "description": "Optional: first and last worksheet row, inclusive and 1-based"},
    ),
    tool(
        "check_deliverables",
        "Verify that deliverable files exist, are non-empty, and are readable. Checks each path you provide.",
        ["paths"],
        paths={
            "type": "array",
            "items": {"type": "string"},
            "description": "List of file paths to verify",
        },
    ),
    tool(
        "view_image",
        "View an image file (PNG, JPEG, GIF, WebP) or render a PDF page as an image. Returns the image for visual inspection. Supports multimodal models. Use dpi for higher resolution, region for cropping, max_width/max_height to control output size.",
        ["path"],
        path={"type": "string", "description": "Path to the image file or PDF"},
        page={"type": "integer", "description": "For PDFs: page number to render (1-indexed, default 1)"},
        dpi={"type": "integer", "description": "For PDFs: rendering DPI (default 150, higher for dense drawings, e.g., 300)"},
        region={"type": "string", "description": "For PDFs: crop region as 'x0,y0,x1,y1' in PDF points (e.g., '100,200,400,600') for high-res detail views"},
        max_width={"type": "integer", "description": "Maximum output width in pixels (for resizing large images)"},
        max_height={"type": "integer", "description": "Maximum output height in pixels (for resizing large images)"},
    ),
    tool(
        "read_image_ocr",
        "Extract text from a scanned image or PDF page using OCR (Tesseract). Useful for scanned drawings and documents without text layers.",
        ["path"],
        path={"type": "string", "description": "Path to the image file or PDF"},
        page={"type": "integer", "description": "For PDFs: page number to OCR (1-indexed, default 1)"},
        lang={"type": "string", "description": "OCR language (default 'eng')"},
        dpi={"type": "integer", "description": "For PDFs: rendering DPI before OCR (default 200)"},
        region={"type": "string", "description": "Optional crop: PDF points 'x0,y0,x1,y1' for PDFs, pixels for images"},
    ),
    tool(
        "facts_ledger",
        "Record or retrieve engineering facts with provenance and lifecycle management. Use 'add' to record a fact, 'get' to retrieve all facts, 'verify'/'dispute'/'supersede'/'set_status' to update a fact's status by fact_id, 'clear' to clear the ledger. Fact lifecycle: extracted -> cross_checked -> verified, or disputed/superseded on conflicts. Preserved across context compaction.",
        ["action"],
        action={
            "type": "string",
            "description": "Action: 'add', 'get', 'clear', 'verify', 'dispute', 'supersede', 'set_status'",
        },
        category={
            "type": "string",
            "description": "Category: 'measurement', 'constraint', 'assumption', 'finding', 'calculation' (required for 'add')",
        },
        fact={
            "type": "string",
            "description": "The fact to record (required for 'add', e.g., 'beam depth = 450mm')",
        },
        value={
            "type": "number",
            "description": "Numeric value if applicable (e.g., 450 for beam depth)",
        },
        unit={
            "type": "string",
            "description": "Unit of measurement (e.g., 'mm', 'm', 'kN', 'MPa')",
        },
        quantity={
            "type": "string",
            "description": "What is being measured (e.g., 'beam depth', 'span', 'load')",
        },
        element={
            "type": "string",
            "description": "Physical element identity (e.g., 'Beam A', 'Grid C-4') for revision scoping",
        },
        location={
            "type": "string",
            "description": "Location within the element or project (e.g., 'Level 2', 'Zone B') for revision scoping",
        },
        revision={
            "type": "string",
            "description": "Drawing/document revision (e.g., 'Rev C', '2024-01'). Automatic supersession requires matching document, element, location and quantity, plus a newer revision.",
        },
        source_file={
            "type": "string",
            "description": "Source file path (optional, for provenance)",
        },
        page={
            "type": "string",
            "description": "Page/sheet number (optional, for provenance)",
        },
        confidence={
            "type": "string",
            "description": "Confidence: 'high', 'medium', 'low' (default 'medium')",
        },
        fact_type={
            "type": "string",
            "description": "Type: 'input', 'assumption', 'derived' (default 'input')",
        },
        fact_id={
            "type": "integer",
            "description": "Fact index for status updates (verify/dispute/supersede/set_status)",
        },
        status={
            "type": "string",
            "description": "New status for 'set_status': 'extracted', 'cross_checked', 'verified', 'disputed', 'superseded'",
        },
        evidence={
            "type": "string",
            "description": "Evidence reference (required when marking VERIFIED): what verified this fact, e.g., 'recalculated via verify_calc', 'cross-checked S-202'",
        },
    ),
    tool(
        "verify_calc",
        "Evaluate a Python expression in the task container to verify calculations. Use for independent recalculation of engineering values.",
        ["expression"],
        expression={
            "type": "string",
            "description": "Python expression to evaluate, e.g., '10 * 6**2 / 8'",
        },
    ),
    tool(
        "register_deliverable",
        "Register an expected deliverable in the checklist. The verifier will check all registered deliverables. Use this to track what the task requires.",
        ["path", "format"],
        path={
            "type": "string",
            "description": "Expected file path (relative to workdir)",
        },
        format={
            "type": "string",
            "description": "Expected file format (e.g., 'docx', 'xlsx', 'pdf', 'ifc', 'md')",
        },
        required_contents={
            "type": "string",
            "description": "What the deliverable must contain (optional)",
        },
    ),
    tool(
        "validate_cad",
        "Inspect DXF and IFC files. Basic structure and entity counts work offline with standard-library Python. Geometry bounds require ezdxf or IfcOpenShell.",
        ["path"],
        path={"type": "string", "description": "Path to the DXF or IFC file"},
        check_type={
            "type": "string",
            "description": "Check to perform: 'info' (default), 'entities', 'bounds', 'validate'",
        },
    ),
]


def clip(text, limit=RESULT_CHARS):
  """Truncates text in the middle if it exceeds limit characters."""
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n{text[-(limit - head):]}"
  )


def marked(messages):
  """Returns the messages a model call sends, with Claude cache markers."""
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list):
      # Already in Claude format - add cache_control to last content block
      new_content = list(content)
      if new_content and isinstance(new_content[-1], dict):
        new_content[-1] = {**new_content[-1], "cache_control": {"type": "ephemeral"}}
      out[i] = {**m, "content": new_content}
    # Skip messages with None content (e.g., tool calls only) - don't add
    # invalid top-level cache_control
  return out


def unique_name(name, taken):
  """Truncates name to 64 chars and appends _2, _3, ... if in taken."""
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text = ""
    self.calls = {}
    self.usage = None
    self.finish = None
    self._by_index = {}
    self._by_id = {}
    self._last = None

  def add_call(self, part):
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by index, or by id when index is omitted. A delta with
    an unseen index or call_id always starts a new call entry. Only a
    delta with neither index nor id nor a new function name continues
    the most recent call.

    Also captures extra_content (e.g. Google's thought_signature) which
    must be preserved when sending the tool call back to the model.
    """
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    args = (getattr(function, "arguments", None) or "") if function else ""
    # Capture extra_content (e.g. Google thought_signature) from model_extra
    extra = getattr(part, "model_extra", None) or {}
    extra_content = extra.get("extra_content") or getattr(part, "extra_content", None)

    # Look up by index first, then by id
    key = self._by_index.get(index) if index is not None else None
    if key is None and call_id:
      key = self._by_id.get(call_id)

    if key is None:
      # No matching entry found. Decide: new call or continuation?
      if index is not None or call_id or name:
        # Has an unseen index, unseen id, or a function name = new call
        key = len(self.calls)
      elif self._last is not None:
        # Pure argument fragment with no identifiers = continue last call
        key = self._last
      else:
        key = len(self.calls)

    if key not in self.calls:
      self.calls[key] = {"id": call_id, "name": name, "arguments": args}
      if extra_content:
        self.calls[key]["extra_content"] = extra_content
      if call_id:
        self._by_id[call_id] = key
      if index is not None:
        self._by_index[index] = key
    else:
      call = self.calls[key]
      if call_id:
        call["id"] = call_id
        self._by_id[call_id] = key
      if name:
        call["name"] = name
      if extra_content:
        call["extra_content"] = extra_content
      call["arguments"] += args
    self._last = key

  def message(self):
    """Returns the accumulated message as a dict for conversation history.

    Preserves extra_content (e.g. Google thought_signature) in tool_calls
    so the model API accepts the conversation history on subsequent turns.
    """
    msg = {"role": "assistant", "content": self.text or None}
    if self.calls:
      tool_calls = []
      for k, c in sorted(self.calls.items()):
        tc = {
            "id": c["id"] or f"call_{k}",
            "type": "function",
            "function": {"name": c["name"], "arguments": c["arguments"]},
        }
        if c.get("extra_content"):
          tc["extra_content"] = c["extra_content"]
        tool_calls.append(tc)
      msg["tool_calls"] = tool_calls
    return {k: v for k, v in msg.items() if v is not None}


class RoleAgent:
  """A single agent role (planner, worker, or verifier) with its own tools."""

  def __init__(self, session, shared, role_tools, system_template, read_only=False, role="worker", model=None):
    self.session = session
    self.shared = shared  # Shared state: MCP tools, context, etc.
    self.tools = list(role_tools)
    self.messages = []
    self.read_only = read_only
    self.role = role
    self.system_template = system_template
    self.prompt_tokens = 0
    self.model = model or (VERIFIER_MODEL if role == "verifier" else MODEL)

  async def setup(self, mcp_section, extra_user=""):
    """Initializes the conversation for this role."""
    left = self.session.time_left()
    self.messages = [
        {
            "role": "system",
            "content": self.system_template.format(
                workdir=self.session.workdir,
                mcp=mcp_section,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": self.session.instruction + extra_user},
    ]

  async def stream_completion(self, messages, tool_choice="auto", reserve=None, model=None) -> Reply:
    """Streams a model completion and accumulates the response."""
    reserve = WRAP_UP_SEC if reserve is None else reserve
    left = self.session.time_left()
    reply = Reply()
    model = model or self.model

    async def read():
      stream = await client.chat.completions.create(
          model=model,
          messages=marked(messages),
          tools=self.tools if tool_choice == "auto" else None,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          reasoning_effort=EFFORT,
          max_completion_tokens=self.completion_budget(messages, tools_enabled=tool_choice == "auto"),
      )
      async with stream:
        async for chunk in stream:
          reply.usage = chunk.usage or reply.usage
          if not chunk.choices:
            continue
          delta = chunk.choices[0].delta
          reply.finish = chunk.choices[0].finish_reason or reply.finish
          reply.text += delta.content or ""
          for part in delta.tool_calls or []:
            reply.add_call(part)

    await asyncio.wait_for(read(), None if left is None else left - reserve)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await self.session.usage(
          model,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      self.prompt_tokens = reply.usage.prompt_tokens or 0
    else:
      self.prompt_tokens = self.estimate_prompt_tokens()
    return reply

  def estimate_prompt_tokens(self, messages=None) -> int:
    """Estimates prompt token count.

    Estimates the messages locally so newly added tool results count before
    the next model call. Uses these heuristics:
    - Text content: ~4 JSON characters per token
    - Image content: ~750 base64 characters per token (conservative
      estimate for vision patch tokenization; actual consumption
      depends on image dimensions and provider processing)

    Note: This is an approximation. Actual token counts are only
    known from provider usage metadata.
    """
    total = 0
    for m in self.messages if messages is None else messages:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content) // 4
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += len(part.get("text", "")) // 4
                elif part.get("type") == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    # Extract base64 length from data URL
                    b64_len = len(url)
                    # Conservative: ~750 base64 chars per vision token
                    total += b64_len // 750
                elif part.get("type") == "tool_use":
                    total += len(json.dumps(part)) // 4
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"])) // 4
    return total

  def completion_budget(self, messages, tools_enabled=True) -> int:
    """Leave space for the prompt and tool schemas in a known context window."""
    if not self.shared.context_window:
      return MAX_OUTPUT_TOKENS
    prompt = self.estimate_prompt_tokens(messages)
    if tools_enabled and self.tools:
      prompt += len(json.dumps(self.tools)) // 4
    available = self.shared.context_window - prompt - CONTEXT_MARGIN
    return min(MAX_OUTPUT_TOKENS, max(MIN_OUTPUT, available))

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from error message."""
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.shared.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.shared.context_window)

  def unread(self) -> list[dict]:
    """Returns tool result messages appended after the last assistant turn."""
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  def _content_size(self, content) -> int:
    """Returns the size of message content (handles both string and list)."""
    if isinstance(content, str):
      return len(content)
    if isinstance(content, list):
      # Estimate size of list content (text + image parts)
      total = 0
      for part in content:
        if isinstance(part, dict):
          if part.get("type") == "text":
            total += len(part.get("text", ""))
          elif part.get("type") == "image_url":
            url = part.get("image_url", {}).get("url", "")
            total += len(url)  # base64 data length
      return total
    return 0

  def _truncate_content(self, content, keep_chars: int = 400) -> str:
    """Truncates content to keep_chars, handling both string and list."""
    if isinstance(content, str):
      if len(content) <= keep_chars:
        return content
      return content[:keep_chars] + "\n[... removed to save context; run the tool again if needed ...]"
    if isinstance(content, list):
      # For list content (images), replace with a text note
      return [{"type": "text", "text": f"[Image content removed to save context; {len(content)} parts] Run the tool again if needed."}]
    return content

  def compact_at(self) -> int:
    """Returns the prompt token threshold for compaction.

    Adapts based on the learned context window if available.
    """
    if self.shared.context_window:
      # Use 60% of context window as threshold, leaving room for output
      adaptive = int(self.shared.context_window * 0.6)
      return min(COMPACT_AT_TOKENS, adaptive)
    return COMPACT_AT_TOKENS

  async def compact(self, force: bool = False, emergency: bool = False) -> bool:
    """Compacts conversation history via truncation and summarization.

    First truncates older read tool outputs. If that is insufficient,
    summarizes older turns via a model call.

    Args:
      force: Whether compaction was triggered by a context-full error.
      emergency: If True, also truncate unread tool results (last resort).

    Returns:
      True if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [(n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"]
    cuts = []
    keep_recent = 8
    for n, m in results if force else results[:-keep_recent]:
      content = m.get("content")
      size = self._content_size(content)
      # In emergency mode, also truncate unread results
      can_truncate = id(m) not in unread or emergency
      if size > 600 and can_truncate:
        m["content"] = self._truncate_content(content)
        cuts.append(n)
    # Also handle large image content in user messages
    # Normal mode: keep 2 most recent images, truncate older ones >50K chars
    # Emergency mode: keep only 1 most recent image, truncate all others
    #                 regardless of size (last resort for context overflow)
    image_messages = [
        (n, m) for n, m in enumerate(self.messages)
        if m["role"] == "user" and isinstance(m.get("content"), list)
        and any(p.get("type") == "image_url" for p in m["content"] if isinstance(p, dict))
    ]
    keep_images = 1 if emergency else 2
    size_threshold = 10000 if emergency else 50000
    for n, m in image_messages[:-keep_images] if len(image_messages) > keep_images else []:
        content = m.get("content")
        size = self._content_size(content)
        if size > size_threshold:
            new_content = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    new_content.append({
                        "type": "text",
                        "text": "[Image removed to save context. Re-run view_image if needed.]",
                    })
                else:
                    new_content.append(part)
            m["content"] = new_content
            cuts.append(n)
    # In emergency mode, if still too large, also truncate the most recent image
    if emergency and not cuts and image_messages:
        n, m = image_messages[-1]
        content = m.get("content")
        if self._content_size(content) > 5000:
            new_content = [
                {"type": "text", "text": "[Most recent image removed in emergency compaction. Re-run view_image if needed.]"}
                if isinstance(part, dict) and part.get("type") == "image_url" else part
                for part in content
            ]
            m["content"] = new_content
            cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old results/images" + (" (emergency)" if emergency else ""))
      self.prompt_tokens = self.estimate_prompt_tokens()
      if not force:
        return True
    # If forced and still too large, summarize older turns
    cut = len(self.messages) - 6
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:
      return bool(cuts)
    try:
      # Build summary prompt with facts ledger included
      facts_text = ""
      if self.shared.facts_ledger:
        facts_text = "\n\n=== RECORDED ENGINEERING FACTS (preserve these exactly) ===\n"
        by_cat: dict[str, list[dict]] = {}
        for f in self.shared.facts_ledger:
          by_cat.setdefault(f["category"], []).append(f)
        for cat, facts in by_cat.items():
          facts_text += f"\n[{cat.upper()}]\n"
          for f in facts:
            prov = ""
            if f.get("source_file"):
              prov = f" [src: {f['source_file']}" + (f", p.{f['page']}" if f.get("page") else "") + "]"
            qty = ""
            if f.get("value") is not None:
              qty = f" = {f['value']} {f.get('unit', '')}"
            rev = f" [rev: {f['revision']}]" if f.get("revision") else ""
            facts_text += f"  - {f['fact']}{qty}{prov}{rev}\n"
      summary_input = self.messages[:cut] + [{
          "role": "user",
          "content": SUMMARY_PROMPT + facts_text,
      }]
      notes_reply = await self.stream_completion(summary_input, tool_choice="none")
    except Exception as exc:
      await self.session.log(f"context notes error={type(exc).__name__}")
      return bool(cuts)
    text = notes_reply.text.strip()
    if not text:
      await self.session.log("context: notes empty, keeping turns")
      return bool(cuts)
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": "Your notes on the work so far (earlier turns were removed to save context):\n" + text,
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  async def run_tool(self, name: str, args: dict) -> str:
    """Dispatches a tool call. Delegates to shared for MCP tools."""
    # Log operational metadata only — never tool arguments (may contain task content)
    await self.session.log(f"tool={name}")
    try:
      if name == "mcp_call":
        name = str(args.get("tool", ""))
        args = args.get("arguments") or {}
        if isinstance(args, str):
          args = json.loads(args)
        # Check if the MCP tool is read-only
        if self.read_only and name in self.shared.mcp_tools:
          _, tool_spec = self.shared.mcp_tools[name]
          if not self.shared.is_mcp_read_only(name, tool_spec):
            return f"error: MCP tool '{name}' is not read-only and cannot be called in read-only mode"
      if name == "mcp_find":
        # mcp_find is read-only (searching schemas), allowed in all roles
        return self.shared.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.shared.bash,
          "read_file": self.shared.read_file,
          "write_file": self.shared.write_file,
          "edit_file": self.shared.edit_file,
          "read_pdf": self.shared.read_pdf,
          "read_docx": self.shared.read_docx,
          "read_xlsx": self.shared.read_xlsx,
          "check_deliverables": self.shared.verify_deliverables,
          "view_image": self.shared.view_image,
          "read_image_ocr": self.shared.read_image_ocr,
          "facts_ledger": self.shared.facts_ledger_tool,
          "verify_calc": self.shared.verify_calc,
          "register_deliverable": lambda path, format, required_contents="": self.shared.register_deliverable(path, format, required_contents),
          "validate_cad": self.shared.validate_cad,
      }.get(name)
      if handler:
        if self.read_only:
          if name in ("write_file", "edit_file"):
            return f"error: {name} is not allowed in this role"
          # Block shared state mutation for read-only roles
          if name == "facts_ledger":
            action = args.get("action", "")
            if action in ("add", "clear", "verify", "dispute", "supersede", "set_status"):
              return f"error: facts_ledger '{action}' is not allowed in read-only mode (read 'get' only)"
          if name == "register_deliverable":
            # Planner may register deliverables (part of planning output).
            # Verifier may NOT — it should only check, not modify the checklist.
            if self.role == "verifier":
              return f"error: register_deliverable is not allowed for the verifier role"
          # bash is allowed for all roles. Read-only enforcement is done by
          # snapshotting file checksums before the verifier runs and verifying
          # they are unchanged afterward (see solve()). Command filtering is
          # fragile and bypassable; post-hoc checksum verification is not.
        result = handler(**args)
        if asyncio.iscoroutine(result):
          result = await result
        if isinstance(result, dict) and ("_image_b64" in result or "_images" in result):
          # Image marker - pass through for execute_call to handle
          return result
        if isinstance(result, dict) and "content" in result:
          # Legacy image content - convert to text
          return json.dumps(result)[:500]
        return clip(result)
      if name in self.shared.mcp_tools:
        if self.read_only:
          _, tool_spec = self.shared.mcp_tools[name]
          if not self.shared.is_mcp_read_only(name, tool_spec):
            return f"error: MCP tool '{name}' is not read-only and cannot be called in read-only mode"
        result = await self.shared.call_mcp(name, args)
        if isinstance(result, dict) and ("_image_b64" in result or "_images" in result):
          return result
        return clip(result)
      return f"error: there is no tool named {name}"
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def recover(self, exc, waits, until) -> bool:
    """Handles a failed model call. Returns True if should retry."""
    status = getattr(exc, "status_code", None)
    error_str = str(exc)
    if status == 400 and CONTEXT_FULL.search(error_str):
      previous_budget = self.completion_budget(self.messages)
      reported_prompt = self.learn_context(error_str)
      new_budget = self.completion_budget(self.messages)
      prompt_fits = (
          not reported_prompt
          or self.prompt_tokens + CONTEXT_MARGIN + MIN_OUTPUT < self.shared.context_window
      )
      if prompt_fits and MIN_OUTPUT < new_budget < previous_budget:
        await self.session.log(f"context: reduced completion budget to {new_budget} tokens")
        return True
      # Track consecutive context-full errors to escalate to emergency mode
      if not hasattr(self, "_context_full_count"):
        self._context_full_count = 0
      self._context_full_count += 1
      # First failure: normal compaction. Second+: emergency mode (truncate unread too)
      emergency = self._context_full_count >= 2
      result = await self.compact(force=True, emergency=emergency)
      if result:
        self._context_full_count = 0  # Reset on successful compaction
      return result
    wait = next(waits, None)
    if wait is None or not (status is None or status in (408, 409, 429) or status >= 500):
      return False
    left = self.session.time_left()
    if left is not None and left > until:
      wait = min(wait, left - until)
    # Log error type only — error messages may contain task content
    err_type = type(exc).__name__ if exc else "Unknown"
    await self.session.log(f"model_call error={err_type} retry_in={wait:.0f}s")
    await asyncio.sleep(wait)
    return True

  async def run(self, until, final=False) -> str:
    """Runs the tool-calling loop for this role until completion.

    Args:
      until: Remaining seconds threshold at which this step wraps up
      final: Whether to update session.final_message

    Returns:
      The final text response
    """
    nudges, head, waits = 0, "", iter(RETRY_WAITS)
    incomplete_count = 0  # Track incomplete streams for bounded recovery
    MAX_INCOMPLETE = 3
    while True:
      left = self.session.time_left()
      wrap_up = left is not None and left <= until
      if wrap_up and self.messages[-1:] != [WRAP_UP]:
        self.messages.append(dict(WRAP_UP))
      try:
        if left is None:
          timeout = None
        elif wrap_up:
          timeout = min(WRAP_UP_SEC, left)
        else:
          timeout = left - until
        reply = await asyncio.wait_for(
            self._stream_with_timeout(timeout, allow_tools=not wrap_up),
            timeout,
        )
      except asyncio.TimeoutError:
        if wrap_up:
          return head
        continue
      except openai.APIError as exc:
        if await self.recover(exc, waits, until):
          continue
        raise
      waits = iter(RETRY_WAITS)
      if reply.finish is None:
        incomplete_count += 1
        await self.session.log(f"incomplete stream (attempt {incomplete_count}/{MAX_INCOMPLETE})")
        if incomplete_count >= MAX_INCOMPLETE:
          await self.session.log("too many incomplete streams, returning partial result")
          return (head or self.session.final_message) if final else ""
        # Brief backoff before retry
        await asyncio.sleep(2)
        continue
      incomplete_count = 0  # Reset on successful completion
      arguments = []
      for index, call in enumerate(reply.calls.values()):
        if not call["id"]:
          call["id"] = f"call_{len(self.messages)}_{index}"
        try:
          args = json.loads(call["arguments"] or "{}")
          if not isinstance(args, dict):
            raise TypeError("not a JSON object")
          call["arguments"] = json.dumps(args, allow_nan=False)
          arguments.append(args)
        except (TypeError, ValueError) as exc:
          call["arguments"] = "{}"
          arguments.append(f"error: the arguments are not a JSON object ({exc}); send the call again")
      if reply.text or reply.calls:
        self.messages.append(reply.message())
      text = head + reply.text
      if final and text:
        self.session.final_message = text
      if wrap_up or not reply.calls:
        if wrap_up and reply.calls:
          # Remove orphaned tool_calls from the last message - they won't be run
          if self.messages and self.messages[-1].get("tool_calls"):
            self.messages[-1] = {
                k: v for k, v in self.messages[-1].items() if k != "tool_calls"
            }
            if not self.messages[-1].get("content"):
              self.messages.pop()  # Remove empty assistant message
        if wrap_up or (reply.text and reply.finish != "length") or nudges == MAX_NUDGES:
          return text
        nudges, head = nudges + 1, text
        self.messages.append({
            "role": "user",
            "content": (
                "Your reply was cut off; continue where it stopped."
                if reply.finish == "length"
                else "Continue, and finish with your answer."
            ),
        })
        continue
      nudges, head = 0, ""
      WRITE_TOOLS = {"write_file", "edit_file"}

      def _write_target(name, args):
        """Returns the target file path for write tools, or None."""
        if not isinstance(args, dict):
          return None
        if name in ("write_file", "edit_file"):
          return args.get("path", "")
        return None

      indexed_calls = list(enumerate(zip(reply.calls.values(), arguments)))
      batches = []
      current_kind = None
      current_items = []

      def _normalize_path(p: str) -> str:
        """Normalizes a path for grouping: resolves ./, ../, and absolute forms."""
        if not p:
          return p
        abs_p = posixpath.normpath(self.shared.path(p))
        workdir = posixpath.normpath(self.shared.path("."))
        if abs_p == workdir:
          return "."
        prefix = workdir.rstrip("/") + "/"
        if abs_p.startswith(prefix):
          return abs_p[len(prefix):]
        return abs_p

      def flush_batch():
        nonlocal current_kind, current_items
        if current_items:
          batches.append((current_kind, current_items))
        current_kind, current_items = None, []

      for orig_idx, (call, args) in indexed_calls:
        name = call["name"]
        kind = "read"
        target = None
        if name in WRITE_TOOLS:
          target = _write_target(name, args)
          if isinstance(target, str) and target:
            kind = "write"
            target = _normalize_path(target)
          else:
            kind = "barrier"
        elif name in ("bash", "register_deliverable"):
          kind = "barrier"
        elif name == "facts_ledger" and isinstance(args, dict) and args.get("action") != "get":
          kind = "barrier"
        elif name == "mcp_call" and isinstance(args, dict):
          wrapped_name = str(args.get("tool", ""))
          if wrapped_name in self.shared.mcp_tools:
            _, tool_spec = self.shared.mcp_tools[wrapped_name]
            kind = "read" if self.shared.is_mcp_read_only(wrapped_name, tool_spec) else "barrier"
          else:
            kind = "barrier"
        elif name in self.shared.mcp_tools:
          _, tool_spec = self.shared.mcp_tools[name]
          kind = "read" if self.shared.is_mcp_read_only(name, tool_spec) else "barrier"

        if kind == "barrier":
          flush_batch()
          batches.append(("barrier", [(orig_idx, call, args, None)]))
        else:
          if current_kind != kind:
            flush_batch()
            current_kind = kind
          current_items.append((orig_idx, call, args, target))
      flush_batch()

      semaphore = asyncio.Semaphore(8)

      async def execute_call(call, args):
        async with semaphore:
          remaining = self.session.time_left()
          if remaining is not None:
            available = remaining - until
            if available < 1:
              return ({"role": "tool", "tool_call_id": call["id"],
                       "content": "error: tool skipped because this role is wrapping up"}, None)
            if call["name"] == "bash" and isinstance(args, dict):
              requested_timeout = int(args.get("timeout_sec", 120))
              args = {**args, "timeout_sec": min(requested_timeout, int(available))}
          # Log operational metadata only — never tool arguments
          await self.session.log(f"tool={call['name']} parallel")
          result = (
              await self.run_tool(call["name"], args)
              if isinstance(args, dict)
              else args
          )
          call_id = call["id"]
          # Handle image markers: return tool message + image user message(s)
          if isinstance(result, dict) and "_images" in result:
            # Multiple images from MCP: create one user message with all images
            tool_msg = {"role": "tool", "tool_call_id": call_id, "content": result["text"]}
            image_parts = [{"type": "text", "text": f"Images from {call['name']}:"}]
            for img in result["_images"]:
              image_parts.append({
                  "type": "image_url",
                  "image_url": {"url": f"data:{img['mime']};base64,{img['_image_b64']}"},
              })
            image_msg = {"role": "user", "content": image_parts}
            return (tool_msg, image_msg)
          if isinstance(result, dict) and "_image_b64" in result:
            tool_msg = {"role": "tool", "tool_call_id": call_id, "content": result["text"]}
            image_msg = {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Image from {call['name']}:"},
                    {"type": "image_url", "image_url": {"url": f"data:{result['mime']};base64,{result['_image_b64']}"}},
                ],
            }
            return (tool_msg, image_msg)
          # Legacy dict with content key
          if isinstance(result, dict) and "content" in result:
            return ({"role": "tool", "tool_call_id": call_id, "content": result["content"]}, None)
          return ({"role": "tool", "tool_call_id": call_id, "content": result}, None)

      all_results = {}  # orig_idx -> result
      async def run_one(orig_idx, call, args):
        try:
          result = await execute_call(call, args)
        except Exception as e:
          result = e
        all_results[orig_idx] = result

      async def execute_batch(kind, items):
        if kind == "read":
          await asyncio.gather(*(
              run_one(orig_idx, call, args)
              for orig_idx, call, args, _ in items
          ))
        elif kind == "write":
          groups = {}
          for item in items:
            groups.setdefault(item[3], []).append(item)

          async def run_group(group):
            for orig_idx, call, args, _ in group:
              await run_one(orig_idx, call, args)

          await asyncio.gather(*(run_group(group) for group in groups.values()))
        else:
          orig_idx, call, args, _ = items[0]
          await run_one(orig_idx, call, args)

      for kind, items in batches:
        await execute_batch(kind, items)

      # Reassemble results in original call order
      results = [all_results[i] for i in range(len(indexed_calls))]
      # Collect all tool messages first, then image messages at the end
      # This ensures valid conversation order: all tool results for the
      # assistant's tool_calls must come before any user messages
      tool_messages = []
      image_messages = []
      for call, result in zip(reply.calls.values(), results):
        if isinstance(result, Exception):
          tool_messages.append({"role": "tool", "tool_call_id": call["id"], "content": f"error: {result}"})
          continue
        tool_msg, image_msg = result
        tool_messages.append(tool_msg)
        if image_msg:
          image_messages.append(image_msg)
      # Append all tool messages first (fulfills all tool_call_ids)
      self.messages.extend(tool_messages)
      # Then append image user messages
      self.messages.extend(image_messages)
      if left is not None:
        # Append time annotation safely - handle both string and list content
        last_msg = self.messages[-1]
        annotation = f"\n[{int((self.session.time_left() - until) // 60)} minutes left for this step]"
        if isinstance(last_msg.get("content"), str):
          last_msg["content"] += annotation
        elif isinstance(last_msg.get("content"), list):
          last_msg["content"].append({"type": "text", "text": annotation})
      # Trigger compaction if prompt is getting large
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def _stream_with_timeout(self, timeout, allow_tools=True):
    """Wrapper for stream_completion with timeout handling."""
    return await self.stream_completion(
        self.messages,
        tool_choice="auto" if allow_tools else "none",
        reserve=WRAP_UP_SEC if timeout is None else max(0, timeout - WRAP_UP_SEC),
    )


class SharedState:
  """Shared state across all roles: MCP tools, file operations, context."""

  def __init__(self, session):
    self.session = session
    self.mcp_tools: dict[str, tuple[taskbridge.MCPClient, dict]] = {}
    self.mcp_servers: dict[str, taskbridge.MCPClient] = {}
    self.context_window = None
    self.prompt_tokens = 0
    self.facts_ledger: list[dict] = []  # Structured engineering facts
    self.deliverables_checklist: list[dict] = []  # Expected deliverables from task

  def is_mcp_read_only(self, tool_name: str, tool_spec: dict) -> bool:
    """Determines if an MCP tool is explicitly marked read-only.

    Only tools whose server-provided schema includes
    `annotations.readOnlyHint: true` are allowed in read-only roles.
    Everything else is blocked — fail-closed, not keyword-based.

    Args:
      tool_name: Full tool name (e.g., 'server__tool')
      tool_spec: Tool specification dict with name, description, annotations, etc.

    Returns:
      True only if the tool explicitly declares readOnlyHint: true.
    """
    annotations = tool_spec.get("annotations") or {}
    return annotations.get("readOnlyHint") is True

  async def snapshot_checksums(self, paths: list[str] | None = None) -> tuple[dict[str, str] | None, str | None]:
    """Returns one aggregate digest per requested deliverable path."""
    paths = list(dict.fromkeys(paths or []))
    if not paths:
      return {}, None
    script = """import sys
import os
import json
import hashlib

root = os.path.abspath(sys.argv[1])
requests = json.loads(sys.argv[2])
result = {}

def update(h, label, data=b''):
    h.update(label)
    h.update(b'\\0')
    h.update(data)
    h.update(b'\\0')

def file_digest(h, path):
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)

def digest(path):
    h = hashlib.sha256()
    if os.path.islink(path):
        update(h, b'symlink', os.readlink(path).encode())
        return 'symlink:' + h.hexdigest()
    elif os.path.isdir(path):
        update(h, b'dir')
        for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
            dirnames.sort()
            filenames.sort()
            for name in list(dirnames):
                child = os.path.join(dirpath, name)
                rel = os.path.relpath(child, path).encode()
                if os.path.islink(child):
                    update(h, b'symlink', rel + b'\\0' + os.readlink(child).encode())
                    dirnames.remove(name)
                else:
                    update(h, b'dir', rel)
            for name in filenames:
                child = os.path.join(dirpath, name)
                rel = os.path.relpath(child, path).encode()
                if os.path.islink(child):
                    update(h, b'symlink', rel + b'\\0' + os.readlink(child).encode())
                elif os.path.isfile(child):
                    update(h, b'file', rel)
                    file_digest(h, child)
                else:
                    update(h, b'other', rel)
    elif os.path.isfile(path):
        if os.path.getsize(path) == 0:
            return 'empty'
        update(h, b'file')
        file_digest(h, path)
    elif os.path.exists(path):
        update(h, b'other')
    else:
        return 'missing'
    return h.hexdigest()

for requested in requests:
    path = os.path.abspath(os.path.join(root, requested))
    try:
        inside = os.path.commonpath([root, path]) == root
    except ValueError:
        inside = False
    result[requested] = digest(path) if inside else 'outside'
print(json.dumps(result, sort_keys=True))"""
    try:
      result = await self.session.exec(
          f"python3 -c {shlex.quote(script)} {shlex.quote(self.path('.'))} {shlex.quote(json.dumps(paths))}",
          timeout_sec=60,
      )
    except taskbridge.TaskError as exc:
      return None, f"snapshot request failed: {exc}"
    if result.get("timed_out"):
      return None, "snapshot timed out"
    if result.get("truncated"):
      return None, "snapshot output truncated"
    if result.get("exit_code") != 0:
      return None, f"snapshot command failed (exit {result.get('exit_code')})"
    try:
      checksums = json.loads(result.get("output", ""))
    except (TypeError, ValueError):
      return None, "snapshot output was not valid JSON"
    if (not isinstance(checksums, dict) or set(checksums) != set(paths)
        or not all(isinstance(digest, str) for digest in checksums.values())):
      return None, "snapshot output was incomplete"
    return checksums, None

  async def verify_checksums_unchanged(self, before: dict[str, str]) -> str | None:
    """Checks that the requested deliverables are unchanged."""
    if not before:
      return None
    after, err = await self.snapshot_checksums(list(before))
    if err:
      return f"deliverable snapshot failed: {err}"
    issues = []
    for path, old_digest in before.items():
      new_digest = after.get(path)
      if new_digest is None:
        issues.append(f"{path} (missing from snapshot)")
      elif old_digest == "missing" and new_digest != "missing":
        issues.append(f"{path} (created)")
      elif new_digest == "missing" and old_digest != "missing":
        issues.append(f"{path} (deleted)")
      elif new_digest != old_digest:
        issues.append(f"{path} (modified)")
    if issues:
      return "Deliverable changes detected: " + ", ".join(issues[:10])
    return None

  def set_deliverables(self, deliverables: list[dict]) -> None:
    """Sets the deliverables checklist from the planner.

    Each deliverable: {path, format, required_contents, validation}
    """
    self.deliverables_checklist = deliverables

  def get_deliverables_summary(self) -> str:
    """Returns a summary of the deliverables checklist."""
    if not self.deliverables_checklist:
      return "No deliverables checklist defined."
    lines = ["=== Deliverables Checklist ==="]
    for i, d in enumerate(self.deliverables_checklist, 1):
      lines.append(f"{i}. {d.get('path', '?')} ({d.get('format', '?')})")
      if d.get("required_contents"):
        lines.append(f"   Contents: {d['required_contents']}")
    return "\n".join(lines)

  def register_deliverable(self, path: str, format: str, required_contents: str = "") -> str:
    """Registers an expected deliverable in the checklist."""
    # Check for duplicates
    for d in self.deliverables_checklist:
      if d.get("path") == path:
        return f"Deliverable '{path}' already registered."
    self.deliverables_checklist.append({
        "path": path,
        "format": format,
        "required_contents": required_contents or None,
    })
    return f"Registered deliverable: {path} ({format}) — total: {len(self.deliverables_checklist)}"

  async def validate_cad(self, path: str, check_type: str = "info") -> str:
    """Validates CAD/BIM files using python3 in the task container.

    Supports DXF and IFC files. Uses sys.argv for safe path passing.

    Args:
      path: Path to DXF or IFC file
      check_type: 'info', 'entities', 'bounds', 'validate'

    Returns:
      Validation report or error. For 'validate', returns PASS/FAIL
      based on structural checks.
    """
    full_path = self.path(path)
    is_ifc = full_path.lower().endswith((".ifc", ".ifcz", ".ifczip"))
    is_dxf = full_path.lower().endswith(".dxf")

    if not (is_ifc or is_dxf):
      return f"error: unsupported file type. Expected .dxf or .ifc, got: {full_path}"
    if check_type not in ("info", "entities", "bounds", "validate"):
      return "error: check_type must be info, entities, bounds, or validate."

    if is_dxf:
      # DXF validation using ezdxf — proper multi-line script with
      # proper exit codes on errors (sys.exit(1) not print)
      script = """import sys, json
check = sys.argv[2]
try:
    import ezdxf
    doc = ezdxf.readfile(sys.argv[1])
    if check == 'info':
        print(json.dumps({'type': 'DXF', 'version': doc.dxfversion, 'entities': len(doc.entitydb)}))
    elif check == 'entities':
        counts = {}
        for e in doc.entitydb:
            t = e.dxftype()
            counts[t] = counts.get(t, 0) + 1
        print(json.dumps(counts, indent=2))
    elif check == 'bounds':
        from ezdxf import bbox
        extents = bbox.extents(doc.modelspace())
        if not extents.has_data:
            sys.exit('no supported DXF modelspace geometry found')
        print(json.dumps({'min': list(extents.extmin), 'max': list(extents.extmax)}))
    elif check == 'validate':
        auditor = doc.audit()
        n_errors = len(auditor.errors)
        n_fixes = len(auditor.fixes)
        status = 'PASS' if n_errors == 0 else 'FAIL'
        print(json.dumps({'status': status, 'errors': n_errors, 'fixes': n_fixes,
                          'validation_scope': 'file_integrity_only_not_engineering_compliance',
                          'error_details': [str(e) for e in auditor.errors[:5]]}))
except ImportError:
    print(json.dumps({'error': 'ezdxf not installed in task container'}))
    sys.exit(2)
except Exception as e:
    print(json.dumps({'error': f'DXF error: {type(e).__name__}: {e}'}))
    sys.exit(1)"""
    else:
      # IFC validation using ifcopenshell — implements bounds and
      # structural validation with proper exit codes
      script = """import sys, json
check = sys.argv[2]
try:
    import ifcopenshell
    ifc = ifcopenshell.open(sys.argv[1])
    if check == 'info':
        print(json.dumps({'type': 'IFC', 'version': ifc.schema, 'products': len(ifc.by_type('IfcProduct'))}))
    elif check == 'entities':
        counts = {}
        for p in ifc.by_type('IfcProduct'):
            t = p.is_a()
            counts[t] = counts.get(t, 0) + 1
        print(json.dumps(counts, indent=2))
    elif check == 'bounds':
        import math
        import ifcopenshell.geom
        settings = ifcopenshell.geom.settings()
        settings.set('use-world-coords', True)
        min_x = min_y = min_z = float('inf')
        max_x = max_y = max_z = float('-inf')
        count = 0
        failed = 0
        geometry_errors = []
        products = ifc.by_type('IfcProduct')
        total = len(products)
        for p in products:
            if not p.Representation:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, p)
                vertices = shape.geometry.verts
                if not vertices or len(vertices) % 3 or not all(map(math.isfinite, vertices)):
                    raise ValueError('no valid XYZ vertices')
                for x, y, z in zip(vertices[::3], vertices[1::3], vertices[2::3]):
                    min_x = min(min_x, x); max_x = max(max_x, x)
                    min_y = min(min_y, y); max_y = max(max_y, y)
                    min_z = min(min_z, z); max_z = max(max_z, z)
                count += 1
            except Exception as e:
                failed += 1
                if len(geometry_errors) < 10:
                    geometry_errors.append({'id': p.id(), 'type': p.is_a(), 'error': str(e)})
        if count == 0:
            print(json.dumps({'error': f'No geometry found in IFC model ({total} products, {failed} extraction errors)'}))
            sys.exit(1)
        result = {'min': [min_x, min_y, min_z], 'max': [max_x, max_y, max_z],
                  'products_with_geometry': count, 'products_total': total,
                  'products_failed': failed, 'products_without_representation': total - count - failed,
                  'geometry_errors': geometry_errors, 'coordinate_space': 'world', 'units': 'm',
                  'validation_scope': 'geometry_bounds_only_not_engineering_compliance'}
        if failed > 0:
            result['warning'] = f'{failed}/{total} products had geometry extraction errors — bounds may be incomplete'
        print(json.dumps(result))
    elif check == 'validate':
        # Structural validation: check schema, entity counts, spatial
        # relationships, and orphaned products
        issues = []
        schema = ifc.schema
        products = ifc.by_type('IfcProduct')
        if len(products) == 0:
            issues.append('No IfcProduct entities found')
        # Check for spatial structure
        sites = ifc.by_type('IfcSite')
        buildings = ifc.by_type('IfcBuilding')
        storeys = ifc.by_type('IfcBuildingStorey')
        if len(sites) == 0:
            issues.append('No IfcSite (project has no spatial structure)')
        if len(buildings) == 0 and len(sites) > 0:
            issues.append('IfcSite exists but no IfcBuilding')
        contained_ids = set()
        for rel in ifc.by_type('IfcRelContainedInSpatialStructure'):
            for element in getattr(rel, 'RelatedElements', []) or []:
                contained_ids.add(element.id())
        structural_products = [p for p in products if not p.is_a('IfcSpatialStructureElement')]
        orphaned = sum(1 for p in structural_products if p.id() not in contained_ids)
        if orphaned > 0:
            issues.append(f'{orphaned} products not contained in any spatial structure')
        status = 'PASS' if len(issues) == 0 else 'FAIL'
        print(json.dumps({'status': status, 'schema': schema,
                          'products': len(products), 'sites': len(sites),
                          'buildings': len(buildings), 'storeys': len(storeys),
                          'orphaned_products': orphaned,
                          'validation_scope': 'structural_file_integrity_only_not_engineering_compliance',
                          'issues': issues}))
except ImportError:
    print(json.dumps({'error': 'ifcopenshell not installed in task container'}))
    sys.exit(2)
except Exception as e:
    print(json.dumps({'error': f'IFC error: {type(e).__name__}: {e}'}))
    sys.exit(1)"""

    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(check_type)}"
    result = await self.session.exec(cmd, timeout_sec=120)
    if result.get("truncated"):
      return "error: CAD validation output was truncated by the output size limit."
    if result.get("exit_code") == 2:
      report = await self.offline_cad_check(full_path, "ifc" if is_ifc else "dxf", check_type)
      return json.dumps(report)
    if result.get("exit_code") == 0:
      output = result.get("output", "").strip()
      return output or "(no output)"
    # Non-zero exit: the script printed a JSON error to stdout
    output = result.get("output", "").strip()
    if output:
      return f"error: {output}"
    return f"error: CAD validation failed (exit {result.get('exit_code')}): {result.get('output', 'Unknown error')}"

  async def offline_cad_check(self, path, file_format, check_type):
    """Run the bundled standard-library checker inside the task container."""
    script = Path(__file__).with_name("cad_checks.py").read_text(encoding="utf-8")
    args = shlex.join([path, check_type, file_format])
    command = f"python3 -c {shlex.quote(script)} {args}"
    result = await self.session.exec(command, timeout_sec=60)
    if result.get("exit_code") == 0 and not (result.get("truncated") or result.get("timed_out")):
      try:
        report = json.loads(result.get("output", ""))
        if isinstance(report, dict):
          return report
      except ValueError:
        pass
    return {"status": "NOT_VERIFIED", "reason": "standard-library CAD check did not complete"}

  async def facts_ledger_tool(
      self, action: str, category: str = "", fact: str = "",
      source_file: str = "", page: str = "", confidence: str = "medium",
      fact_type: str = "input", value: float | None = None,
      unit: str = "", quantity: str = "", element: str = "", location: str = "",
      revision: str = "", fact_id: int | None = None, status: str = "", evidence: str = "",
  ) -> str:
    """Records or retrieves engineering facts with provenance and typed quantities.

    Supports a fact lifecycle: EXTRACTED -> CROSS_CHECKED -> VERIFIED,
    or DISPUTED / SUPERSEDED when conflicts arise.

    Args:
      action: 'add', 'get', 'clear', 'verify', 'dispute', 'supersede', 'set_status'
      category: Fact category (measurement, constraint, assumption, finding, calculation)
      fact: The fact to record
      source_file: Source file path for provenance
      page: Page/sheet number for provenance
      confidence: 'high', 'medium', 'low'
      fact_type: 'input', 'assumption', 'derived'
      value: Numeric value (optional)
      unit: Unit of measurement (optional)
      quantity: What is being measured (optional)
      element: Physical element identity for revision scoping (optional)
      location: Location within the element or project for revision scoping (optional)
      revision: Drawing/document revision (optional)
      fact_id: Index of fact to update (for verify/dispute/supersede/set_status)
      status: New status for 'set_status' action
      evidence: Evidence reference required when marking VERIFIED
        (e.g., 'recalculated via verify_calc', 'cross-checked S-202', 'measured in CAD')

    Returns:
      Confirmation or the facts list
    """
    VALID_STATUSES = {"extracted", "cross_checked", "verified", "disputed", "superseded"}

    def revision_key(rev):
      text = str(rev or "").strip().lower()
      match = re.fullmatch(r"(?:rev|revision|r)\s*([a-z]+)", text)
      if match:
        return ("alpha", match.group(1))
      match = re.fullmatch(r"(?:rev|revision|r)?\s*v?(\d+(?:\.\d+)*)", text)
      if match:
        return ("number", tuple(int(part) for part in match.group(1).split(".")))
      match = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?", text)
      if match:
        return ("date", (int(match.group(1)), int(match.group(2)), int(match.group(3) or 1)))
      return None

    if action == "add":
      if not category or not fact:
        return "error: category and fact are required for 'add'"
      import time
      entry = {
          "id": len(self.facts_ledger),
          "category": category,
          "fact": fact,
          "timestamp": time.time(),
          "source_file": source_file or None,
          "page": page or None,
          "confidence": confidence,
          "fact_type": fact_type,
          "status": "extracted",
          "value": value,
          "unit": unit or None,
          "quantity": quantity or None,
          "element": element or None,
          "location": location or None,
          "revision": revision or None,
      }
      if quantity and revision and source_file and element and location:
        candidates = [
            existing for existing in self.facts_ledger
            if existing.get("source_file") == source_file
            and existing.get("page") == (page or None)
            and existing.get("element") == element
            and existing.get("location") == location
            and existing.get("quantity") == quantity
            and existing.get("revision")
            and existing["revision"] != revision
            and existing.get("status") not in ("superseded", "disputed")
        ]
        new_key = revision_key(revision)
        candidate_keys = [revision_key(existing["revision"]) for existing in candidates]
        comparable = new_key is not None and all(
            key is not None and key[0] == new_key[0] for key in candidate_keys
        )
        if candidates and comparable:
          latest = max(candidates, key=lambda existing: revision_key(existing["revision"]))
          latest_key = revision_key(latest["revision"])
          if new_key > latest_key:
            for existing in candidates:
              existing["status"] = "superseded"
              existing["superseded_by"] = f"rev:{revision}"
              existing["superseded_by_id"] = entry["id"]
          else:
            for existing, old_key in zip(candidates, candidate_keys):
              if new_key > old_key:
                existing["status"] = "superseded"
                existing["superseded_by"] = f"rev:{revision}"
                existing["superseded_by_id"] = entry["id"]
            if new_key < latest_key:
              entry["status"] = "superseded"
              entry["superseded_by"] = f"rev:{latest['revision']}"
              entry["superseded_by_id"] = latest["id"]
        elif candidates:
          for existing in candidates:
            entry.setdefault("conflict_with", []).append(existing["id"])
            existing.setdefault("conflict_with", []).append(entry["id"])
      self.facts_ledger.append(entry)
      prov = f" (src: {source_file}" + (f", p.{page}" if page else "") + ")" if source_file else ""
      qty_str = f" = {value} {unit}" if value is not None and unit else ""
      rev_str = f" [rev: {revision}]" if revision else ""
      superseded_note = f", superseded_by: {entry['superseded_by']}" if entry.get("superseded_by") else ""
      return f"Recorded [{category}] id={entry['id']}: {fact}{qty_str}{prov}{rev_str} (status: {entry['status']}{superseded_note}, total: {len(self.facts_ledger)} facts)"
    elif action == "get":
      if not self.facts_ledger:
        return "Facts ledger is empty."
      lines = ["=== Engineering Facts Ledger ==="]
      by_cat: dict[str, list[dict]] = {}
      for f in self.facts_ledger:
        by_cat.setdefault(f["category"], []).append(f)
      for cat, facts in by_cat.items():
        lines.append(f"\n[{cat.upper()}]")
        for f in facts:
          prov = ""
          if f.get("source_file"):
            prov = f" [src: {f['source_file']}" + (f", p.{f['page']}" if f.get("page") else "") + f", {f.get('confidence', 'medium')}, {f.get('fact_type', 'input')}]"
          qty = ""
          if f.get("value") is not None:
            qty = f" = {f['value']} {f.get('unit', '')}"
          rev = f" [rev: {f['revision']}]" if f.get("revision") else ""
          status = f" [{f.get('status', 'extracted').upper()}]"
          lines.append(f"  - id={f.get('id', '?')}{status} {f['fact']}{qty}{prov}{rev}")
      return "\n".join(lines)
    elif action in ("verify", "dispute", "supersede", "set_status"):
      if fact_id is None:
        return "error: fact_id is required for status updates"
      if fact_id < 0 or fact_id >= len(self.facts_ledger):
        return f"error: fact_id {fact_id} out of range (0-{len(self.facts_ledger) - 1})"
      # Map action names to status names
      ACTION_TO_STATUS = {
          "verify": "verified",
          "dispute": "disputed",
          "supersede": "superseded",
      }
      new_status = status if action == "set_status" else ACTION_TO_STATUS[action]
      if new_status not in VALID_STATUSES:
        return f"error: invalid status '{new_status}'. Valid: {', '.join(VALID_STATUSES)}"
      # Require evidence when marking a fact as VERIFIED
      if new_status == "verified" and not evidence:
        return ("error: evidence is required when marking a fact as VERIFIED. "
                "Provide what verified it (e.g., 'recalculated via verify_calc', "
                "'cross-checked against S-202', 'measured in CAD').")
      self.facts_ledger[fact_id]["status"] = new_status
      self.facts_ledger[fact_id]["status_timestamp"] = __import__("time").time()
      if evidence:
        self.facts_ledger[fact_id]["evidence"] = evidence
      return f"Fact id={fact_id} status updated to {new_status.upper()}" + (f" (evidence: {evidence})" if evidence else "")
    elif action == "clear":
      count = len(self.facts_ledger)
      self.facts_ledger.clear()
      return f"Cleared {count} facts from ledger."
    return f"error: unknown action '{action}'. Use 'add', 'get', 'clear', 'verify', 'dispute', 'supersede', or 'set_status'."

  async def connect_mcp(self) -> str:
    """Connects to MCP servers. Returns system-prompt section."""
    for spec in self.session.mcp_servers:
      client = taskbridge.MCPClient(self.session, spec["url"])
      try:
        await client.initialize()
        tools = await client.list_tools()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"mcp_server={spec['name']} error={type(exc).__name__}")
        continue
      self.mcp_servers[spec["name"]] = client
      for t in tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{spec['name']}__{t['name']}")
        self.mcp_tools[unique_name(name, self.mcp_tools)] = (client, t)
      await self.session.log(f"mcp_server={spec['name']} tools={len(tools)}")
    if not self.mcp_tools:
      return ""
    servers: dict[str, list[str]] = []
    for name, (client, t) in self.mcp_tools.items():
      server_name = next(s for s, c in self.mcp_servers.items() if c is client)
      servers.append((server_name, name))
    by_server: dict[str, list[str]] = {}
    for s, n in servers:
      by_server.setdefault(s, []).append(n)
    return MCP_CATALOG.format(
        catalog="\n".join(f"{s}: {', '.join(names)}" for s, names in by_server.items())
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching query using intent-based scoring.

    Uses synonym expansion for common engineering terms and weighted
    scoring: exact name match > name contains > description contains.
    """
    # Synonym expansion for common engineering terms
    synonyms = {
        "drawing": ["plan", "sheet", "cad", "dxf", "ifc", "blueprint"],
        "email": ["mail", "message", "correspondence"],
        "spreadsheet": ["excel", "xlsx", "sheet", "workbook", "table"],
        "document": ["doc", "docx", "word", "pdf", "file"],
        "search": ["find", "lookup", "query", "retrieve"],
        "read": ["open", "extract", "parse", "get"],
        "write": ["create", "save", "update", "edit", "modify"],
        "cable": ["wire", "conductor", "conduit"],
        "load": ["demand", "capacity", "power"],
        "beam": ["girder", "joist", "member"],
        "column": ["pier", "post", "support"],
        "foundation": ["footing", "pier", "spread", "base"],
        "duct": ["air", "hvac", "ventilation"],
        "pipe": ["piping", "chilled", "water", "hydraulic"],
    }

    # Expand query with synonyms
    query_lower = query.lower()
    words = set(re.split(r"[^a-z0-9]+", query_lower))
    expanded_words = set(words)
    for word in words:
        if word in synonyms:
            expanded_words.update(synonyms[word])

    def score(item):
      name, (_, t) = item
      name_lower = name.lower()
      desc = (t.get("description") or "").lower()
      text = f"{name_lower} {desc}"

      # Exact name match: highest score
      if query_lower == name_lower:
        return 1000
      # Name contains query: high score
      if query_lower in name_lower:
        return 500
      # Count matching words in name (weighted higher)
      name_score = sum(10 for w in expanded_words if w in name_lower)
      # Count matching words in description (weighted lower)
      desc_score = sum(3 for w in expanded_words if w in desc)
      # Bonus for category keywords in name
      category_bonus = 0
      for cat_word in ["read", "write", "search", "list", "get", "create", "update", "delete"]:
        if cat_word in name_lower and cat_word in words:
          category_bonus += 5
      return name_score + desc_score + category_bonus

    best = [
        item
        for item in sorted(self.mcp_tools.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no tool matches {query!r}; the names are listed in the system prompt"
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  def path(self, path: str) -> str:
    """Resolves path relative to the workdir if not absolute."""
    return path if path.startswith("/") else posixpath.join(self.session.workdir, path)

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes a command with bash in the task container."""
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    timeout = max(1, min(int(timeout_sec), cap))
    result = await self.session.exec(command, timeout)
    note = " (timed out)" if result.get("timed_out") else ""
    return f"exit code {result['exit_code']}{note}\n{result['output'] or '(no output)'}"

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from the task container."""
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return f"{path} is a binary file ({len(data)} bytes); inspect it with bash (python3, unzip -l, ...)"
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(self, path: str, content: str, append: bool = False) -> str:
    """Writes or appends content to a file in the task container."""
    size = await self.session.write_file(self.path(path), content, append=bool(append))
    return f"{path} now holds {size} bytes"

  async def edit_file(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Replaces old_text with new_text in a file inside the task container."""
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return f"error: old_text occurs {count} times in {path}; add context to make it unique, or set replace_all"
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  async def read_pdf(self, path: str, pages: list[int] | None = None) -> str:
    """Extracts text from a PDF using python3 in the task container.

    Uses sys.argv to pass the path safely, avoiding Python source injection.
    Falls back to pdftotext (poppler-utils) if pypdf is not installed.
    """
    if pages is not None and (
        not isinstance(pages, list) or any(type(page) is not int or page < 1 for page in pages)
    ):
      return "error: PDF pages must be a list of positive 1-based integers."
    full_path = self.path(path)
    pages_json = json.dumps(pages) if pages else "null"
    script = (
        "import sys, json; "
        "from pypdf import PdfReader; "
        "path = sys.argv[1]; "
        "pages = json.loads(sys.argv[2]); "
        "r = PdfReader(path); "
        "total = len(r.pages); "
        "invalid = [p for p in pages or [] if p > total]; "
        "sys.exit(f'pages {invalid} out of range; PDF has {total} pages') if invalid else None; "
        "selected = [p-1 for p in pages] if pages else list(range(total)); "
        "[print(f'--- Page {i+1} ---\\n' + (r.pages[i].extract_text() or '(no text - scanned image)')) for i in selected]"
    )
    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(pages_json)}"
    result = await self.session.exec(cmd, timeout_sec=60)
    if result.get("truncated"):
      return (f"error: PDF text extraction output was truncated by the output size limit. "
              f"The document may be too large for a single extraction. "
              f"Try extracting specific pages using the 'pages' parameter.")
    if result.get("exit_code") == 0:
      return result.get("output", "(no output)")
    output = result.get("output", "")
    if "ModuleNotFoundError" in output or "ImportError" in output or "No module named" in output:
      # Fallback: try pdftotext (poppler-utils)
      quoted = shlex.quote(full_path)
      if pages:
        page_list = " ".join(str(page) for page in pages)
        fallback_cmd = (
            f'for p in {page_list}; do printf -- "--- Page %s ---\\n" "$p"; '
            f'pdftotext -f "$p" -l "$p" -layout {quoted} - || exit "$?"; done'
        )
      else:
        fallback_cmd = f"pdftotext -layout {quoted} -"
      fb = await self.session.exec(fallback_cmd, timeout_sec=60)
      if fb.get("truncated"):
        return "error: PDF text extraction (pdftotext fallback) output was truncated by the output size limit. Try specific pages."
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via pdftotext fallback; pypdf not available)"
      if fb.get("exit_code") == 0:
        return "(no extractable PDF text; try view_image or read_image_ocr)"
      if fb.get("exit_code") == 127:
        return "error: neither pypdf nor pdftotext is available in the task container. Cannot extract PDF text."
      return f"error: pdftotext failed (exit {fb.get('exit_code')}): {fb.get('output', '').strip()}"
    return f"error: {output or 'PDF parsing failed'}"

  async def read_docx(self, path: str) -> str:
    """Extracts text from a Word document using python3 in the task container.

    Uses sys.argv to pass the path safely.
    Falls back to stdlib zipfile + regex if python-docx is not installed.
    """
    full_path = self.path(path)
    script = (
        "import sys; "
        "from docx import Document; "
        "doc = Document(sys.argv[1]); "
        "[print(p.text) for p in doc.paragraphs if p.text.strip()]; "
        "[print(f'--- Table {i+1} ---') or [print(' | '.join(c.text.strip() for c in row.cells)) for row in t.rows] for i, t in enumerate(doc.tables)]"
    )
    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)}"
    result = await self.session.exec(cmd, timeout_sec=60)
    if result.get("truncated"):
      return "error: DOCX text extraction output was truncated by the output size limit. The document may be too large."
    if result.get("exit_code") == 0:
      return result.get("output", "(empty document)") or "(empty document)"
    output = result.get("output", "")
    if "ModuleNotFoundError" in output or "ImportError" in output or "No module named" in output:
      # Fallback: stdlib-only DOCX text extraction (zipfile + regex on document.xml)
      fallback_script = (
          "import sys, zipfile, re; "
          "z = zipfile.ZipFile(sys.argv[1]); "
          "xml = z.read('word/document.xml').decode('utf-8', errors='replace'); "
          "xml = re.sub(r'<w:tab[^>]*/>', '\\t', xml); "
          "xml = re.sub(r'</w:p>', '\\n', xml); "
          "xml = re.sub(r'</w:tr>', '\\n', xml); "
          "xml = re.sub(r'</w:tc>', ' | ', xml); "
          "text = re.sub(r'<[^>]+>', '', xml); "
          "import html; "
          "print(html.unescape(text))"
      )
      fb = await self.session.exec(
          f"python3 -c {shlex.quote(fallback_script)} {shlex.quote(full_path)}",
          timeout_sec=30,
      )
      if fb.get("truncated"):
        return "error: DOCX text extraction (stdlib fallback) output was truncated by the output size limit."
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via stdlib fallback; python-docx not available)"
      return "error: neither python-docx nor stdlib extraction worked. Cannot read DOCX."
    return f"error: {output or 'docx parsing failed'}"

  async def read_xlsx(self, path: str, sheet: str | None = None,
                      rows: list[int] | None = None) -> str:
    """Extracts data from an Excel spreadsheet using python3 in the task container.

    Shows formulas and saved calculation results. Uses sys.argv for safe path passing.
    Falls back to stdlib zipfile + XML parsing if openpyxl is not installed.
    """
    if rows is not None and (
        not isinstance(rows, list) or len(rows) != 2
        or any(type(row) is not int for row in rows)
        or not 1 <= rows[0] <= rows[1] <= 1_048_576
    ):
      return "error: rows must be [first, last] with 1 <= first <= last <= 1048576."
    full_path = self.path(path)
    args = f"{shlex.quote(full_path)} {shlex.quote(json.dumps([sheet, rows]))}"
    script = """import json
import sys
from openpyxl import load_workbook

path = sys.argv[1]
requested, bounds = json.loads(sys.argv[2])
first, last = bounds or (None, None)
formulas = load_workbook(path, data_only=False, read_only=True)
values = load_workbook(path, data_only=True, read_only=True)
worksheets = {sheet.title: sheet for sheet in formulas.worksheets}
if requested and requested not in worksheets:
    sys.exit(f'worksheet not found: {requested}')

for name in [requested] if requested else worksheets:
    print(f'=== Sheet: {name} ===')
    formula_rows = worksheets[name].iter_rows(min_row=first, max_row=last)
    value_rows = values[name].iter_rows(min_row=first, max_row=last, values_only=True)
    for formula_row, value_row in zip(formula_rows, value_rows):
        cells = []
        for cell, value in zip(formula_row, value_row):
            if cell.value is None:
                continue
            if cell.data_type == 'f':
                expression = getattr(cell.value, 'text', cell.value)
                cached = value if value is not None else '(no cached value)'
                cells.append(f'{cell.coordinate}={expression} -> {cached}')
            else:
                cells.append(f'{cell.coordinate}={cell.value}')
        if cells:
            print(' | '.join(cells))
formulas.close()
values.close()"""
    cmd = f"python3 -c {shlex.quote(script)} {args}"
    result = await self.session.exec(cmd, timeout_sec=60)
    if result.get("truncated"):
      return "error: XLSX extraction output was truncated. Try reading one sheet or a smaller row range."
    if result.get("exit_code") == 0:
      return result.get("output", "(empty spreadsheet)")
    output = result.get("output", "")
    if "ModuleNotFoundError" in output or "ImportError" in output or "No module named" in output:
      # Fallback: stdlib-only XLSX extraction (zipfile + xml.etree)
      fallback_script = """import json
import posixpath
import sys
import xml.etree.ElementTree as ET
import zipfile

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL_ID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
requested, bounds = json.loads(sys.argv[2])
first, last = bounds or (1, 1048576)

with zipfile.ZipFile(sys.argv[1]) as archive:
    shared = []
    if 'xl/sharedStrings.xml' in archive.namelist():
        strings = ET.fromstring(archive.read('xl/sharedStrings.xml'))
        shared = [
            ''.join(t.text or '' for t in item.iter(NS + 't'))
            for item in strings.findall(NS + 'si')
        ]

    workbook = ET.fromstring(archive.read('xl/workbook.xml'))
    relationships = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
    worksheets = {
        rel.get('Id'): rel.get('Target')
        for rel in relationships
        if rel.get('Type', '').endswith('/worksheet')
        and rel.get('TargetMode') != 'External'
    }
    found = False
    for sheet in workbook.iter(NS + 'sheet'):
        name = sheet.get('name')
        target = worksheets.get(sheet.get(REL_ID))
        if not target or (requested and requested != name):
            continue
        found = True
        part = posixpath.normpath(posixpath.join('xl', target)).lstrip('/')
        root = ET.fromstring(archive.read(part))
        print(f'=== Sheet: {name} ===')
        row_number = 0
        for row in root.iter(NS + 'row'):
            row_number = int(row.get('r', row_number + 1))
            if row_number < first or row_number > last:
                continue
            values = []
            for cell in row.findall(NS + 'c'):
                ref, kind = cell.get('r'), cell.get('t')
                value = cell.findtext(NS + 'v')
                inline = cell.find(NS + 'is')
                formula = cell.find(NS + 'f')
                if kind == 's' and value:
                    value = shared[int(value)]
                elif kind == 'inlineStr' and inline is not None:
                    value = ''.join(t.text or '' for t in inline.iter(NS + 't'))
                if formula is not None:
                    expression = '=' + formula.text if formula.text else '(linked formula)'
                    cached = value if value not in (None, '') else '(no cached value)'
                    values.append(f'{ref}={expression} -> {cached}')
                elif value is not None:
                    values.append(f'{ref}={value}')
            if values:
                print(' | '.join(values))
    if not found:
        raise ValueError(f'worksheet not found: {requested}' if requested else 'no worksheets')"""
      fb = await self.session.exec(
          f"python3 -c {shlex.quote(fallback_script)} {args}",
          timeout_sec=30,
      )
      if fb.get("truncated"):
        return "error: XLSX extraction (stdlib fallback) was truncated. Try a smaller row range."
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via stdlib fallback; openpyxl not available)"
      return f"error: XLSX stdlib extraction failed: {fb.get('output', 'no worksheet data')}"
    return f"error: {output or 'xlsx parsing failed'}"

  async def view_image(self, path: str, page: int = 1, dpi: int = 150,
                       region: str | None = None, max_width: int | None = None,
                       max_height: int | None = None) -> dict | str:
    """Loads an image for multimodal viewing.

    Returns a dict with '_image_b64', 'mime', and 'text' keys. The caller
    (execute_call) converts this into a tool message + user image message.

    Args:
      path: Path to image file or PDF
      page: For PDFs, page number (1-indexed, default 1)
      dpi: For PDFs, rendering DPI (default 150)
      region: For PDFs, crop region 'x0,y0,x1,y1' in PDF points
      max_width: Maximum output width in pixels (resizes large images)
      max_height: Maximum output height in pixels (resizes large images)

    Returns:
      Dict with image data, or a text error message.
    """
    full_path = self.path(path)
    rendered_path = None

    async def rendered_image(path, description):
      data = await self.session.read_file(path)
      if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "error: renderer did not produce a PNG image."
      return {
          "_image_b64": base64.b64encode(data).decode("ascii"),
          "mime": "image/png",
          "text": description,
      }

    try:
      page = int(page)
      dpi = int(dpi)
      if max_width is not None:
        max_width = int(max_width)
      if max_height is not None:
        max_height = int(max_height)
      # Check file type
      result = await self.session.exec(f"file -b -- {shlex.quote(full_path)}")
      file_info = result.get("output", "")

      if full_path.lower().endswith(".pdf") or "PDF" in file_info:
        if page < 1 or dpi < 1:
          return "error: PDF page and DPI must be positive integers."
        rendered_path = f"/tmp/ple-render-{os.urandom(8).hex()}.png"
        # Render PDF page using PyMuPDF (fitz) in task container
        # Supports dpi, region crop, and max dimensions
        script = """import sys
import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2]) - 1]
dpi = int(sys.argv[3])
region = sys.argv[4]
mw = sys.argv[5]
mh = sys.argv[6]
clip = None
if region and region != 'null':
    x0, y0, x1, y1 = [float(v) for v in region.split(',')]
    clip = fitz.Rect(x0, y0, x1, y1)
pix = page.get_pixmap(dpi=dpi, clip=clip)
if mw != 'null' or mh != 'null':
    import io
    from PIL import Image
    img = Image.open(io.BytesIO(pix.tobytes('png')))
    w, h = img.size
    mw_val = int(mw) if mw != 'null' else w
    mh_val = int(mh) if mh != 'null' else h
    img.thumbnail((mw_val, mh_val))
    img.save(sys.argv[7], 'PNG')
else:
    pix.save(sys.argv[7])"""
        region_arg = region or "null"
        mw_arg = str(max_width) if max_width is not None else "null"
        mh_arg = str(max_height) if max_height is not None else "null"
        cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {page} {dpi} {shlex.quote(region_arg)} {shlex.quote(mw_arg)} {shlex.quote(mh_arg)} {shlex.quote(rendered_path)}"
        result = await self.session.exec(cmd, timeout_sec=60)
        if result.get("exit_code") == 0:
          region_desc = f", region={region}" if region else ""
          return await rendered_image(
              rendered_path, f"Rendered PDF page {page} of {path} ({dpi} DPI{region_desc}). Image follows.",
          )
        output = result.get("output", "")
        if "ModuleNotFoundError" in output or "No module named" in output or "ImportError" in output:
          # Fallback: pdftoppm (poppler-utils) renders PDF pages to PNG
          quoted = shlex.quote(full_path)
          crop_args = ""
          if region:
            try:
              x0, y0, x1, y1 = [float(v) for v in region.split(",")]
              if x1 <= x0 or y1 <= y0:
                raise ValueError
            except ValueError:
              return "error: region must be 'x0,y0,x1,y1' with x1>x0 and y1>y0"
            scale = dpi / 72
            crop_args = (
                f"-x {int(x0 * scale)} -y {int(y0 * scale)} "
                f"-W {max(1, int((x1 - x0) * scale))} -H {max(1, int((y1 - y0) * scale))} "
            )
          scale_args = ""
          if max_width is not None:
            scale_args += f" -scale-to-x {max_width}"
          if max_height is not None:
            scale_args += f" -scale-to-y {max_height}"
          fb = await self.session.exec(
              f"pdftoppm -f {page} -l {page} -r {dpi} -png -singlefile {crop_args}{scale_args} {quoted} {shlex.quote(rendered_path[:-4])}",
              timeout_sec=60,
          )
          if fb.get("exit_code") == 0:
            region_desc = f", region={region}" if region else ""
            return await rendered_image(
                rendered_path, f"Rendered PDF page {page} of {path} ({dpi} DPI{region_desc}, via pdftoppm). Image follows.",
            )
          if fb.get("exit_code") == 127:
            return "error: neither PyMuPDF nor pdftoppm is available in the task container. Cannot render PDF pages."
          return f"error: pdftoppm could not render page {page}: {fb.get('output', '').strip()}"
        return f"Could not render PDF page {page}. Error: {output or 'Unknown'}"

      # For image files, check size and resize if needed to stay under
      # the 10 MB read_file limit (base64 adds ~33% overhead).
      size_result = await self.session.exec(f"stat -c %s {shlex.quote(full_path)} 2>/dev/null || echo 0", timeout_sec=10)
      file_size = int(size_result.get("output", "0").strip() or 0)
      # Resize if file is large (base64 of 5MB file is ~6.7MB, safely under 10MB)
      if file_size > 5 * 1024 * 1024:
        # Resize using Python PIL in the task container
        resize_script = (
            "import sys; "
            "from PIL import Image; "
            "img = Image.open(sys.argv[1]); "
            "img.thumbnail((2048, 2048)); "
            "img.save(sys.argv[2], 'PNG')"
        )
        rendered_path = f"/tmp/ple-render-{os.urandom(8).hex()}.png"
        resize_result = await self.session.exec(
            f"python3 -c {shlex.quote(resize_script)} {shlex.quote(full_path)} {shlex.quote(rendered_path)}",
            timeout_sec=60,
        )
        if resize_result.get("exit_code") == 0:
          return await rendered_image(
              rendered_path, f"Image: {path} (resized from {file_size} bytes to fit limits). Image follows.",
          )
        # PIL not available — fall through to direct read (may fail if >10MB)
      data = await self.session.read_file(full_path)
      # Detect image type from magic bytes
      if data[:8] == b"\x89PNG\r\n\x1a\n":
        mime = "image/png"
      elif data[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
      elif data[:6] in (b"GIF87a", b"GIF89a"):
        mime = "image/gif"
      elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
      else:
        return f"Unsupported image format: {file_info}"

      b64 = base64.b64encode(data).decode()
      return {
          "_image_b64": b64,
          "mime": mime,
          "text": f"Image: {path} ({mime}, {len(data)} bytes). Image follows.",
      }
    except taskbridge.Cancelled:
      raise
    except Exception as exc:
      return f"error viewing image: {type(exc).__name__}: {exc}"
    finally:
      if rendered_path:
        with contextlib.suppress(taskbridge.TaskError, taskbridge.Cancelled):
          await self.session.exec(f"rm -f -- {shlex.quote(rendered_path)}", timeout_sec=5)

  async def read_image_ocr(self, path: str, page: int = 1, lang: str = "eng",
                           dpi: int = 200, region: str | None = None) -> str:
    """Extracts text from a scanned image or PDF page using Tesseract OCR.

    Args:
      path: Path to image file or PDF
      page: For PDFs, page number to OCR (1-indexed)
      lang: OCR language (default 'eng')
      dpi: For PDFs, rendering DPI before OCR (default 200)
      region: Optional crop in PDF points for PDFs or pixels for images

    Returns:
      Extracted text, NOT_VERIFIED for incomplete OCR, or an error message
    """
    full_path = self.path(path)
    try:
      page = int(page)
      dpi = int(dpi)
      check = await self.session.exec("which tesseract", timeout_sec=10)
      if check.get("exit_code") != 0:
        return "error: tesseract is not installed in the task container. Install with: apt-get install tesseract-ocr"

      if ".pdf" in full_path.lower():
        import uuid
        tmp_file = f"/tmp/ocr_{uuid.uuid4().hex[:8]}.png"
        script = """import sys
import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2]) - 1]
dpi = int(sys.argv[3])
region = sys.argv[4]
clip = None
if region and region != 'null':
    x0, y0, x1, y1 = [float(v) for v in region.split(',')]
    clip = fitz.Rect(x0, y0, x1, y1)
pix = page.get_pixmap(dpi=dpi, clip=clip)
pix.save(sys.argv[5])"""
        region_arg = region or "null"
        cmd = (
            f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {page} {dpi} "
            f"{shlex.quote(region_arg)} {shlex.quote(tmp_file)} && "
            f"tesseract {shlex.quote(tmp_file)} stdout -l {shlex.quote(lang)} 2>/dev/null; "
            f"status=$?; rm -f {shlex.quote(tmp_file)}; exit $status"
        )
      elif region:
        import uuid
        tmp_file = f"/tmp/ocr_{uuid.uuid4().hex[:8]}.png"
        script = """import sys
from PIL import Image

img = Image.open(sys.argv[1])
box = tuple(int(v) for v in sys.argv[2].split(','))
if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
    raise ValueError('invalid crop')
img.crop(box).save(sys.argv[3])"""
        cmd = (
            f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(region)} "
            f"{shlex.quote(tmp_file)} && tesseract {shlex.quote(tmp_file)} stdout -l {shlex.quote(lang)} 2>/dev/null; "
            f"status=$?; rm -f {shlex.quote(tmp_file)}; exit $status"
        )
      else:
        cmd = f"tesseract {shlex.quote(full_path)} stdout -l {shlex.quote(lang)} 2>/dev/null"

      result = await self.session.exec(cmd, timeout_sec=120)
      if result.get("truncated"):
        return ("NOT_VERIFIED: OCR output was truncated by the output size limit. "
                "The extracted text is incomplete — the middle portion was omitted. "
                "Retry with a bounded region or smaller page section.")
      if result.get("exit_code") == 0:
        return result.get("output", "(no text extracted)") or "(no text extracted - image may be blank or too low resolution)"
      return f"error: OCR failed: {result.get('output', 'Unknown error')}"
    except Exception as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def call_mcp(self, tool_name: str, arguments: dict) -> str:
    """Calls an MCP tool and formats the result.

    Returns a string for text results, or a dict when the MCP server
    returns image content:
    - Single image: {'_image_b64': ..., 'mime': ..., 'text': ...}
    - Multiple images: {'_images': [{'_image_b64': ..., 'mime': ...}, ...], 'text': ...}
    The caller (execute_call) converts these into tool messages + user
    image messages, same as the local view_image path.
    """
    if tool_name not in self.mcp_tools:
      return f"error: no tool named {tool_name!r}; use mcp_find"
    client, t = self.mcp_tools[tool_name]
    result = await client.call_tool(t["name"], arguments)
    parts = []
    image_items = []
    content = result.get("content") if isinstance(result.get("content"), list) else []
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "image":
        # MCP image content: {type: "image", data: <base64>, mimeType: "image/png"}
        data = item.get("data", "")
        mime = item.get("mimeType", "image/png")
        if data:
          image_items.append({"_image_b64": data, "mime": mime})
      elif kind == "audio":
        parts.append(f"[audio content from MCP: {len(item.get('data', ''))} bytes base64]")
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    if result.get("isError"):
      return f"error: {text}"
    # If MCP returned image content, return image marker dict(s).
    # Supports multiple images: _images list for batches, _image_b64 for single.
    if image_items:
      note = f"MCP tool '{tool_name}' returned {len(image_items)} image(s)."
      if parts:
        note += "\n" + text
      if len(image_items) == 1:
        return {**image_items[0], "text": note}
      # Multiple images: return _images list for execute_call to expand
      return {"_images": image_items, "text": note}
    return text

  async def verify_deliverables(self, paths: list[str]) -> str:
    """Checks that deliverable files exist, are non-empty, and are readable.

    Always verifies the union of registered checklist paths and any
    explicitly supplied paths. This ensures mandatory deliverables are
    never omitted, even if the verifier supplies only a subset.

    Args:
      paths: List of file paths to verify (relative to workdir or absolute).
             Always merged with checklist paths (deduplicated).

    Returns:
      Verification report with per-deliverable status
    """
    # Always use the union of checklist paths and supplied paths
    all_paths = set(paths or [])
    if self.deliverables_checklist:
      for d in self.deliverables_checklist:
        p = d.get("path", "")
        if p:
          all_paths.add(p)
    paths = sorted(all_paths)
    if not paths:
      return "No deliverable paths provided and no checklist defined."

    report = []
    all_ok = True
    for path in paths:
      full_path = self.path(path)
      quoted = shlex.quote(full_path)
      # Find checklist entry for this path
      checklist_entry = next(
          (d for d in self.deliverables_checklist if d.get("path") == path),
          None,
      )
      label = path
      expected_format = None
      if checklist_entry:
        expected_format = checklist_entry.get("format", "")
        label = f"{path} [{expected_format}]"
      try:
        result = await self.session.exec(
            f"test -f {quoted} && test ! -L {quoted} && echo 'EXISTS' || echo 'MISSING'"
        )
        exists = result.get("output", "").strip() == "EXISTS"
        if not exists:
          report.append(f"  FAIL: {label} — MISSING or not a regular file")
          all_ok = False
          continue
        # Check file size
        size_result = await self.session.exec(f"stat -c %s {quoted} 2>/dev/null || echo 0")
        size = int(size_result.get("output", "0").strip() or 0)
        if size == 0:
          report.append(f"  FAIL: {label} — EMPTY (0 bytes)")
          all_ok = False
          continue
        # Format-specific validation
        format_check = await self._validate_file_format(full_path, expected_format)
        if format_check:
          report.append(f"  FAIL: {label} — {format_check}")
          all_ok = False
          continue
        report.append(f"  PASS: {label} — {size} bytes, format valid")
      except Exception as exc:
        report.append(f"  NOT_VERIFIED: {label} — {exc}")
        all_ok = False
    status = "ALL DELIVERABLES PASS" if all_ok else "SOME DELIVERABLES FAILED OR NOT VERIFIED"
    return f"{status}:\n" + "\n".join(report)

  async def _validate_file_format(self, full_path: str, expected_format: str | None) -> str | None:
    """Validates that a file matches its expected format.

    Returns None if valid, or an error message if invalid.
    Uses format-specific checks and MIME detection for images.
    """
    if not expected_format:
      return None  # No format specified, skip validation

    expected_format = expected_format.strip().lower().lstrip(".")
    quoted = shlex.quote(full_path)

    # Format-specific checks
    if expected_format in ("pdf",):
      script = """import sys
with open(sys.argv[1], 'rb') as handle:
    header = handle.read(1024)
if b'%PDF-' not in header:
    raise ValueError('missing PDF header')"""
      check = await self.session.exec(
          f"python3 -c {shlex.quote(script)} {quoted}",
          timeout_sec=30,
      )
      if check.get("exit_code") != 0:
        return f"PDF is corrupt or unreadable: {check.get('output', '')[:200]}"

    elif expected_format in ("docx", "xlsx", "pptx", "zip"):
      script = """import sys
import zipfile

path, fmt = sys.argv[1], sys.argv[2]
required = {
    'docx': ['[Content_Types].xml', 'word/document.xml'],
    'xlsx': ['[Content_Types].xml', 'xl/workbook.xml'],
    'pptx': ['[Content_Types].xml', 'ppt/presentation.xml'],
    'zip': [],
}[fmt]
with zipfile.ZipFile(path) as archive:
    bad = archive.testzip()
    if bad is not None:
        raise ValueError(f'corrupt ZIP member: {bad}')
    names = set(archive.namelist())
    missing = [part for part in required if part not in names]
    if missing:
        raise ValueError(f'missing required parts: {missing}')"""
      check = await self.session.exec(
          f"python3 -c {shlex.quote(script)} {quoted} {shlex.quote(expected_format)}",
          timeout_sec=30,
      )
      if check.get("exit_code") != 0:
        return f"{expected_format.upper()} is corrupt or missing required parts: {check.get('output', '')[:200]}"

    elif expected_format in ("ifc", "dxf"):
      report = await self.offline_cad_check(full_path, expected_format, "validate")
      if report.get("status") != "PASS":
        return f"{expected_format.upper()} integrity {report.get('status')}: {report.get('reason', '')}"

    elif expected_format in ("csv",):
      # CSV must have at least one row with consistent column count
      # A generic text file is not necessarily CSV
      # Stream through ALL rows, validating column consistency. Does not
      # load the entire file into memory.
      csv_check = await self.session.exec(
          f"python3 -c {shlex.quote('''import sys, csv
with open(sys.argv[1], \"r\", errors=\"replace\") as f:
    reader = csv.reader(f)
    cols = None
    row_count = 0
    for i, row in enumerate(reader, 1):
        row_count = i
        if cols is None:
            cols = len(row)
            if cols < 1:
                print(\"NO_COLS\"); sys.exit(1)
        elif len(row) != cols:
            print(f\"INCONSISTENT at row {i}: {len(row)} vs {cols}\"); sys.exit(1)
    if row_count < 1:
        print(\"EMPTY\"); sys.exit(1)
    print(f\"VALID_CSV rows={row_count} cols={cols}\")''')} {quoted}",
          timeout_sec=30,
      )
      csv_output = csv_check.get("output", "")
      if csv_check.get("exit_code") != 0 or "VALID_CSV" not in csv_output:
        return f"expected valid CSV but file does not have consistent structure: {csv_output[:200]}"

    elif expected_format in ("png", "jpg", "jpeg", "gif", "webp"):
      result = await self.session.exec(f"file --brief --mime-type -- {quoted}", timeout_sec=10)
      if result.get("exit_code") != 0 or result.get("timed_out") or result.get("truncated"):
        return f"could not determine image format: {result.get('output', '')[:200]}"
      mime = result.get("output", "").strip().lower()
      expected_mime = "image/jpeg" if expected_format == "jpg" else f"image/{expected_format}"
      if mime != expected_mime:
        return f"expected {expected_mime} but file is '{mime}'"

    return None

  async def verify_calc(self, expression: str) -> str:
    """Safely evaluates a mathematical expression using AST whitelist.

    Only allows: numeric constants, basic arithmetic (+, -, *, /, **, %),
    parentheses, and approved math functions including trigonometric,
    logarithmic, and angle-conversion functions. Rejects imports, attribute
    access, unknown functions, and all other Python constructs.

    Args:
      expression: Mathematical expression (e.g., '2 * 3.14 * 5')

    Returns:
      The result or an error message
    """
    import ast
    import math

    # Resource limits to prevent DoS
    MAX_EXPR_LEN = 1000
    MAX_AST_DEPTH = 20
    MAX_EXPONENT = 1000
    MAX_MAGNITUDE = 1e15

    def safe_pow(base, exp):
      """Safe power function with exponent limit check."""
      if abs(exp) > MAX_EXPONENT:
        raise ValueError(f"Exponent too large: {exp} (max {MAX_EXPONENT})")
      result = base ** exp
      if abs(result) > MAX_MAGNITUDE:
        raise ValueError(f"Result too large: {result} (max {MAX_MAGNITUDE})")
      return result

    if len(expression) > MAX_EXPR_LEN:
      return f"Error: expression too long (max {MAX_EXPR_LEN} chars)"

    # Approved functions and constants
    ALLOWED_FUNCS = {
        "sqrt": math.sqrt,
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "pow": safe_pow,
        "floor": math.floor,
        "ceil": math.ceil,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "radians": math.radians,
        "degrees": math.degrees,
    }
    ALLOWED_CONSTS = {
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
    }

    def safe_eval(node, depth=0):
      if depth > MAX_AST_DEPTH:
        raise ValueError(f"Expression too deeply nested (max depth {MAX_AST_DEPTH})")
      if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
          if abs(node.value) > MAX_MAGNITUDE:
            raise ValueError(f"Number too large: {node.value} (max {MAX_MAGNITUDE})")
          return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
      elif isinstance(node, ast.BinOp):
        left = safe_eval(node.left, depth + 1)
        right = safe_eval(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
          result = left + right
        elif isinstance(node.op, ast.Sub):
          result = left - right
        elif isinstance(node.op, ast.Mult):
          result = left * right
        elif isinstance(node.op, ast.Div):
          result = left / right
        elif isinstance(node.op, ast.Pow):
          if abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent too large: {right} (max {MAX_EXPONENT})")
          result = left ** right
        elif isinstance(node.op, ast.Mod):
          result = left % right
        elif isinstance(node.op, ast.FloorDiv):
          result = left // right
        else:
          raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        if abs(result) > MAX_MAGNITUDE:
          raise ValueError(f"Result too large: {result} (max {MAX_MAGNITUDE})")
        return result
      elif isinstance(node, ast.UnaryOp):
        operand = safe_eval(node.operand, depth + 1)
        if isinstance(node.op, ast.USub):
          return -operand
        elif isinstance(node.op, ast.UAdd):
          return +operand
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
      elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
          raise ValueError("Only simple function names allowed")
        func_name = node.func.id
        if func_name not in ALLOWED_FUNCS:
          raise ValueError(f"Function '{func_name}' not allowed")
        args = [safe_eval(arg, depth + 1) for arg in node.args]
        if node.keywords:
          raise ValueError("Keyword arguments not allowed")
        result = ALLOWED_FUNCS[func_name](*args)
        if abs(result) > MAX_MAGNITUDE:
          raise ValueError(f"Result too large: {result} (max {MAX_MAGNITUDE})")
        return result
      elif isinstance(node, ast.Name):
        if node.id in ALLOWED_CONSTS:
          return ALLOWED_CONSTS[node.id]
        raise ValueError(f"Name '{node.id}' not allowed")
      elif isinstance(node, ast.Expression):
        return safe_eval(node.body, depth + 1)
      raise ValueError(f"Unsupported node type: {type(node).__name__}")

    try:
      tree = ast.parse(expression, mode="eval")
      result = safe_eval(tree)
      return f"Result: {result}"
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
      return f"Error: {exc}"
    except Exception as exc:
      return f"Error: {type(exc).__name__}: {exc}"


async def solve(session: taskbridge.Session) -> str:
  """Executes the planner, worker, and verifier loop for the session.

  Fixed time shares are used until benchmark calibration is available.
  """
  total = session.time_left()
  plan_share = PLAN_SHARE
  check_share = CHECK_SHARE

  await session.log(f"budget plan_share={plan_share:.2f} check_share={check_share:.2f}")
  
  def until(share):
    """Computes remaining seconds when share of total time is left."""
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least MIN_STEP_SEC remains before wrap_up."""
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  shared = SharedState(session)
  mcp_section = await shared.connect_mcp()

  # Build tool lists for each role
  planner_tools = list(READ_ONLY_TOOLS) + DOC_TOOLS
  worker_tools = list(BASE_TOOLS) + DOC_TOOLS
  verifier_tools = list(READ_ONLY_TOOLS) + DOC_TOOLS

  # Add MCP tools: direct exposure for small catalogs, find/call for large
  if shared.mcp_tools:
    direct_functions = []
    read_only_functions = []
    for name, (_, tool_spec) in shared.mcp_tools.items():
      function = {
          "type": "function",
          "function": {
              "name": name,
              "description": (tool_spec.get("description") or tool_spec["name"])[:1024],
              "parameters": {
                  k: v for k, v in (tool_spec.get("inputSchema") or {}).items()
                  if k != "$schema"
              } or {"type": "object", "properties": {}},
          },
      }
      direct_functions.append(function)
      if shared.is_mcp_read_only(name, tool_spec):
        read_only_functions.append(function)
    if (
        len(json.dumps(direct_functions)) <= DIRECT_MCP_CHARS
        and len(worker_tools) + len(direct_functions) <= MAX_TOOLS
    ):
      planner_tools += read_only_functions
      verifier_tools += read_only_functions
      worker_tools += direct_functions
      mcp_section = MCP_DIRECT
    else:
      planner_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]
      worker_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]
      verifier_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]

  planner = RoleAgent(session, shared, planner_tools, PLANNER, read_only=True, role="planner")
  plan_floor = until(1 - plan_share)
  remaining = session.time_left()
  plan_window = None if remaining is None else max(0, remaining - plan_floor)
  # Include the planner's final response in its allocation.
  plan_wrap = 0 if total is None else min(WRAP_UP_SEC, total * plan_share / 5)
  plan = ""
  try:
    async with asyncio.timeout(plan_window):
      await planner.setup(mcp_section)
      plan = await planner.run(plan_floor + plan_wrap)
  except TimeoutError:
    await session.log("stage=plan timeout; continuing to worker")
  except openai.APIError as exc:
    await session.log(f"stage=plan error={type(exc).__name__}; continuing to worker")
  await session.log(f"stage=plan complete chars={len(plan)}")

  # Phase 2: Worker (all tools)
  worker = RoleAgent(session, shared, worker_tools, WORKER, role="worker")
  await worker.setup(mcp_section, extra_user=f"\n\n## Plan\n{plan}" if plan else "")
  summary = await worker.run(until(check_share), final=True)
  await session.log(f"stage=worker complete chars={len(summary)}")

  # Phase 3: Verifier + fix rounds
  verification_status = "NOT_VERIFIED"  # Track verification state
  for round_index in range(MAX_FIX_ROUNDS + 1):
    if not time_for(until(check_share / 2)):
      break
    deliverable_paths = [
        d.get("path") for d in shared.deliverables_checklist if d.get("path")
    ]
    checksums_before, snap_err = await shared.snapshot_checksums(deliverable_paths)
    if snap_err:
      await session.log(f"verifier integrity warning: {snap_err}")
    verifier = RoleAgent(session, shared, verifier_tools, VERIFIER, read_only=True, role="verifier")
    checklist_summary = shared.get_deliverables_summary()
    review = f"## Plan\n{plan}\n\n## Deliverables Checklist\n{checklist_summary}\n\n## The engineer's summary\n{summary}"
    await verifier.setup(mcp_section, extra_user="\n\n" + review)
    left = session.time_left()
    review_window = None if left is None else max(0, left - until(check_share / 2))
    review_wrap = 0 if review_window is None else min(WRAP_UP_SEC, review_window / 5)
    try:
      async with asyncio.timeout(review_window):
        verdict = await verifier.run(until(check_share / 2) + review_wrap)
    except TimeoutError:
      verification_status = "NOT_VERIFIED_TIMEOUT"
      break
    except openai.APIError as exc:
      await session.log(f"stage=verifier error={type(exc).__name__}")
      verification_status = "NOT_VERIFIED_MODEL_ERROR"
      break
    await session.log(f"stage=verifier complete chars={len(verdict)}")
    checksum_issue = await shared.verify_checksums_unchanged(checksums_before or {})
    if checksum_issue:
      await session.log(f"verifier integrity warning: {checksum_issue}")
    missing_paths = [path for path, digest in (checksums_before or {}).items()
                     if digest == "missing"]
    invalid_paths = [path for path, digest in (checksums_before or {}).items()
                     if digest == "empty" or digest.startswith("symlink:")]
    normalized = verdict.strip("*_. \r\n\t").upper()
    is_pass = normalized == "PASS" and not (snap_err or checksum_issue or missing_paths or invalid_paths)
    if is_pass:
      verification_status = "VERIFIED"
      break
    verification_status = "GAPS_FOUND"
    if round_index == MAX_FIX_ROUNDS:
      break
    if not time_for(WRAP_UP_SEC):
      verification_status = "NOT_VERIFIED_TIMEOUT"
      break
    gaps = []
    if normalized != "PASS":
      gaps.append(verdict if verdict.strip() else
                  "(verifier returned no verdict - please double-check all deliverables)")
    if missing_paths:
      gaps.append("Registered deliverables missing at review: " + ", ".join(missing_paths))
    if invalid_paths:
      gaps.append("Replace empty or symlinked deliverables with non-empty files: " + ", ".join(invalid_paths))
    if snap_err or checksum_issue:
      gaps.append("Integrity warning: deliverable snapshot/check failed; please re-check the deliverables.")
    gap_text = "\n".join(gaps)
    worker.messages.append({
        "role": "user",
        "content": f"A reviewer checked your files and found these gaps:\n{gap_text}\n\nFix them, then reply with your updated summary.",
    })
    summary = await worker.run(WRAP_UP_SEC, final=True) or summary
    verification_status = "NOT_VERIFIED_AFTER_FIX"

  final = summary or session.final_message or "The harness did not produce a final answer."
  await session.log(f"verification_status={verification_status}")
  return final


if __name__ == "__main__":
  taskbridge.run(solve)
