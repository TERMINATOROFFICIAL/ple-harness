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
- Time-budgeted phases (plan 10%, check 25% reserved)
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import re
import shlex

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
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

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file. Then reply with the plan: each deliverable with its exact path and format, what it must contain, the data and method to use, and how to check it."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools act inside it: bash (it starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

A plan for the task follows the task; use it, and correct it where the files show it is wrong.

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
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
        "View an image file (PNG, JPEG, GIF, WebP) or render a PDF page as an image. Returns the image for visual inspection. Supports multimodal models.",
        ["path"],
        path={"type": "string", "description": "Path to the image file or PDF"},
        page={"type": "integer", "description": "For PDFs: page number to render (1-indexed, default 1)"},
    ),
    tool(
        "read_image_ocr",
        "Extract text from a scanned image or PDF page using OCR (Tesseract). Useful for scanned drawings and documents without text layers.",
        ["path"],
        path={"type": "string", "description": "Path to the image file or PDF"},
        page={"type": "integer", "description": "For PDFs: page number to OCR (1-indexed, default 1)"},
        lang={"type": "string", "description": "OCR language (default 'eng')"},
    ),
    tool(
        "validate_engineering",
        "Perform deterministic engineering validation checks across all four disciplines. Supports: unit_conversion, sanity_check, constraint, and load_calc (structural: bending_moment/shear_force/deflection/stress/section_modulus; civil: settlement/bearing_capacity/earthwork/pipe_flow; electrical: voltage_drop/power/cable_ampacity; mechanical: pressure_drop/flow_rate/pump_power/heat_transfer).",
        ["check_type", "values"],
        check_type={
            "type": "string",
            "description": "Type of check: 'unit_conversion', 'sanity_check', 'constraint', 'load_calc'",
        },
        values={
            "type": "object",
            "description": "Check-specific parameters. For load_calc, include 'calc' (calculation type) and 'discipline' (structural/civil/electrical/mechanical).",
        },
    ),
    tool(
        "facts_ledger",
        "Record or retrieve engineering facts with provenance. Use 'add' to record a fact, 'get' to retrieve all facts, 'clear' to clear the ledger. Facts include source file, page, confidence, and status. Preserved across context compaction.",
        ["action"],
        action={
            "type": "string",
            "description": "Action: 'add', 'get', or 'clear'",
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
        revision={
            "type": "string",
            "description": "Drawing/document revision (e.g., 'Rev C', '2024-01')",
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
        "Validate CAD/BIM files. Supports DXF (geometry, entities) and IFC (BIM structure, elements). Checks file integrity, entity counts, and bounding box.",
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

  def __init__(self, session, shared, role_tools, system_template, read_only=False):
    self.session = session
    self.shared = shared  # Shared state: MCP tools, context, etc.
    self.tools = list(role_tools)
    self.messages = []
    self.read_only = read_only
    self.system_template = system_template
    self.prompt_tokens = 0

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

  async def stream_completion(self, messages, tool_choice="auto", reserve=None) -> Reply:
    """Streams a model completion and accumulates the response."""
    reserve = WRAP_UP_SEC if reserve is None else reserve
    left = self.session.time_left()
    reply = Reply()

    async def read():
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=self.tools if tool_choice == "auto" else None,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          reasoning_effort=EFFORT,
          max_completion_tokens=MAX_OUTPUT_TOKENS,
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError):
      raise
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await self.session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      self.prompt_tokens = reply.usage.prompt_tokens or 0
    else:
      self.prompt_tokens = self.estimate_prompt_tokens()
    return reply

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token."""
    return sum(len(json.dumps(m)) for m in self.messages) // 4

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
      await self.session.log(f"context: notes failed ({str(exc)[:200]})")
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
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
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
          "validate_engineering": self.shared.validate_engineering,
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
            if action in ("add", "clear"):
              return f"error: facts_ledger '{action}' is not allowed in read-only mode (read 'get' only)"
          if name == "register_deliverable":
            return f"error: register_deliverable is not allowed in read-only mode"
          if name == "bash":
            cmd = args.get("command", "").strip()
            # Block newline-separated commands
            if "\n" in cmd or "\r" in cmd:
              return f"error: multi-line bash commands are not allowed in read-only mode"
            # Block command chaining operators (;, &&, ||, |)
            if re.search(r"[;&|]", cmd):
              return f"error: bash command chaining is not allowed in read-only mode"
            # Block command substitution $(...) and backticks
            if re.search(r"\$\(|`", cmd):
              return f"error: bash command substitution is not allowed in read-only mode"
            # Block redirect operators
            if re.search(r">\s*[^&]|>>", cmd):
              return f"error: bash command with output redirection is not allowed in read-only mode"
            # Block find -exec and other dangerous find options
            if re.search(r"\bfind\b.*\s-exec\b", cmd):
              return f"error: find -exec is not allowed in read-only mode"
            # Allowlist of safe read-only bash commands for planner/verifier
            # NOTE: python3 is NOT allowed in read-only mode — too dangerous
            safe_prefixes = [
                "ls", "cat", "head", "tail", "less", "more", "file",
                "stat", "wc", "grep", "which", "echo",
                "pwd", "tree", "du", "df", "md5sum", "sha256sum",
            ]
            is_safe = any(cmd.startswith(p) or cmd == p for p in safe_prefixes)
            if cmd.startswith("find"):
              # find is allowed only for listing/searching, not execution
              if "-exec" in cmd or "-delete" in cmd or "-fls" in cmd or "-fprint" in cmd:
                return f"error: find with execution/deletion options is not allowed in read-only mode"
              is_safe = True
            if cmd.startswith("python3") or cmd.startswith("python"):
              return f"error: python is not allowed in read-only mode"
            if not is_safe:
              return f"error: bash command '{cmd[:50]}...' is not allowed in read-only mode (allowlist)"
        result = await handler(**args)
        if isinstance(result, dict) and "_image_b64" in result:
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
        if isinstance(result, dict) and "_image_b64" in result:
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
      self.learn_context(error_str)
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
    await self.session.log(f"model call failed ({error_str[:200]}); again in {wait:.0f} s")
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
      wrap_up = left is not None and left < until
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
            self._stream_with_timeout(timeout),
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
          return head or self.session.final_message or "Stream ended unexpectedly."
        # Brief backoff before retry
        await asyncio.sleep(2)
        continue
      incomplete_count = 0  # Reset on successful completion
      arguments = []
      for call in reply.calls.values():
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
      # Execute tool calls with write-dependency awareness.
      # Read-only calls run in parallel (max 8 concurrent).
      # Write calls targeting the same file are serialized to prevent races.
      WRITE_TOOLS = {"write_file", "edit_file"}

      def _write_target(name, args):
        """Returns the target file path for write tools, or None."""
        if not isinstance(args, dict):
          return None
        if name in ("write_file", "edit_file"):
          return args.get("path", "")
        return None

      # Partition indexed calls into dependency groups:
      # - Group 0: all read-only calls (run in parallel)
      # - Subsequent groups: write calls, grouped by target path
      # Calls within a group run in parallel; groups run sequentially.
      indexed_calls = list(enumerate(zip(reply.calls.values(), arguments)))
      read_calls = []  # (orig_idx, call, args)
      write_groups: dict[str, list] = {}  # target_path -> [(orig_idx, call, args)]
      other_calls = []  # bash with writes, MCP, etc.

      for orig_idx, (call, args) in indexed_calls:
        name = call["name"]
        target = _write_target(name, args)
        if target:
          write_groups.setdefault(target, []).append((orig_idx, call, args))
        elif name in WRITE_TOOLS:
          other_calls.append((orig_idx, call, args))
        elif name == "bash" and isinstance(args, dict):
          cmd = args.get("command", "")
          if re.search(r"\b(rm|mv|cp|touch|mkdir|tee)\b", cmd) or re.search(r"[^&]>>?\s*[^&]", cmd):
            other_calls.append((orig_idx, call, args))
          else:
            read_calls.append((orig_idx, call, args))
        else:
          read_calls.append((orig_idx, call, args))

      # Build execution plan: reads first (parallel), then each write group
      # sequentially, then other potentially-conflicting calls sequentially.
      execution_plan = []
      if read_calls:
        execution_plan.append(read_calls)
      for target, group in write_groups.items():
        execution_plan.append(group)
      execution_plan.extend([[c] for c in other_calls])

      semaphore = asyncio.Semaphore(8)

      async def execute_call(call, args, idx):
        async with semaphore:
          await self.session.log(f"{call['name']} {call['arguments'][:200]}")
          result = (
              await self.run_tool(call["name"], args)
              if isinstance(args, dict)
              else args
          )
          call_id = call["id"] or f"call_{idx}"
          # Handle image marker: return tool message + image user message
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

      # Execute each group sequentially; within a group, run in parallel
      all_results = {}  # orig_idx -> result
      base_idx = len(self.messages)
      for group in execution_plan:
        tasks = [
            execute_call(call, args, base_idx + orig_idx)
            for orig_idx, call, args in group
        ]
        group_results = await asyncio.gather(*tasks, return_exceptions=True)
        for (orig_idx, call, args), result in zip(group, group_results):
          all_results[orig_idx] = result

      # Reassemble results in original call order
      results = [all_results[i] for i in range(len(indexed_calls))]
      # Collect all tool messages first, then image messages at the end
      # This ensures valid conversation order: all tool results for the
      # assistant's tool_calls must come before any user messages
      tool_messages = []
      image_messages = []
      for i, (call, result) in enumerate(zip(reply.calls.values(), results)):
        if isinstance(result, Exception):
          call_id = call["id"] or f"call_{len(self.messages) + i}"
          tool_messages.append({"role": "tool", "tool_call_id": call_id, "content": f"error: {result}"})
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

  async def _stream_with_timeout(self, timeout):
    """Wrapper for stream_completion with timeout handling."""
    return await self.stream_completion(
        self.messages,
        tool_choice="none" if timeout is not None and timeout <= WRAP_UP_SEC else "auto",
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
    """Determines if an MCP tool is read-only based on its name and description.

    Uses keyword analysis to classify tools as read-only (search, read, list,
    get) vs mutating (create, update, delete, send, write, modify).

    Args:
      tool_name: Full tool name (e.g., 'server__tool')
      tool_spec: Tool specification dict with name, description, etc.

    Returns:
      True if the tool appears to be read-only, False otherwise.
    """
    name = tool_spec.get("name", tool_name).lower()
    desc = (tool_spec.get("description") or "").lower()
    text = f"{name} {desc}"

    # Mutating keywords — if any present, tool is NOT read-only
    mutating_keywords = [
        "create", "update", "delete", "remove", "send", "write", "modify",
        "edit", "insert", "add", "upload", "download", "upload", "post",
        "put", "patch", "move", "copy", "rename", "archive", "publish",
    ]
    for kw in mutating_keywords:
        if kw in name or kw in desc:
            return False

    # Read-only keywords — if any present, tool is likely read-only
    readonly_keywords = [
        "read", "search", "list", "get", "find", "query", "lookup",
        "fetch", "retrieve", "open", "view", "inspect", "describe",
        "download", "export", "show", "display",
    ]
    for kw in readonly_keywords:
        if kw in name or kw in desc:
            return True

    # Default: if no mutating keywords found, assume read-only (fail-safe for read-only roles)
    # But log a warning since this is uncertain
    return True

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
      Validation report or error
    """
    full_path = self.path(path)
    is_ifc = full_path.lower().endswith((".ifc", ".ifcz"))
    is_dxf = full_path.lower().endswith(".dxf")

    if not (is_ifc or is_dxf):
      return f"error: unsupported file type. Expected .dxf or .ifc, got: {full_path}"

    if is_dxf:
      # DXF validation using ezdxf — proper multi-line script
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
        print(json.dumps({'min': list(extents.extmin), 'max': list(extents.extmax)}))
    elif check == 'validate':
        auditor = doc.audit()
        print(json.dumps({'errors': len(auditor.errors), 'fixes': len(auditor.fixes)}))
except ImportError:
    print('ezdxf not installed in task container')
except Exception as e:
    print(f'DXF error: {e}')"""
    else:
      # IFC validation using ifcopenshell — proper multi-line script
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
    elif check == 'validate':
        print(json.dumps({'status': 'valid', 'schema': ifc.schema}))
except ImportError:
    print('ifcopenshell not installed in task container')
except Exception as e:
    print(f'IFC error: {e}')"""

    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(check_type)}"
    result = await self.session.exec(cmd, timeout_sec=120)
    if result.get("exit_code") == 0:
      output = result.get("output", "").strip()
      return output or "(no output)"
    return f"error: CAD validation failed: {result.get('output', 'Unknown error')}"

  async def facts_ledger_tool(
      self, action: str, category: str = "", fact: str = "",
      source_file: str = "", page: str = "", confidence: str = "medium",
      fact_type: str = "input", value: float | None = None,
      unit: str = "", quantity: str = "", revision: str = "",
  ) -> str:
    """Records or retrieves engineering facts with provenance and typed quantities.

    Args:
      action: 'add', 'get', or 'clear'
      category: Fact category (measurement, constraint, assumption, finding, calculation)
      fact: The fact to record
      source_file: Source file path for provenance
      page: Page/sheet number for provenance
      confidence: 'high', 'medium', 'low'
      fact_type: 'input', 'assumption', 'derived'
      value: Numeric value (optional)
      unit: Unit of measurement (optional)
      quantity: What is being measured (optional)
      revision: Drawing/document revision (optional)

    Returns:
      Confirmation or the facts list
    """
    if action == "add":
      if not category or not fact:
        return "error: category and fact are required for 'add'"
      import time
      entry = {
          "category": category,
          "fact": fact,
          "timestamp": time.time(),
          "source_file": source_file or None,
          "page": page or None,
          "confidence": confidence,
          "fact_type": fact_type,
          "status": "unverified",
          "value": value,
          "unit": unit or None,
          "quantity": quantity or None,
          "revision": revision or None,
      }
      self.facts_ledger.append(entry)
      prov = f" (src: {source_file}" + (f", p.{page}" if page else "") + ")" if source_file else ""
      qty_str = f" = {value} {unit}" if value is not None and unit else ""
      return f"Recorded [{category}]: {fact}{qty_str}{prov} (total: {len(self.facts_ledger)} facts)"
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
          lines.append(f"  - {f['fact']}{qty}{prov}{rev}")
      return "\n".join(lines)
    elif action == "clear":
      count = len(self.facts_ledger)
      self.facts_ledger.clear()
      return f"Cleared {count} facts from ledger."
    return f"error: unknown action '{action}'. Use 'add', 'get', or 'clear'."

  async def connect_mcp(self) -> str:
    """Connects to MCP servers. Returns system-prompt section."""
    for spec in self.session.mcp_servers:
      client = taskbridge.MCPClient(self.session, spec["url"])
      try:
        await client.initialize()
        tools = await client.list_tools()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {spec['name']} unavailable: {exc}")
        continue
      self.mcp_servers[spec["name"]] = client
      for t in tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{spec['name']}__{t['name']}")
        self.mcp_tools[unique_name(name, self.mcp_tools)] = (client, t)
      await self.session.log(f"MCP server {spec['name']}: {len(tools)} tools")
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
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - WRAP_UP_SEC)))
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
    full_path = self.path(path)
    pages_json = json.dumps(pages) if pages else "null"
    script = (
        "import sys, json; "
        "from pypdf import PdfReader; "
        "path = sys.argv[1]; "
        "pages = json.loads(sys.argv[2]); "
        "r = PdfReader(path); "
        "total = len(r.pages); "
        "selected = [p-1 for p in pages if 1 <= p <= total] if pages else list(range(total)); "
        "[print(f'--- Page {i+1} ---\\n' + (r.pages[i].extract_text() or '(no text - scanned image)')) for i in selected]"
    )
    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(pages_json)}"
    result = await self.session.exec(cmd, timeout_sec=60)
    if result.get("exit_code") == 0:
      return result.get("output", "(no output)")
    output = result.get("output", "")
    if "ModuleNotFoundError" in output or "ImportError" in output or "No module named" in output:
      # Fallback: try pdftotext (poppler-utils)
      quoted = shlex.quote(full_path)
      if pages:
        page_args = " ".join(f"-f {p} -l {p}" for p in pages)
        fallback_cmd = f"for p in {' '.join(str(x) for x in pages)}; do echo \"--- Page $p ---\"; pdftotext -f $p -l $p -layout {quoted} - 2>/dev/null; done"
      else:
        fallback_cmd = f"pdftotext -layout {quoted} - 2>/dev/null"
      fb = await self.session.exec(fallback_cmd, timeout_sec=60)
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via pdftotext fallback; pypdf not available)"
      return "error: neither pypdf nor pdftotext is available in the task container. Cannot extract PDF text."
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
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via stdlib fallback; python-docx not available)"
      return "error: neither python-docx nor stdlib extraction worked. Cannot read DOCX."
    return f"error: {output or 'docx parsing failed'}"

  async def read_xlsx(self, path: str, sheet: str | None = None) -> str:
    """Extracts data from an Excel spreadsheet using python3 in the task container.

    Shows both formulas and computed values. Uses sys.argv for safe path passing.
    Falls back to stdlib zipfile + XML parsing if openpyxl is not installed.
    """
    full_path = self.path(path)
    sheet_json = json.dumps(sheet) if sheet else "null"
    script = (
        "import sys, json; "
        "from openpyxl import load_workbook; "
        "path = sys.argv[1]; "
        "sheet = json.loads(sys.argv[2]); "
        "wb_f = load_workbook(path, data_only=False); "
        "wb_v = load_workbook(path, data_only=True); "
        "sheets = [sheet] if sheet else wb_f.sheetnames; "
        "exec('''"
        "for sn in sheets:\\n"
        "    print(f'=== Sheet: {sn} ===')\\n"
        "    ws_f, ws_v = wb_f[sn], wb_v[sn]\\n"
        "    for row in ws_f.iter_rows():\\n"
        "        vals = []\\n"
        "        for c in row:\\n"
        "            if c.value is not None:\\n"
        "                v = ws_v[c.coordinate].value\\n"
        "                if isinstance(c.value, str) and c.value.startswith('='):\\n"
        "                    vals.append(f'{c.coordinate}={c.value} -> {v}')\\n"
        "                else:\\n"
        "                    vals.append(f'{c.coordinate}={c.value}')\\n"
        "        if vals:\\n"
        "            print(' | '.join(vals))\\n"
        "'''"
        ")"
    )
    cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {shlex.quote(sheet_json)}"
    result = await self.session.exec(cmd, timeout_sec=60)
    if result.get("exit_code") == 0:
      return result.get("output", "(empty spreadsheet)")
    output = result.get("output", "")
    if "ModuleNotFoundError" in output or "ImportError" in output or "No module named" in output:
      # Fallback: stdlib-only XLSX extraction (zipfile + xml.etree)
      fallback_script = (
          "import sys, zipfile, re, json; "
          "import xml.etree.ElementTree as ET; "
          "NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'; "
          "z = zipfile.ZipFile(sys.argv[1]); "
          "# Shared strings\n"
          "shared = [];\n"
          "if 'xl/sharedStrings.xml' in z.namelist():\n"
          "    root = ET.fromstring(z.read('xl/sharedStrings.xml'));\n"
          "    for si in root.findall(NS+'si'):\n"
          "        shared.append(''.join(t.text or '' for t in si.iter(NS+'t')));\n"
          "# Workbook sheets\n"
          "wb = ET.fromstring(z.read('xl/workbook.xml'));\n"
          "sheets = [(s.get('name'), s.get('sheetId')) for s in wb.iter(NS+'sheet')];\n"
          "requested = json.loads(sys.argv[2]);\n"
          "for idx, (name, sid) in enumerate(sheets, 1):\n"
          "    if requested and name != requested: continue\n"
          "    print(f'=== Sheet: {name} ===');\n"
          "    sheet_file = f'xl/worksheets/sheet{idx}.xml';\n"
          "    if sheet_file not in z.namelist(): continue\n"
          "    sroot = ET.fromstring(z.read(sheet_file));\n"
          "    for row in sroot.iter(NS+'row'):\n"
          "        vals = [];\n"
          "        for c in row.findall(NS+'c'):\n"
          "            ref = c.get('r'); t = c.get('t');\n"
          "            v = c.find(NS+'v'); f = c.find(NS+'f');\n"
          "            is_el = c.find(NS+'is');\n"
          "            val = None;\n"
          "            if t == 's' and v is not None:\n"
          "                val = shared[int(v.text)];\n"
          "            elif t == 'inlineStr' and is_el is not None:\n"
          "                val = ''.join(x.text or '' for x in is_el.iter(NS+'t'));\n"
          "            elif v is not None:\n"
          "                val = v.text;\n"
          "            if f is not None:\n"
          "                vals.append(f'{ref}={f.text} -> {val}');\n"
          "            elif val is not None:\n"
          "                vals.append(f'{ref}={val}');\n"
          "        if vals: print(' | '.join(vals));"
      )
      fb = await self.session.exec(
          f"python3 -c {shlex.quote(fallback_script)} {shlex.quote(full_path)} {shlex.quote(sheet_json)}",
          timeout_sec=30,
      )
      if fb.get("exit_code") == 0 and fb.get("output", "").strip():
        return fb["output"] + "\n\n(note: extracted via stdlib fallback; openpyxl not available)"
      return "error: neither openpyxl nor stdlib extraction worked. Cannot read XLSX."
    return f"error: {output or 'xlsx parsing failed'}"

  async def view_image(self, path: str, page: int = 1) -> dict | str:
    """Loads an image for multimodal viewing.

    Returns a dict with '_image_b64', 'mime', and 'text' keys. The caller
    (execute_call) converts this into a tool message + user image message.

    Returns:
      Dict with image data, or a text error message.
    """
    full_path = self.path(path)
    try:
      # Check file type
      result = await self.session.exec(f"file {shlex.quote(full_path)}")
      file_info = result.get("output", "")

      if ".pdf" in full_path.lower() or "PDF" in file_info:
        # Render PDF page using PyMuPDF (fitz) in task container
        script = (
            "import sys, base64; "
            "import fitz; "
            "doc = fitz.open(sys.argv[1]); "
            "page = doc[int(sys.argv[2]) - 1]; "
            "pix = page.get_pixmap(dpi=150); "
            "img_bytes = pix.tobytes('png'); "
            "print(base64.b64encode(img_bytes).decode())"
        )
        cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {page}"
        result = await self.session.exec(cmd, timeout_sec=60)
        b64 = result.get("output", "").strip()
        if b64 and result.get("exit_code") == 0:
          return {
              "_image_b64": b64,
              "mime": "image/png",
              "text": f"Rendered PDF page {page} of {path} (150 DPI). Image follows.",
          }
        output = result.get("output", "")
        if "ModuleNotFoundError" in output or "No module named" in output or "ImportError" in output:
          # Fallback: pdftoppm (poppler-utils) renders PDF pages to PNG
          quoted = shlex.quote(full_path)
          tmp_out = f"/tmp/pdf_render_{page}_{os.urandom(4).hex()}"
          fb = await self.session.exec(
              f"pdftoppm -f {page} -l {page} -r 150 -png -singlefile {quoted} {shlex.quote(tmp_out)} 2>/dev/null && base64 -w0 {shlex.quote(tmp_out + '.png')} && rm -f {shlex.quote(tmp_out + '.png')}",
              timeout_sec=60,
          )
          if fb.get("exit_code") == 0 and fb.get("output", "").strip():
            return {
                "_image_b64": fb["output"].strip(),
                "mime": "image/png",
                "text": f"Rendered PDF page {page} of {path} (150 DPI, via pdftoppm). Image follows.",
            }
          return "error: neither PyMuPDF nor pdftoppm is available in the task container. Cannot render PDF pages."
        return f"Could not render PDF page {page}. Error: {output or 'Unknown'}"

      # For image files, read directly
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
    except Exception as exc:
      return f"error viewing image: {type(exc).__name__}: {exc}"

  async def read_image_ocr(self, path: str, page: int = 1, lang: str = "eng") -> str:
    """Extracts text from a scanned image or PDF page using Tesseract OCR.

    Runs tesseract in the task container. For PDFs, renders the page first.

    Args:
      path: Path to image file or PDF
      page: For PDFs, page number to OCR (1-indexed)
      lang: OCR language (default 'eng')

    Returns:
      Extracted text or error message
    """
    full_path = self.path(path)
    try:
      # Check if tesseract is available
      check = await self.session.exec("which tesseract", timeout_sec=10)
      if check.get("exit_code") != 0:
        return "error: tesseract is not installed in the task container. Install with: apt-get install tesseract-ocr"

      if ".pdf" in full_path.lower():
        # Render PDF page to image using PyMuPDF, then OCR
        # Uses sys.argv to avoid Python source injection
        # Uses unique temp file to avoid race conditions with parallel calls
        import uuid
        tmp_file = f"/tmp/ocr_{uuid.uuid4().hex[:8]}.png"
        script = (
            "import sys; "
            "import fitz; "
            "doc = fitz.open(sys.argv[1]); "
            "page = doc[int(sys.argv[2]) - 1]; "
            "pix = page.get_pixmap(dpi=200); "
            f"pix.save('{tmp_file}')"
        )
        cmd = f"python3 -c {shlex.quote(script)} {shlex.quote(full_path)} {page} && tesseract {tmp_file} stdout -l {shlex.quote(lang)} 2>/dev/null; rm -f {tmp_file}"
      else:
        # Direct image OCR
        cmd = f"tesseract {shlex.quote(full_path)} stdout -l {shlex.quote(lang)} 2>/dev/null"

      result = await self.session.exec(cmd, timeout_sec=120)
      if result.get("exit_code") == 0:
        return result.get("output", "(no text extracted)") or "(no text extracted - image may be blank or too low resolution)"
      return f"error: OCR failed: {result.get('output', 'Unknown error')}"
    except Exception as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def validate_engineering(self, check_type: str, values: dict) -> str:
    """Performs deterministic engineering validation checks.

    Supported check types:
    - unit_conversion: Convert between units and verify
    - sanity_check: Check if a value is within plausible bounds
    - constraint: Verify a value satisfies a constraint
    - load_calc: Calculate loads (bending moment, shear, etc.)

    Args:
      check_type: Type of validation check
      values: Check-specific parameters

    Returns:
      Validation result with PASS/FAIL and details
    """
    try:
      if check_type == "unit_conversion":
        # Convert between common engineering units
        from_value = values.get("from_value")
        from_unit = values.get("from_unit", "")
        to_unit = values.get("to_unit", "")
        if from_value is None:
          return "error: from_value is required"
        # Common conversions
        conversions = {
            ("mm", "m"): lambda v: v / 1000,
            ("m", "mm"): lambda v: v * 1000,
            ("kN", "N"): lambda v: v * 1000,
            ("N", "kN"): lambda v: v / 1000,
            ("kN/m", "N/m"): lambda v: v * 1000,
            ("MPa", "Pa"): lambda v: v * 1e6,
            ("Pa", "MPa"): lambda v: v / 1e6,
            ("deg", "rad"): lambda v: v * 3.14159265359 / 180,
            ("rad", "deg"): lambda v: v * 180 / 3.14159265359,
        }
        key = (from_unit, to_unit)
        if key in conversions:
          result = conversions[key](float(from_value))
          return f"PASS: {from_value} {from_unit} = {result:.6g} {to_unit}"
        return f"FAIL: No conversion available from '{from_unit}' to '{to_unit}'"

      elif check_type == "sanity_check":
        # Check if value is within plausible bounds
        value = values.get("value")
        min_val = values.get("min", float("-inf"))
        max_val = values.get("max", float("inf"))
        label = values.get("label", "value")
        if value is None:
          return "error: value is required"
        v = float(value)
        if min_val <= v <= max_val:
          return f"PASS: {label} = {v} is within [{min_val}, {max_val}]"
        return f"FAIL: {label} = {v} is outside plausible range [{min_val}, {max_val}]"

      elif check_type == "constraint":
        # Verify value satisfies a constraint
        value = values.get("value")
        operator = values.get("operator", "<=")
        limit = values.get("limit")
        label = values.get("label", "value")
        if value is None or limit is None:
          return "error: value and limit are required"
        v, lim = float(value), float(limit)
        ops = {
            "<=": v <= lim,
            "<": v < lim,
            ">=": v >= lim,
            ">": v > lim,
            "==": abs(v - lim) < 1e-9,
        }
        if operator in ops and ops[operator]:
          return f"PASS: {label} = {v} {operator} {lim} (constraint satisfied)"
        return f"FAIL: {label} = {v} {operator} {lim} (constraint VIOLATED)"

      elif check_type == "load_calc":
        # Comprehensive engineering calculations across all disciplines
        calc_type = values.get("calc", "")
        discipline = values.get("discipline", "")

        # Input validation helper
        def validate_positive(name, value, allow_zero=False):
          """Validates that a value is positive (or non-negative)."""
          if value is None:
            return None  # Let the specific check handle missing values
          try:
            v = float(value)
            if allow_zero:
              if v < 0:
                return f"error: {name} must be non-negative, got {v}"
            else:
              if v <= 0:
                return f"error: {name} must be positive, got {v}"
            return None
          except (TypeError, ValueError):
            return f"error: {name} must be a number, got {value!r}"

        # Validate common inputs based on calc_type
        if calc_type in ("bending_moment", "shear_force", "deflection"):
          for field in ("w", "L", "P", "E", "I"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "stress":
          for field in ("P", "A", "M", "y", "I"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "section_modulus":
          for field in ("b", "h", "d"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "settlement":
          for field in ("q", "B", "E"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "bearing_capacity":
          err = validate_positive("B", values.get("B"))
          if err:
            return err
          phi = values.get("phi", 30)
          if phi is not None and (float(phi) < 0 or float(phi) > 90):
            return f"error: phi must be between 0 and 90 degrees, got {phi}"
        elif calc_type == "earthwork":
          for field in ("L", "W", "D"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "pipe_flow":
          for field in ("A", "R"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
          S = values.get("S")
          if S is not None and float(S) < 0:
            return f"error: slope S must be non-negative, got {S}"
        elif calc_type == "voltage_drop":
          for field in ("I", "R", "L"):
            err = validate_positive(field, values.get(field), allow_zero=(field == "R"))
            if err:
              return err
        elif calc_type == "pressure_drop":
          for field in ("L", "D", "v"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "flow_rate":
          for field in ("A", "v"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
        elif calc_type == "pump_power":
          for field in ("Q", "H"):
            err = validate_positive(field, values.get(field))
            if err:
              return err
          eta = values.get("eta", 0.75)
          if eta is not None and not (0 < float(eta) <= 1):
            return f"error: pump efficiency eta must be in (0, 1], got {eta}"
        elif calc_type == "heat_transfer":
          err = validate_positive("m", values.get("m"))
          if err:
            return err

        # ===== STRUCTURAL ENGINEERING =====
        if calc_type == "bending_moment":
          support = values.get("support", "simply_supported")
          load_type = values.get("load_type", "udl")  # udl, point
          if load_type == "udl":
            w = values.get("w")  # kN/m
            L = values.get("L")  # m
            if w is None or L is None:
              return "error: w (kN/m) and L (m) are required for UDL"
            w, L = float(w), float(L)
            if support == "simply_supported":
              M = w * L ** 2 / 8
              return f"Bending moment (SS beam, UDL): M = {M:.2f} kN·m (w={w}, L={L})"
            elif support == "cantilever":
              M = w * L ** 2 / 2
              return f"Bending moment (cantilever, UDL): M = {M:.2f} kN·m (w={w}, L={L})"
          elif load_type == "point":
            P = values.get("P")  # kN
            L = values.get("L")
            a = values.get("a", L / 2 if L else 1)  # distance from left support
            if P is None or L is None:
              return "error: P (kN) and L (m) are required for point load"
            P, L, a = float(P), float(L), float(a)
            if support == "simply_supported":
              M = P * a * (L - a) / L
              return f"Bending moment (SS beam, point load): M = {M:.2f} kN·m (P={P}, L={L}, a={a})"
          return f"error: unsupported combination support={support}, load_type={load_type}"

        elif calc_type == "shear_force":
          load_type = values.get("load_type", "udl")
          if load_type == "udl":
            w = values.get("w")
            L = values.get("L")
            if w is None or L is None:
              return "error: w (kN/m) and L (m) are required"
            w, L = float(w), float(L)
            V = w * L / 2
            return f"Shear force (SS beam, UDL): V = {V:.2f} kN (w={w}, L={L})"
          elif load_type == "point":
            P = values.get("P")
            L = values.get("L")
            a = values.get("a", L / 2 if L else 1)
            if P is None or L is None:
              return "error: P and L are required"
            P, L, a = float(P), float(L), float(a)
            V_left = P * (L - a) / L
            V_right = P * a / L
            return f"Shear force (SS beam, point load): V_left={V_left:.2f} kN, V_right={V_right:.2f} kN"

        elif calc_type == "deflection":
          w = values.get("w")
          L = values.get("L")
          E = values.get("E")  # kN/m^2
          I = values.get("I")  # m^4
          support = values.get("support", "simply_supported")
          if None in (w, L, E, I):
            return "error: w, L, E, I are required"
          w, L, E, I = float(w), float(L), float(E), float(I)
          if support == "simply_supported":
            delta = 5 * w * L ** 4 / (384 * E * I)
            return f"Deflection (SS beam, UDL): δ = {delta*1000:.2f} mm"
          elif support == "cantilever":
            delta = w * L ** 4 / (8 * E * I)
            return f"Deflection (cantilever, UDL): δ = {delta*1000:.2f} mm"

        elif calc_type == "stress":
          # Normal stress: σ = P/A or σ = M*y/I
          calc = values.get("stress_type", "axial")
          if calc == "axial":
            P = values.get("P")  # kN
            A = values.get("A")  # m^2
            if P is None or A is None:
              return "error: P (kN) and A (m^2) are required"
            sigma = float(P) * 1000 / float(A)  # Pa
            return f"Axial stress: σ = {sigma/1e6:.2f} MPa (P={P} kN, A={A} m²)"
          elif calc == "bending":
            M = values.get("M")  # kN·m
            y = values.get("y")  # m (distance from neutral axis)
            I = values.get("I")  # m^4
            if None in (M, y, I):
              return "error: M, y, I are required"
            sigma = float(M) * 1000 * float(y) / float(I)  # Pa
            return f"Bending stress: σ = {sigma/1e6:.2f} MPa (M={M} kN·m, y={y} m, I={I} m⁴)"

        elif calc_type == "section_modulus":
          # Rectangular section: S = b*h^2/6
          b = values.get("b")  # m (width)
          h = values.get("h")  # m (height)
          shape = values.get("shape", "rectangular")
          if shape == "rectangular":
            if b is None or h is None:
              return "error: b (m) and h (m) are required"
            S = float(b) * float(h) ** 2 / 6
            I = float(b) * float(h) ** 3 / 12
            return f"Rectangular section: S = {S:.6g} m³, I = {I:.6g} m⁴ (b={b} m, h={h} m)"
          elif shape == "circular":
            d = values.get("d")  # m (diameter)
            if d is None:
              return "error: d (m) is required"
            d = float(d)
            S = 3.14159265359 * d ** 3 / 32
            I = 3.14159265359 * d ** 4 / 64
            return f"Circular section: S = {S:.6g} m³, I = {I:.6g} m⁴ (d={d} m)"

        # ===== CIVIL ENGINEERING =====
        elif calc_type == "settlement":
          # Terzaghi settlement: S = q*B*(1-ν²)*If/E
          q = values.get("q")  # kPa (applied pressure)
          B = values.get("B")  # m (footing width)
          nu = values.get("nu", 0.3)  # Poisson's ratio
          If = values.get("If", 1.0)  # influence factor
          E = values.get("E")  # kPa (soil modulus)
          if None in (q, B, E):
            return "error: q (kPa), B (m), E (kPa) are required"
          q, B, E = float(q), float(B), float(E)
          nu, If = float(nu), float(If)
          S = q * B * (1 - nu ** 2) * If / E
          return f"Settlement (Terzaghi): S = {S*1000:.2f} mm (q={q} kPa, B={B} m, E={E} kPa)"

        elif calc_type == "bearing_capacity":
          # Terzaghi bearing capacity: q_ult = c*Nc + q*Nq + 0.5*γ*B*Nγ
          # Uses proper bearing capacity factor relationships
          import math
          c = values.get("c", 0)  # kPa (cohesion)
          q = values.get("q", 0)  # kPa (surcharge at foundation level)
          gamma = values.get("gamma", 18)  # kN/m³ (unit weight of soil)
          B = values.get("B")  # m (footing width)
          phi = values.get("phi", 30)  # degrees (friction angle)
          if B is None:
            return "error: B (m) is required"
          B, phi = float(B), float(phi)
          c, q, gamma = float(c), float(q), float(gamma)
          phi_rad = math.radians(phi)

          # Terzaghi bearing capacity factors
          if phi == 0:
            # Purely cohesive soil (φ = 0)
            Nc = 5.14
            Nq = 1.0
            Nγ = 0.0
          else:
            tan_phi = math.tan(phi_rad)
            Nq = math.exp(math.pi * tan_phi) * math.tan(math.pi/4 + phi_rad/2) ** 2
            Nc = (Nq - 1) / tan_phi
            Nγ = 2 * (Nq + 1) * tan_phi  # Common approximation (Terzaghi)

          q_ult = c * Nc + q * Nq + 0.5 * gamma * B * Nγ
          q_allow = q_ult / 3.0  # Typical factor of safety = 3
          return (
              f"Bearing capacity (Terzaghi):\n"
              f"  Factors: Nc={Nc:.2f}, Nq={Nq:.2f}, Nγ={Nγ:.2f}\n"
              f"  q_ult = {q_ult:.1f} kPa\n"
              f"  q_allow (FS=3) = {q_allow:.1f} kPa\n"
              f"  (c={c} kPa, q={q} kPa, γ={gamma} kN/m³, B={B} m, φ={phi}°)"
          )

        elif calc_type == "earthwork":
          # Volume = Length * Width * Depth
          L = values.get("L")  # m
          W = values.get("W")  # m
          D = values.get("D")  # m
          if None in (L, W, D):
            return "error: L, W, D (all in m) are required"
          V = float(L) * float(W) * float(D)
          return f"Earthwork volume: V = {V:.1f} m³ (L={L}, W={W}, D={D} m)"

        elif calc_type == "pipe_flow":
          # Manning's equation: Q = (1/n) * A * R^(2/3) * S^(1/2)
          n = values.get("n", 0.013)  # Manning's roughness
          A = values.get("A")  # m² (cross-sectional area)
          R = values.get("R")  # m (hydraulic radius)
          S = values.get("S")  # m/m (slope)
          if None in (A, R, S):
            return "error: A (m²), R (m), S (m/m) are required"
          n, A, R, S = float(n), float(A), float(R), float(S)
          Q = (1 / n) * A * R ** (2/3) * S ** 0.5
          return f"Pipe flow (Manning): Q = {Q:.3f} m³/s (n={n}, A={A}, R={R}, S={S})"

        # ===== ELECTRICAL ENGINEERING =====
        elif calc_type == "voltage_drop":
          # VD = I * R * L (single phase) or VD = √3 * I * R * L (three phase)
          I = values.get("I")  # A (current)
          R = values.get("R")  # Ω/m (resistance per meter)
          L = values.get("L")  # m (length)
          phase = values.get("phase", 1)  # 1 or 3
          if None in (I, R, L):
            return "error: I (A), R (Ω/m), L (m) are required"
          I, R, L = float(I), float(R), float(L)
          if phase == 3:
            VD = 1.732 * I * R * L
            return f"Voltage drop (3φ): VD = {VD:.2f} V (I={I}A, R={R}Ω/m, L={L}m)"
          else:
            VD = 2 * I * R * L  # round trip
            return f"Voltage drop (1φ): VD = {VD:.2f} V (I={I}A, R={R}Ω/m, L={L}m)"

        elif calc_type == "power":
          # P = V*I or P = I²*R or P = V²/R
          calc = values.get("power_type", "vi")
          if calc == "vi":
            V = values.get("V")  # V
            I = values.get("I")  # A
            if V is None or I is None:
              return "error: V and I are required"
            P = float(V) * float(I)
            return f"Power: P = {P:.1f} W (V={V}, I={I})"
          elif calc == "i2r":
            I = values.get("I")
            R = values.get("R")
            if I is None or R is None:
              return "error: I and R are required"
            P = float(I) ** 2 * float(R)
            return f"Power loss: P = {P:.1f} W (I={I}A, R={R}Ω)"
          elif calc == "v2r":
            V = values.get("V")
            R = values.get("R")
            if V is None or R is None:
              return "error: V and R are required"
            P = float(V) ** 2 / float(R)
            return f"Power: P = {P:.1f} W (V={V}, R={R}Ω)"

        elif calc_type == "cable_ampacity":
          # Simplified: check if current exceeds ampacity
          I = values.get("I")  # A
          ampacity = values.get("ampacity")  # A
          if I is None or ampacity is None:
            return "error: I (A) and ampacity (A) are required"
          I, ampacity = float(I), float(ampacity)
          if I <= ampacity:
            return f"PASS: Current {I}A ≤ ampacity {ampacity}A (margin: {ampacity-I:.1f}A)"
          return f"FAIL: Current {I}A > ampacity {ampacity}A (EXCEEDS by {I-ampacity:.1f}A)"

        # ===== MECHANICAL ENGINEERING =====
        elif calc_type == "pressure_drop":
          # Darcy-Weisbach: ΔP = f * (L/D) * (ρ*v²/2)
          f = values.get("f", 0.02)  # friction factor
          L = values.get("L")  # m
          D = values.get("D")  # m (diameter)
          rho = values.get("rho", 1000)  # kg/m³
          v = values.get("v")  # m/s (velocity)
          if None in (L, D, v):
            return "error: L (m), D (m), v (m/s) are required"
          f, L, D, rho, v = float(f), float(L), float(D), float(rho), float(v)
          dP = f * (L / D) * (rho * v ** 2 / 2)
          return f"Pressure drop (Darcy): ΔP = {dP:.1f} Pa = {dP/1000:.3f} kPa"

        elif calc_type == "flow_rate":
          # Continuity: Q = A * v
          A = values.get("A")  # m²
          v = values.get("v")  # m/s
          if A is None or v is None:
            return "error: A (m²) and v (m/s) are required"
          Q = float(A) * float(v)
          return f"Flow rate: Q = {Q:.4f} m³/s = {Q*1000:.1f} L/s (A={A} m², v={v} m/s)"

        elif calc_type == "pump_power":
          # P = ρ * g * Q * H / η
          rho = values.get("rho", 1000)  # kg/m³
          Q = values.get("Q")  # m³/s
          H = values.get("H")  # m (head)
          eta = values.get("eta", 0.75)  # pump efficiency
          if Q is None or H is None:
            return "error: Q (m³/s) and H (m) are required"
          rho, Q, H, eta = float(rho), float(Q), float(H), float(eta)
          P = rho * 9.81 * Q * H / eta
          return f"Pump power: P = {P/1000:.2f} kW (Q={Q} m³/s, H={H} m, η={eta})"

        elif calc_type == "heat_transfer":
          # Q = m * cp * ΔT
          m = values.get("m")  # kg/s (mass flow rate)
          cp = values.get("cp", 4186)  # J/(kg·K) (water)
          dT = values.get("dT")  # K
          if m is None or dT is None:
            return "error: m (kg/s) and dT (K) are required"
          m, cp, dT = float(m), float(cp), float(dT)
          Q = m * cp * dT
          return f"Heat transfer: Q = {Q/1000:.2f} kW (m={m} kg/s, cp={cp}, ΔT={dT} K)"

        return f"error: unknown load_calc type '{calc_type}' for discipline '{discipline}'"

      return f"error: unknown check_type '{check_type}'"
    except Exception as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def call_mcp(self, tool_name: str, arguments: dict) -> str:
    """Calls an MCP tool and formats the result.

    Returns a string for text results, or a dict with '_image_b64', 'mime',
    and 'text' keys when the MCP server returns image content. The caller
    (execute_call) converts image dicts into a tool message + user image
    message, same as the local view_image path.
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
    # execute_call handles a single image marker; for multiple images we
    # return the first as the marker and append notes about the rest.
    if image_items:
      first = image_items[0]
      note = f"MCP tool '{tool_name}' returned {len(image_items)} image(s)."
      if len(image_items) > 1:
        note += f" Showing first; {len(image_items) - 1} more not displayed."
      if parts:
        note += "\n" + text
      return {**first, "text": note}
    return text

  async def verify_deliverables(self, paths: list[str]) -> str:
    """Checks that deliverable files exist, are non-empty, and are readable.

    If a deliverables checklist is set (by the planner), verifies ALL
    expected deliverables, not just the paths provided. Reports per-item
    PASS/FAIL/NOT_VERIFIED status.

    Args:
      paths: List of file paths to verify (relative to workdir or absolute).
             If empty and checklist exists, uses checklist paths.

    Returns:
      Verification report with per-deliverable status
    """
    # Use checklist paths if no paths provided and checklist exists
    if not paths and self.deliverables_checklist:
      paths = [d.get("path", "") for d in self.deliverables_checklist if d.get("path")]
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
      required_contents = None
      if checklist_entry:
        expected_format = checklist_entry.get("format", "")
        required_contents = checklist_entry.get("required_contents")
        label = f"{path} [{expected_format}]"
      try:
        result = await self.session.exec(f"test -f {quoted} && echo 'EXISTS' || echo 'MISSING'")
        exists = "EXISTS" in result.get("output", "")
        if not exists:
          report.append(f"  FAIL: {label} — MISSING")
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
        # Semantic content validation against required_contents
        if required_contents:
          content_check = await self._validate_required_contents(full_path, expected_format, required_contents)
          if content_check:
            report.append(f"  FAIL: {label} — {content_check}")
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
    Uses `file` command and format-specific checks.
    """
    if not expected_format:
      return None  # No format specified, skip validation

    expected_format = expected_format.lower()
    quoted = shlex.quote(full_path)

    # Use `file` command to detect actual format
    result = await self.session.exec(f"file -b {quoted}", timeout_sec=10)
    file_type = result.get("output", "").strip().lower()

    # Format-specific checks
    if expected_format in ("pdf",):
      if "pdf" not in file_type:
        return f"expected PDF but file is '{file_type}'"
      # Try to open with pypdf
      check = await self.session.exec(
          f"python3 -c {shlex.quote('import sys; from pypdf import PdfReader; PdfReader(sys.argv[1])')} {quoted}",
          timeout_sec=30,
      )
      if check.get("exit_code") != 0:
        return "PDF is corrupt or unreadable"

    elif expected_format in ("docx", "xlsx", "pptx"):
      # Office formats are ZIP files
      if "zip" not in file_type and "microsoft" not in file_type and "office" not in file_type:
        return f"expected {expected_format.upper()} but file is '{file_type}'"
      # Try to open with appropriate library
      lib_map = {"docx": "docx", "xlsx": "openpyxl", "pptx": "pptx"}
      lib = lib_map.get(expected_format, "zipfile")
      if lib == "docx":
        script = f"import sys; from docx import Document; Document(sys.argv[1])"
      elif lib == "openpyxl":
        script = f"import sys; from openpyxl import load_workbook; load_workbook(sys.argv[1])"
      else:
        script = f"import sys, zipfile; zipfile.ZipFile(sys.argv[1]).testzip()"
      check = await self.session.exec(
          f"python3 -c {shlex.quote(script)} {quoted}",
          timeout_sec=30,
      )
      if check.get("exit_code") != 0:
        return f"{expected_format.upper()} is corrupt or unreadable"

    elif expected_format in ("ifc",):
      if "ifc" not in file_type and "iso" not in file_type and "text" not in file_type:
        return f"expected IFC but file is '{file_type}'"

    elif expected_format in ("dxf",):
      if "dxf" not in file_type and "autocad" not in file_type and "text" not in file_type:
        return f"expected DXF but file is '{file_type}'"

    elif expected_format in ("csv",):
      if "csv" not in file_type and "text" not in file_type and "ascii" not in file_type:
        return f"expected CSV but file is '{file_type}'"

    elif expected_format in ("png", "jpg", "jpeg", "gif", "webp"):
      if "image" not in file_type:
        return f"expected image but file is '{file_type}'"

    return None

  async def _validate_required_contents(self, full_path: str, expected_format: str | None, required_contents: str) -> str | None:
    """Validates that a file contains the required content keywords.

    Extracts meaningful keywords from the required_contents description and
    checks whether they appear in the file. Works for text-based formats
    (md, txt, csv, json, xml, py, etc.). For binary formats (pdf, docx,
    xlsx), extracts text via available tools when possible.

    Returns None if content check passes or cannot be performed,
    or an error message if required content is missing.
    """
    if not required_contents:
      return None

    # Extract keywords: split on common delimiters, filter stopwords and short tokens
    stopwords = {"must", "contain", "include", "the", "a", "an", "and", "or", "of", "to", "in", "for", "with", "be", "is", "are", "was", "were", "has", "have", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "this", "that", "these", "those", "it", "its", "as", "at", "by", "from", "on", "not", "but", "if", "then", "than", "so", "such", "into", "over", "after", "before", "between", "through", "during", "under", "above", "below", "up", "down", "out", "off", "again", "further", "once", "here", "there", "when", "where", "why", "how", "all", "each", "few", "more", "most", "other", "some", "only", "own", "same", "too", "very", "just", "about", "above", "below", "until", "while"}
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-\.]+", required_contents.lower())
    keywords = [w for w in words if len(w) >= 3 and w not in stopwords]
    if not keywords:
      return None  # No meaningful keywords to check

    fmt = (expected_format or "").lower()
    text_formats = {"md", "markdown", "txt", "text", "csv", "json", "xml", "yaml", "yml", "py", "js", "ts", "html", "css", "log"}

    if fmt in text_formats or not fmt:
      # Read file directly and search for keywords
      try:
        data = await self.session.read_file(full_path)
        text = data.decode("utf-8", errors="replace").lower()
      except Exception:
        # Fall back to bash cat
        result = await self.session.exec(f"cat {shlex.quote(full_path)} 2>/dev/null | head -c 200000", timeout_sec=15)
        text = result.get("output", "").lower()
      missing = [kw for kw in keywords if kw not in text]
      if missing:
        return f"missing required content: {', '.join(missing[:5])}"
      return None

    # For binary formats, try to extract text using appropriate tools
    quoted = shlex.quote(full_path)
    extract_cmd = None
    if fmt == "pdf":
      extract_cmd = f"python3 -c {shlex.quote('import sys; from pypdf import PdfReader; r=PdfReader(sys.argv[1]); print(chr(10).join((p.extract_text() or \"\") for p in r.pages))')} {quoted}"
    elif fmt == "docx":
      extract_cmd = f"python3 -c {shlex.quote('import sys; from docx import Document; d=Document(sys.argv[1]); print(chr(10).join(p.text for p in d.paragraphs))')} {quoted}"
    elif fmt == "xlsx":
      extract_cmd = f"python3 -c {shlex.quote('import sys; from openpyxl import load_workbook; wb=load_workbook(sys.argv[1], data_only=True); print(chr(10).join(str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value is not None))')} {quoted}"

    if extract_cmd:
      result = await self.session.exec(extract_cmd, timeout_sec=30)
      if result.get("exit_code") == 0:
        text = result.get("output", "").lower()
        missing = [kw for kw in keywords if kw not in text]
        if missing:
          return f"missing required content: {', '.join(missing[:5])}"
        return None

    # Cannot extract text from this format — note as limitation, not a failure
    return None

  async def verify_calc(self, expression: str) -> str:
    """Safely evaluates a mathematical expression using AST whitelist.

    Only allows: numeric constants, basic arithmetic (+, -, *, /, **, %),
    parentheses, and approved math functions (sqrt, abs, min, max, round,
    pow). Rejects imports, attribute access, function calls to unknown
    functions, and all other Python constructs.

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

    if len(expression) > MAX_EXPR_LEN:
      return f"Error: expression too long (max {MAX_EXPR_LEN} chars)"

    # Approved functions and constants
    ALLOWED_FUNCS = {
        "sqrt": math.sqrt,
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "pow": pow,
        "floor": math.floor,
        "ceil": math.ceil,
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


def _estimate_complexity(instruction: str) -> tuple[float, dict]:
  """Estimates task complexity from the instruction text.

  Uses weighted keyword analysis: specific engineering deliverable terms
  count more than generic words. Also detects structured deliverable
  lists and multiple file-format mentions.

  Returns (complexity_score_0_to_1, debug_info_dict).
  """
  instruction_lower = instruction.lower()
  instruction_len = len(instruction)

  # Weighted deliverable keywords: (keyword, weight)
  # Specific terms weight higher; generic words like "file"/"document" weight low.
  deliverable_keywords = [
      ("deliverable", 3.0), ("report", 2.0), ("memo", 2.0),
      ("spreadsheet", 2.5), ("workbook", 2.5), ("drawing", 2.5),
      ("calculation", 2.0), ("specification", 2.0), ("package", 1.5),
      ("model", 1.0), ("document", 0.5), ("file", 0.3),
  ]
  deliverable_score = 0.0
  for kw, weight in deliverable_keywords:
    count = instruction_lower.count(kw)
    if count > 0:
      # First occurrence gets full weight, subsequent ones get diminishing returns
      deliverable_score += weight * 1.0 + weight * 0.3 * min(count - 1, 2)

  # Count distinct file extensions mentioned (strong signal of multiple deliverables)
  extensions = set(re.findall(r"\.(pdf|docx|xlsx|csv|dxf|ifc|dwg|png|jpg|md|txt)\b", instruction_lower))
  extension_score = len(extensions) * 1.5

  # Detect structured lists (numbered items or bullet points suggest multiple deliverables)
  list_items = len(re.findall(r"^\s*(?:\d+[.)]|[-*•])\s+", instruction, re.MULTILINE))
  list_score = min(list_items, 5) * 0.8

  # Count disciplines mentioned (specific engineering terms)
  discipline_keywords = [
      "structural", "civil", "electrical", "mechanical",
      "beam", "foundation", "cable", "hvac", "pipe", "duct",
      "concrete", "steel", "soil", "hydraulic", "thermal",
  ]
  discipline_count = sum(1 for kw in discipline_keywords if kw in instruction_lower)
  discipline_score = min(discipline_count, 4) * 1.2

  # Complexity score: 0-1 scale
  length_score = min(instruction_len / 3000, 1.0) * 0.2
  complexity = min(1.0,
      length_score
      + min(deliverable_score / 10.0, 1.0) * 0.4
      + min(extension_score / 6.0, 1.0) * 0.2
      + min(list_score / 4.0, 1.0) * 0.1
      + min(discipline_score / 5.0, 1.0) * 0.1
  )
  debug = {
      "length": instruction_len,
      "deliverable_score": round(deliverable_score, 2),
      "extensions": sorted(extensions),
      "list_items": list_items,
      "discipline_count": discipline_count,
  }
  return complexity, debug


async def solve(session: taskbridge.Session) -> str:
  """Executes the planner, worker, and verifier loop for the session.

  Time budget:
  - Planner: uses first 10% of task time
  - Worker: wraps up when 25% of time remains
  - Verifier + fix rounds: use the remaining 25%
  """
  total = session.time_left()

  # Adaptive time budgeting based on task complexity.
  instruction = session.instruction
  complexity, debug = _estimate_complexity(instruction)

  # Adaptive shares based on complexity:
  # - Simple tasks: less planning (5%), more working time, standard check (20%)
  # - Complex tasks: more planning (15%), more verification (35%)
  plan_share = 0.05 + complexity * 0.10  # 5% to 15%
  check_share = 0.20 + complexity * 0.15  # 20% to 35%
  
  await session.log(f"Task complexity: {complexity:.2f} {debug}, plan_share={plan_share:.2f}, check_share={check_share:.2f}")
  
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
    direct_functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": {
                    k: v for k, v in (t.get("inputSchema") or {}).items()
                    if k != "$schema"
                } or {"type": "object", "properties": {}},
            },
        }
        for name, (_, t) in shared.mcp_tools.items()
    ]
    if (
        len(json.dumps(direct_functions)) <= DIRECT_MCP_CHARS
        and len(worker_tools) + len(direct_functions) <= MAX_TOOLS
    ):
      # Small catalog: expose directly
      planner_tools += direct_functions
      worker_tools += direct_functions
      verifier_tools += direct_functions
      mcp_section = MCP_DIRECT
    else:
      # Large catalog: use mcp_find/mcp_call
      planner_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]
      worker_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]
      verifier_tools += [MCP_FIND_TOOL, MCP_CALL_TOOL]

  # Phase 1: Planner (read-only)
  planner = RoleAgent(session, shared, planner_tools, PLANNER, read_only=True)
  await planner.setup(mcp_section)
  plan = await planner.run(until(1 - plan_share))
  await session.log(f"plan: {plan[:1000]}")

  # Phase 2: Worker (all tools)
  worker = RoleAgent(session, shared, worker_tools, WORKER)
  await worker.setup(mcp_section, extra_user=f"\n\n## Plan\n{plan}")
  summary = await worker.run(until(check_share), final=True)

  # Phase 3: Verifier + fix rounds
  verification_status = "NOT_VERIFIED"  # Track verification state
  for _ in range(MAX_FIX_ROUNDS):
    if not time_for(until(check_share / 2)):
      break
    verifier = RoleAgent(session, shared, verifier_tools, VERIFIER, read_only=True)
    checklist_summary = shared.get_deliverables_summary()
    review = f"## Task\n{session.instruction}\n\n## Plan\n{plan}\n\n## Deliverables Checklist\n{checklist_summary}\n\n## The engineer's summary\n{summary}"
    await verifier.setup(mcp_section, extra_user="\n\n" + review)
    verdict = await verifier.run(until(check_share / 2))
    await session.log(f"verifier: {verdict[:1000]}")
    # FAIL-CLOSED: only explicit "PASS" (any case, optional Markdown) means no gaps.
    # Empty, timed-out, or error verdicts are treated as gaps requiring fixes.
    normalized = verdict.strip("*_. \r\n\t").upper()
    is_pass = normalized == "PASS"
    if is_pass:
      verification_status = "VERIFIED"
      break
    if not time_for(WRAP_UP_SEC):
      verification_status = "NOT_VERIFIED_TIMEOUT"
      break
    # Empty or error verdict: treat as a gap so the worker gets another chance
    verification_status = "GAPS_FOUND"
    gap_text = verdict if verdict.strip() else "(verifier returned no verdict - please double-check all deliverables)"
    worker.messages.append({
        "role": "user",
        "content": f"A reviewer checked your files and found these gaps:\n{gap_text}\n\nFix them, then reply with your updated summary.",
    })
    summary = await worker.run(WRAP_UP_SEC, final=True) or summary

  # Append verification status to final message
  final = summary or session.final_message or "Task completed."
  status_labels = {
      "VERIFIED": "✅ VERIFIED: All deliverables passed independent review.",
      "GAPS_FOUND": "⚠️ GAPS FOUND: Verification identified issues that may need attention.",
      "NOT_VERIFIED_TIMEOUT": "⏱️ NOT VERIFIED: Time expired before verification could complete.",
      "NOT_VERIFIED": "❓ NOT VERIFIED: Verification was not completed.",
  }
  status_label = status_labels.get(verification_status, "")
  if status_label:
    final = f"{final}\n\n---\n{status_label}"
  return final


if __name__ == "__main__":
  taskbridge.run(solve)
