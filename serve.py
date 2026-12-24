"""Tool-calling harness for PLE engineering tasks.

Features:
- Streaming model calls with deadline-aware cutoff
- MCP tool support: direct exposure for small catalogs, mcp_find/mcp_call for large
- edit_file tool for precise text replacements
- write_file with append support for large files
- Context compaction via model-based summarization
- Context window learning from API errors
- Binary file detection in read_file
- Improved system prompt with engineering workflow guidance
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import re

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
    "content": "Time is almost up. Stop and reply with your summary.",
}
RESULT_CHARS = 20_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# Patterns to extract context window and prompt size from error messages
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
# MCP tools: expose directly if catalog is small enough
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

client = openai.AsyncOpenAI(max_retries=0, timeout=900)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

How to work:
- Read the whole task, then look at the files you were given before choosing an approach.
- Work in small, verified steps. Compute numbers with code rather than by hand, and check units.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code, such as python3 and the libraries in the container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) and the key results. That answer is graded together with your files."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you continue without them: what the task requires, what you found in the files, every file you created or changed (with its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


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

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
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
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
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
    """Adds one streamed tool-call delta to the accumulated calls."""
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    args = (getattr(function, "arguments", None) or "") if function else ""

    key = self._by_index.get(index) if index is not None else None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if key is None:
      key = self._last if self._last is not None else len(self.calls)

    if key not in self.calls:
      self.calls[key] = {"id": call_id, "name": name, "arguments": args}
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
      call["arguments"] += args
    self._last = key

  def message(self):
    """Returns the accumulated message as a dict for conversation history."""
    msg = {"role": "assistant", "content": self.text or None}
    if self.calls:
      msg["tool_calls"] = [
          {
              "id": c["id"] or f"call_{k}",
              "type": "function",
              "function": {"name": c["name"], "arguments": c["arguments"]},
          }
          for k, c in sorted(self.calls.items())
      ]
    return {k: v for k, v in msg.items() if v is not None}


class MCPTool:
  """A discovered MCP tool from a task server."""

  def __init__(self, server_name, server_url, name, description, schema):
    self.server_name = server_name
    self.server_url = server_url
    self.name = name
    self.description = description or name
    self.schema = schema or {"type": "object", "properties": {}}
    self.full_name = f"{server_name}__{name}"


class Agent:
  """Manages the conversation, tool execution, MCP, and context compaction."""

  def __init__(self, session):
    self.session = session
    self.tools = list(BASE_TOOLS)
    self.messages = []
    self.mcp_tools: dict[str, tuple[taskbridge.MCPClient, dict]] = {}
    self.mcp_servers: dict[str, taskbridge.MCPClient] = {}
    self.prompt_tokens = 0
    self.context_window = None
    self.output_ceiling = MAX_OUTPUT_TOKENS
    self.max_output = MAX_OUTPUT_TOKENS
    self.finish_margin = WRAP_UP_SEC

  async def connect_mcp(self) -> str:
    """Connects to MCP servers. Exposes tools directly if catalog is small.

    Returns:
      The system-prompt section describing available MCP tools.
    """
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
    # Try direct exposure for small catalogs
    functions = [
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
        for name, (_, t) in self.mcp_tools.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    # Large catalog: use mcp_find/mcp_call
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (client, t) in self.mcp_tools.items():
      server_name = next(
          s for s, c in self.mcp_servers.items() if c is client
      )
      servers.setdefault(server_name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching query and formats their schemas."""
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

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
      cap = min(cap, max(1, int(left - self.finish_margin)))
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

  async def call_mcp(self, tool_name: str, arguments: dict) -> str:
    """Calls an MCP tool and formats the result as text."""
    if tool_name not in self.mcp_tools:
      return f"error: no tool named {tool_name!r}; use mcp_find"
    client, t = self.mcp_tools[tool_name]
    result = await client.call_tool(t["name"], arguments)
    parts = []
    content = result.get("content") if isinstance(result.get("content"), list) else []
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text

  async def run_tool(self, name: str, args: dict) -> str:
    """Dispatches a tool call by name and returns its clipped text output."""
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name = str(args.get("tool", ""))
        args = args.get("arguments") or {}
        if isinstance(args, str):
          args = json.loads(args)
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      if handler:
        return clip(await handler(**args))
      if name in self.mcp_tools:
        return clip(await self.call_mcp(name, args))
      return f"error: there is no tool named {name}"
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token."""
    return sum(len(json.dumps(m)) for m in self.messages) // 4

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from error message."""
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self):
    """Returns remaining output token capacity in the known context window."""
    if not self.context_window:
      return None
    return self.context_window - self.prompt_tokens - CONTEXT_MARGIN

  def output_limit(self) -> int:
    """Computes max output tokens to request, clamped to known room."""
    room = self.room()
    if room is None:
      return self.output_ceiling
    return max(MIN_OUTPUT, min(self.output_ceiling, room))

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction."""
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def unread(self) -> list[dict]:
    """Returns tool result messages appended after the last assistant turn."""
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history via truncation and summarization."""
    unread = {id(m) for m in self.unread()}
    results = [(n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"]
    cuts = []
    size = max(self.estimate_prompt_tokens(), self.prompt_tokens if force else 0)
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if not force or not self.context_window or self.prompt_tokens <= self.compact_at():
        return True
    cut = len(self.messages) - SUMMARY_KEEP_TURNS
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:
      return bool(cuts)
    try:
      notes = await self.stream_completion(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          tool_choice="none",
      )
    except Exception as exc:
      await self.session.log(f"context: notes failed ({str(exc)[:200]})")
      return bool(cuts)
    text = notes.text.strip()
    if not text:
      await self.session.log("context: the notes came back empty, so the turns are kept")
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

  async def stream_completion(self, messages, tool_choice="auto", reserve=None) -> Reply:
    """Streams a model completion and accumulates the response.

    Args:
      messages: Conversation messages
      tool_choice: 'auto' or 'none'
      reserve: Seconds before deadline to cut off (default: finish_margin)

    Returns:
      Accumulated Reply object
    """
    reserve = self.finish_margin if reserve is None else reserve
    left = self.session.time_left()
    self.max_output = self.output_limit()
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
          max_completion_tokens=self.max_output,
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

  async def recover(self, exc, waits) -> bool:
    """Handles a failed model call. Returns True if should retry."""
    status = getattr(exc, "status_code", None)
    error_str = str(exc)
    if status == 400 and CONTEXT_FULL.search(error_str):
      self.learn_context(error_str)
      return await self.compact(force=True)
    wait = next(waits, None)
    if wait is None or not (status is None or status in (408, 409, 429) or status >= 500):
      return False
    left = self.session.time_left()
    if left is not None and left > self.finish_margin:
      wait = min(wait, left - self.finish_margin)
    await self.session.log(f"model call failed ({error_str[:200]}); again in {wait:.0f} s")
    await asyncio.sleep(wait)
    return True

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up."""
    self.messages.append({
        "role": "user",
        "content": f"{why} Stop working now and answer with your final summary: what you delivered, where, and the key results.",
    })
    left = self.session.time_left()
    reserve = 0 if left is None else left - max(5, left // 6)
    try:
      reply = await self.stream_completion(
          self.messages, tool_choice="none", reserve=reserve
      )
      return reply.text or self.session.final_message
    except Exception:
      return self.session.final_message

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete."""
    mcp_section = await self.connect_mcp()
    left = self.session.time_left()
    self.finish_margin = (
        WRAP_UP_SEC if left is None else min(WRAP_UP_SEC, max(left, 0) / 4)
    )
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp_section,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": self.session.instruction},
    ]
    nudges, head, waits = 0, "", iter(RETRY_WAITS)
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      try:
        reply = await self.stream_completion(
            self.messages,
            tool_choice="none" if (left is not None and left < self.finish_margin) else "auto",
            reserve=self.finish_margin,
        )
      except (asyncio.TimeoutError, asyncio.CancelledError):
        return await self.finish("Time is almost up, and the model is not answering.")
      except openai.APIError as exc:
        if await self.recover(exc, waits):
          continue
        raise
      waits = iter(RETRY_WAITS)
      if reply.finish is None:
        # Stream ended without finish reason - retry
        continue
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
      if text:
        self.session.final_message = text
      if not reply.calls:
        if reply.text and reply.finish == "length":
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": f"Your reply was cut off at the {self.max_output}-token output limit. Continue where it stopped, and put long content in files with write_file rather than in a reply.",
          })
          continue
        if reply.text or nudges >= 2:
          return text or self.session.final_message
        nudges += 1
        self.messages.append({
            "role": "user",
            "content": "Continue the task; when it is done, answer with your summary of the deliverables.",
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += f" Your reply hit the {self.max_output}-token output limit; write large files in parts."
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"] or f"call_{len(self.messages)}", "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()


async def solve(session: taskbridge.Session) -> str:
  """Runs the Agent on session and returns the final answer."""
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
