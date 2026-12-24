"""Tool-calling harness for PLE engineering tasks.

Upgraded from the minimal starter with:
- MCP tool support (mcp_find / mcp_call for on-demand tool discovery)
- edit_file tool for precise text replacements
- write_file with append support for large files
- Context compaction via model-based summarization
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
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "120000"))
KEEP_RECENT_RESULTS = 8
SUMMARY_KEEP_TURNS = 6

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools act inside it, and bash starts in {workdir}.{mcp}

How to work:
- Read the whole task, then look at the files it points to before choosing an approach.
- Work in small, verified steps. Compute numbers with code (python3) rather than by hand, and check units.
- When the task says how the result is checked (a time limit, a format, a test), check it that way yourself.
- Write each deliverable exactly where, under the name and in the format the task asks for. Write it early, then improve it.
- Produce office and binary formats (docx, xlsx, pdf, ...) with code and the libraries in the container, so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the path of each file) and the key results. That answer is graded together with your files."""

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


TOOLS = [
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
    self.messages = []
    self.mcp_tools: dict[str, MCPTool] = {}
    self.mcp_servers: dict[str, taskbridge.MCPClient] = {}
    self.prompt_tokens = 0

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and catalogs their tools.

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
        self.mcp_tools[name] = MCPTool(
            spec["name"], spec["url"], t["name"],
            t.get("description"), t.get("inputSchema"),
        )
      await self.session.log(
          f"MCP server {spec['name']}: {len(tools)} tools"
      )
    if not self.mcp_tools:
      return ""
    servers: dict[str, list[str]] = {}
    for name, mt in self.mcp_tools.items():
      servers.setdefault(mt.server_name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching query and formats their schemas."""
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, mt = item
      text = f"{name} {mt.description}".lower()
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
        f"{name}: {mt.description[:400]}\nparameters: {json.dumps(mt.schema)}"
        for name, mt in best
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

  async def call_mcp(self, tool_name: str, arguments: dict) -> str:
    """Calls an MCP tool and formats the result as text."""
    mt = self.mcp_tools.get(tool_name)
    if not mt:
      return f"error: no tool named {tool_name!r}; use mcp_find"
    client = self.mcp_servers[mt.server_name]
    result = await client.call_tool(mt.name, arguments)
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

  def unread(self) -> list[dict]:
    """Returns tool result messages appended after the last assistant turn."""
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history via truncation and summarization.

    First truncates older read tool outputs. If that is insufficient,
    summarizes older turns via a model call.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      True if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [(n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"]
    cuts = []
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if len(m["content"]) > 600 and id(m) not in unread:
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if not force or self.prompt_tokens <= COMPACT_AT_TOKENS:
        return True
    cut = len(self.messages) - SUMMARY_KEEP_TURNS
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:
      return bool(cuts)
    try:
      notes = await self.complete_messages(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          tool_choice="none",
      )
    except Exception as exc:
      await self.session.log(f"context: notes failed ({str(exc)[:200]})")
      return bool(cuts)
    text = notes.strip()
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

  async def complete_messages(self, messages, tool_choice="auto"):
    """Makes a model call with the given messages and returns text content."""
    left = self.session.time_left()
    reply = await client.chat.completions.create(
        model=MODEL,
        messages=marked(messages),
        tools=TOOLS if tool_choice == "auto" else None,
        tool_choice=tool_choice,
        reasoning_effort=EFFORT,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
    )
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await self.session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    return reply.choices[0].message.content or ""

  async def recover(self, exc, waits):
    """Handles a failed model call and returns whether to retry."""
    status = getattr(exc, "status_code", None)
    if status == 400 and CONTEXT_FULL.search(str(exc)):
      return await self.compact(force=True)
    wait = next(waits, None)
    if wait is None or not (status is None or status in (408, 409, 429) or status >= 500):
      return False
    left = self.session.time_left()
    if left is not None and left > WRAP_UP_SEC:
      wait = min(wait, left - WRAP_UP_SEC)
    await self.session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
    await asyncio.sleep(wait)
    return True

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete."""
    mcp_section = await self.connect_mcp()
    left = self.session.time_left()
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
      wrap_up = left is not None and left < WRAP_UP_SEC
      if wrap_up and self.messages[-1:] != [WRAP_UP]:
        self.messages.append(dict(WRAP_UP))
      try:
        reply = await asyncio.wait_for(
            client.chat.completions.create(
                model=MODEL,
                messages=marked(self.messages),
                tools=TOOLS,
                tool_choice="none" if wrap_up else "auto",
                reasoning_effort=EFFORT,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
            ),
            None if left is None or wrap_up else left - WRAP_UP_SEC,
        )
      except asyncio.TimeoutError:
        continue
      except openai.APIError as exc:
        if await self.recover(exc, waits):
          continue
        raise
      waits = iter(RETRY_WAITS)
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
      message, cut = (
          reply.choices[0].message,
          reply.choices[0].finish_reason == "length",
      )
      text = head + (message.content or "")
      if text:
        self.session.final_message = text
      turn = message.model_dump(exclude_none=True)
      if wrap_up or not message.tool_calls:
        if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
          return self.session.final_message
        nudges, head = nudges + 1, text
        if message.content:
          self.messages.append(turn)
        self.messages.append({
            "role": "user",
            "content": (
                "Your reply was cut off; continue where it stopped."
                if cut
                else "Continue the task, and finish with your summary."
            ),
        })
        continue
      nudges, head = 0, ""
      self.messages.append(turn)
      for call in turn["tool_calls"]:
        await self.session.log(
            f"{call['function']['name']} {call['function']['arguments'][:200]}"
        )
        try:
          args = json.loads(call["function"]["arguments"] or "{}")
          if not isinstance(args, dict):
            raise TypeError("not a JSON object")
          call["function"]["arguments"] = json.dumps(args, allow_nan=False)
        except (TypeError, ValueError) as exc:
          call["function"]["arguments"] = "{}"
          content = f"error: the arguments are not a JSON object ({exc}); send the call again"
          self.messages.append(
              {"role": "tool", "tool_call_id": call["id"], "content": content}
          )
          continue
        content = await self.run_tool(call["function"]["name"], args)
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": content}
        )
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(self.session.time_left() // 60)} minutes left]"
      if self.prompt_tokens > COMPACT_AT_TOKENS:
        await self.compact()


async def solve(session: taskbridge.Session) -> str:
  """Runs the Agent on session and returns the final answer."""
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
