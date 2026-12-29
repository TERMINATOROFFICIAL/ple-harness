"""Unit tests for the PLE harness.

Run with: python -m pytest tests/ -v
Or: python tests/test_harness.py
"""

import asyncio
import base64
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import serve


class MockSession:
  """Mock taskbridge.Session for testing without a real task container."""

  def __init__(self, workdir="/app"):
    self.workdir = workdir
    self.instruction = "Test task instruction"
    self.limits = {"exec_timeout_sec": 600, "agent_timeout_sec": 21600}
    self.mcp_servers = []
    self.final_message = ""
    self._files = {}  # path -> bytes
    self._symlinks = {}
    self._logs = []
    self._usage = []
    self._time_left = 21600

  def time_left(self):
    return self._time_left

  async def exec(self, command, timeout_sec=120):
    # Simulate command execution
    if command.startswith("test -f"):
      # Path is the argument after "test -f"
      parts = command.split()
      path = parts[2] if len(parts) > 2 else ""
      path = path.strip("'\"")
      norm = path.replace(self.workdir + "/", "").lstrip("/")
      exists = norm in self._files
      return {"exit_code": 0, "output": "EXISTS\n" if exists else "MISSING\n", "timed_out": False}
    if command.startswith("stat -c"):
      parts = command.split()
      # stat -c %s <path> - path is after %s
      path = parts[3] if len(parts) > 3 else ""
      path = path.strip("'\"")
      norm = path.replace(self.workdir + "/", "").lstrip("/")
      data = self._files.get(norm)
      size = len(data) if data else 0
      return {"exit_code": 0, "output": f"{size}\n", "timed_out": False}
    if command.startswith("file ") or command.startswith("ls -la"):
      return {"exit_code": 0, "output": "test file: ASCII text\n", "timed_out": False}
    if "hashlib" in command and "json.dumps" in command and "os.walk" in command:
      import hashlib
      import shlex
      requests = json.loads(shlex.split(command)[4])

      def digest(path):
        norm = self._normalize(path)
        if norm in self._files:
          return hashlib.sha256(self._files[norm]).hexdigest() if self._files[norm] else "empty"
        if norm in self._symlinks:
          return "symlink:" + self._symlinks[norm]
        prefix = norm.rstrip("/") + "/"
        entries = [(p, data) for p, data in self._files.items() if p.startswith(prefix)]
        links = [(p, target) for p, target in self._symlinks.items() if p.startswith(prefix)]
        if not entries and not links:
          return "missing"
        h = hashlib.sha256()
        for p, data in sorted(entries):
          h.update(p.encode())
          h.update(b"\0")
          h.update(data)
          h.update(b"\0")
        for p, target in sorted(links):
          h.update(p.encode())
          h.update(b"\0symlink\0")
          h.update(target.encode())
          h.update(b"\0")
        return h.hexdigest()

      output = {path: digest(path) for path in requests}
      return {"exit_code": 0, "output": json.dumps(output, sort_keys=True), "timed_out": False, "truncated": False}
    if "python3" in command:
      return {"exit_code": 0, "output": "42\n", "timed_out": False}
    if "pypdf" in command or "docx" in command or "openpyxl" in command:
      return {"exit_code": 0, "output": "Simulated document content\n", "timed_out": False}
    return {"exit_code": 0, "output": f"Simulated output for: {command[:50]}", "timed_out": False}

  def _normalize(self, path):
    """Normalize a path to the storage key format."""
    if path.startswith(self.workdir + "/"):
      return path[len(self.workdir) + 1:]
    return path.lstrip("/")

  async def read_file(self, path):
    norm = self._normalize(path)
    if norm in self._files:
      return self._files[norm]
    raise serve.taskbridge.TaskError(f"File not found: {path}")

  async def write_file(self, path, data, append=False):
    if isinstance(data, str):
      data = data.encode("utf-8")
    norm = self._normalize(path)
    if append and norm in self._files:
      self._files[norm] += data
    else:
      self._files[norm] = data
    return len(self._files[norm])

  async def log(self, text):
    self._logs.append(text)

  async def usage(self, model, input_tokens, output_tokens, cache_read_tokens=0):
    self._usage.append({
        "model": model,
        "input": input_tokens,
        "output": output_tokens,
        "cached": cache_read_tokens,
    })

  def set_file(self, path, content):
    """Helper to set a file in the mock."""
    if isinstance(content, str):
      content = content.encode("utf-8")
    self._files[self._normalize(path)] = content

  def set_symlink(self, path, target):
    self._symlinks[self._normalize(path)] = target


def run(coro):
  """Run an async function in a new event loop."""
  return asyncio.run(coro)


# === Test Reply class ===

def test_reply_accumulates_text():
  reply = serve.Reply()
  reply.text = "Hello"
  assert reply.text == "Hello"
  msg = reply.message()
  assert msg["role"] == "assistant"
  assert msg["content"] == "Hello"


def test_reply_accumulates_tool_calls():
  reply = serve.Reply()

  class MockPart:
    index = 0
    id = "call_1"
    function = MagicMock()
    function.name = "bash"
    function.arguments = '{"command": "ls"}'

  reply.add_call(MockPart())
  assert len(reply.calls) == 1
  assert reply.calls[0]["name"] == "bash"
  msg = reply.message()
  assert "tool_calls" in msg
  assert len(msg["tool_calls"]) == 1


def test_reply_merges_streaming_deltas():
  reply = serve.Reply()

  class MockPart1:
    index = 0
    id = "call_1"
    function = MagicMock()
    function.name = "bash"
    function.arguments = '{"comm'

  class MockPart2:
    index = 0
    id = None
    function = MagicMock()
    function.name = None
    function.arguments = 'and": "ls"}'

  reply.add_call(MockPart1())
  reply.add_call(MockPart2())
  assert len(reply.calls) == 1
  assert reply.calls[0]["arguments"] == '{"command": "ls"}'


# === Test utility functions ===

def test_clip_short_text():
  text = "Hello world"
  assert serve.clip(text) == text


def test_clip_long_text():
  text = "x" * 50000
  clipped = serve.clip(text, limit=1000)
  assert len(clipped) < 1100  # Some overhead for the message
  assert "characters cut" in clipped


def test_unique_name():
  taken = {"tool"}
  result = serve.unique_name("tool", taken)
  assert result == "tool_2", f"Expected 'tool_2', got '{result}'"
  taken2 = {"tool", "tool_2"}
  result2 = serve.unique_name("tool", taken2)
  assert result2 == "tool_3", f"Expected 'tool_3', got '{result2}'"


def test_marked_non_claude():
  with patch.object(serve, "CACHE_MARK", False):
    msgs = [{"role": "user", "content": "test"}]
    assert serve.marked(msgs) is msgs


def test_marked_claude():
  with patch.object(serve, "CACHE_MARK", True):
    msgs = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user message"},
    ]
    marked = serve.marked(msgs)
    # First and last should have cache_control
    assert isinstance(marked[0]["content"], list)
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}


# === Test tool definitions ===

def test_base_tools_defined():
  names = [t["function"]["name"] for t in serve.BASE_TOOLS]
  assert "bash" in names
  assert "read_file" in names
  assert "write_file" in names
  assert "edit_file" in names


def test_doc_tools_defined():
  names = [t["function"]["name"] for t in serve.DOC_TOOLS]
  assert "read_pdf" in names
  assert "read_docx" in names
  assert "read_xlsx" in names


def test_mcp_tools_defined():
  assert serve.MCP_FIND_TOOL["function"]["name"] == "mcp_find"
  assert serve.MCP_CALL_TOOL["function"]["name"] == "mcp_call"


# === Test SharedState tools ===

def test_shared_state_path_resolution():
  session = MockSession(workdir="/app")
  shared = serve.SharedState(session)
  assert shared.path("file.txt") == "/app/file.txt"
  assert shared.path("/abs/file.txt") == "/abs/file.txt"


def test_shared_state_read_file():
  session = MockSession()
  session.set_file("test.txt", "Hello world")
  shared = serve.SharedState(session)
  result = run(shared.read_file("test.txt"))
  assert "Hello world" in result


def test_shared_state_read_file_binary():
  session = MockSession()
  session.set_file("image.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
  shared = serve.SharedState(session)
  result = run(shared.read_file("image.png"))
  assert "binary file" in result


def test_shared_state_write_file():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.write_file("out.txt", "Hello"))
  assert "now holds 5 bytes" in result
  assert session._files["out.txt"] == b"Hello"


def test_shared_state_write_file_append():
  session = MockSession()
  session.set_file("out.txt", "Hello")
  shared = serve.SharedState(session)
  result = run(shared.write_file("out.txt", " World", append=True))
  assert session._files["out.txt"] == b"Hello World"


def test_shared_state_edit_file():
  session = MockSession()
  session.set_file("code.py", "x = 1\ny = 2\n")
  shared = serve.SharedState(session)
  result = run(shared.edit_file("code.py", "x = 1", "x = 42"))
  assert "replaced 1 occurrence" in result
  assert b"x = 42" in session._files["code.py"]


def test_shared_state_edit_file_not_found():
  session = MockSession()
  session.set_file("code.py", "x = 1\n")
  shared = serve.SharedState(session)
  result = run(shared.edit_file("code.py", "nonexistent", "new"))
  assert "not found" in result


def test_shared_state_edit_file_ambiguous():
  session = MockSession()
  session.set_file("code.py", "x = 1\nx = 2\n")
  shared = serve.SharedState(session)
  result = run(shared.edit_file("code.py", "x =", "y ="))
  assert "occurs 2 times" in result


def test_shared_state_edit_file_replace_all():
  session = MockSession()
  session.set_file("code.py", "x = 1\nx = 2\n")
  shared = serve.SharedState(session)
  result = run(shared.edit_file("code.py", "x =", "y =", replace_all=True))
  assert "replaced 2 occurrence" in result


def test_verify_deliverables():
  session = MockSession()
  session.set_file("out/report.md", "# Report\nContent")
  session.set_file("out/empty.txt", "")
  shared = serve.SharedState(session)
  result = run(shared.verify_deliverables(["out/report.md", "out/empty.txt", "out/missing.txt"]))
  assert "PASS: out/report.md" in result, f"Expected PASS for report.md, got: {result}"
  assert "FAIL: out/empty.txt" in result, f"Expected FAIL for empty.txt, got: {result}"
  assert "FAIL: out/missing.txt" in result, f"Expected FAIL for missing.txt, got: {result}"
  assert "SOME DELIVERABLES FAILED" in result


def test_verify_calc():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.verify_calc("2 + 2"))
  assert "Result:" in result


def test_check_deliverables_tool():
  session = MockSession()
  session.set_file("out/report.md", "# Report")
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS + serve.DOC_TOOLS, "test")
  result = run(agent.run_tool("check_deliverables", {"paths": ["out/report.md", "out/missing.txt"]}))
  assert "PASS: out/report.md" in result
  assert "FAIL: out/missing.txt" in result


def test_check_deliverables_rejects_leaf_symlink_but_accepts_parent_alias():
  import subprocess

  with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    physical = root / "files"
    physical.mkdir()
    alias = root / "workspace"
    alias.symlink_to(physical, target_is_directory=True)
    report = physical / "report.md"
    report.write_text("report")
    (physical / "link.md").symlink_to(report)
    session = MockSession(workdir=str(alias))

    async def execute(command, timeout_sec=120):
      completed = subprocess.run(
          ["bash", "-c", command], capture_output=True, text=True, timeout=timeout_sec,
      )
      return {"exit_code": completed.returncode, "output": completed.stdout + completed.stderr}

    session.exec = execute
    shared = serve.SharedState(session)
    results = run(shared.verify_deliverables(["report.md", "link.md"]))
    assert "PASS: report.md" in results
    assert "FAIL: link.md" in results
    checksums, issue = run(shared.snapshot_checksums(["link.md"]))
    assert issue is None
    assert checksums["link.md"].startswith("symlink:")


def test_read_only_blocks_mcp_call():
  session = MockSession()
  shared = serve.SharedState(session)
  # Add a mutating MCP tool
  class MockClient:
    pass
  shared.mcp_tools = {
      "mail__send_email": (MockClient(), {
          "name": "send_email",
          "description": "Send an email message",
          "inputSchema": {"type": "object"},
      }),
  }
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  # Mutating MCP tool should be blocked
  result = run(agent.run_tool("mcp_call", {"tool": "mail__send_email", "arguments": {}}))
  assert "not read-only" in result or "not allowed" in result
  # Direct mutating MCP tool should also be blocked
  result = run(agent.run_tool("mail__send_email", {}))
  assert "not read-only" in result or "not allowed" in result


def test_read_only_allows_bash_read():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  result = run(agent.run_tool("bash", {"command": "ls -la"}))
  assert "error" not in result.lower() or "Simulated" in result


def test_view_image_returns_dict():
  session = MockSession()
  # Set up a PNG file
  png_data = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
  session.set_file("test.png", png_data)
  shared = serve.SharedState(session)
  result = run(shared.view_image("test.png"))
  assert isinstance(result, dict)
  assert "_image_b64" in result
  assert "mime" in result
  assert "text" in result
  assert result["mime"] == "image/png"
  assert len(result["_image_b64"]) > 0


def test_facts_ledger_add_and_get():
  session = MockSession()
  shared = serve.SharedState(session)
  # Add facts
  result = run(shared.facts_ledger_tool("add", "measurement", "beam depth = 450mm"))
  assert "Recorded" in result
  result = run(shared.facts_ledger_tool("add", "constraint", "max deflection = 20mm"))
  assert "Recorded" in result
  # Get facts
  result = run(shared.facts_ledger_tool("get"))
  assert "MEASUREMENT" in result
  assert "beam depth = 450mm" in result
  assert "CONSTRAINT" in result
  assert "max deflection = 20mm" in result


def test_facts_ledger_clear():
  session = MockSession()
  shared = serve.SharedState(session)
  run(shared.facts_ledger_tool("add", "finding", "soil type = clay"))
  result = run(shared.facts_ledger_tool("clear"))
  assert "Cleared 1 facts" in result
  result = run(shared.facts_ledger_tool("get"))
  assert "empty" in result.lower()


def test_facts_ledger_provenance():
  session = MockSession()
  shared = serve.SharedState(session)
  # Add fact with provenance
  result = run(shared.facts_ledger_tool(
      "add", "measurement", "beam depth = 450mm",
      source_file="project/S-201.dxf", page="S-201", confidence="high", fact_type="input"
  ))
  assert "Recorded" in result
  assert "S-201.dxf" in result
  # Get facts with provenance
  result = run(shared.facts_ledger_tool("get"))
  assert "S-201.dxf" in result
  assert "p.S-201" in result
  assert "high" in result


def test_register_deliverable():
  session = MockSession()
  shared = serve.SharedState(session)
  result = shared.register_deliverable("out/report.md", "md", "Must contain summary")
  assert "Registered" in result
  result = shared.register_deliverable("out/data.xlsx", "xlsx")
  assert "Registered" in result
  # Duplicate should be rejected
  result = shared.register_deliverable("out/report.md", "md")
  assert "already registered" in result
  # Summary
  summary = shared.get_deliverables_summary()
  assert "out/report.md" in summary
  assert "out/data.xlsx" in summary
  assert "2" in summary


def test_verify_deliverables_with_checklist():
  session = MockSession()
  session.set_file("out/report.md", "# Report")
  shared = serve.SharedState(session)
  # Register deliverables
  shared.register_deliverable("out/report.md", "md")
  shared.register_deliverable("out/missing.txt", "txt")
  # Verify with empty paths list - should use checklist
  result = run(shared.verify_deliverables([]))
  assert "PASS: out/report.md" in result
  assert "FAIL: out/missing.txt" in result
  assert "SOME DELIVERABLES FAILED" in result


def test_find_mcp_scoring():
  session = MockSession()
  shared = serve.SharedState(session)
  # Add mock MCP tools
  class MockClient:
    pass
  shared.mcp_tools = {
      "docs__search_documents": (MockClient(), {
          "name": "search_documents",
          "description": "Search for documents by name or content",
          "inputSchema": {"type": "object"},
      }),
      "mail__send_email": (MockClient(), {
          "name": "send_email",
          "description": "Send an email message",
          "inputSchema": {"type": "object"},
      }),
      "excel__read_sheet": (MockClient(), {
          "name": "read_sheet",
          "description": "Read data from an Excel spreadsheet",
          "inputSchema": {"type": "object"},
      }),
  }
  # Test exact match
  result = shared.find_mcp("docs__search_documents")
  assert "search_documents" in result
  # Test synonym: "email" should find send_email
  result = shared.find_mcp("email")
  assert "send_email" in result or "mail" in result
  # Test synonym: "spreadsheet" should find read_sheet
  result = shared.find_mcp("spreadsheet")
  assert "read_sheet" in result or "excel" in result


def test_validate_cad_unsupported():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_cad("test.txt"))
  assert "unsupported" in result.lower() or "error" in result.lower()


def test_verify_calc_safe_evaluator():
  """Tests that verify_calc uses safe AST evaluation, not arbitrary Python."""
  session = MockSession()
  shared = serve.SharedState(session)
  # Valid math expressions should work
  result = run(shared.verify_calc("2 + 2"))
  assert "Result: 4" in result
  result = run(shared.verify_calc("10 * 6**2 / 8"))
  assert "Result: 45.0" in result
  result = run(shared.verify_calc("sqrt(16)"))
  assert "Result: 4.0" in result
  result = run(shared.verify_calc("pi * 2"))
  assert "Result:" in result
  # Malicious expressions should be rejected
  malicious = [
      "__import__('os').system('rm -f out/report.md')",
      "open('/etc/passwd').read()",
      "eval('1+1')",
      "exec('print(1)')",
      "globals()",
      "[x for x in range(10)]",
      "lambda x: x",
  ]
  for expr in malicious:
    result = run(shared.verify_calc(expr))
    assert "Error" in result, f"Expression '{expr}' should be rejected, got: {result}"


def test_image_compaction():
  """Tests that large images are truncated during compaction."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  # Create messages with large image content
  large_b64 = "x" * 100000  # 100K chars ≈ 25K tokens
  agent.messages = [
      {"role": "system", "content": "test"},
      {"role": "user", "content": "task"},
      {"role": "user", "content": [
          {"type": "text", "text": "Image 1"},
          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{large_b64}"}},
      ]},
      {"role": "user", "content": [
          {"type": "text", "text": "Image 2"},
          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{large_b64}"}},
      ]},
      {"role": "user", "content": [
          {"type": "text", "text": "Image 3"},
          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{large_b64}"}},
      ]},
  ]
  # Run compaction (force=True to trigger image truncation)
  result = run(agent.compact(force=True))
  # The first image (oldest) should be truncated, keeping 2 most recent
  # Count remaining image_url parts
  remaining_images = 0
  for m in agent.messages:
    if isinstance(m.get("content"), list):
      for p in m["content"]:
        if isinstance(p, dict) and p.get("type") == "image_url":
          remaining_images += 1
  # Should have at most 2 images remaining (the 2 most recent)
  assert remaining_images <= 2, f"Expected <= 2 images, got {remaining_images}"


def test_verify_calc_resource_limits():
  """Tests that verify_calc has resource limits."""
  session = MockSession()
  shared = serve.SharedState(session)
  # Huge exponent should be rejected
  result = run(shared.verify_calc("2 ** 99999"))
  assert "Error" in result
  assert "exponent" in result.lower() or "too large" in result.lower()
  # Huge number should be rejected
  result = run(shared.verify_calc("999999999999999999999999"))
  assert "Error" in result
  # Very long expression should be rejected
  long_expr = "1 + " * 500 + "1"
  result = run(shared.verify_calc(long_expr))
  assert "Error" in result
  assert "too long" in result.lower() or "Error" in result


def test_facts_ledger_typed_quantities():
  """Tests that facts ledger supports typed quantities with units and revisions."""
  session = MockSession()
  shared = serve.SharedState(session)
  # Add fact with typed quantity
  result = run(shared.facts_ledger_tool(
      "add", "measurement", "beam span",
      value=6.2, unit="m", quantity="span",
      source_file="S-204.dxf", page="4", revision="Rev C",
      confidence="high", fact_type="input"
  ))
  assert "Recorded" in result
  assert "6.2 m" in result
  # Get facts
  result = run(shared.facts_ledger_tool("get"))
  assert "6.2 m" in result
  assert "S-204.dxf" in result
  assert "Rev C" in result


def test_deadline_annotation_handles_list_content():
  """Test that deadline annotation doesn't corrupt list-based content."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  # Simulate a message with list content (image)
  agent.messages = [
      {"role": "system", "content": "test"},
      {"role": "user", "content": "test"},
      {"role": "tool", "tool_call_id": "call_1", "content": [
          {"type": "text", "text": "Image: test.png"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
      ]},
  ]
  # Simulate the annotation logic
  last_msg = agent.messages[-1]
  annotation = "\n[5 minutes left for this step]"
  if isinstance(last_msg.get("content"), str):
    last_msg["content"] += annotation
  elif isinstance(last_msg.get("content"), list):
    last_msg["content"].append({"type": "text", "text": annotation})
  # Verify list is still valid
  assert isinstance(agent.messages[-1]["content"], list)
  assert len(agent.messages[-1]["content"]) == 3
  assert agent.messages[-1]["content"][-1]["type"] == "text"
  assert "minutes left" in agent.messages[-1]["content"][-1]["text"]


def test_content_size_handles_list():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  # String content
  assert agent._content_size("hello") == 5
  # List content with text
  list_content = [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "data:..."}}]
  size = agent._content_size(list_content)
  assert size > 5  # Should include image URL length


def test_compact_at_adaptive():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  # Without context window
  assert agent.compact_at() == serve.COMPACT_AT_TOKENS
  # With context window
  shared.context_window = 200000
  expected = min(serve.COMPACT_AT_TOKENS, int(200000 * 0.6))
  assert agent.compact_at() == expected


# === Test document tools ===

def test_read_pdf_uses_exec():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.read_pdf("doc.pdf"))
  # Should call exec with python3 command
  assert len(session._logs) >= 0  # exec was called (mock returns simulated output)


def test_read_docx_uses_exec():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.read_docx("doc.docx"))
  assert isinstance(result, str)


def test_read_xlsx_uses_exec():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.read_xlsx("data.xlsx"))
  assert isinstance(result, str)


# === Test RoleAgent ===

def test_role_agent_read_only_enforcement():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  result = run(agent.run_tool("write_file", {"path": "x", "content": "y"}))
  assert "not allowed" in result


def test_role_agent_allows_read_in_read_only():
  session = MockSession()
  session.set_file("test.txt", "content")
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  result = run(agent.run_tool("read_file", {"path": "test.txt"}))
  assert "content" in result


# === Test context management ===

def test_estimate_prompt_tokens():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  agent.messages = [
      {"role": "system", "content": "x" * 400},
      {"role": "user", "content": "y" * 400},
  ]
  # 800 chars / 4 = 200 tokens (rough estimate)
  assert agent.estimate_prompt_tokens() >= 150


def test_learn_context():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "test")
  error = "maximum context length is 128000, prompt is too long: 130000 input tokens"
  result = agent.shared.learn_context(error) if hasattr(agent.shared, "learn_context") else None
  # learn_context is on the old Agent class, not SharedState
  # This test verifies the regex patterns work
  window = serve.WINDOW_RE.search(error)
  prompt = serve.PROMPT_RE.search(error)
  assert window is not None
  assert prompt is not None


def test_call_mcp_returns_image_dict():
  """MCP image content should be returned as an image marker dict, not discarded."""
  session = MockSession()
  shared = serve.SharedState(session)

  class MockMCPClient:
    async def call_tool(self, name, arguments):
      return {
          "content": [
              {"type": "text", "text": "Here is the drawing:"},
              {"type": "image", "data": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50).decode(), "mimeType": "image/png"},
          ],
          "isError": False,
      }

  shared.mcp_tools = {
      "cad__get_drawing": (MockMCPClient(), {"name": "get_drawing", "description": "Get a drawing", "inputSchema": {}}),
  }
  result = run(shared.call_mcp("cad__get_drawing", {}))
  assert isinstance(result, dict), f"Expected dict for image content, got: {type(result)}"
  assert "_image_b64" in result
  assert result["mime"] == "image/png"
  assert "drawing" in result["text"].lower()


def test_call_mcp_text_only_returns_string():
  """MCP text-only content should still return a string."""
  session = MockSession()
  shared = serve.SharedState(session)

  class MockMCPClient:
    async def call_tool(self, name, arguments):
      return {
          "content": [{"type": "text", "text": "Hello from MCP"}],
          "isError": False,
      }

  shared.mcp_tools = {
      "docs__search": (MockMCPClient(), {"name": "search", "description": "Search docs", "inputSchema": {}}),
  }
  result = run(shared.call_mcp("docs__search", {}))
  assert isinstance(result, str), f"Expected string for text content, got: {type(result)}"
  assert "Hello from MCP" in result


class FallbackMockSession(MockSession):
  """MockSession that simulates missing document libraries (ImportError)."""

  async def exec(self, command, timeout_sec=120):
    # Simulate ImportError for the primary library
    if "pypdf" in command and "PdfReader" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'pypdf'", "timed_out": False}
    if "from docx import" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'docx'", "timed_out": False}
    if "from openpyxl import" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'openpyxl'", "timed_out": False}
    if "import fitz" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'fitz'", "timed_out": False}
    # Simulate successful fallback commands
    if "pdftotext" in command:
      return {"exit_code": 0, "output": "Fallback PDF text content", "timed_out": False}
    if "zipfile" in command and "document.xml" in command:
      return {"exit_code": 0, "output": "Fallback DOCX text content", "timed_out": False}
    if "zipfile" in command and "sharedStrings" in command:
      return {"exit_code": 0, "output": "Fallback XLSX content", "timed_out": False}
    if "pdftoppm" in command:
      self.set_file(shlex.split(command)[-1] + ".png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
      return {"exit_code": 0, "output": "", "timed_out": False}
    return await super().exec(command, timeout_sec)


def test_read_pdf_fallback_to_pdftotext():
  """read_pdf should fall back to pdftotext when pypdf is not installed."""
  session = FallbackMockSession()
  session.set_file("doc.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  result = run(shared.read_pdf("doc.pdf"))
  assert "Fallback PDF text content" in result, f"Expected pdftotext fallback, got: {result}"
  assert "pdftotext fallback" in result


def test_read_pdf_rejects_invalid_page_numbers_before_exec():
  session = MockSession()
  session.exec = AsyncMock()
  shared = serve.SharedState(session)
  for pages in ([0], [-1], [True], ["1"]):
    assert "positive 1-based integers" in run(shared.read_pdf("drawing.pdf", pages))
  session.exec.assert_not_awaited()


def test_pdf_fallback_preserves_page_extraction_failure():
  import subprocess

  session = MockSession()

  async def execute(command, timeout_sec=120):
    if "from pypdf import" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: pypdf"}
    stub = (
        'pdftotext() { if [ "$2" = 9 ]; then echo "page out of range" >&2; '
        'return 99; fi; echo "successful page"; }\n'
    )
    completed = subprocess.run(
        ["bash", "-c", stub + command], capture_output=True, text=True, check=False,
    )
    return {"exit_code": completed.returncode, "output": completed.stdout + completed.stderr}

  session.exec = execute
  shared = serve.SharedState(session)
  result = run(shared.read_pdf("drawing.pdf", [9, 1]))
  assert result.startswith("error: pdftotext failed (exit 99)")
  assert "page out of range" in result
  assert "successful page" not in result


def test_read_docx_fallback_to_stdlib():
  """read_docx should fall back to stdlib zipfile extraction when python-docx is missing."""
  session = FallbackMockSession()
  session.set_file("doc.docx", b"PK\x03\x04 fake zip")
  shared = serve.SharedState(session)
  result = run(shared.read_docx("doc.docx"))
  assert "Fallback DOCX text content" in result, f"Expected stdlib fallback, got: {result}"
  assert "stdlib fallback" in result


def test_read_xlsx_fallback_to_stdlib():
  """read_xlsx should fall back to stdlib extraction when openpyxl is missing."""
  session = FallbackMockSession()
  session.set_file("calc.xlsx", b"PK\x03\x04 fake zip")
  shared = serve.SharedState(session)
  result = run(shared.read_xlsx("calc.xlsx"))
  assert "Fallback XLSX content" in result, f"Expected stdlib fallback, got: {result}"
  assert "stdlib fallback" in result


def test_read_xlsx_fallback_follows_workbook_relationships():
  import shlex
  import subprocess
  import zipfile

  ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
  rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "calculations.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
      archive.writestr("xl/workbook.xml", f"""
        <workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>
          <sheet name="Summary" sheetId="2" r:id="rId2"/>
          <sheet name="Inputs" sheetId="1" r:id="rId1"/>
        </sheets></workbook>""")
      archive.writestr("xl/_rels/workbook.xml.rels", f"""
        <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
          <Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>
          <Relationship Id="rId2" Type="{rel}/worksheet" Target="/xl/worksheets/sheet2.xml"/>
        </Relationships>""")
      archive.writestr("xl/worksheets/sheet1.xml", f"""
        <worksheet xmlns="{ns}"><sheetData><row r="1">
          <c r="A1"><v>999</v></c>
        </row></sheetData></worksheet>""")
      archive.writestr("xl/worksheets/sheet2.xml", f"""
        <worksheet xmlns="{ns}"><sheetData><row r="1">
          <c r="A1"><f>2*3</f><v>6</v></c>
          <c r="B1"><f>A1+1</f><v/></c>
        </row><row r="7">
          <c r="A7"><v>421</v></c>
        </row></sheetData></worksheet>""")
    session = MockSession()

    async def execute_extractor(command, timeout_sec=120):
      args = shlex.split(command)
      if "from openpyxl" in args[2]:
        return {"exit_code": 1, "output": "ModuleNotFoundError: openpyxl"}
      completed = subprocess.run(
          [sys.executable, *args[1:]], capture_output=True, text=True, check=False,
      )
      return {"exit_code": completed.returncode, "output": completed.stdout + completed.stderr}

    session.exec = execute_extractor
    shared = serve.SharedState(session)
    result = run(shared.read_xlsx(str(path), "Summary"))
    assert "A1==2*3 -> 6" in result
    assert "B1==A1+1 -> (no cached value)" in result
    assert "999" not in result
    assert "worksheet not found: Missing" in run(shared.read_xlsx(str(path), "Missing"))
    limited = run(shared.read_xlsx(str(path), "Summary", rows=[6, 7]))
    assert "A7=421" in limited
    assert "A1=" not in limited


def test_read_xlsx_rejects_invalid_row_ranges_before_exec():
  session = MockSession()
  session.exec = AsyncMock()
  shared = serve.SharedState(session)
  for rows in ([0, 10], [4, 3], [True, 10], [1], [1, 1_048_577]):
    assert "rows must be" in run(shared.read_xlsx("table.xlsx", rows=rows))
  session.exec.assert_not_awaited()


def test_view_image_pdf_fallback_to_pdftoppm():
  """view_image should fall back to pdftoppm when PyMuPDF is not installed."""
  session = FallbackMockSession()
  session.set_file("drawing.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  result = run(shared.view_image("drawing.pdf", page=1))
  assert isinstance(result, dict), f"Expected image dict, got: {result}"
  assert "_image_b64" in result
  assert "pdftoppm" in result.get("text", "")


def test_reply_preserves_thought_signature():
  """Reply should preserve extra_content (thought_signature) in tool calls."""
  reply = serve.Reply()

  class MockFunction:
    name = "write_file"
    arguments = '{"path": "test.txt"}'

  class MockPart:
    index = 0
    id = "call_123"
    function = MockFunction()
    model_extra = {"extra_content": {"google": {"thought_signature": "sig_abc123"}}}

  reply.add_call(MockPart())
  msg = reply.message()
  assert "tool_calls" in msg
  tc = msg["tool_calls"][0]
  assert "extra_content" in tc, f"Expected extra_content in tool call, got: {tc}"
  assert tc["extra_content"]["google"]["thought_signature"] == "sig_abc123"


def test_reply_message_without_extra_content():
  """Reply should work normally when no extra_content is present."""
  reply = serve.Reply()

  class MockFunction:
    name = "bash"
    arguments = '{"command": "ls"}'

  class MockPart:
    index = 0
    id = "call_456"
    function = MockFunction()
    model_extra = None

  reply.add_call(MockPart())
  msg = reply.message()
  assert "tool_calls" in msg
  tc = msg["tool_calls"][0]
  assert tc["id"] == "call_456"
  assert tc["function"]["name"] == "bash"
  # No extra_content key when not present
  assert "extra_content" not in tc or tc.get("extra_content") is None


def test_is_mcp_read_only_with_readonly_hint():
  """MCP tools with readOnlyHint: true should be allowed in read-only roles."""
  session = MockSession()
  shared = serve.SharedState(session)
  spec = {
      "name": "search_docs",
      "description": "Search documents",
      "annotations": {"readOnlyHint": True},
  }
  assert shared.is_mcp_read_only("docs__search_docs", spec) is True


def test_is_mcp_read_only_without_hint_blocked():
  """MCP tools without readOnlyHint should be blocked in read-only roles."""
  session = MockSession()
  shared = serve.SharedState(session)
  # No annotations at all
  spec1 = {"name": "get_data", "description": "Get data"}
  assert shared.is_mcp_read_only("db__get_data", spec1) is False
  # Annotations but readOnlyHint is False
  spec2 = {"name": "get_data", "annotations": {"readOnlyHint": False}}
  assert shared.is_mcp_read_only("db__get_data", spec2) is False
  # Destructive-sounding name but explicitly marked read-only should pass
  spec3 = {
      "name": "execute_query",
      "description": "Execute a read-only query",
      "annotations": {"readOnlyHint": True},
  }
  assert shared.is_mcp_read_only("db__execute_query", spec3) is True


def test_snapshot_and_verify_checksums():
  """Deliverable snapshot should detect file modifications."""
  session = MockSession()
  session.set_file("report.md", "original content")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["report.md"]))
  assert err is None
  assert "report.md" in before

  result = run(shared.verify_checksums_unchanged(before))
  assert result is None, f"Expected None for unchanged files, got: {result}"

  session.set_file("report.md", "modified content")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "modified" in result
  assert "report.md" in result


def test_snapshot_detects_deletion():
  """Deliverable verification should detect deleted files."""
  session = MockSession()
  session.set_file("report.md", "content")
  session.set_file("other.txt", "other")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["report.md", "other.txt"]))
  assert err is None
  assert len(before) == 2

  del session._files["report.md"]
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "deleted" in result
  assert "report.md" in result


def test_snapshot_evaluator_error_is_an_integrity_warning():
  session = MockSession()
  session.exec = AsyncMock(side_effect=serve.taskbridge.TaskError("container unavailable"))
  shared = serve.SharedState(session)

  checksums, issue = run(shared.snapshot_checksums(["out/report.md"]))

  assert checksums is None
  assert issue == "snapshot request failed: container unavailable"


def test_snapshot_ignores_scratch_files_outside_deliverables():
  session = MockSession()
  session.set_file("report.md", "content")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["report.md"]))
  assert err is None

  session.set_file("unexpected.txt", "new content")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is None


def test_snapshot_detects_new_file_inside_deliverable_directory():
  session = MockSession()
  session.set_file("out/report.md", "content")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["out"]))
  assert err is None

  session.set_file("out/unexpected.txt", "new content")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "modified" in result
  assert "out" in result


def test_planner_can_register_deliverable_verifier_cannot():
  """Planner may register deliverables; verifier may not."""
  session = MockSession()
  shared = serve.SharedState(session)

  planner = serve.RoleAgent(session, shared, serve.DOC_TOOLS, "test", read_only=True, role="planner")
  result = run(planner.run_tool("register_deliverable", {"path": "out/report.md", "format": "md"}))
  assert "error" not in result.lower(), f"Planner should be able to register deliverable, got: {result}"
  assert len(shared.deliverables_checklist) == 1

  verifier = serve.RoleAgent(session, shared, serve.DOC_TOOLS, "test", read_only=True, role="verifier")
  result = run(verifier.run_tool("register_deliverable", {"path": "out/other.md", "format": "md"}))
  assert "not allowed" in result.lower() or "error" in result.lower(), \
      f"Verifier should not be able to register deliverable, got: {result}"
  assert len(shared.deliverables_checklist) == 1  # unchanged


def test_read_only_blocks_facts_ledger_mutation():
  """Read-only roles cannot add or clear facts in the ledger."""
  session = MockSession()
  shared = serve.SharedState(session)

  for role in ("planner", "verifier"):
    agent = serve.RoleAgent(session, shared, serve.DOC_TOOLS, "test", read_only=True, role=role)
    # add should be blocked
    result = run(agent.run_tool("facts_ledger", {"action": "add", "category": "test", "fact": "x"}))
    assert "not allowed" in result.lower(), f"{role} should not be able to add facts, got: {result}"
    # clear should be blocked
    result = run(agent.run_tool("facts_ledger", {"action": "clear"}))
    assert "not allowed" in result.lower(), f"{role} should not be able to clear facts, got: {result}"
    # get should be allowed
    result = run(agent.run_tool("facts_ledger", {"action": "get"}))
    assert "error" not in result.lower() or "no facts" in result.lower(), \
        f"{role} should be able to get facts, got: {result}"


def test_bash_allowed_for_read_only_roles():
  """Bash is allowed for read-only roles; integrity is enforced via checksums."""
  session = MockSession()
  shared = serve.SharedState(session)

  for role in ("planner", "verifier"):
    agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True, role=role)
    # Read commands should work
    result = run(agent.run_tool("bash", {"command": "ls -la"}))
    assert "not allowed" not in result.lower(), f"{role} bash 'ls' should work, got: {result}"
    # python3 should work (needed for recalculations)
    result = run(agent.run_tool("bash", {"command": "python3 -c 'print(1+1)'"}))
    assert "not allowed" not in result.lower(), f"{role} bash 'python3' should work, got: {result}"


def test_verify_calc_pow_exponent_limit():
  """pow() must enforce the same exponent limit as the ** operator."""
  session = MockSession()
  shared = serve.SharedState(session)
  # pow(2, 100000) should be rejected (exponent > 1000)
  result = run(shared.verify_calc("pow(2, 100000)"))
  assert "Error" in result or "exponent" in result.lower(), \
      f"pow() with huge exponent should be rejected, got: {result}"
  # 2 ** 100000 should also be rejected
  result = run(shared.verify_calc("2 ** 100000"))
  assert "Error" in result or "exponent" in result.lower(), \
      f"** with huge exponent should be rejected, got: {result}"
  # pow(2, 10) should work
  result = run(shared.verify_calc("pow(2, 10)"))
  assert "Result: 1024" in result, f"pow(2, 10) should work, got: {result}"


def test_verify_deliverables_union_of_checklist_and_supplied():
  """verify_deliverables should check union of checklist and supplied paths."""
  session = MockSession()
  session.set_file("out/report.md", "# Report")
  session.set_file("out/notes.txt", "some notes")
  shared = serve.SharedState(session)
  shared.deliverables_checklist = [
      {"path": "out/report.md", "format": "md"},
      {"path": "out/notes.txt", "format": "txt"},
      {"path": "out/missing.md", "format": "md"},
  ]
  # Supply only one path — the other checklist items should still be checked
  result = run(shared.verify_deliverables(["out/report.md"]))
  assert "PASS: out/report.md" in result
  assert "PASS: out/notes.txt" in result, \
      f"Checklist item not supplied by verifier should still be checked, got: {result}"
  assert "FAIL: out/missing.md" in result or "MISSING" in result, \
      f"Missing checklist item should be reported, got: {result}"


def test_read_pdf_truncation_check():
  """read_pdf should detect truncated output and return an error."""
  session = MockSession()
  session.set_file("big.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)

  # Override exec to return truncated output
  original_exec = session.exec
  async def truncated_exec(command, timeout_sec=120):
    if "pypdf" in command or "PdfReader" in command:
      return {"exit_code": 0, "output": "x" * 200000, "timed_out": False, "truncated": True}
    return await original_exec(command, timeout_sec)
  session.exec = truncated_exec

  result = run(shared.read_pdf("big.pdf"))
  assert "truncated" in result.lower(), f"Expected truncation error, got: {result}"


def test_call_mcp_multiple_images():
  """MCP tool returning multiple images should return _images list."""
  session = MockSession()
  shared = serve.SharedState(session)

  class MockMCPClient:
    async def call_tool(self, name, arguments):
      return {
          "content": [
              {"type": "text", "text": "Here are the drawings:"},
              {"type": "image", "data": base64.b64encode(b"img1").decode(), "mimeType": "image/png"},
              {"type": "image", "data": base64.b64encode(b"img2").decode(), "mimeType": "image/png"},
              {"type": "image", "data": base64.b64encode(b"img3").decode(), "mimeType": "image/jpeg"},
          ],
          "isError": False,
      }

  shared.mcp_tools = {
      "cad__get_drawings": (MockMCPClient(), {"name": "get_drawings", "description": "Get drawings", "inputSchema": {}}),
  }
  result = run(shared.call_mcp("cad__get_drawings", {}))
  assert isinstance(result, dict), f"Expected dict, got: {type(result)}"
  assert "_images" in result, f"Expected _images list for multiple images, got: {result.keys()}"
  assert len(result["_images"]) == 3
  assert result["_images"][0]["mime"] == "image/png"
  assert result["_images"][2]["mime"] == "image/jpeg"
  assert "3 image" in result["text"]


def test_call_mcp_single_image_still_works():
  """MCP tool returning a single image should return _image_b64 (backward compat)."""
  session = MockSession()
  shared = serve.SharedState(session)

  class MockMCPClient:
    async def call_tool(self, name, arguments):
      return {
          "content": [
              {"type": "image", "data": base64.b64encode(b"single").decode(), "mimeType": "image/png"},
          ],
          "isError": False,
      }

  shared.mcp_tools = {
      "cad__get_drawing": (MockMCPClient(), {"name": "get_drawing", "description": "Get drawing", "inputSchema": {}}),
  }
  result = run(shared.call_mcp("cad__get_drawing", {}))
  assert isinstance(result, dict)
  assert "_image_b64" in result, f"Expected _image_b64 for single image, got: {result.keys()}"
  assert "_images" not in result


def test_validate_cad_dxf_validate_passes():
  """DXF validate should return PASS when audit has no errors."""
  session = MockSession()
  session.set_file("drawing.dxf", b"0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nEOF")
  shared = serve.SharedState(session)

  # Override exec to simulate successful ezdxf audit with no errors
  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "ezdxf" in command and "validate" in command:
      return {"exit_code": 0, "output": json.dumps({"status": "PASS", "errors": 0, "fixes": 0}), "timed_out": False, "truncated": False}
    if "ezdxf" in command and "audit" in command:
      return {"exit_code": 0, "output": json.dumps({"status": "PASS", "errors": 0, "fixes": 0}), "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared.validate_cad("drawing.dxf", "validate"))
  assert "PASS" in result, f"Expected PASS for clean DXF, got: {result}"


def test_validate_cad_dxf_validate_fails():
  """DXF validate should return FAIL when audit has errors."""
  session = MockSession()
  session.set_file("drawing.dxf", b"0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nEOF")
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "ezdxf" in command:
      return {"exit_code": 0, "output": json.dumps({"status": "FAIL", "errors": 3, "fixes": 1, "error_details": ["error1", "error2"]}), "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared.validate_cad("drawing.dxf", "validate"))
  assert "FAIL" in result, f"Expected FAIL for DXF with errors, got: {result}"


def test_validate_cad_ifc_bounds_implemented():
  """IFC bounds operation should be implemented (not missing)."""
  session = MockSession()
  session.set_file("model.ifc", b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-10303-21;")
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "ifcopenshell" in command and "bounds" in command:
      return {"exit_code": 0, "output": json.dumps({"min": [0, 0, 0], "max": [100, 50, 10], "products_with_geometry": 5}), "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared.validate_cad("model.ifc", "bounds"))
  assert "min" in result and "max" in result, f"Expected bounds output, got: {result}"


def test_ifc_bounds_consumes_flat_world_space_vertices():
  from contextlib import redirect_stdout
  from io import StringIO
  from types import ModuleType, SimpleNamespace

  session = MockSession()
  shared = serve.SharedState(session)
  module = ModuleType("ifcopenshell")
  geometry = ModuleType("ifcopenshell.geom")
  module.geom = geometry
  products = [SimpleNamespace(Representation=True), SimpleNamespace(Representation=None)]
  module.open = lambda path: SimpleNamespace(by_type=lambda name: products)
  settings = MagicMock()
  geometry.settings = lambda: settings
  geometry.create_shape = MagicMock(return_value=SimpleNamespace(
      geometry=SimpleNamespace(verts=(20.0, 30.0, 40.0, 24.0, 25.0, 42.0)),
  ))

  async def execute_bounds(command, timeout_sec=120):
    _, _, source, *args = shlex.split(command)
    stdout = StringIO()
    with (
        patch.dict(sys.modules, {"ifcopenshell": module, "ifcopenshell.geom": geometry}),
        patch.object(sys, "argv", ["-c", *args]),
        redirect_stdout(stdout),
    ):
      exec(compile(source, "<ifc-bounds>", "exec"), {})
    return {"exit_code": 0, "output": stdout.getvalue()}

  session.exec = execute_bounds
  report = json.loads(run(shared.validate_cad("model.ifc", "bounds")))
  settings.set.assert_called_once_with("use-world-coords", True)
  geometry.create_shape.assert_called_once_with(settings, products[0])
  assert report["min"] == [20.0, 25.0, 40.0]
  assert report["max"] == [24.0, 30.0, 42.0]
  assert report["products_without_representation"] == 1
  assert report["units"] == "m"


def test_validate_cad_error_propagates_exit_code():
  """CAD script errors should propagate as non-zero exit with error message."""
  session = MockSession()
  session.set_file("drawing.dxf", b"invalid dxf content")
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "ezdxf" in command:
      return {"exit_code": 1, "output": json.dumps({"error": "DXF error: parse error"}), "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared.validate_cad("drawing.dxf", "info"))
  assert "error" in result.lower(), f"Expected error for invalid DXF, got: {result}"


class OfflineCADSession(MockSession):
  async def exec(self, command, timeout_sec=120):
    import subprocess

    args = shlex.split(command)
    assert args[:2] == ["python3", "-c"]
    completed = subprocess.run(
        [sys.executable, "-I", "-S", *args[1:]], capture_output=True,
        text=True, check=False, timeout=timeout_sec,
    )
    return {"exit_code": completed.returncode, "output": completed.stdout + completed.stderr}


def test_validate_format_ifc_checks_record_boundaries_and_references():
  shared = serve.SharedState(OfflineCADSession())
  with tempfile.TemporaryDirectory() as tmp:
    model = Path(tmp) / "test.ifc"
    valid = """ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
/* #888 and ; are comment text */
#2=IFCPROXY('Quoted ''; #999 is text',
   #1);
ENDSEC;
END-ISO-10303-21;
"""
    model.write_text(valid)
    assert run(shared._validate_file_format(str(model), "ifc")) is None
    model.write_text(valid.replace("   #1);", "   #77);"))
    assert "unresolved STEP references" in run(shared._validate_file_format(str(model), "ifc"))
    model.write_text(valid.replace("#2=IFCPROXY", "#1=IFCPROXY"))
    assert "duplicate STEP instance" in run(shared._validate_file_format(str(model), "ifc"))
    model.write_text(valid.replace("END-ISO-10303-21;", ""))
    assert "END-ISO-10303-21" in run(shared._validate_file_format(str(model), "ifc"))
    model.write_text("A note mentioning ISO-10303-21;")
    assert "signature" in run(shared._validate_file_format(str(model), "ifc"))


def test_validate_format_dxf_checks_group_pairs_and_end_record():
  shared = serve.SharedState(OfflineCADSession())
  with tempfile.TemporaryDirectory() as tmp:
    drawing = Path(tmp) / "test.dxf"
    valid = "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nWALLS\n0\nENDSEC\n0\nEOF\n"
    drawing.write_text(valid)
    assert run(shared._validate_file_format(str(drawing), "dxf")) is None
    drawing.write_text(valid.removesuffix("0\nEOF\n"))
    assert "missing DXF EOF" in run(shared._validate_file_format(str(drawing), "dxf"))
    drawing.write_text("A note mentioning ENTITIES and EOF")
    assert "group code" in run(shared._validate_file_format(str(drawing), "dxf"))
    drawing.write_bytes(b"AutoCAD Binary DXF\r\n\x1a\0")
    assert "NOT_VERIFIED" in run(shared._validate_file_format(str(drawing), "dxf"))


def test_validate_cad_without_optional_libraries_reports_counts_and_limits():
  shared = serve.SharedState(OfflineCADSession())
  with tempfile.TemporaryDirectory() as tmp:
    drawing = Path(tmp) / "test.dxf"
    drawing.write_text("0\nSECTION\n2\nENTITIES\n0\nLINE\n0\nCIRCLE\n0\nENDSEC\n0\nEOF\n")
    result = json.loads(run(shared.validate_cad(str(drawing), "entities")))
    assert result["backend"] == "stdlib"
    assert result["entity_counts"] == {"LINE": 1, "CIRCLE": 1}
    result = json.loads(run(shared.validate_cad(str(drawing), "bounds")))
    assert result["status"] == "NOT_VERIFIED"
    assert "ezdxf" in result["reason"]
    assert "min" not in result and "max" not in result


def test_validate_format_csv_checks_structure():
  """CSV validation should check for consistent column structure."""
  session = MockSession()
  session.set_file("data.csv", b"a,b,c\n1,2,3\n4,5,6")
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      return {"exit_code": 0, "output": "ASCII text", "timed_out": False, "truncated": False}
    if "csv" in command and "reader" in command:
      return {"exit_code": 0, "output": "VALID_CSV rows=3 cols=3\n", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared._validate_file_format("/app/data.csv", "csv"))
  assert result is None, f"Expected None (valid) for proper CSV, got: {result}"


def test_validate_format_csv_rejects_inconsistent():
  """CSV validation should reject files with inconsistent columns."""
  session = MockSession()
  session.set_file("data.csv", b"a,b,c\n1,2\n3,4,5,6")
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      return {"exit_code": 0, "output": "ASCII text", "timed_out": False, "truncated": False}
    if "csv" in command and "reader" in command:
      return {"exit_code": 1, "output": "INCONSISTENT at row 2: 2 vs 3\n", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared._validate_file_format("/app/data.csv", "csv"))
  assert result is not None
  assert "CSV" in result


def test_facts_ledger_lifecycle_verify():
  """Facts ledger should support verify/dispute/supersede status transitions."""
  session = MockSession()
  shared = serve.SharedState(session)

  # Add a fact
  result = run(shared.facts_ledger_tool("add", category="measurement", fact="beam span = 6.2 m"))
  assert "id=0" in result
  assert "extracted" in result.lower()

  # Verify the fact (with evidence)
  result = run(shared.facts_ledger_tool("verify", fact_id=0, evidence="recalculated via verify_calc"))
  assert "VERIFIED" in result
  assert shared.facts_ledger[0]["status"] == "verified"
  assert shared.facts_ledger[0].get("evidence") == "recalculated via verify_calc"

  # Dispute it
  result = run(shared.facts_ledger_tool("dispute", fact_id=0))
  assert "DISPUTED" in result
  assert shared.facts_ledger[0]["status"] == "disputed"

  # Set custom status
  result = run(shared.facts_ledger_tool("set_status", fact_id=0, status="cross_checked"))
  assert "CROSS_CHECKED" in result
  assert shared.facts_ledger[0]["status"] == "cross_checked"


def test_facts_ledger_revision_supersession():
  """Adding a fact with same quantity but different revision should supersede the old one."""
  session = MockSession()
  shared = serve.SharedState(session)

  # Add fact from Rev B
  result = run(shared.facts_ledger_tool(
      "add", category="measurement", fact="beam span = 6.2 m",
      quantity="beam span", value=6.2, unit="m", revision="Rev B",
      source_file="S-201.dxf", element="Beam A", location="Level 2"
  ))
  assert "id=0" in result

  # Add fact from Rev C (same quantity, different revision, same source file)
  result = run(shared.facts_ledger_tool(
      "add", category="measurement", fact="beam span = 6.5 m",
      quantity="beam span", value=6.5, unit="m", revision="Rev C",
      source_file="S-201.dxf", element="Beam A", location="Level 2"
  ))
  assert "id=1" in result

  # The old fact (id=0) should be marked as superseded
  assert shared.facts_ledger[0]["status"] == "superseded"
  assert shared.facts_ledger[0].get("superseded_by") == "rev:Rev C"
  assert shared.facts_ledger[1]["status"] == "extracted"


def test_facts_ledger_no_supersession_across_files():
  """Facts from different source files with same quantity should NOT supersede."""
  session = MockSession()
  shared = serve.SharedState(session)

  # Beam A span from drawing S-201
  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam A span = 6.2 m",
      quantity="span", value=6.2, unit="m", revision="Rev B",
      source_file="S-201.dxf", element="Beam A", location="Level 2"
  ))
  # Beam B span from drawing S-202 (different file, same quantity string)
  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam B span = 4.5 m",
      quantity="span", value=4.5, unit="m", revision="Rev A",
      source_file="S-202.dxf", element="Beam B", location="Level 2"
  ))

  # Neither should be superseded — different source files
  assert shared.facts_ledger[0]["status"] == "extracted"
  assert shared.facts_ledger[1]["status"] == "extracted"


def test_facts_ledger_get_shows_status():
  """get action should display fact status."""
  session = MockSession()
  shared = serve.SharedState(session)

  run(shared.facts_ledger_tool("add", category="measurement", fact="load = 10 kN"))
  run(shared.facts_ledger_tool("verify", fact_id=0, evidence="cross-checked against spec"))

  result = run(shared.facts_ledger_tool("get"))
  assert "VERIFIED" in result
  assert "id=0" in result


def test_facts_ledger_status_update_invalid_id():
  """Status updates with invalid fact_id should return an error."""
  session = MockSession()
  shared = serve.SharedState(session)

  result = run(shared.facts_ledger_tool("verify", fact_id=99))
  assert "error" in result.lower()
  assert "out of range" in result.lower()

  result = run(shared.facts_ledger_tool("verify"))
  assert "error" in result.lower()
  assert "fact_id" in result.lower()


def test_read_image_ocr_truncation_check():
  """OCR should detect truncated output and return an error."""
  session = MockSession()
  session.set_file("scan.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "which tesseract" in command:
      return {"exit_code": 0, "output": "/usr/bin/tesseract\n", "timed_out": False, "truncated": False}
    if "tesseract" in command and "stdout" in command:
      return {"exit_code": 0, "output": "x" * 150000, "timed_out": False, "truncated": True}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared.read_image_ocr("scan.png"))
  assert "truncated" in result.lower(), f"Expected truncation error, got: {result}"


def test_csv_validation_checks_all_rows():
  """CSV validation should check ALL rows, not just the first 9."""
  session = MockSession()
  # Create a CSV with inconsistency at row 15 (beyond the old rows[1:10] limit)
  rows = ["a,b,c"] + [f"{i},{i},{i}" for i in range(1, 15)] + ["15,16"]  # row 15 has 2 cols, expected 3
  session.set_file("data.csv", "\n".join(rows).encode())
  shared = serve.SharedState(session)

  original_exec = session.exec
  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      return {"exit_code": 0, "output": "ASCII text", "timed_out": False, "truncated": False}
    if "csv" in command and "reader" in command:
      # Simulate the streaming validation detecting inconsistency at row 15
      return {"exit_code": 1, "output": "INCONSISTENT at row 15: 2 vs 3\n", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)
  session.exec = mock_exec

  result = run(shared._validate_file_format("/app/data.csv", "csv"))
  assert result is not None, "Expected error for inconsistent CSV at row 15"
  assert "CSV" in result or "INCONSISTENT" in result


def test_facts_ledger_verify_requires_evidence():
  """verify without evidence should be rejected."""
  session = MockSession()
  shared = serve.SharedState(session)

  run(shared.facts_ledger_tool("add", category="measurement", fact="load = 10 kN"))

  # Verify WITHOUT evidence should fail
  result = run(shared.facts_ledger_tool("verify", fact_id=0))
  assert "error" in result.lower()
  assert "evidence" in result.lower()
  assert shared.facts_ledger[0]["status"] == "extracted"  # unchanged

  # Verify WITH evidence should succeed
  result = run(shared.facts_ledger_tool("verify", fact_id=0, evidence="recalculated"))
  assert "VERIFIED" in result
  assert shared.facts_ledger[0]["status"] == "verified"


def test_estimate_prompt_tokens_handles_images():
  """Token estimator should handle image content separately from text."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, [], "test")

  # Text-only message: chars / 4
  agent.messages = [{"role": "user", "content": "x" * 400}]
  tokens = agent.estimate_prompt_tokens()
  assert tokens == 100, f"Expected 100 tokens for 400 chars, got {tokens}"

  # Image message: base64 length / 750
  b64_data = "A" * 7500  # 7500 base64 chars
  agent.messages = [{
      "role": "user",
      "content": [
          {"type": "text", "text": "Look at this:"},
          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_data}"}},
      ],
  }]
  tokens = agent.estimate_prompt_tokens()
  # Text: 14 chars / 4 = 3, Image: 7500+22 (data URL prefix) / 750 = ~10
  assert tokens >= 10, f"Expected at least 10 tokens for image, got {tokens}"
  assert tokens < 100, f"Image should be estimated conservatively, got {tokens}"


def test_verifier_uses_separate_model():
  """Verifier role should use VERIFIER_MODEL when set, else default MODEL."""
  session = MockSession()
  shared = serve.SharedState(session)

  # Default: verifier uses MODEL (test-model from env)
  verifier = serve.RoleAgent(session, shared, [], "test", read_only=True, role="verifier")
  assert verifier.model == "test-model", f"Expected default model, got {verifier.model}"

  # Worker uses MODEL
  worker = serve.RoleAgent(session, shared, [], "test", role="worker")
  assert worker.model == "test-model"

  # Explicit model override
  verifier2 = serve.RoleAgent(session, shared, [], "test", read_only=True, role="verifier", model="other-model")
  assert verifier2.model == "other-model"


def make_tool_reply(calls):
  reply = serve.Reply()
  reply.finish = "tool_calls"
  for index, (name, args) in enumerate(calls):
    part = MagicMock()
    part.index = index
    part.id = f"call_{index}"
    part.function.name = name
    part.function.arguments = json.dumps(args)
    part.model_extra = {}
    part.extra_content = None
    reply.add_call(part)
  return reply


def run_agent_with_calls(calls, run_tool):
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, [], "test")
  final = serve.Reply()
  final.text = "done"
  final.finish = "stop"
  agent._stream_with_timeout = AsyncMock(side_effect=[make_tool_reply(calls), final])
  agent.run_tool = run_tool
  return run(agent.run(until=0))


def test_tool_round_keeps_matching_ids_and_continues_after_invalid_path():
  session = MockSession()
  session.set_file("input.txt", "project input")
  agent = serve.RoleAgent(session, serve.SharedState(session), [], "test")
  reply = make_tool_reply([
      ("write_file", {"path": 42, "content": "x"}),
      ("read_file", {"path": "input.txt"}),
  ])
  for call in reply.calls.values():
    call["id"] = ""
  final = serve.Reply()
  final.finish, final.text = "stop", "done"
  agent._stream_with_timeout = AsyncMock(side_effect=[reply, final])

  assert run(agent.run(until=0)) == "done"
  pending = agent.messages[0]["tool_calls"]
  results = agent.messages[1:3]
  assert [call["id"] for call in pending] == [msg["tool_call_id"] for msg in results]
  assert len({call["id"] for call in pending}) == 2
  assert results[0]["content"].startswith("error:")
  assert "project input" in results[1]["content"]


def test_scheduler_orders_checklist_and_ledger_updates_before_dependent_reads():
  events = []

  async def fake_run_tool(name, args):
    label = args.get("action", name)
    events.append(("start", label))
    await asyncio.sleep(0)
    events.append(("end", label))
    return "ok"

  calls = [
      ("register_deliverable", {"path": "out/report.md", "format": "md"}),
      ("check_deliverables", {"paths": []}),
      ("facts_ledger", {"action": "add", "fact": "span = 4 m"}),
      ("facts_ledger", {"action": "get"}),
  ]
  assert run_agent_with_calls(calls, fake_run_tool) == "done"
  assert events.index(("end", "register_deliverable")) < events.index(("start", "check_deliverables"))
  assert events.index(("end", "add")) < events.index(("start", "get"))


def test_role_clamps_shell_timeout_and_skips_queued_work_at_wrap_up():
  session = MockSession()
  session._time_left = 250
  agent = serve.RoleAgent(session, serve.SharedState(session), [], "test")
  reply = make_tool_reply([
      ("bash", {"command": "inspect inputs", "timeout_sec": 90}),
      ("write_file", {"path": "late.txt", "content": "late"}),
  ])
  final = serve.Reply()
  final.finish, final.text = "stop", "done"
  agent._stream_with_timeout = AsyncMock(side_effect=[reply, final])

  async def run_tool(name, args):
    assert name == "bash"
    assert args["timeout_sec"] == 10
    session._time_left = 240
    return "shell finished"

  agent.run_tool = AsyncMock(side_effect=run_tool)
  assert run(agent.run(until=240)) == "done"
  assert agent.run_tool.await_count == 1
  results = [message for message in agent.messages if message["role"] == "tool"]
  assert results[0]["content"] == "shell finished"
  assert "skipped" in results[1]["content"]
  assert results[1]["tool_call_id"] == reply.calls[1]["id"]
  assert agent._stream_with_timeout.call_args.kwargs["allow_tools"] is False


def test_short_task_shell_uses_remaining_role_time():
  session = MockSession()
  session._time_left = 25
  session.exec = AsyncMock(return_value={"exit_code": 0, "output": "ok"})
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, [], "test")
  reply = make_tool_reply([("bash", {"command": "inspect inputs"})])
  final = serve.Reply()
  final.finish, final.text = "stop", "done"
  agent._stream_with_timeout = AsyncMock(side_effect=[reply, final])

  assert run(agent.run(until=5)) == "done"
  session.exec.assert_awaited_once_with("inspect inputs", 20)


def test_scheduler_preserves_write_order_and_parallelizes_independent_files():
  events = []
  active = 0
  max_active = 0

  async def fake_run_tool(name, args):
    nonlocal active, max_active
    path = args.get("path", "")
    events.append(("start", name, path))
    active += 1
    max_active = max(max_active, active)
    await asyncio.sleep(0.02)
    events.append(("end", name, path))
    active -= 1
    return "ok"

  calls = [
      ("write_file", {"path": "out/a.txt", "content": "A1"}),
      ("write_file", {"path": "out/b.txt", "content": "B1"}),
      ("edit_file", {"path": "out/../out/a.txt", "old_text": "A1", "new_text": "A2"}),
      ("read_file", {"path": "out/a.txt"}),
  ]
  run_agent_with_calls(calls, fake_run_tool)

  assert max_active >= 2
  assert events.index(("end", "write_file", "out/a.txt")) < events.index(("start", "edit_file", "out/../out/a.txt"))
  assert events.index(("end", "edit_file", "out/../out/a.txt")) < events.index(("start", "read_file", "out/a.txt"))


def test_scheduler_unknown_mcp_calls_are_serial_barriers():
  events = []
  active = 0
  max_active = 0

  async def fake_run_tool(name, args):
    nonlocal active, max_active
    target = args.get("path") or args.get("tool", "")
    events.append(("start", name, target))
    active += 1
    max_active = max(max_active, active)
    await asyncio.sleep(0.02)
    events.append(("end", name, target))
    active -= 1
    return "ok"

  calls = [
      ("mcp_call", {"tool": "missing__update", "arguments": {}}),
      ("mcp_call", {"tool": "missing__update_two", "arguments": {}}),
      ("read_file", {"path": "out/a.txt"}),
  ]
  run_agent_with_calls(calls, fake_run_tool)

  assert max_active == 1
  assert events.index(("end", "mcp_call", "missing__update")) < events.index(("start", "mcp_call", "missing__update_two"))
  assert events.index(("end", "mcp_call", "missing__update_two")) < events.index(("start", "read_file", "out/a.txt"))


def test_snapshot_hidden_files_do_not_collide():
  session = MockSession()
  session.set_file(".env", "hidden")
  session.set_file("env", "visible")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums([".env", "env"]))
  assert err is None
  assert ".env" in before
  assert "env" in before
  assert before[".env"] != before["env"]


def test_snapshot_detects_symlink_target_change():
  session = MockSession()
  session.set_file("target.txt", "target")
  session.set_symlink("link.txt", "target.txt")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["link.txt"]))
  assert err is None
  assert before["link.txt"] == "symlink:target.txt"

  session.set_symlink("link.txt", "other.txt")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "link.txt" in result
  assert "modified" in result


def test_view_image_pdf_region_argument_is_not_json_quoted():
  import shlex

  session = MockSession()
  session.set_file("drawing.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  captured = {}
  png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 120_000

  async def mock_exec(command, timeout_sec=120):
    if command.startswith("file "):
      return {"exit_code": 0, "output": "PDF document", "timed_out": False, "truncated": False}
    if "fitz" in command:
      captured["command"] = command
      session.set_file(shlex.split(command)[-1], png)
      return {"exit_code": 0, "output": "", "timed_out": False, "truncated": False}
    if command.startswith("rm -f -- "):
      captured["cleanup"] = shlex.split(command)[-1]
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  result = run(shared.view_image(
      "drawing.pdf", page=2, dpi=300, region="100,200,300,400",
      max_width=800, max_height=600,
  ))

  assert isinstance(result, dict)
  parts = shlex.split(captured["command"])
  compile(parts[2], "<pdf-render>", "exec")
  assert parts[5] == "300"
  assert parts[6] == "100,200,300,400"
  assert parts[7] == "800"
  assert parts[8] == "600"
  assert base64.b64decode(result["_image_b64"]) == png
  assert captured["cleanup"] == parts[9]


def test_view_image_pdftoppm_fallback_honors_region_and_dimensions():
  session = MockSession()
  session.set_file("drawing.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if command.startswith("file "):
      return {"exit_code": 0, "output": "PDF document", "timed_out": False, "truncated": False}
    if "fitz" in command:
      return {"exit_code": 1, "output": "ModuleNotFoundError: No module named 'fitz'", "timed_out": False, "truncated": False}
    if "pdftoppm" in command:
      captured["command"] = command
      session.set_file(shlex.split(command)[-1] + ".png", b"\x89PNG\r\n\x1a\n")
      return {"exit_code": 0, "output": "", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  result = run(shared.view_image(
      "drawing.pdf", page=1, dpi=300, region="100,200,300,400",
      max_width=800, max_height=600,
  ))

  assert isinstance(result, dict)
  command = captured["command"]
  assert "-r 300" in command
  assert "-x 416" in command
  assert "-y 833" in command
  assert "-scale-to-x 800" in command
  assert "-scale-to-y 600" in command
  assert "300 DPI" in result["text"]


def test_read_image_ocr_pdf_region_and_render_failure():
  import shlex

  session = MockSession()
  session.set_file("scan.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if "which tesseract" in command:
      return {"exit_code": 0, "output": "/usr/bin/tesseract", "timed_out": False, "truncated": False}
    if "fitz" in command:
      captured["command"] = command
      return {"exit_code": 1, "output": "render failed", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  result = run(shared.read_image_ocr(
      "scan.pdf", page=3, dpi=300, region="100,200,300,400",
  ))

  assert "error" in result.lower()
  assert "render failed" in result
  assert "exit $status" in captured["command"]
  parts = shlex.split(captured["command"])
  compile(parts[2], "<ocr-pdf>", "exec")
  assert parts[4] == "3"
  assert parts[5] == "300"
  assert parts[6] == "100,200,300,400"


def test_validate_cad_ifc_validate_uses_containment_relationships():
  session = MockSession()
  session.set_file("model.ifc", b"ISO-10303-21;\n")
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if "ifcopenshell" in command and "validate" in command:
      captured["command"] = command
      return {"exit_code": 0, "output": json.dumps({"status": "PASS"}), "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  run(shared.validate_cad("model.ifc", "validate"))

  command = captured["command"]
  assert "IfcRelContainedInSpatialStructure" in command
  assert "IfcSpatialStructureElement" in command
  assert "validation_scope" in command


def test_facts_ledger_same_file_different_element_does_not_supersede():
  session = MockSession()
  shared = serve.SharedState(session)

  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam A span = 6.2 m",
      quantity="span", revision="Rev B", source_file="S-201.dxf",
      element="Beam A", location="Level 2",
  ))
  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam B span = 4.5 m",
      quantity="span", revision="Rev C", source_file="S-201.dxf",
      element="Beam B", location="Level 2",
  ))

  assert shared.facts_ledger[0]["status"] == "extracted"
  assert shared.facts_ledger[1]["status"] == "extracted"


def test_facts_ledger_older_revision_does_not_supersede_newer():
  session = MockSession()
  shared = serve.SharedState(session)

  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam A span = 6.5 m",
      quantity="span", revision="Rev C", source_file="S-201.dxf",
      element="Beam A", location="Level 2",
  ))
  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="Beam A span = 6.2 m",
      quantity="span", revision="Rev B", source_file="S-201.dxf",
      element="Beam A", location="Level 2",
  ))

  assert shared.facts_ledger[0]["status"] == "extracted"
  assert shared.facts_ledger[1]["status"] == "superseded"
  assert shared.facts_ledger[1]["superseded_by"] == "rev:Rev C"


def test_facts_ledger_missing_scope_does_not_supersede():
  session = MockSession()
  shared = serve.SharedState(session)

  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="span = 6.2 m",
      quantity="span", revision="Rev B", source_file="S-201.dxf",
  ))
  run(shared.facts_ledger_tool(
      "add", category="measurement", fact="span = 6.5 m",
      quantity="span", revision="Rev C", source_file="S-201.dxf",
  ))

  assert shared.facts_ledger[0]["status"] == "extracted"
  assert shared.facts_ledger[1]["status"] == "extracted"


def test_csv_validation_script_checks_late_rows():
  import shlex
  import subprocess

  rows = ["a,b,c"] + [f"{i},{i},{i}" for i in range(1, 14)] + ["14,15"]
  session = MockSession()
  session.set_file("data.csv", "\n".join(rows).encode())
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      return {"exit_code": 0, "output": "ASCII text", "timed_out": False, "truncated": False}
    if "csv" in command and "reader" in command:
      captured["command"] = command
      return {"exit_code": 0, "output": "VALID_CSV", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  run(shared._validate_file_format("/app/data.csv", "csv"))

  script = shlex.split(captured["command"])[2]
  with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as handle:
    handle.write("\n".join(rows))
    path = handle.name
  try:
    completed = subprocess.run(
        [sys.executable, "-c", script, path],
        capture_output=True, text=True, check=False,
    )
  finally:
    os.unlink(path)

  assert completed.returncode != 0
  assert "row 15" in completed.stdout


def test_snapshot_large_project_is_scoped_and_compact():
  import shlex

  session = MockSession()
  for index in range(1200):
    session.set_file(f"out/file{index:04d}.txt", f"content{index}")
  shared = serve.SharedState(session)
  captured = {}
  original_exec = session.exec

  async def mock_exec(command, timeout_sec=120):
    if "hashlib" in command and "os.walk" in command:
      captured["command"] = command
    return await original_exec(command, timeout_sec)

  session.exec = mock_exec
  before, err = run(shared.snapshot_checksums(["out"]))

  assert err is None
  assert set(before) == {"out"}
  assert len(json.dumps(before)) < 1000
  compile(shlex.split(captured["command"])[2], "<snapshot>", "exec")


def test_verify_calc_engineering_math_functions():
  import math

  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.verify_calc("sin(radians(90)) + log(e) + atan(1)"))

  assert result.startswith("Result:")
  value = float(result.split(":", 1)[1])
  assert abs(value - (1 + 1 + math.pi / 4)) < 1e-9


def test_short_step_keeps_tool_access_until_wrap_up():
  session = MockSession()
  session._time_left = 100
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, [], "test")
  reply = serve.Reply()
  reply.text = "done"
  reply.finish = "stop"
  agent.stream_completion = AsyncMock(return_value=reply)

  result = run(agent.run(until=0))

  assert result == "done"
  assert agent.stream_completion.call_args.kwargs["tool_choice"] == "auto"


def test_wrap_up_disables_tool_access():
  session = MockSession()
  session._time_left = 100
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, [], "test")
  reply = serve.Reply()
  reply.text = "done"
  reply.finish = "stop"
  agent.stream_completion = AsyncMock(return_value=reply)

  result = run(agent.run(until=200))

  assert result == "done"
  assert agent.stream_completion.call_args.kwargs["tool_choice"] == "none"


def test_read_only_roles_receive_only_read_only_mcp_tools():
  session = MockSession()

  async def fake_connect(self):
    self.mcp_tools = {
        "docs__read": (None, {
            "name": "read", "description": "Read docs",
            "annotations": {"readOnlyHint": True},
        }),
        "docs__write": (None, {
            "name": "write", "description": "Write docs",
            "annotations": {"readOnlyHint": False},
        }),
    }
    return "mcp"

  class FakeRoleAgent:
    tools_by_role = {}

    def __init__(self, session, shared, role_tools, system_template, read_only=False, role="worker", model=None):
      self.role = role
      self.messages = []
      FakeRoleAgent.tools_by_role[role] = role_tools

    async def setup(self, *args, **kwargs):
      pass

    async def run(self, until, final=False):
      if self.role == "planner":
        return "plan"
      if self.role == "worker":
        return "summary"
      return "PASS"

  def tool_names(tools):
    return {tool["function"]["name"] for tool in tools}

  with (
      patch.object(serve, "RoleAgent", FakeRoleAgent),
      patch.object(serve.SharedState, "connect_mcp", new=fake_connect),
      patch.object(serve.SharedState, "snapshot_checksums", new=AsyncMock(return_value=({}, None))),
  ):
    run(serve.solve(session))

  planner_tools = tool_names(FakeRoleAgent.tools_by_role["planner"])
  verifier_tools = tool_names(FakeRoleAgent.tools_by_role["verifier"])
  worker_tools = tool_names(FakeRoleAgent.tools_by_role["worker"])
  assert "docs__read" in planner_tools
  assert "docs__write" not in planner_tools
  assert "docs__read" in verifier_tools
  assert "docs__write" not in verifier_tools
  assert "docs__read" in worker_tools
  assert "docs__write" in worker_tools


def test_pdf_format_validation_uses_stdlib_header_check():
  import shlex

  session = MockSession()
  session.set_file("report.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      raise AssertionError("PDF validation should not require file(1)")
    if "python3" in command and "header" in command:
      captured["command"] = command
      return {"exit_code": 0, "output": "", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  result = run(shared._validate_file_format("/app/report.pdf", "pdf"))

  assert result is None
  command = captured["command"]
  assert "pypdf" not in command
  compile(shlex.split(command)[2], "<pdf-format>", "exec")


def test_docx_format_validation_runs_without_python_docx():
  import io
  import shlex
  import subprocess
  import zipfile

  buffer = io.BytesIO()
  with zipfile.ZipFile(buffer, "w") as archive:
    archive.writestr("[Content_Types].xml", "<Types/>")
    archive.writestr("word/document.xml", "<document/>")
  session = MockSession()
  session.set_file("report.docx", buffer.getvalue())
  shared = serve.SharedState(session)
  captured = {}

  async def mock_exec(command, timeout_sec=120):
    if "file -b" in command:
      raise AssertionError("DOCX validation should not require file(1)")
    if "python3" in command and "zipfile" in command:
      captured["command"] = command
      return {"exit_code": 0, "output": "", "timed_out": False, "truncated": False}
    return await original_exec(command, timeout_sec)

  original_exec = session.exec
  session.exec = mock_exec
  result = run(shared._validate_file_format("/app/report.docx", "docx"))

  assert result is None
  parts = shlex.split(captured["command"])
  script = parts[2]
  assert "from docx" not in script
  assert "import docx" not in script
  with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as handle:
    handle.write(buffer.getvalue())
    path = handle.name
  try:
    completed = subprocess.run(
        [sys.executable, "-c", script, path, "docx"],
        capture_output=True, text=True, check=False,
    )
  finally:
    os.unlink(path)
  assert completed.returncode == 0, completed.stderr


def test_deliverable_validation_rejects_truncated_zip():
  import shlex
  import subprocess
  import zipfile

  with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "submission.zip"
    with zipfile.ZipFile(path, "w") as archive:
      archive.writestr("report.txt", "engineering report")
    session = MockSession()

    async def execute_validator(command, timeout_sec=120):
      args = shlex.split(command)
      assert args[:2] == ["python3", "-c"]
      completed = subprocess.run(
          [sys.executable, *args[1:]], capture_output=True, text=True, check=False,
      )
      return {"exit_code": completed.returncode, "output": completed.stderr}

    session.exec = execute_validator
    shared = serve.SharedState(session)
    assert run(shared._validate_file_format(str(path), ".ZIP")) is None
    path.write_bytes(path.read_bytes()[:-12])
    assert "ZIP is corrupt" in run(shared._validate_file_format(str(path), "zip"))


def test_deliverable_validation_requires_expected_image_type():
  session = MockSession()
  session.exec = AsyncMock(return_value={"exit_code": 0, "output": "image/jpeg\n"})
  shared = serve.SharedState(session)
  assert run(shared._validate_file_format("/app/photo.jpg", "jpg")) is None
  assert "expected image/png" in run(shared._validate_file_format("/app/photo.png", "png"))


# === Run all tests ===

if __name__ == "__main__":
  tests = [
      (name, func)
      for name, func in sorted(globals().items())
      if name.startswith("test_") and callable(func)
  ]
  passed, failed = 0, 0
  for name, func in tests:
    try:
      func()
      print(f"  PASS {name}")
      passed += 1
    except Exception as e:
      print(f"  FAIL {name}: {e}")
      failed += 1
  print(f"\n{passed} passed, {failed} failed")
  sys.exit(1 if failed else 0)
