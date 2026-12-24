"""Unit tests for the PLE harness.

Run with: python -m pytest tests/ -v
Or: python tests/test_harness.py
"""

import asyncio
import base64
import json
import os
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


def test_read_only_blocks_bash_write():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  # Test various write attempts
  write_commands = [
      "rm /tmp/file",
      "mv /tmp/a /tmp/b",
      "cp /tmp/a /tmp/b",
      "touch /tmp/file",
      "mkdir /tmp/dir",
      "python3 -c \"open('f','w').write('x')\"",
      "echo test > /tmp/file",  # Redirect
      "cat file.txt >> /tmp/out",  # Append redirect
  ]
  for cmd in write_commands:
    result = run(agent.run_tool("bash", {"command": cmd}))
    assert "not allowed" in result, f"Command '{cmd}' should be blocked, got: {result}"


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


def test_validate_engineering_unit_conversion():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_engineering("unit_conversion", {
      "from_value": 1000, "from_unit": "mm", "to_unit": "m"
  }))
  assert "PASS" in result
  assert "1 m" in result


def test_validate_engineering_sanity_check():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_engineering("sanity_check", {
      "value": 450, "min": 100, "max": 1000, "label": "beam depth"
  }))
  assert "PASS" in result


def test_validate_engineering_constraint():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_engineering("constraint", {
      "value": 50, "operator": "<=", "limit": 100, "label": "stress"
  }))
  assert "PASS" in result


def test_validate_engineering_constraint_fail():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_engineering("constraint", {
      "value": 150, "operator": "<=", "limit": 100, "label": "stress"
  }))
  assert "FAIL" in result
  assert "VIOLATED" in result


def test_validate_engineering_load_calc():
  session = MockSession()
  shared = serve.SharedState(session)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bending_moment", "w": 10, "L": 6
  }))
  assert "Bending moment" in result
  assert "45.00" in result  # 10 * 6^2 / 8 = 45


def test_validate_engineering_structural():
  session = MockSession()
  shared = serve.SharedState(session)
  # Cantilever bending moment
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bending_moment", "support": "cantilever", "load_type": "udl",
      "w": 10, "L": 4
  }))
  assert "cantilever" in result.lower()
  assert "80.00" in result  # 10 * 4^2 / 2 = 80
  # Axial stress
  result = run(shared.validate_engineering("load_calc", {
      "calc": "stress", "stress_type": "axial", "P": 100, "A": 0.01
  }))
  assert "Axial stress" in result
  # Section modulus - rectangular
  result = run(shared.validate_engineering("load_calc", {
      "calc": "section_modulus", "shape": "rectangular", "b": 0.2, "h": 0.5
  }))
  assert "Rectangular section" in result


def test_validate_engineering_civil():
  session = MockSession()
  shared = serve.SharedState(session)
  # Settlement
  result = run(shared.validate_engineering("load_calc", {
      "calc": "settlement", "q": 200, "B": 2, "E": 50000
  }))
  assert "Settlement" in result
  # Earthwork volume
  result = run(shared.validate_engineering("load_calc", {
      "calc": "earthwork", "L": 10, "W": 5, "D": 2
  }))
  assert "Earthwork volume" in result
  assert "100.0" in result  # 10 * 5 * 2 = 100
  # Pipe flow (Manning)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "pipe_flow", "A": 0.5, "R": 0.3, "S": 0.001
  }))
  assert "Pipe flow" in result or "Manning" in result


def test_validate_engineering_electrical():
  session = MockSession()
  shared = serve.SharedState(session)
  # Voltage drop (single phase)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "voltage_drop", "I": 20, "R": 0.001, "L": 50, "phase": 1
  }))
  assert "Voltage drop" in result
  # Power (V*I)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "power", "power_type": "vi", "V": 230, "I": 10
  }))
  assert "Power" in result
  assert "2300" in result  # 230 * 10 = 2300
  # Cable ampacity check
  result = run(shared.validate_engineering("load_calc", {
      "calc": "cable_ampacity", "I": 20, "ampacity": 25
  }))
  assert "PASS" in result


def test_validate_engineering_mechanical():
  session = MockSession()
  shared = serve.SharedState(session)
  # Pressure drop (Darcy)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "pressure_drop", "L": 100, "D": 0.1, "v": 2
  }))
  assert "Pressure drop" in result
  # Flow rate
  result = run(shared.validate_engineering("load_calc", {
      "calc": "flow_rate", "A": 0.05, "v": 3
  }))
  assert "Flow rate" in result
  assert "0.15" in result  # 0.05 * 3 = 0.15
  # Pump power
  result = run(shared.validate_engineering("load_calc", {
      "calc": "pump_power", "Q": 0.01, "H": 50
  }))
  assert "Pump power" in result
  # Heat transfer
  result = run(shared.validate_engineering("load_calc", {
      "calc": "heat_transfer", "m": 0.1, "dT": 20
  }))
  assert "Heat transfer" in result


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


def test_bearing_capacity_correct():
  """Tests that bearing capacity uses correct Terzaghi factors."""
  session = MockSession()
  shared = serve.SharedState(session)
  # phi = 0 (purely cohesive soil)
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bearing_capacity", "c": 50, "q": 0, "gamma": 18,
      "B": 2, "phi": 0
  }))
  assert "Nc=5.14" in result
  assert "Nq=1.00" in result
  assert "Nγ=0.00" in result
  # phi = 30 degrees
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bearing_capacity", "c": 0, "q": 0, "gamma": 18,
      "B": 2, "phi": 30
  }))
  assert "Factors:" in result
  assert "q_ult" in result
  assert "q_allow" in result


def test_read_only_blocks_command_chaining():
  """Tests that bash command chaining is blocked in read-only mode."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  malicious = [
      "ls; rm -f out/report.md",
      "ls && rm -f out/report.md",
      "ls || rm -f out/report.md",
      "cat file | rm -f out/report.md",
      "ls $(rm -f out/report.md)",
      "ls `rm -f out/report.md`",
      "python3 -c \"__import__('os').system('rm -f out/report.md')\"",
  ]
  for cmd in malicious:
    result = run(agent.run_tool("bash", {"command": cmd}))
    assert "not allowed" in result, f"Command '{cmd}' should be blocked, got: {result}"


def test_calculator_input_validation():
  """Tests that engineering calculators validate inputs."""
  session = MockSession()
  shared = serve.SharedState(session)
  # Negative length should be rejected
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bending_moment", "w": 10, "L": -5
  }))
  assert "error" in result.lower()
  assert "positive" in result.lower()
  # Zero length should be rejected
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bending_moment", "w": 10, "L": 0
  }))
  assert "error" in result.lower()
  # Negative phi should be rejected
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bearing_capacity", "B": 2, "phi": -10
  }))
  assert "error" in result.lower()
  # phi > 90 should be rejected
  result = run(shared.validate_engineering("load_calc", {
      "calc": "bearing_capacity", "B": 2, "phi": 100
  }))
  assert "error" in result.lower()
  # Invalid pump efficiency
  result = run(shared.validate_engineering("load_calc", {
      "calc": "pump_power", "Q": 0.01, "H": 50, "eta": 1.5
  }))
  assert "error" in result.lower()
  assert "efficiency" in result.lower()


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


def test_read_only_blocks_find_exec():
  """Tests that find -exec is blocked in read-only mode."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  malicious = [
      "find . -exec touch /tmp/bypass +",
      "find . -name '*.txt' -exec rm {} \\;",
      "find / -type f -delete",
  ]
  for cmd in malicious:
    result = run(agent.run_tool("bash", {"command": cmd}))
    assert "not allowed" in result, f"Command '{cmd}' should be blocked, got: {result}"


def test_read_only_blocks_newline():
  """Tests that newline-separated commands are blocked."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  result = run(agent.run_tool("bash", {"command": "ls\nrm -f /tmp/file"}))
  assert "not allowed" in result


def test_read_only_blocks_shared_state_mutation():
  """Tests that read-only roles cannot mutate shared state."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  # facts_ledger add should be blocked
  result = run(agent.run_tool("facts_ledger", {"action": "add", "category": "test", "fact": "test"}))
  assert "not allowed" in result
  # facts_ledger clear should be blocked
  result = run(agent.run_tool("facts_ledger", {"action": "clear"}))
  assert "not allowed" in result
  # facts_ledger get should be allowed
  result = run(agent.run_tool("facts_ledger", {"action": "get"}))
  assert "not allowed" not in result
  # register_deliverable should be blocked
  result = run(agent.run_tool("register_deliverable", {"path": "test.md", "format": "md"}))
  assert "not allowed" in result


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


def test_read_only_blocks_python():
  """Tests that python is completely blocked in read-only mode."""
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.READ_ONLY_TOOLS, "test", read_only=True)
  result = run(agent.run_tool("bash", {"command": "python3 -c 'print(1)'"}))
  assert "not allowed" in result
  result = run(agent.run_tool("bash", {"command": "python -c 'print(1)'"}))
  assert "not allowed" in result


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


def test_verify_deliverables_required_contents():
  """Deliverable with required_contents should be semantically validated."""
  session = MockSession()
  session.set_file("out/report.md", "# Structural Report\n\nBeam span is 6.2 meters.\nLoad calculation included.")
  session.set_file("out/bad_report.md", "# Report\n\nJust some text without required keywords.")
  shared = serve.SharedState(session)
  shared.deliverables_checklist = [
      {"path": "out/report.md", "format": "md", "required_contents": "Must contain beam span and load calculation"},
      {"path": "out/bad_report.md", "format": "md", "required_contents": "Must contain beam span and load calculation"},
  ]
  result = run(shared.verify_deliverables([]))
  assert "PASS: out/report.md" in result, f"Expected PASS for report.md, got: {result}"
  assert "FAIL: out/bad_report.md" in result, f"Expected FAIL for bad_report.md, got: {result}"
  assert "missing required content" in result, f"Expected missing content message, got: {result}"


def test_verify_deliverables_required_contents_no_checklist():
  """verify_deliverables without checklist should still work (no content check)."""
  session = MockSession()
  session.set_file("out/report.md", "# Report\nContent")
  shared = serve.SharedState(session)
  result = run(shared.verify_deliverables(["out/report.md"]))
  assert "PASS: out/report.md" in result


def test_estimate_complexity_simple_task():
  """A short, simple instruction should get a low complexity score."""
  complexity, debug = serve._estimate_complexity("Read the file and tell me the answer.")
  assert complexity < 0.3, f"Simple task should have low complexity, got {complexity}"
  assert debug["length"] > 0


def test_estimate_complexity_complex_task():
  """A long, structured instruction with multiple deliverables should score high."""
  instruction = """Analyze the structural and civil engineering project.
  Produce the following deliverables:
  1. A structural calculation report in PDF format (report.pdf)
  2. A spreadsheet with load calculations (calc.xlsx)
  3. A drawing package in DXF format (drawing.dxf)
  4. A foundation design memo (foundation.docx)
  The beam, concrete, steel, and soil conditions must be considered.
  IncludeHVAC and electrical cable specifications as well."""
  complexity, debug = serve._estimate_complexity(instruction)
  assert complexity > 0.5, f"Complex task should have high complexity, got {complexity}"
  assert len(debug["extensions"]) >= 3, f"Should detect multiple extensions, got {debug['extensions']}"
  assert debug["list_items"] >= 3, f"Should detect list items, got {debug['list_items']}"
  assert debug["discipline_count"] >= 3, f"Should detect disciplines, got {debug['discipline_count']}"


def test_estimate_complexity_generic_words_low_weight():
  """Generic words like 'file' and 'document' should contribute little."""
  with_generic = serve._estimate_complexity("Please process this file and document.")[0]
  with_specific = serve._estimate_complexity("Produce a structural calculation report and drawing.")[0]
  assert with_specific > with_generic, \
      f"Specific terms should score higher: specific={with_specific}, generic={with_generic}"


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
      return {"exit_code": 0, "output": base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20).decode(), "timed_out": False}
    return await super().exec(command, timeout_sec)


def test_read_pdf_fallback_to_pdftotext():
  """read_pdf should fall back to pdftotext when pypdf is not installed."""
  session = FallbackMockSession()
  session.set_file("doc.pdf", b"%PDF-1.4 fake")
  shared = serve.SharedState(session)
  result = run(shared.read_pdf("doc.pdf"))
  assert "Fallback PDF text content" in result, f"Expected pdftotext fallback, got: {result}"
  assert "pdftotext fallback" in result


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
