"""Integration test: simulates a full PLE task flow.

Tests the complete planner → worker → verifier loop with mocked model
responses. Verifies that:
- Planner produces a plan
- Worker executes tools and creates deliverables
- Verifier checks deliverables
- Fix rounds work correctly
- Final message is produced
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import serve
from test_harness import MockSession, run


class MockStreamChunk:
  """Mock a streaming chat completion chunk."""

  def __init__(self, content="", tool_calls=None, finish_reason=None, usage=None):
    self.choices = []
    if content or tool_calls or finish_reason:
      delta = MagicMock()
      delta.content = content
      delta.tool_calls = tool_calls or []
      choice = MagicMock()
      choice.delta = delta
      choice.finish_reason = finish_reason
      self.choices = [choice]
    self.usage = usage


class MockStream:
  """Mock a streaming response."""

  def __init__(self, chunks):
    self._chunks = chunks

  async def __aenter__(self):
    return self

  async def __aexit__(self, *args):
    pass

  def __aiter__(self):
    return self

  async def __anext__(self):
    if not self._chunks:
      raise StopAsyncIteration
    return self._chunks.pop(0)


def make_tool_call_delta(index, call_id, name, arguments):
  """Creates a mock tool call delta for streaming."""
  func = MagicMock()
  func.name = name
  func.arguments = arguments
  part = MagicMock()
  part.index = index
  part.id = call_id
  part.function = func
  return part


def make_delta(content="", tool_calls=None):
  delta = MagicMock()
  delta.content = content
  delta.tool_calls = tool_calls or []
  return delta


def make_chunk(content="", tool_calls=None, finish_reason=None):
  chunk = MagicMock()
  chunk.usage = None
  if content or tool_calls or finish_reason:
    delta = make_delta(content, tool_calls)
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason
    chunk.choices = [choice]
  else:
    chunk.choices = []
  return chunk


def test_full_task_flow_components():
  """Tests that SharedState components work together."""
  session = MockSession()
  session.instruction = "Create a report at out/report.md summarizing the project"
  session.set_file("input/data.txt", "Project data: beam depth = 450mm")

  shared = serve.SharedState(session)

  # Test that SharedState can be created and used
  assert shared is not None
  assert shared.facts_ledger == []
  assert shared.deliverables_checklist == []

  # Test register_deliverable (sync method)
  shared.register_deliverable("out/report.md", "md")
  assert len(shared.deliverables_checklist) == 1

  # Test facts_ledger (async method)
  result = run(shared.facts_ledger_tool("add", "measurement", "beam depth = 450mm"))
  assert "Recorded" in result
  assert len(shared.facts_ledger) == 1

  # Test verify_deliverables with checklist (async method)
  session.set_file("out/report.md", "# Report\nContent")
  result = run(shared.verify_deliverables([]))
  assert "PASS: out/report.md" in result
  assert "ALL DELIVERABLES PASS" in result

  print("  PASS test_full_task_flow_components")


def test_reply_message_format():
  """Tests that Reply.message() produces valid OpenAI format."""
  reply = serve.Reply()
  reply.text = "Hello"
  msg = reply.message()
  assert msg["role"] == "assistant"
  assert msg["content"] == "Hello"
  assert "tool_calls" not in msg

  # Add a tool call
  part = MagicMock()
  part.index = 0
  part.id = "call_1"
  part.function = MagicMock()
  part.function.name = "bash"
  part.function.arguments = '{"command": "ls"}'
  reply.add_call(part)

  msg = reply.message()
  assert "tool_calls" in msg
  assert len(msg["tool_calls"]) == 1
  assert msg["tool_calls"][0]["function"]["name"] == "bash"


def test_marked_messages_format():
  """Tests that marked() produces valid message format."""
  with patch.object(serve, "CACHE_MARK", True):
    messages = [
        {"role": "system", "content": "You are an assistant"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    ]
    marked = serve.marked(messages)
    # First message should have cache_control in content list
    assert isinstance(marked[0]["content"], list)
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Last message (assistant with None content) should NOT have top-level cache_control
    assert "cache_control" not in marked[2]


def test_checksum_snapshot_flow():
  """Tests deliverable-scoped snapshot and verification."""
  session = MockSession()
  session.set_file("report.md", "original")
  session.set_file("data.txt", "data")
  shared = serve.SharedState(session)

  before, err = run(shared.snapshot_checksums(["report.md", "data.txt"]))
  assert err is None
  assert len(before) == 2

  result = run(shared.verify_checksums_unchanged(before))
  assert result is None

  session.set_file("report.md", "modified")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "modified" in result

  session.set_file("report.md", "original")
  session.set_file("new_file.txt", "new")
  result = run(shared.verify_checksums_unchanged(before))
  assert result is None

  del session._files["new_file.txt"]
  del session._files["data.txt"]
  result = run(shared.verify_checksums_unchanged(before))
  assert result is not None
  assert "deleted" in result


def test_facts_ledger_full_lifecycle():
  """Tests the complete facts ledger lifecycle: add -> verify -> dispute -> supersede."""
  session = MockSession()
  shared = serve.SharedState(session)

  # Add a fact
  result = run(shared.facts_ledger_tool(
      "add", category="measurement", fact="beam depth = 450 mm",
      quantity="beam depth", value=450, unit="mm",
      source_file="S-201.dxf", element="Beam A", location="Level 2", revision="Rev B"
  ))
  assert "id=0" in result
  assert shared.facts_ledger[0]["status"] == "extracted"

  # Verify with evidence
  result = run(shared.facts_ledger_tool("verify", fact_id=0, evidence="measured in CAD"))
  assert "VERIFIED" in result
  assert shared.facts_ledger[0]["status"] == "verified"
  assert shared.facts_ledger[0]["evidence"] == "measured in CAD"

  # Add conflicting revision from same source — should supersede
  result = run(shared.facts_ledger_tool(
      "add", category="measurement", fact="beam depth = 500 mm",
      quantity="beam depth", value=500, unit="mm",
      source_file="S-201.dxf", element="Beam A", location="Level 2", revision="Rev C"
  ))
  assert shared.facts_ledger[0]["status"] == "superseded"
  assert shared.facts_ledger[0]["superseded_by"] == "rev:Rev C"
  assert shared.facts_ledger[1]["status"] == "extracted"

  # Get shows all facts with status
  result = run(shared.facts_ledger_tool("get"))
  assert "SUPERSEDED" in result
  assert "id=0" in result
  assert "id=1" in result


def test_deliverable_checklist_union():
  """Tests that verify_deliverables checks union of checklist and supplied paths."""
  session = MockSession()
  session.set_file("out/a.md", "A")
  session.set_file("out/b.md", "B")
  session.set_file("out/c.md", "C")
  shared = serve.SharedState(session)

  shared.deliverables_checklist = [
      {"path": "out/a.md", "format": "md"},
      {"path": "out/b.md", "format": "md"},
  ]

  # Supply only one path — both checklist items should be checked
  result = run(shared.verify_deliverables(["out/a.md"]))
  assert "PASS: out/a.md" in result
  assert "PASS: out/b.md" in result, "Checklist item should be checked even if not supplied"

  # Supply a non-checklist path — it should also be checked
  result = run(shared.verify_deliverables(["out/c.md"]))
  assert "PASS: out/c.md" in result
  assert "PASS: out/a.md" in result
  assert "PASS: out/b.md" in result


def test_planner_does_not_abort_and_final_has_no_verification_suffix():
  session = MockSession()

  class FakeRoleAgent:
    instances = []

    def __init__(self, session, shared, role_tools, system_template, read_only=False, role="worker", model=None):
      self.session = session
      self.shared = shared
      self.role = role
      self.messages = []
      FakeRoleAgent.instances.append(self)

    async def setup(self, *args, **kwargs):
      pass

    async def run(self, until, final=False):
      if self.role == "planner":
        return "plan"
      if self.role == "worker":
        return "summary"
      return "PASS"

  with (
      patch.object(serve, "RoleAgent", FakeRoleAgent),
      patch.object(
          serve.SharedState, "snapshot_checksums",
          new=AsyncMock(return_value=({}, None)),
      ) as snapshot,
  ):
    result = run(serve.solve(session))

  assert result == "summary"
  assert [agent.role for agent in FakeRoleAgent.instances] == ["planner", "worker", "verifier"]
  assert snapshot.call_count == 1
  assert "VERIFIED" not in result
  assert "verification_status=VERIFIED" in session._logs


def test_verifier_integrity_warning_allows_fix_round():
  session = MockSession()
  worker_calls = []

  class FakeRoleAgent:
    def __init__(self, session, shared, role_tools, system_template, read_only=False, role="worker", model=None):
      self.shared = shared
      self.role = role
      self.messages = []

    async def setup(self, *args, **kwargs):
      pass

    async def run(self, until, final=False):
      if self.role == "planner":
        self.shared.register_deliverable("out/report.md", "md")
        return "plan"
      if self.role == "worker":
        worker_calls.append(1)
        return "fixed" if len(worker_calls) > 1 else "summary"
      return "PASS"

  with (
      patch.object(serve, "RoleAgent", FakeRoleAgent),
      patch.object(serve, "MAX_FIX_ROUNDS", 1),
      patch.object(
          serve.SharedState, "snapshot_checksums",
          new=AsyncMock(side_effect=[
              ({"out/report.md": "old"}, None),
              ({"out/report.md": "new"}, None),
              ({"out/report.md": "fixed"}, None),
              ({"out/report.md": "fixed"}, None),
          ]),
      ),
  ):
    result = run(serve.solve(session))

  assert result == "fixed"
  assert len(worker_calls) == 2
  assert "verifier integrity warning" in "\n".join(session._logs)
  assert "INTEGRITY VIOLATION" not in result
  assert "verification_status=VERIFIED" in session._logs


def test_verifier_model_failure_preserves_worker_answer():
  session = MockSession()

  async def role_run(agent, until, final=False):
    if agent.role == "verifier":
      raise serve.openai.APIError("provider failure", request=None, body=None)
    return agent.role

  with patch.object(serve.RoleAgent, "run", role_run):
    result = run(serve.solve(session))

  assert result == "worker"
  assert "verification_status=NOT_VERIFIED_MODEL_ERROR" in session._logs


def test_missing_registered_deliverable_overrides_model_pass():
  session = MockSession()
  worker_feedback = []

  async def role_run(agent, until, final=False):
    if agent.role == "planner":
      agent.shared.register_deliverable("out/report.md", "md")
      return "write report"
    if agent.role == "verifier":
      return "PASS"
    message = agent.messages[-1]["content"]
    if "found these gaps" in message:
      worker_feedback.append(message)
      session.set_file("out/report.md", "Repaired report")
      return "created the report"
    return "initial response"

  with patch.object(serve.RoleAgent, "run", role_run):
    result = run(serve.solve(session))

  assert result == "created the report"
  assert len(worker_feedback) == 1
  assert "Registered deliverables missing at review: out/report.md" in worker_feedback[0]
  assert "verification_status=VERIFIED" in session._logs


def test_empty_and_symlinked_deliverables_override_model_pass():
  session = MockSession()
  session.set_file("empty.zip", b"")
  session.set_symlink("model.ifc", "input.ifc")
  worker_feedback = []

  async def role_run(agent, until, final=False):
    if agent.role == "planner":
      agent.shared.register_deliverable("empty.zip", "zip")
      agent.shared.register_deliverable("model.ifc", "ifc")
      return "plan"
    if agent.role == "verifier":
      return "PASS"
    message = agent.messages[-1]["content"]
    if "found these gaps" in message:
      worker_feedback.append(message)
      session.set_file("empty.zip", b"submission")
      session._symlinks.pop("model.ifc")
      session.set_file("model.ifc", b"model")
    return "summary"

  with patch.object(serve.RoleAgent, "run", role_run):
    assert run(serve.solve(session)) == "summary"

  assert len(worker_feedback) == 1
  assert "non-empty files: empty.zip, model.ifc" in worker_feedback[0]
  assert "verification_status=VERIFIED" in session._logs


def test_incomplete_verifier_stream_does_not_reuse_worker_answer():
  session = MockSession()
  session.final_message = "PASS"
  agent = serve.RoleAgent(session, serve.SharedState(session), [], "test", role="verifier")
  agent.stream_completion = AsyncMock(return_value=serve.Reply())

  with patch.object(asyncio, "sleep", new=AsyncMock()):
    assert run(agent.run(until=0)) == ""


def test_cancelling_model_read_closes_stream():
  async def check():
    started = asyncio.Event()
    closed = asyncio.Event()

    class BlockingStream(MockStream):
      async def __anext__(self):
        started.set()
        await asyncio.Future()

      async def __aexit__(self, *args):
        closed.set()

    session = MockSession()
    agent = serve.RoleAgent(session, serve.SharedState(session), [], "test")
    with patch.object(serve.client.chat.completions, "create",
                      new=AsyncMock(return_value=BlockingStream([]))):
      async with asyncio.timeout(1):
        task = asyncio.create_task(agent.stream_completion([]))
        try:
          await started.wait()
        finally:
          task.cancel()
          await asyncio.gather(task, return_exceptions=True)
      assert task.cancelled()
      assert closed.is_set()

  run(check())


def test_context_error_retries_with_smaller_completion():
  session = MockSession()
  shared = serve.SharedState(session)
  agent = serve.RoleAgent(session, shared, serve.BASE_TOOLS, "system")
  error = serve.openai.APIError(
      "maximum context length is 8192, request contains 1500 input tokens",
      request=None, body=None,
  )
  error.status_code = 400
  response = MockStream([make_chunk("answer", finish_reason="stop")])
  create = AsyncMock(side_effect=[error, response])
  with patch.object(serve.client.chat.completions, "create", create):
    run(agent.setup(""))
    assert run(agent.run(until=0)) == "answer"

  first, retry = [call.kwargs["max_completion_tokens"] for call in create.call_args_list]
  assert first == serve.MAX_OUTPUT_TOKENS
  assert serve.MIN_OUTPUT < retry < 8192 - serve.CONTEXT_MARGIN
  assert shared.context_window == 8192


def test_context_error_compacts_when_reported_prompt_exceeds_window():
  session = MockSession()
  agent = serve.RoleAgent(session, serve.SharedState(session), [], "system")
  error = serve.openai.APIError(
      "maximum context length is 8192, request contains 9000 input tokens",
      request=None, body=None,
  )
  error.status_code = 400
  agent.compact = AsyncMock(return_value=True)

  assert run(agent.recover(error, iter(()), 0))
  agent.compact.assert_awaited_once_with(force=True, emergency=False)


def test_planner_timeout_still_runs_worker():
  session = MockSession()
  session._time_left = 1
  roles = []

  async def role_run(agent, until, final=False):
    roles.append(agent.role)
    if agent.role == "planner":
      await asyncio.Event().wait()
    return "worker completed without a plan"

  with (
      patch.object(serve, "PLAN_SHARE", 0.02),
      patch.object(serve.RoleAgent, "run", role_run),
  ):
    result = run(serve.solve(session))

  assert roles == ["planner", "worker"]
  assert result == "worker completed without a plan"
  assert "stage=plan timeout; continuing to worker" in session._logs


def test_planner_model_failure_still_runs_worker():
  session = MockSession()
  session._time_left = 1

  async def role_run(agent, until, final=False):
    if agent.role == "planner":
      raise serve.openai.APIError("provider failure", request=None, body=None)
    assert agent.messages[-1]["content"] == session.instruction
    return "worker recovery"

  with patch.object(serve.RoleAgent, "run", role_run):
    result = run(serve.solve(session))

  assert result == "worker recovery"
  assert "stage=plan error=APIError; continuing to worker" in session._logs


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
      passed += 1
    except Exception as e:
      print(f"  FAIL {name}: {e}")
      import traceback
      traceback.print_exc()
      failed += 1
  print(f"\n{passed} passed, {failed} failed")
  sys.exit(1 if failed else 0)
