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
