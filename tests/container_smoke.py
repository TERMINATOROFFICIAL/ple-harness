"""Exercise the bundled harness over WebSocket using a loopback model stub."""

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import sys
import threading

from websockets.asyncio.client import connect


class ModelStub(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["stream"] is True
        self.server.turns += 1
        turn = self.server.turns
        if turn == 2:
            delta = {"tool_calls": [{
                "index": 0, "type": "function",
                "function": {"name": "write_file", "arguments": json.dumps({
                    "path": "report.md", "content": "Smoke test deliverable\n",
                })},
            }]}
            finish = "tool_calls"
        else:
            if turn == 3:
                assistant, tool_result = request["messages"][-2:]
                assert tool_result["role"] == "tool"
                call_id = assistant["tool_calls"][0]["id"]
                assert call_id and call_id == tool_result["tool_call_id"]
            delta = {"content": {1: "Write report.md", 3: "Created report.md", 4: "PASS"}[turn]}
            finish = "stop"
        chunk = {"id": "smoke", "object": "chat.completion.chunk", "created": 0,
                 "model": "smoke-model", "choices": [{"index": 0, "delta": delta,
                                                       "finish_reason": finish}]}
        body = ("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


async def smoke():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with ThreadingHTTPServer(("127.0.0.1", 0), ModelStub) as stub:
        stub.turns = 0
        threading.Thread(target=stub.serve_forever, daemon=True).start()
        harness = await asyncio.create_subprocess_exec(
            sys.executable, "/opt/harness/src/serve.py",
            env={**os.environ, "MODEL_NAME": "smoke-model", "OPENAI_API_KEY": "stub-key",
                 "OPENAI_BASE_URL": f"http://127.0.0.1:{stub.server_port}/v1", "PORT": str(port)},
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            assert b"listening" in await asyncio.wait_for(harness.stdout.readline(), 10)
            async with asyncio.timeout(20), connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "task", "protocol": 1, "session": "smoke",
                    "instruction": "Write a short report to report.md.", "workdir": "/work",
                    "limits": {"agent_timeout_sec": 1200}, "mcp_servers": []}))
                received_write = verified = False
                async for raw in ws:
                    frame = json.loads(raw)
                    if frame["type"] == "write_file":
                        assert frame["path"] == "/work/report.md", frame
                        payload = base64.b64decode(frame["content_b64"])
                        assert payload == b"Smoke test deliverable\n", frame
                        await ws.send(json.dumps({"type": "result", "id": frame["id"],
                                                  "ok": True, "size": len(payload)}))
                        received_write = True
                    elif frame["type"] == "log":
                        verified |= frame["text"] == "verification_status=VERIFIED"
                    elif frame["type"] == "done":
                        assert frame["final_message"] == "Created report.md", frame
                        assert received_write and verified and stub.turns == 4
                        print("PASS: container WebSocket task, streamed tool call, verifier, and done")
                        return
                    else:
                        assert frame["type"] == "usage", frame
                raise AssertionError("connection closed without done")
        finally:
            if harness.returncode is None:
                harness.terminate()
            await harness.wait()
            stub.shutdown()


if __name__ == "__main__":
    asyncio.run(smoke())
