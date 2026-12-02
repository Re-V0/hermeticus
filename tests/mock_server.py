# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tiny fake llama-server for offline tests: SSE streaming, tool calls, timings, prefix-cache emulation."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"cached": "", "requests": [], "ready_at": 0.0, "n_ctx": 16384,
         "generic": False, "slots": False, "saved": {}, "slot_calls": [], "vision": False}   # generic: behave like vLLM / LM Studio (OpenAI API only, no llama.cpp extras)


def render(messages, tools) -> str:
    return json.dumps(tools, sort_keys=True) + json.dumps(messages, sort_keys=True)


def script(messages: list[dict]) -> dict:
    """Decide the next 'model' action from the conversation."""
    last = messages[-1]
    user = next(m for m in reversed(messages) if m["role"] == "user")["content"]
    if isinstance(user, list):                       # a message with images
        n = sum(1 for p in user if p.get("type") == "image_url")
        return {"content": f"I see {n} image(s)."}
    if last["role"] == "tool":
        if re.search(r"\bask\b", user) and "user answered" not in last["content"]:
            pass
        else:
            return {"reasoning": "I have the result.", "content": f"Done. Tool said: {last['content'][:40]}"}
    if "longwrite" in user and "was cut off" not in str(last.get("content")):
        # a huge heredoc that hits max_tokens mid-string (what Inkling did on 2026-11-26)
        return {"raw_tool": ("bash", '{"cmd": "cat > big.c << \'EOF\'\\nint main(void) {\\n  return'),
                "finish": "length"}
    if "streamerr" in user and "was cut off" not in str(last.get("content")):
        return {"raw_tool": ("bash", '{"cmd": "cat > x.c << EOF\\nint'), "error": True}
    if "commit message" in user:
        return {"content": "Add hello.txt\n\n- greet the world"}
    if "sleepy" in user:
        return {"tool": ("bash", {"cmd": "sleep 5; echo woke"})}
    if "compact" in user.lower() or "Summarize this session" in user:
        return {"content": "- goal: test\n- state: fine"}
    if "todo" in user:
        return {"reasoning": "Plan the steps first.",
                "tool": ("todo", {"items": "[x] read config\n[>] add feature\n[ ] run tests"})}
    if re.search(r"\bask\b", user):
        return {"reasoning": "Need input.", "tool": ("ask", {"question": "Which one?", "options": ["red", "blue"]})}
    if "edit" in user:
        return {"tool": ("write_file", {"file_path": "hello.txt", "content": "hi\n"})}  # aliases on purpose
    if "bash" in user:
        return {"tool": ("bash", {"cmd": "echo sandboxed; touch /etc/x 2>&1; curl -sm2 1.1.1.1 || echo nonet"})}
    return {"reasoning": "Let me look.", "tool": ("ls", {"path": "."})}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _loading(self) -> bool:
        """Like llama-server while it loads the model: everything but /health answers 503."""
        if time.time() < STATE["ready_at"] and self.path != "/health":
            self._json({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}, 503)
            return True
        return False

    def do_GET(self):
        if self._loading():
            return
        if STATE["generic"] and self.path != "/v1/models":
            self._json({"error": "not found"}, 404)
        elif STATE["generic"]:
            self._json({"object": "list", "data": [{"id": "generic-7b", "object": "model"}]})
        elif self.path == "/health":
            ok = time.time() >= STATE["ready_at"]
            self._json({"status": "ok"} if ok else {"error": {"code": 503, "message": "Loading model"}},
                       200 if ok else 503)
        elif self.path == "/v1/models":
            self._json({"data": [{"id": "mock", "meta": {"n_ctx": STATE["n_ctx"], "n_params": 26e9, "ftype": "Q4_K"}}]})
        elif self.path == "/props":
            self._json({"build_info": "b0-mock", "model_path": "/x/mock.gguf", "total_slots": 1,
                        "modalities": {"vision": STATE["vision"], "audio": False}})
        else:
            self._json({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self._loading():
            return
        if STATE["generic"] and self.path != "/v1/chat/completions":
            self._json({"error": "not found"}, 404)
            return
        if self.path.startswith("/slots/0"):
            action = self.path.split("action=")[-1]
            STATE["slot_calls"].append((action, body.get("filename")))
            if not STATE["slots"]:
                self._json({"error": {"code": 501, "message": "This server does not support slots action. "
                                                             "Start it with `--slot-save-path`"}}, 501)
            elif action == "save":
                time.sleep(STATE.get("save_delay", 0))         # a multi-GB cache takes a while to write
                STATE["saved"][body["filename"]] = STATE["cached"]
                if STATE.get("slot_dir"):                      # like llama-server: a file that outlives us
                    (Path(STATE["slot_dir"]) / body["filename"]).write_text(STATE["cached"])
                self._json({"id_slot": 0, "filename": body["filename"], "n_saved": len(STATE["cached"]) // 4})
            elif STATE.get("slot_dir") and (Path(STATE["slot_dir"]) / body["filename"]).is_file():
                STATE["cached"] = (Path(STATE["slot_dir"]) / body["filename"]).read_text()
                self._json({"id_slot": 0, "filename": body["filename"], "n_restored": len(STATE["cached"]) // 4})
            elif body["filename"] in STATE["saved"]:
                STATE["cached"] = STATE["saved"][body["filename"]]
                self._json({"id_slot": 0, "filename": body["filename"], "n_restored": len(STATE["cached"]) // 4})
            else:
                self._json({"error": {"code": 400, "message": "failed to open file"}}, 400)
            return
        if self.path == "/apply-template":
            self._json({"prompt": render(body["messages"], body.get("tools"))})
            return
        if self.path == "/tokenize":
            self._json({"tokens": [0] * (len(body["content"]) // 4)})
            return
        STATE["requests"].append(body)
        for m in body["messages"]:          # like llama-server: a history with broken tool JSON is a 500
            for c in m.get("tool_calls") or []:
                try:
                    json.loads(c["function"]["arguments"])
                except ValueError:
                    self._json({"error": {"code": 500, "type": "server_error",
                                          "message": "Failed to parse tool call arguments as JSON: "
                                                     "[json.exception.parse_error.101] missing closing quote"}},
                               500)
                    return
        user = next(m for m in reversed(body["messages"]) if m["role"] == "user")["content"]
        pruned = any("[output pruned" in (m.get("content") or "") for m in body["messages"])
        if "overflow" in user and not pruned:
            self._json({"error": {"code": 400, "type": "exceed_context_size_error",
                                  "message": "the request exceeds the available context size"}}, 400)
            return
        prompt = render(body["messages"], body["tools"])
        if STATE.get("max_chars") and len(prompt) > STATE["max_chars"]:     # a too-long prompt, like llama-server
            STATE["rejected"] = STATE.get("rejected", 0) + 1
            self._json({"error": {"code": 400, "type": "exceed_context_size_error",
                                  "message": f"request ({len(prompt) // 4} tokens) exceeds the available context "
                                             f"size ({STATE['max_chars'] // 4} tokens), try increasing it"}}, 400)
            return
        # Emulate prefix caching: count common prefix with the previously processed prompt.
        old = STATE["cached"]
        n = 0
        while n < min(len(old), len(prompt)) and old[n] == prompt[n]:
            n += 1
        act = script(body["messages"])
        out_text = json.dumps(act)
        STATE["cached"] = prompt
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(delta, finish=None, extra=None):
            chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if extra:
                chunk.update(extra)
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        if r := act.get("reasoning"):
            for w in r.split(" "):
                send({"reasoning_content": w + " "})
        if c := act.get("content"):
            for w in c.split(" "):
                send({"content": w + " "})
        if t := act.get("tool"):
            send({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": t[0], "arguments": ""}}]})
            send({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(t[1])}}]})
        if t := act.get("raw_tool"):
            send({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": t[0], "arguments": ""}}]})
            send({"tool_calls": [{"index": 0, "function": {"arguments": t[1]}}]})
            if act.get("error"):
                self.wfile.write(("data: " + json.dumps({"error": {
                    "code": 500, "type": "server_error",
                    "message": "Failed to parse tool call arguments as JSON"}}) + "\n\n").encode())
                self.wfile.flush()
                return
        timings = {"cache_n": n // 4, "prompt_n": (len(prompt) - n) // 4, "prompt_ms": 100.0,
                   "predicted_n": len(out_text) // 4, "predicted_ms": 1000.0}
        extra = ({"usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(out_text) // 4,
                            "prompt_tokens_details": {"cached_tokens": n // 4}}}
                 if STATE["generic"] else {"timings": timings})
        send({}, act.get("finish") or ("tool_calls" if act.get("tool") else "stop"), extra)
        self.wfile.write(b"data: [DONE]\n\n")


def start(port: int = 0) -> ThreadingHTTPServer:
    """Run in a background thread (for pytest). Returns the server; .server_address[1] is the port."""
    STATE.update(cached="", requests=[], slots=False, saved={}, slot_calls=[], generic=False, ready_at=0.0,
                 vision=False, max_chars=0, rejected=0, save_delay=0)
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    # Accepts llama-server style flags too, so tests can use it as a profile's "bin":
    #   mock_server.py [PORT] [--port N] [--mock-delay SECONDS] [any llama-server flags...]
    args = sys.argv[1:]
    port = int(args[0]) if args and args[0].isdigit() else 18080
    if "--port" in args:
        port = int(args[args.index("--port") + 1])
    if "--slot-save-path" in args:
        STATE["slots"] = True
        STATE["slot_dir"] = args[args.index("--slot-save-path") + 1]
    if "--mock-delay" in args:
        delay = float(args[args.index("--mock-delay") + 1])
        STATE["ready_at"] = time.time() + delay
        print("llama_model_load: loading model tensors (mock)", flush=True)
    for flag in ("-c", "--ctx-size"):
        if flag in args:
            STATE["n_ctx"] = int(args[args.index(flag) + 1])
    print(f"llama_kv_cache:    Vulkan0 KV buffer size = {STATE['n_ctx'] / 64:.2f} MiB", flush=True)
    print(f"main: server is listening on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
