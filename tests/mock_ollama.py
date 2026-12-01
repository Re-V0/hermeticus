# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Tiny fake Ollama (native API) for tests: /api/chat NDJSON streaming with tool calls and thinking,
/api/show model_info, /api/generate load / unload, /api/ps, /api/tags, /api/version."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE: dict = {"requests": [], "generate": [], "loaded": [], "thinking": False, "models": ["qwen-mock:7b"],
               "vision": False}
INFO = {"general.architecture": "qwen2", "general.parameter_count": 7_000_000_000, "qwen2.block_count": 4,
        "qwen2.context_length": 32768, "qwen2.embedding_length": 1024, "qwen2.attention.head_count": 16,
        "qwen2.attention.head_count_kv": 2, "qwen2.attention.key_length": 64}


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

    def do_GET(self):
        if self.path == "/api/version":
            self._json({"version": "0.40.17"})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": m, "size": 4_700_000_000,
                                    "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"}}
                                   for m in STATE["models"]]})
        elif self.path == "/api/ps":
            self._json({"models": [{"name": m, "context_length": 4096} for m in STATE["loaded"]]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/show":
            caps = ["completion", "tools"] + (["thinking"] if STATE["thinking"] else []) + \
                (["vision"] if STATE["vision"] else [])
            self._json({"model_info": INFO, "capabilities": caps,
                        "details": {"quantization_level": "Q4_K_M", "parameter_size": "7B"}})
            return
        if self.path == "/api/generate":
            STATE["generate"].append(body)
            if body.get("model") not in STATE["models"]:
                self._json({"error": f"model '{body.get('model')}' not found"}, 404)
                return
            if body.get("keep_alive") == 0:
                STATE["loaded"] = [m for m in STATE["loaded"] if m != body["model"]]
            elif body["model"] not in STATE["loaded"]:
                STATE["loaded"].append(body["model"])
            self._json({"model": body["model"], "done": True, "response": ""})
            return
        if self.path != "/api/chat":
            self._json({"error": "not found"}, 404)
            return
        STATE["requests"].append(body)
        if "think" in body and not STATE["thinking"]:
            self._json({"error": f"\"{body['model']}\" does not support thinking"}, 400)
            return
        msgs = body["messages"]
        last = msgs[-1]
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        def send(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()
        if body.get("think"):
            send({"message": {"role": "assistant", "content": "", "thinking": "Let me look."}, "done": False})
        if last["role"] == "tool":
            for w in f"Done. Tool said: {last['content'][:30]}".split(" "):
                send({"message": {"role": "assistant", "content": w + " "}, "done": False})
            calls = None
        else:
            calls = [{"function": {"name": "ls", "arguments": {"path": "."}}}]
            send({"message": {"role": "assistant", "content": "", "tool_calls": calls}, "done": False})
        send({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
              "prompt_eval_count": 40, "prompt_eval_duration": 200_000_000, "eval_count": 12,
              "eval_duration": 600_000_000})


def start() -> ThreadingHTTPServer:
    STATE.update(requests=[], generate=[], loaded=[], thinking=False, models=["qwen-mock:7b"], vision=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
