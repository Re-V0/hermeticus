# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""`hermeticus acp`: Hermeticus as an agent inside an editor that speaks the Agent Client Protocol
(Zed's agent panel, https://agentclientprotocol.com). JSON-RPC 2.0, one message per line on
stdin/stdout; anything else goes to stderr.

The agent, its tools and its sandbox are the same as in the terminal: it works on the files on disk
in the editor's project directory and never outside it. The editor shows its messages, thinking, tool
calls with diffs, the task list, and asks for the approvals."""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from . import server as srv
from . import setup
from .gguf import human
from .agent import Agent
from .config import Config
from .llm import Timings
from .sandbox import SandboxError
from .tools import ToolResult, clip

PROTOCOL_VERSION = 1
KINDS = {"read": "read", "ls": "read", "grep": "search", "edit": "edit", "write": "edit", "bash": "execute",
         "todo": "think", "ask": "other"}
MODES = [  # id, name, description -> (mode, approve)
    ("ask", "Ask", "Ask before edits and commands"),
    ("edits", "Accept edits", "Edit files without asking, ask before commands"),
    ("plan", "Plan", "Read-only: investigate, then give a plan"),
    ("auto", "Auto", "Run everything without asking (still in the sandbox)"),
]
TODO_STATUS = {"todo": "pending", "doing": "in_progress", "done": "completed"}


def log(*a: Any) -> None:
    print("hermeticus-acp:", *a, file=sys.stderr, flush=True)


class Session:
    """One conversation: an Agent whose UI turns events into session/update notifications."""

    def __init__(self, conn: "Connection", sid: str, cwd: str):
        self.conn, self.sid = conn, sid
        cfg = Config.load()
        cfg.workdir = cwd
        self.agent = Agent(cfg, self)
        self.task: asyncio.Task | None = None
        self.calls: list[str] = []                 # ids of tool calls waiting for their result
        self.connected = False

    # ---- UI (agent.py's UI protocol) ----
    def _update(self, update: dict) -> None:
        self.conn.notify("session/update", {"sessionId": self.sid, "update": update})

    def reasoning(self, text: str) -> None:
        self._update({"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": text}})

    def content(self, text: str) -> None:
        self._update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})

    def info(self, text: str) -> None:
        self._update({"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": f"\n[{text}]\n"}})

    def request_done(self, t: Timings) -> None:
        if self.agent.server.n_ctx:
            self._update({"sessionUpdate": "usage_update", "used": t.ctx, "size": self.agent.server.n_ctx})

    def _location(self, args: dict) -> list[dict]:
        path = args.get("path")
        if not path:
            return []
        try:
            full = self.agent.sandbox.path(str(path), read=True)
        except SandboxError:
            return []
        loc: dict = {"path": str(full)}
        if isinstance(args.get("offset"), int):
            loc["line"] = max(1, args["offset"])
        return [loc]

    def tool_call(self, name: str, args: dict) -> None:
        cid = f"call_{uuid.uuid4().hex[:12]}"
        self.calls.append(cid)
        self._update({"sessionUpdate": "tool_call", "toolCallId": cid, "title": title(name, args),
                      "kind": KINDS.get(name, "other"), "status": "in_progress",
                      "locations": self._location(args), "rawInput": args})

    def tool_result(self, name: str, args: dict, result: ToolResult) -> None:
        cid = self.calls.pop(0) if self.calls else f"call_{uuid.uuid4().hex[:12]}"
        content: list[dict] = []
        change = self.agent.tools.last_change
        if name in ("edit", "write") and result.ok and change:
            path, before, after = change
            content.append({"type": "diff", "path": str(path), "oldText": before, "newText": after})
            self.agent.tools.last_change = None
        else:
            content.append({"type": "content", "content": {"type": "text",
                                                           "text": "```\n" + clip(result.text, 6000) + "\n```"}})
        self._update({"sessionUpdate": "tool_call_update", "toolCallId": cid,
                      "status": "completed" if result.ok else "failed", "content": content})
        if name == "todo":
            self._update({"sessionUpdate": "plan", "entries": [
                {"content": text, "priority": "medium", "status": TODO_STATUS.get(st, "pending")}
                for st, text in self.agent.tools.todos]})

    async def confirm(self, name: str, args: dict) -> str:
        cid = self.calls[0] if self.calls else f"call_{uuid.uuid4().hex[:12]}"
        options = [{"optionId": "y", "name": "Yes", "kind": "allow_once"},
                   {"optionId": "a", "name": "Always, in this session", "kind": "allow_always"},
                   {"optionId": "p", "name": "Always, in this project", "kind": "allow_always"},
                   {"optionId": "n", "name": "No", "kind": "reject_once"}]
        res = await self.conn.request("session/request_permission", {
            "sessionId": self.sid, "options": options,
            "toolCall": {"toolCallId": cid, "title": title(name, args), "kind": KINDS.get(name, "other"),
                         "status": "pending", "rawInput": args, "locations": self._location(args)}})
        outcome = (res or {}).get("outcome") or {}
        if outcome.get("outcome") == "selected" and outcome.get("optionId") in ("y", "a", "p"):
            return outcome["optionId"]
        return "n"

    async def ask(self, question: str, options: list[str]) -> str:
        """ACP has no question of its own (yet): the answers become the options of a permission dialog."""
        opts = [{"optionId": str(i), "name": o, "kind": "allow_once"} for i, o in enumerate(options[:9])]
        opts.append({"optionId": "skip", "name": "No answer" if options else "Go ahead",
                     "kind": "reject_once" if options else "allow_once"})
        res = await self.conn.request("session/request_permission", {
            "sessionId": self.sid, "options": opts,
            "toolCall": {"toolCallId": self.calls[0] if self.calls else f"ask_{uuid.uuid4().hex[:8]}",
                         "title": question, "kind": "other", "status": "pending"}})
        outcome = (res or {}).get("outcome") or {}
        oid = outcome.get("optionId") if outcome.get("outcome") == "selected" else None
        if oid and oid.isdigit() and int(oid) < len(options):
            return options[int(oid)]
        return "go ahead" if oid == "skip" and not options else ""

    # ---- the session's work ----
    async def ensure_server(self) -> str:
        """Connect to the model server; offer to start the default profile when none answers. '' or why not."""
        a = self.agent
        try:
            si = await a.connect()
            if si.n_ctx or si.model not in ("", "?"):
                self.connected = True
                return ""
        except Exception as e:  # noqa: BLE001
            log("connect:", e)
        name = srv.default_profile()
        mode = a.cfg.server_autostart
        if not name or mode == "never":
            return (f"No model server answers at {a.cfg.url}. Start one (llama-server or Ollama), or run "
                    f"`hermeticus` in a terminal once: /setup makes a server profile.")
        fits, need, have = await asyncio.to_thread(setup.profile_fits, srv.profiles()[name])
        room = f" It needs about {human(need)}; {human(have)} is free." if need and have else ""
        if mode == "always" or (mode == "auto" and fits is True):
            pass                                             # seamless: it fits, just start it
        else:
            res = await self.conn.request("session/request_permission", {
                "sessionId": self.sid,
                "options": [{"optionId": "start", "name": f"Start '{name}'", "kind": "allow_once"},
                            {"optionId": "no", "name": "Not now", "kind": "reject_once"}],
                "toolCall": {"toolCallId": f"server_{uuid.uuid4().hex[:8]}", "kind": "execute",
                             "title": f"No model server is running. Start profile '{name}'?{room}",
                             "status": "pending"}})
            outcome = (res or {}).get("outcome") or {}
            if outcome.get("optionId") != "start":
                return f"No model server answers at {a.cfg.url}."
        p = srv.profiles()[name]
        try:
            pid = await asyncio.to_thread(srv.start, p, a.cfg.kv_slots)
            self.info(f"starting {name}…")
            await srv.wait_ready(p, pid)
        except srv.ServerStartError as e:
            return f"Could not start '{name}': {e}"
        await a.use_server(p.url)
        si = await a.connect()
        self.connected = bool(si.n_ctx or si.model not in ("", "?"))
        return "" if self.connected else f"'{name}' started, but does not answer at {p.url}."

    async def prompt(self, blocks: list[dict]) -> str:
        if not self.connected and (why := await self.ensure_server()):
            self.content(why)
            return "end_turn"
        text, images = self.text_of(blocks)
        before = self.agent.stats.requests
        await self.agent.turn(text, images or None)
        steps = self.agent.stats.requests - before
        return "max_turn_requests" if steps >= self.agent.cfg.max_steps else "end_turn"

    def text_of(self, blocks: list[dict]) -> tuple[str, list[str]]:
        """The prompt as one message: text, files the editor attached (as Hermeticus attaches @files),
        and images (data: URIs, for models that can see)."""
        parts, files, images = [], [], []
        root = self.agent.root
        for b in blocks:
            kind = b.get("type")
            if kind == "text":
                parts.append(b.get("text", ""))
            elif kind == "resource":
                r = b.get("resource") or {}
                if "text" in r:
                    files.append(f'<file path="{rel_uri(r.get("uri", ""), root)}">\n{r["text"]}\n</file>')
            elif kind == "resource_link":
                parts.append(f"@{rel_uri(b.get('uri', ''), root)}")
            elif kind == "image" and b.get("data"):
                images.append(f"data:{b.get('mimeType', 'image/png')};base64,{b['data']}")
        text = " ".join(p for p in parts if p).strip() or "Look at the attached files."
        return text + ("\n\n" + "\n".join(files) if files else ""), images

    def set_mode(self, mode: str) -> None:
        c = self.agent.cfg
        c.mode = "plan" if mode == "plan" else "build"
        if mode in ("ask", "edits", "auto"):
            c.approve = mode

    def mode_id(self) -> str:
        c = self.agent.cfg
        return "plan" if c.mode == "plan" else c.approve if c.approve in ("ask", "edits", "auto") else "ask"


def rel_uri(uri: str, root: Path) -> str:
    path = uri.removeprefix("file://")
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return path


def title(name: str, args: dict) -> str:
    if name == "bash":
        return str(args.get("cmd", ""))[:200]
    if name == "grep":
        return f"Search {args.get('pattern', '')!r}" + (f" in {args['path']}" if args.get("path") else "")
    if name == "todo":
        return "Update the task list"
    if name == "ask":
        return str(args.get("question", ""))[:200]
    label = {"read": "Read", "ls": "List", "edit": "Edit", "write": "Write"}.get(name, name)
    return f"{label} {args.get('path', '')}".strip()


class Connection:
    """reader: an async function returning the next line (b'' at the end); write: bytes -> None."""

    def __init__(self, reader, write):
        self.reader, self.write = reader, write
        self.sessions: dict[str, Session] = {}
        self.pending: dict[int, asyncio.Future] = {}
        self.next_id = 0
        self.initialized = False

    def _write(self, msg: dict) -> None:
        self.write((json.dumps(msg, ensure_ascii=False) + "\n").encode())

    def notify(self, method: str, params: dict) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    async def request(self, method: str, params: dict) -> Any:
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.next_id] = fut
        self._write({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        return await fut

    def reply(self, mid: Any, result: Any = None, error: tuple[int, str] | None = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "id": mid}
        if error:
            msg["error"] = {"code": error[0], "message": error[1]}
        else:
            msg["result"] = result if result is not None else {}
        self._write(msg)

    async def serve(self) -> None:
        while line := await self.reader():
            try:
                msg = json.loads(line)
            except ValueError:
                self.reply(None, error=(-32700, "parse error"))
                continue
            if "method" not in msg:                                  # the editor's answer to our request
                fut = self.pending.pop(msg.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(msg.get("result") if "error" not in msg else None)
                continue
            asyncio.create_task(self.dispatch(msg))
        for s in self.sessions.values():                             # the editor went away
            if s.task:
                s.task.cancel()
            await s.agent.close()

    async def dispatch(self, msg: dict) -> None:
        method, mid, p = msg["method"], msg.get("id"), msg.get("params") or {}
        try:
            if method == "initialize":
                self.initialized = True
                self.reply(mid, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "agentCapabilities": {"loadSession": False,
                                          "promptCapabilities": {"image": True, "audio": False,
                                                                 "embeddedContext": True}},
                    "agentInfo": {"name": "hermeticus", "title": "Hermeticus", "version": __version__},
                    "authMethods": []})
            elif not self.initialized and mid is not None:
                self.reply(mid, error=(-32600, "initialize first"))
            elif method == "session/new":
                sid = f"sess_{uuid.uuid4().hex[:16]}"
                try:
                    s = Session(self, sid, p.get("cwd") or ".")
                except SandboxError as e:
                    self.reply(mid, error=(-32602, str(e)))
                    return
                self.sessions[sid] = s
                self.reply(mid, {"sessionId": sid, "modes": {
                    "currentModeId": s.mode_id(),
                    "availableModes": [{"id": i, "name": n, "description": d} for i, n, d in MODES]}})
            elif method == "session/set_mode":
                s = self.sessions.get(p.get("sessionId", ""))
                if not s:
                    self.reply(mid, error=(-32002, "unknown session"))
                elif p.get("modeId") not in [m[0] for m in MODES]:
                    self.reply(mid, error=(-32602, f"unknown mode {p.get('modeId')}"))
                else:
                    s.set_mode(p["modeId"])
                    self.reply(mid, {})
            elif method == "session/prompt":
                s = self.sessions.get(p.get("sessionId", ""))
                if not s:
                    self.reply(mid, error=(-32002, "unknown session"))
                    return
                s.task = asyncio.create_task(s.prompt(p.get("prompt") or []))
                try:
                    reason = await s.task
                except asyncio.CancelledError:
                    reason = "cancelled"
                except Exception as e:  # noqa: BLE001 - the model server failed: say so in the chat
                    log("turn:", repr(e))
                    s.content(f"\n\nerror: {type(e).__name__}: {e}")
                    reason = "end_turn"
                finally:
                    s.task = None
                    s.calls.clear()
                self.reply(mid, {"stopReason": reason})
            elif method == "session/cancel":
                s = self.sessions.get(p.get("sessionId", ""))
                if s and s.task:
                    s.task.cancel()
            elif mid is not None:
                self.reply(mid, error=(-32601, f"method not found: {method}"))
        except Exception as e:  # noqa: BLE001 - never let one message end the connection
            log(method, repr(e))
            if mid is not None:
                self.reply(mid, error=(-32603, str(e)))


def _stdio():
    """Lines from stdin (read in a thread, so any kind of stdin works: pipe, file, terminal) and a
    writer to stdout that flushes every message."""
    import threading
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue()

    def pump() -> None:
        for line in sys.stdin.buffer:
            loop.call_soon_threadsafe(queue.put_nowait, line)
        loop.call_soon_threadsafe(queue.put_nowait, b"")
    threading.Thread(target=pump, daemon=True).start()
    out = sys.stdout.buffer

    def write(data: bytes) -> None:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, ValueError):            # the editor went away
            pass
    return queue.get, write


def main() -> int:
    async def run() -> None:
        reader, write = _stdio()
        await Connection(reader, write).serve()
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    return 0
