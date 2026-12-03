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
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from . import server as srv
from . import setup
from .gguf import human
from .agent import INTERNAL, Agent
from .config import DATA_DIR
from .llm import text_of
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
# The editor's / menu: (name, description, hint for the argument or "")
COMMANDS = [
    ("undo", "Take back the last turn and restore the files it changed", ""),
    ("compact", "Summarize the conversation to free context", ""),
    ("context", "How full the context window is", ""),
    ("diff", "Changes in the working tree (git), or of this session", "all"),
    ("init", "Write AGENTS.md for this project", ""),
    ("memory", "Show AGENTS.md", ""),
    ("remember", "Add a line to AGENTS.md", "note"),
    ("effort", "How long the model thinks", "none | minimal | low | medium | high | max"),
    ("sandbox", "Network for the agent's shell", "strict | net"),
    ("server", "Model servers running here", ""),
    ("help", "Hermeticus commands", ""),
]
EFFORTS = ("none", "minimal", "low", "medium", "high", "max")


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
        self.kv_mark = -1                          # requests counted when the prompt cache was last saved
        self.kv_pending = False                    # a loaded conversation: bring its prompt cache back first
        self.custom = custom_commands(self.agent.root)
        f = self.agent.session_file                # one file per thread, even for two threads in one second
        if f.exists() or any(s.agent.session_file == f for s in conn.sessions.values()):
            self.agent.session_file = f.with_name(f"{f.stem}-{uuid.uuid4().hex[:6]}.json")

    @property
    def stem(self) -> str:
        return self.agent.session_file.stem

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
        cid = self.calls[0] if self.calls else f"ask_{uuid.uuid4().hex[:8]}"
        if not self.calls:                                       # the editor must know the call it asks about
            self._update({"sessionUpdate": "tool_call", "toolCallId": cid, "title": question, "kind": "other",
                          "status": "pending"})
        res = await self.conn.request("session/request_permission", {
            "sessionId": self.sid, "options": opts,
            "toolCall": {"toolCallId": cid, "title": question, "kind": "other", "status": "pending"}})
        outcome = (res or {}).get("outcome") or {}
        oid = outcome.get("optionId") if outcome.get("outcome") == "selected" else None
        if oid and oid.isdigit() and int(oid) < len(options):
            return options[int(oid)]
        return "go ahead" if oid == "skip" and not options else ""

    # ---- the session's work ----
    async def ensure_server(self) -> str:
        """Connect to the model server, starting the default profile when none answers. Everything shows
        in the editor as a tool call ("Start noumen"), so the thread never just waits in silence.
        '' or why not."""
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
        p = srv.profiles()[name]
        cid = f"server_{uuid.uuid4().hex[:8]}"
        # announced first: an editor only shows a permission question for a tool call it knows
        self._update({"sessionUpdate": "tool_call", "toolCallId": cid, "title": f"Start the model server '{name}'",
                      "kind": "execute", "status": "pending", "rawInput": {"command": shlex_join(p.argv())}})

        def done(status: str, text: str) -> None:
            self._update({"sessionUpdate": "tool_call_update", "toolCallId": cid, "status": status,
                          "content": [{"type": "content", "content": {"type": "text", "text": text}}]})
        loading = await asyncio.to_thread(srv.port_listening, p.port)        # started elsewhere, still loading
        if not loading:
            fits, need, have = await asyncio.to_thread(setup.profile_fits, p)
            room = f" It needs about {human(need)}; {human(have)} is free." if need and have else ""
            if not (mode == "always" or (mode == "auto" and fits is True)):
                res = await self.conn.request("session/request_permission", {
                    "sessionId": self.sid,
                    "options": [{"optionId": "start", "name": f"Start '{name}'", "kind": "allow_once"},
                                {"optionId": "no", "name": "Not now", "kind": "reject_once"}],
                    "toolCall": {"toolCallId": cid, "kind": "execute", "status": "pending",
                                 "title": f"No model server is running. Start '{name}'?{room}"}})
                outcome = (res or {}).get("outcome") or {}
                if outcome.get("optionId") != "start":
                    done("failed", "not started")
                    return f"No model server answers at {a.cfg.url}."
        self._update({"sessionUpdate": "tool_call_update", "toolCallId": cid, "status": "in_progress"})
        last = [0.0]

        def progress(line: str, secs: float) -> None:            # the server's log, every few seconds
            if secs - last[0] >= 3 and line.strip():
                last[0] = secs
                self._update({"sessionUpdate": "tool_call_update", "toolCallId": cid, "content": [
                    {"type": "content", "content": {"type": "text", "text": f"{secs:.0f}s · {line.strip()[-160:]}"}}]})
        try:
            if loading:
                await wait_health(p.url, 600, progress)
            else:
                pid = await asyncio.to_thread(srv.start, p, a.cfg.kv_slots)
                await srv.wait_ready(p, pid, on_progress=progress)
        except (srv.ServerStartError, TimeoutError) as e:
            done("failed", str(e)[:2000])
            return f"Could not start '{name}': {e}"
        await a.use_server(p.url)
        si = await a.connect()
        self.connected = bool(si.n_ctx or si.model not in ("", "?"))
        done("completed" if self.connected else "failed",
             f"{name} is ready at {p.url}" if self.connected else f"no answer at {p.url}")
        return "" if self.connected else f"'{name}' started, but does not answer at {p.url}."

    async def prompt(self, blocks: list[dict]) -> str:
        text, images = self.text_of(blocks)
        if text.startswith("/") and not images:
            name, _, arg = text[1:].partition(" ")
            if name in self.custom:
                template = self.custom[name][1]
                text = template.replace("$ARGUMENTS", arg) if "$ARGUMENTS" in template else \
                    template + ("\n\n" + arg if arg else "")
            elif name in [c[0] for c in COMMANDS]:
                await self.command(name, arg.strip())
                return "end_turn"
        if not self.connected and (why := await self.ensure_server()):
            self.content(why)
            return "end_turn"
        if self.kv_pending:
            self.kv_pending = False
            if note := await self.kv_restore():
                self.info(note)
        before = self.agent.stats.requests
        await self.agent.turn(text, images or None)
        steps = self.agent.stats.requests - before
        return "max_turn_requests" if steps >= self.agent.cfg.max_steps else "end_turn"

    # ---- the prompt cache of a thread (llama-server with --slot-save-path) ----
    def _kv_ok(self) -> bool:
        a = self.agent
        return bool(self.connected and a.server.backend == "llama.cpp" and a.server.build and a.cfg.kv_slots)

    async def kv_save(self) -> None:
        """Keep the thread's prompt cache on disk, so reopening it in the editor does not re-read it all."""
        a = self.agent
        if not self._kv_ok() or len(a.messages) <= 1 or a.stats.requests == self.kv_mark:
            return
        a.save()
        name = f"hermeticus-{a.session_file.stem}.bin"
        if await a.client.slot("save", name):
            self.kv_mark = a.stats.requests
            srv.kv_remember(a.session_file.name, name, a.cfg.url, a.server.model)
            await asyncio.to_thread(srv.prune_kv, max(1, a.cfg.kv_keep))

    async def kv_restore(self) -> str:
        a = self.agent
        if not self._kv_ok():
            return ""
        name = srv.kv_lookup(a.session_file.name, a.cfg.url, a.server.model)
        res = await a.client.slot("restore", name) if name else None
        if not res:
            return ""
        self.kv_mark = a.stats.requests
        return f"prompt cache restored ({res.get('n_restored') or res.get('n_read') or 0} tokens)"

    def replay(self) -> None:
        """A loaded thread, told to the editor as it happened (session/load)."""
        results = {m.get("tool_call_id"): text_of(m.get("content")) for m in self.agent.messages if m["role"] == "tool"}
        for m in self.agent.messages[1:]:
            if m["role"] == "user":
                text = text_of(m["content"])
                if text.startswith("Summary of the"):
                    self.reasoning("Summary of the earlier conversation:\n" + text.split("\n", 1)[-1])
                elif not text.startswith(INTERNAL):
                    self._update({"sessionUpdate": "user_message_chunk",
                                  "content": {"type": "text", "text": text.split("\n\n<file path=")[0]}})
            elif m["role"] == "assistant":
                if m.get("content"):
                    self.content(m["content"])
                for c in m.get("tool_calls") or []:
                    from .tools import normalize, parse_args
                    name, args = normalize(c["function"]["name"], parse_args(c["function"].get("arguments")))
                    out = results.get(c.get("id"), "")
                    self._update({"sessionUpdate": "tool_call", "toolCallId": f"old_{c.get('id', uuid.uuid4().hex)}",
                                  "title": title(name, args), "kind": KINDS.get(name, "other"),
                                  "status": "failed" if out.startswith("error") else "completed",
                                  "locations": self._location(args), "rawInput": args,
                                  "content": [{"type": "content", "content": {"type": "text",
                                                                               "text": "```\n" + clip(out, 2000) + "\n```"}}]})
        if self.agent.tools.todos:
            self._update({"sessionUpdate": "plan", "entries": [
                {"content": text, "priority": "medium", "status": TODO_STATUS.get(st, "pending")}
                for st, text in self.agent.tools.todos]})

    async def command(self, name: str, arg: str) -> None:
        """A / command typed in the editor; its answer is a message in the thread."""
        a = self.agent
        out = ""
        if name == "help":
            rows = [f"- `/{n}`{' ' + h if h else ''}: {d}" for n, d, h in COMMANDS]
            rows += [f"- `/{n}`: {d}" for n, (d, _) in self.custom.items()]
            out = "**Hermeticus commands**\n\n" + "\n".join(rows)
        elif name == "undo":
            files, prev = a.undo()
            out = ("Nothing to undo in this conversation." if not files and not prev else
                   "Took back the last turn" + (f" and restored {', '.join(files)}" if files else "")
                   + (f". It was: _{prev[:200]}_" if prev else "."))
        elif name in ("compact", "context", "init"):
            if not self.connected and (why := await self.ensure_server()):
                out = why
            elif name == "compact":
                summary = await a.compact()
                a.save()
                out = (f"**Summary that now replaces the conversation**\n\n{summary}" if summary
                       else "Nothing to compact yet.")
            elif name == "context":
                b = await a.breakdown()
                n = b.get("n_ctx") or 0
                pct = f" ({b['total'] / n:.0%} of {n})" if n else ""
                out = (f"**Context: {b['total']} tokens{pct}**\n\n- system prompt: {b['system']}\n"
                       f"- tool definitions: {b['tools']}\n- conversation: {b['history']}"
                       + (f"\n\nIt is compacted above {a.cfg.auto_compact:.0%}." if a.cfg.auto_compact else ""))
            else:
                from .agent import INIT_PROMPT
                await a.turn(INIT_PROMPT)
                return
        elif name == "diff":
            out = await asyncio.to_thread(diff_text, a, arg in ("all", "--all"))
        elif name == "memory":
            f = a.root / "AGENTS.md"
            out = f"**{f.name}**\n\n" + (f.read_text()[:3000] if f.exists() else "_(none yet: /init writes one)_")
        elif name == "remember":
            out = f"Added to {a.remember(arg).name}: {arg}" if arg else "Usage: /remember a note for every session here"
        elif name == "effort":
            if arg in EFFORTS:
                a.cfg.effort = arg
                await a.refresh_base()
            out = f"Effort: {a.cfg.effort}" + ("" if arg in EFFORTS or not arg else f" (one of {', '.join(EFFORTS)})")
        elif name == "sandbox":
            if arg in ("strict", "net"):
                a.cfg.sandbox = a.sandbox.mode = arg
            out = f"Sandbox: {a.sandbox.describe()} (strict = no network)"
        elif name == "server":
            found = await srv.scan(a.cfg.url, headers=a.cfg.auth(a.cfg.url))
            rows = [f"- {d.kind} at {d.url}: {d.model or '?'}" + (f", context {d.n_ctx}" if d.n_ctx else "")
                    + (" **(connected)**" if d.url.rstrip("/") == a.cfg.url.rstrip("/") else "") for d in found]
            out = "**Model servers here**\n\n" + ("\n".join(rows) or f"none answers (configured: {a.cfg.url})")
        self.content(out)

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


def shlex_join(argv: list[str]) -> str:
    import shlex
    return shlex.join(argv)


async def wait_health(url: str, timeout: float, progress) -> None:
    """Wait for a server another program is starting (its port listens, /health says 503 meanwhile)."""
    import time

    import httpx
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=1.0)) as client:
        while time.monotonic() - t0 < timeout:
            try:
                if (await client.get(f"{url}/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            progress("loading the model (started elsewhere)", time.monotonic() - t0)
            await asyncio.sleep(1.0)
    raise TimeoutError(f"{url} did not become ready in {timeout:.0f}s")


def custom_commands(root: Path) -> dict[str, tuple[str, str]]:
    """Your own /commands (as in the terminal): name -> (description, prompt template)."""
    from .config import CONFIG_PATH
    out: dict[str, tuple[str, str]] = {}
    for folder in (CONFIG_PATH.parent / "commands", root / ".hermeticus" / "commands"):
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.md")):
            text = f.read_text("utf-8", "replace").strip()
            if text:
                first, _, rest = text.partition("\n")
                out[f.stem] = (first.lstrip("# ").strip()[:60], rest.strip() or first)
    return out


def diff_text(agent: Agent, everything: bool) -> str:
    """What /diff shows, as Markdown. git runs as the user, without the repository's diff drivers."""
    import subprocess

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-c", "core.pager=cat", "-c", "diff.external=", "-c", "color.ui=never", *args],
                              cwd=agent.root, capture_output=True, text=True, timeout=20)
    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        ch = agent.tools.changes
        return ("Not a git repository, and nothing was changed here yet." if not ch else
                "**Changed in this session**\n\n" + "\n".join(f"- {p}: +{a} -{d}" for p, (a, d) in ch.items()))
    status = git("status", "--short").stdout.rstrip()
    if not status:
        return "Working tree clean."
    base = "HEAD" if git("rev-parse", "HEAD").returncode == 0 else "--cached"
    lines = git("diff", "--no-ext-diff", "--no-textconv", base).stdout.splitlines()
    limit = 600 if everything else 120
    more = f"\n… {len(lines) - limit} more lines (/diff all)" if len(lines) > limit else ""
    return f"**git status**\n```\n{status}\n```\n```diff\n" + "\n".join(lines[:limit]) + f"\n```{more}"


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

    @staticmethod
    def modes(s: Session) -> dict:
        return {"currentModeId": s.mode_id(),
                "availableModes": [{"id": i, "name": n, "description": d} for i, n, d in MODES]}

    def announce_commands(self, s: Session) -> None:
        cmds = [{"name": n, "description": d, **({"input": {"hint": h}} if h else {})} for n, d, h in COMMANDS]
        cmds += [{"name": n, "description": d or "your command"} for n, (d, _) in s.custom.items()]
        self.notify("session/update", {"sessionId": s.sid, "update": {"sessionUpdate": "available_commands_update",
                                                                        "availableCommands": cmds}})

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
            try:                                                     # keep each thread's cache for next time
                await asyncio.wait_for(s.kv_save(), 60)
            except Exception as e:  # noqa: BLE001 - a lost cache costs time, never work
                log("kv save:", repr(e))
            s.agent.save()
            await s.agent.close()

    async def dispatch(self, msg: dict) -> None:
        method, mid, p = msg["method"], msg.get("id"), msg.get("params") or {}
        try:
            if method == "initialize":
                self.initialized = True
                self.reply(mid, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "audio": False,
                                                                 "embeddedContext": True}},
                    "agentInfo": {"name": "hermeticus", "title": "Hermeticus", "version": __version__},
                    "authMethods": []})
            elif not self.initialized and mid is not None:
                self.reply(mid, error=(-32600, "initialize first"))
            elif method == "session/new":
                try:
                    s = Session(self, "", p.get("cwd") or ".")
                except SandboxError as e:
                    self.reply(mid, error=(-32602, str(e)))
                    return
                sid = s.sid = s.stem                      # the id is the session file: session/load finds it
                self.sessions[sid] = s
                self.reply(mid, {"sessionId": sid, "modes": self.modes(s)})
                self.announce_commands(s)
            elif method == "session/load":
                sid = str(p.get("sessionId", ""))
                if not re.fullmatch(r"[\w.-]{1,100}", sid) or sid.startswith("."):
                    self.reply(mid, error=(-32602, f"not a Hermeticus session id: {sid!r}"))
                    return
                path = DATA_DIR / "sessions" / f"{sid}.json"
                try:
                    s = Session(self, sid, p.get("cwd") or ".")
                    if path.is_file():
                        s.agent.load(path)                # moves to the session's own directory
                        s.kv_pending = True
                    else:
                        # Zed keeps threads Hermeticus never wrote (nothing was said yet, or the first
                        # turn failed): open it empty under the same id instead of failing every time
                        log(f"session {sid} was never saved: starting it empty")
                except (SandboxError, OSError, ValueError, KeyError) as e:
                    self.reply(mid, error=(-32602, f"cannot load {sid}: {e}"))
                    return
                s.agent.session_file = path
                self.sessions[sid] = s
                s.replay()
                self.reply(mid, {"modes": self.modes(s)})
                self.announce_commands(s)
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
                    s.agent.save()                        # also a failed turn: the thread must load later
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
