# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Agent loop, tuned for a small local model behind llama-server.

Token/latency rules this module follows:
  1. The prompt prefix never changes during a session: system prompt has no clock/date, tool list is
     constant (plan mode is enforced in code, not by swapping tools), history is append-only.
     -> every request only prefills the new tail (tool result / user message).
  2. Assistant messages are sent back exactly as generated, including reasoning_content, because the
     Inkling template renders it. Dropping it makes the prompt diverge right after the cached part, and
     on SWA models llama.cpp then has to re-process the WHOLE prompt.
  3. No side requests (titles, summaries) that would overwrite the single slot's cache.
  4. Compaction is explicit (/compact) or triggered near the context limit, never per turn.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import platform
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import DATA_DIR, Config
from .hooks import Hooks
from .llm import LlamaClient, OllamaClient, ServerError, ServerInfo, Timings, images_of, is_ollama, text_of
from .sandbox import Sandbox
from .tools import SCHEMAS, ToolResult, Tools, approval_key, needs_approval, normalize, parse_args

SYSTEM = """You are Hermeticus, a coding agent in a terminal. Workspace: {cwd} ({os}).
Use tools to act; do not guess file contents.
- Explore with ls/grep/read (no approval needed), not bash. Read only the lines you need.
- Change files with edit (copy old text exactly). Use write only for new files.
- Never write files through bash (no cat/echo/heredoc). Long new file: write ~150 lines, then append=true.
- Check your work with bash (build/test) when possible.
- One step at a time. When done, reply with a short summary.
- For tasks with 3+ steps, track them with todo and update it as you go.
- If unsure what the user wants, call ask.
- In PLAN mode: do not change anything; reply with a numbered plan.
Be brief. No filler."""

PLAN_NOTE = "[PLAN mode: read-only. Investigate, then give a numbered plan.]\n"
# user messages Hermeticus writes itself: never a session's title
INTERNAL = ("Summary of the session", "Summary of the previous session", "Continue the task from the summary",
            "[after_turn hook", "[earlier steps of this session", "Your last reply was empty")
NOTE_LINE = re.compile(r"^\[[^\]]*\]$")      # a whole-line [note] Hermeticus adds to a user message
COMPACT_PROMPT = ("Do not call tools. Summarize this session so work can continue from the summary alone: "
                  "user's goal, decisions, files changed, current state, open problems, next steps. "
                  "Max 200 words, bullet points.")
INIT_PROMPT = ("Explore this repository briefly (ls, read the main files, check build files) and write "
               "AGENTS.md: purpose, layout, how to build/run/test, code conventions. Max 40 lines, terse.")
NUDGE = "Your last reply was empty. Either call a tool or answer the user."
CONTINUE = ("Continue the task from the summary above. Do not redo finished steps; if it is done, "
            "answer the user briefly.")
CUT_OFF = ("error: this {name} call was cut off at the output limit (max_tokens={limit}) before its "
           "arguments were complete, so it was NOT run. Do not repeat it as one big call: write long files "
           "in parts (write ~150 lines, then write with append=true for the rest). Never put file "
           "contents in bash.")
BAD_JSON = "error: the arguments of this {name} call were not valid JSON, so it was NOT run. Try again."


def saved_title(data: dict) -> str:
    """Title of a saved session. Sessions compacted by 0.9.2-0.9.5 were titled with Hermeticus's own
    message; for those, the first line of their summary says more."""
    title = str(data.get("title") or "")
    if title and title != "New session" and not title.startswith(INTERNAL):
        return title
    for m in data.get("messages") or []:
        text = text_of(m.get("content")) if m.get("role") == "user" else ""
        if text.startswith("Summary of the"):
            for line in text.splitlines()[1:]:
                line = re.sub(r"[*_`#>]+", "", line).strip(" -:")
                if not line or re.match(r"(session )?summary\b", line, re.I):
                    continue
                return re.sub(r"^(the )?(user'?s )?(main )?(goal|task|objective|aim)\s*[:—-]\s*", "", line,
                              flags=re.I)[:60] or title
            return title
    return title


def _approvals_file() -> Path:
    return DATA_DIR / "approvals.json"


def saved_approvals(root: Path) -> set[str]:
    """What the user answered "always in this project" for this directory (bash:cargo, edit, ...)."""
    try:
        return set(json.loads(_approvals_file().read_text()).get(str(root), []))
    except (OSError, ValueError, AttributeError):
        return set()


def save_approval(root: Path, key: str | None) -> None:
    """Remember an approval for this project; key None forgets all of them."""
    try:
        data = json.loads(_approvals_file().read_text())
    except (OSError, ValueError):
        data = {}
    keys = set(data.get(str(root), [])) if key else set()
    if key:
        keys.add(key)
    if keys:
        data[str(root)] = sorted(keys)
    else:
        data.pop(str(root), None)
    _approvals_file().parent.mkdir(parents=True, exist_ok=True)
    _approvals_file().write_text(json.dumps(data, indent=1))


def is_overflow(e: Exception) -> bool:
    low = str(e).lower()
    return "exceed" in low or "context size" in low or "too long" in low


def drop_oldest(msgs: list[dict], share: float = 0.2) -> list[dict] | None:
    """The history without its oldest exchanges (about `share` of the messages): the system prompt and
    the first user message stay, and an assistant message always leaves together with its tool results,
    so the request stays valid. None when nothing more can go."""
    first_user = next((i for i, m in enumerate(msgs) if i and m["role"] == "user"), None)
    if first_user is None:
        return None
    keep_tail = 4
    body = msgs[first_user + 1:len(msgs) - keep_tail]
    if not body:
        return None
    target = max(1, int(len(msgs) * share))
    cut = 0
    while cut < len(body) and (cut < target or body[cut]["role"] == "tool"):
        cut += 1                                   # never split an assistant call from its results
    while cut < len(body) and body[cut]["role"] == "tool":
        cut += 1
    if cut == 0:
        return None
    note = {"role": "user", "content": "[earlier steps of this session were left out to fit the context]"}
    rest = body[cut:] + msgs[len(msgs) - keep_tail:]
    while rest and rest[0]["role"] == "tool":     # a tool result must follow its call
        rest = rest[1:]
    return msgs[:first_user + 1] + [{"role": "assistant", "content": "(…)"}, note] + rest


def answered_openai(si: ServerInfo) -> bool:
    return si.model not in ("", "?")


def valid_args(raw: Any) -> bool:
    if isinstance(raw, dict):
        return True
    try:
        return isinstance(json.loads(raw or "{}"), dict)
    except (TypeError, ValueError):
        return False


class UI(Protocol):
    def reasoning(self, text: str) -> None: ...
    def content(self, text: str) -> None: ...
    def tool_call(self, name: str, args: dict) -> None: ...
    def tool_result(self, name: str, args: dict, result: ToolResult) -> None: ...
    def request_done(self, t: Timings) -> None: ...
    def info(self, text: str) -> None: ...
    async def confirm(self, name: str, args: dict) -> str: ...      # 'y' | 'a' (always) | 'n' | 'n:<feedback>'
    async def ask(self, question: str, options: list[str]) -> str: ...


@dataclass
class Stats:
    started: float = field(default_factory=time.monotonic)
    requests: int = 0
    turns: int = 0
    prompt_n: int = 0          # processed (paid) prompt tokens
    cache_n: int = 0           # reused prompt tokens
    gen_n: int = 0
    prompt_ms: float = 0.0
    gen_ms: float = 0.0
    tool_calls: int = 0
    ctx: int = 0               # context occupied after the last request
    last: Timings = field(default_factory=Timings)
    busy_s: float = 0.0        # wall time spent waiting on the model + tools
    model_s: float = 0.0       # of which: the model (prefill + generation, streaming included)
    tool_s: float = 0.0        # of which: running tools
    wait_s: float = 0.0        # time the agent waited for the user (approvals, questions)

    def add(self, t: Timings) -> None:
        self.requests += 1
        self.prompt_n += t.prompt_n
        self.cache_n += t.cache_n
        self.gen_n += t.predicted_n
        self.prompt_ms += t.prompt_ms
        self.gen_ms += t.predicted_ms
        self.ctx = t.ctx
        self.last = t

    @property
    def cache_ratio(self) -> float:
        total = self.prompt_n + self.cache_n
        return self.cache_n / total if total else 0.0


def load_project_notes(root: Path) -> str:
    for name in ("AGENTS.md", "CLAUDE.md", ".hermeticus.md"):
        f = root / name
        if f.is_file():
            text = f.read_text("utf-8", "replace").strip()
            return f"\n\nProject notes ({name}):\n{text[:3000]}"
    return ""


class Agent:
    def __init__(self, cfg: Config, ui: UI):
        self.cfg = cfg
        self.ui = ui
        self.root = Path(cfg.workdir).expanduser().resolve()
        cfg.bind_key()
        self.client = LlamaClient(cfg.url, cfg.auth(cfg.url))
        self.sandbox = Sandbox(self.root, cfg.sandbox, cfg.git_write, cfg.ro_paths)
        self.turn_starts: list[int] = []     # message index of each user turn (for /undo)
        self.tools = Tools(self.sandbox, cfg.tool_output_chars, cfg.bash_timeout)
        self.tools.diagnostics = cfg.diagnostics
        self.tools.lsp = cfg.lsp
        self.hooks = Hooks(self.tools, self.root, cfg.hooks)
        self.server = ServerInfo()
        self.stats = Stats()
        self.allowed: set[str] = saved_approvals(self.root)   # "always" answers: this session + this project
        self.base_tokens = 0       # system prompt + tool schemas
        self.messages: list[dict[str, Any]] = []
        self.session_file: Path = DATA_DIR / "sessions" / "unused.json"
        self.prev_root: Path | None = None   # for /cd -
        self.persist = True                  # False: never write session files (benchmark runs)
        self.pending_note = ""               # told to the model with the next message (e.g. /add-dir)
        self.first_title = ""                # the first thing the user asked (kept across compaction)
        self.stash: dict[str, dict] = {}     # workdir -> in-memory session left by /cd (keeps /undo)
        self.reset()

    # ---- session ----
    def system_prompt(self) -> str:
        text = SYSTEM.format(cwd=self.root, os=f"{platform.system()} {platform.machine()}")
        return text + (load_project_notes(self.root) if self.cfg.agents_md else "")

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt()}]
        self.session_file = DATA_DIR / "sessions" / time.strftime("%Y%m%d-%H%M%S.json")
        self.first_title = ""
        self.tools.todos = []
        self.tools.checkpoints = []
        self.turn_starts = []
        self.stats.ctx = 0

    @property
    def title(self) -> str:
        if self.first_title:
            return self.first_title
        for m in self.messages:
            content = text_of(m["content"]) if m["role"] == "user" else ""
            if m["role"] == "user" and not content.startswith(INTERNAL):
                # skip the notes Hermeticus prepends ([PLAN mode…], [You may now READ…])
                lines = [l for l in content.strip().splitlines()
                         if l.strip() and not NOTE_LINE.match(l.strip())]
                if lines:
                    return lines[0][:60]
        return "New session"

    def remember(self, note: str) -> Path:
        """'#' memory: append a line to AGENTS.md (picked up by the next session's system prompt)."""
        f = self.root / "AGENTS.md"
        prefix = "" if not f.exists() else ("\n" if not f.read_text().endswith("\n") else "")
        with f.open("a") as fh:
            fh.write(f"{prefix}- {note.strip()}\n")
        return f

    async def connect(self) -> ServerInfo:
        want = self.cfg.backend
        if isinstance(self.client, LlamaClient) and (want == "ollama" or (want == "auto" and await is_ollama(self.cfg.url, self.cfg.auth(self.cfg.url)))):
            await self.client.close()
            last = self.cfg.ollama_last_model if self.cfg.ollama_model_pick in ("last", "ask") else ""
            self.client = OllamaClient(self.cfg.url, self.cfg.model, self.cfg.ollama_ctx, last,
                                       self.cfg.auth(self.cfg.url))
        self.server = await self.client.info()
        if self.server.backend == "llama.cpp" and not self.server.build and answered_openai(self.server):
            self.server.backend = "openai"
        if not self.cfg.model:
            self.cfg.model = self.server.model
        try:
            self.base_tokens = await self.client.count(self.messages[:1], SCHEMAS, **self._tpl_kwargs())
        except Exception:
            self.base_tokens = 0
        return self.server

    async def use_server(self, url: str) -> None:
        """Talk to another model server from now on (the conversation stays; its cache does not)."""
        await self.client.close()
        self.client = LlamaClient(url, self.cfg.auth(url))
        self.cfg.url = url
        self.cfg.model = ""
        self.server = ServerInfo()

    def _tpl_kwargs(self) -> dict:
        kw = self.client.template_kwargs(self.cfg.effort)
        return {"chat_template_kwargs": kw} if kw else {}

    def save(self) -> Path:
        if len(self.messages) <= 1 or not self.persist:
            return self.session_file
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        self.session_file.write_text(json.dumps(
            {"workdir": str(self.root), "model": self.cfg.model, "title": self.title,
             "todos": self.tools.todos, "messages": self.messages}, ensure_ascii=False, indent=1))
        return self.session_file

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text())
        wd = data.get("workdir")
        if wd and Path(wd) != self.root:
            self.chdir(wd)                    # a session belongs to its directory (raises SandboxError if gone)
        self.messages = data["messages"]
        t = saved_title(data)
        self.first_title = "" if t in ("New session", "?") or t.startswith(INTERNAL) else t
        self.tools.todos = [tuple(t) for t in data.get("todos", [])]
        self.turn_starts = []                 # file checkpoints are not persisted, so no /undo past here
        self.session_file = path
        self.heal()                           # sessions saved by 0.2.1 and older may hold a cut-off call

    # ---- workspace switching (/cd) ----
    def _snapshot(self) -> dict:
        t = self.tools
        return {"messages": self.messages, "todos": t.todos, "checkpoints": t.checkpoints,
                "turn_starts": self.turn_starts, "session_file": self.session_file, "changes": t.changes,
                "allowed": self.allowed, "ctx": self.stats.ctx, "extra": list(self.sandbox.extra),
                "note": self.pending_note, "title": self.first_title}

    def _restore(self, snap: dict) -> None:
        t = self.tools
        self.messages, t.todos, t.checkpoints = snap["messages"], snap["todos"], snap["checkpoints"]
        self.turn_starts, self.session_file, t.changes = snap["turn_starts"], snap["session_file"], snap["changes"]
        self.allowed, self.stats.ctx = snap["allowed"], snap["ctx"]
        self.sandbox.extra = [d for d in snap.get("extra", []) if d.is_dir()]
        self.pending_note = snap.get("note", "")
        self.first_title = snap.get("title", "")

    def chdir(self, path: str | Path) -> bool:
        """Move the agent to another workspace. The current session is saved and parked in memory
        (so /cd - brings it back with /undo intact); the new directory gets its parked session or a
        fresh one. The old sandbox stops applying immediately. Returns True if a parked session came back.
        Raises SandboxError for /, $HOME or a missing directory (same rules as at startup)."""
        new = Path(path).expanduser().resolve()
        if new == self.root:
            return True
        sb = Sandbox(new, self.cfg.sandbox, self.cfg.git_write, self.cfg.ro_paths)
        self.save()
        self.stash[str(self.root)] = self._snapshot()
        self.prev_root = self.root
        self.root, self.sandbox, self.tools.sb = new, sb, sb
        self.hooks = Hooks(self.tools, new, self.cfg.hooks)
        self.cfg.workdir = str(new)
        self.tools.last_diff = []
        snap = self.stash.pop(str(new), None)
        if snap:
            self._restore(snap)
            return True
        self.tools.changes = {}
        self.allowed = saved_approvals(self.root)
        self.pending_note = ""
        self.reset()
        return False

    def seed(self, summary: str, origin: Path) -> None:
        """Start the (fresh) session with a summary carried over from another directory (/cd --carry)."""
        self.messages[1:] = [
            {"role": "user", "content": f"Summary of the previous session in another project "
                                        f"({origin.name}); its file paths do not apply here:\n{summary}"},
            {"role": "assistant", "content": "Understood. Continuing in this project."}]

    async def refresh_base(self) -> None:
        try:
            self.base_tokens = await self.client.count(self.messages[:1], SCHEMAS, **self._tpl_kwargs())
        except Exception:
            self.base_tokens = 0

    @staticmethod
    def delete_session(path: Path) -> None:
        """Permanently delete one saved session file (only files in the sessions folder)."""
        folder = (DATA_DIR / "sessions").resolve()
        p = Path(path).resolve()
        if p.parent != folder or p.suffix != ".json":
            raise ValueError(f"not a saved session: {path}")
        p.unlink(missing_ok=True)

    @staticmethod
    def sessions(workdir: Path | None = None) -> list[dict]:
        """Saved sessions, newest first (optionally only for one workspace). A small index keyed by
        file size and mtime means each session file is parsed once, not on every picker / resume."""
        folder = DATA_DIR / "sessions"
        index_path = folder / "index.cache"
        try:
            index = json.loads(index_path.read_text())
        except (OSError, ValueError):
            index = {}
        changed, seen, out = False, set(), []
        for f in sorted(folder.glob("*.json"), reverse=True):
            try:
                st = f.stat()
            except OSError:
                continue
            seen.add(f.name)
            e = index.get(f.name)
            if not e or e.get("v") != 3 or e.get("mtime") != st.st_mtime_ns or e.get("size") != st.st_size:
                try:
                    d = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                e = {"v": 3, "mtime": st.st_mtime_ns, "size": st.st_size, "title": saved_title(d) or "?",
                     "n": len(d.get("messages", [])), "workdir": d.get("workdir", "")}
                index[f.name], changed = e, True
            if workdir and e["workdir"] != str(workdir):
                continue
            out.append({"path": f, "title": e["title"], "n": e["n"], "workdir": e["workdir"], "when": f.stem})
        for gone in set(index) - seen:
            del index[gone]
            changed = True
        if changed:
            try:
                index_path.write_text(json.dumps(index))
            except OSError:
                pass
        return out

    async def breakdown(self) -> dict[str, int]:
        """Exact token split of the current prompt (uses /apply-template + /tokenize, cache-safe)."""
        kw = self._tpl_kwargs()
        system = await self.client.count(self.messages[:1], None, **kw)
        with_tools = await self.client.count(self.messages[:1], SCHEMAS, **kw)
        total = await self.client.count(self.messages, SCHEMAS, **kw)
        return {"system": system, "tools": with_tools - system, "history": total - with_tools,
                "total": total, "n_ctx": self.server.n_ctx}

    @staticmethod
    async def _ui(fn, *args) -> None:
        """UI hooks may be plain functions (headless) or coroutines (Textual)."""
        res = fn(*args)
        if inspect.isawaitable(res):
            await res

    # ---- model call ----
    async def _complete(self, messages: list[dict], record_partial: bool = True) -> tuple[dict, str]:
        t0 = time.monotonic()
        partial = {"content": "", "reasoning": ""}
        try:
            async for ev in self.client.chat(messages, SCHEMAS, model=self.cfg.model, effort=self.cfg.effort,
                                             temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens):
                if ev.kind == "reasoning":
                    partial["reasoning"] += ev.text
                    await self._ui(self.ui.reasoning, ev.text)
                elif ev.kind == "content":
                    partial["content"] += ev.text
                    await self._ui(self.ui.content, ev.text)
                elif ev.kind == "done":
                    assert ev.message is not None and ev.timings is not None
                    self.stats.add(ev.timings)
                    await self._ui(self.ui.request_done, ev.timings)
                    msg = ev.message
                    if not self.cfg.keep_reasoning:
                        msg.pop("reasoning_content", None)
                    return msg, ev.finish
        except asyncio.CancelledError:
            # Keep what the user already saw, so the model knows what it said before the interrupt.
            if record_partial and partial["content"].strip():
                self.messages.append({"role": "assistant", "content": partial["content"] + " [interrupted]"})
            raise
        finally:
            self.stats.busy_s += time.monotonic() - t0
            self.stats.model_s += time.monotonic() - t0
        raise RuntimeError("stream ended without a final chunk")

    # ---- tools ----
    async def _run_tool(self, name: str, args: dict, recent: list[str]) -> ToolResult:
        await self._ui(self.ui.tool_call, name, args)
        sig = name + json.dumps(args, sort_keys=True)
        recent.append(sig)
        if recent[-3:] == [sig] * 3:
            # Small models loop easily; break it with an explicit instruction.
            return ToolResult("error: you already made this exact call 3 times with the same result. "
                              "Try something different or answer the user.", False)
        if name == "ask":
            q = str(args.get("question", "")).strip() or "?"
            opts = [str(o) for o in args.get("options") or []][:9]
            t0 = time.monotonic()
            answer = await self.ui.ask(q, opts)
            self.stats.wait_s += time.monotonic() - t0
            return ToolResult(f"user answered: {answer}" if answer else "user gave no answer")
        gated = needs_approval(name, args, self.allowed)
        if self.cfg.mode == "plan" and (name in ("write", "edit")
                                        or (name == "bash" and needs_approval(name, args, set()))):
            return ToolResult(f"error: {name} is blocked in PLAN mode. Only read/ls/grep and read-only "
                              "commands are allowed. Finish with a plan.", False)
        auto = self.cfg.approve == "auto" or (self.cfg.approve == "edits" and name in ("write", "edit"))
        if gated and not auto:
            t0 = time.monotonic()
            ans = await self.ui.confirm(name, args)
            self.stats.wait_s += time.monotonic() - t0
            if ans in ("a", "p"):
                self.allowed.add(approval_key(name, args))
                if ans == "p":
                    save_approval(self.root, approval_key(name, args))
            elif ans != "y":
                feedback = ans[2:].strip() if ans.startswith("n:") else ""
                if feedback:
                    return ToolResult(f"user denied this {name} call and said: {feedback}", False)
                hint = " Use ls/grep/read to explore instead." if name == "bash" else ""
                return ToolResult(f"user denied this {name} call. Do not repeat it.{hint}", False)
        if name == "bash" and (blocked := await self.hooks.before_bash(str(args.get("cmd", "")))):
            return ToolResult(blocked, False)
        self.stats.tool_calls += 1
        t0 = time.monotonic()
        try:
            res = await self.tools.run(name, args)
            if name in ("write", "edit") and res.ok:
                # your hooks first (e.g. a formatter), then the check on the final file
                try:
                    p = self.sandbox.path(str(args.get("path", "")))
                    extra = [x for x in (await self.hooks.after_edit(p), await self.tools.diagnose(p)) if x]
                except Exception as e:  # noqa: BLE001 - a hook or checker must never break the edit
                    extra = [f"[check failed: {e}]"]
                if extra:
                    res = ToolResult(res.text + "\n" + "\n".join(extra), True)
            return res
        finally:
            self.stats.busy_s += time.monotonic() - t0
            self.stats.tool_s += time.monotonic() - t0

    # ---- public ----
    async def turn(self, text: str, images: list[str] | None = None) -> None:
        """One user message (images: data: URIs, sent as OpenAI image_url parts) and the agent's work."""
        self.stats.turns += 1
        prefix = PLAN_NOTE if self.cfg.mode == "plan" else ""
        self.turn_starts.append(len(self.messages))
        self.tools.begin_checkpoint()
        if self.pending_note:                 # appended, never inserted: the cached prefix stays valid
            prefix += self.pending_note + "\n"
            self.pending_note = ""
        content: Any = prefix + text
        if images:
            content = [{"type": "text", "text": prefix + text}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in images]
        if not self.first_title:
            self.first_title = next((l.strip()[:60] for l in text.splitlines() if l.strip()), "")
        self.messages.append({"role": "user", "content": content})
        n_ctx = self.server.n_ctx
        await self._steps()
        for round_ in range(3):     # after_turn hooks (e.g. tests) can hand a failure back twice
            report, feedback = await self.hooks.after_turn()
            for line in report:
                await self._ui(self.ui.info, line)
            if not feedback or round_ == 2:
                break
            self.messages.append({"role": "user", "content": feedback})
            await self._steps()
        self.save()
        if self.cfg.auto_compact and n_ctx and self.stats.ctx > self.cfg.auto_compact * n_ctx:
            await self._ui(self.ui.info, f"context {self.stats.ctx}/{n_ctx}: compacting history")
            await self.compact()

    async def _steps(self) -> None:
        """Model calls and tool runs until the model answers without tools (or max_steps)."""
        recent: list[str] = []
        nudged = False
        cut = 0
        compactions = 0
        n_ctx = self.server.n_ctx
        for _ in range(self.cfg.max_steps):
            if n_ctx and self.cfg.auto_compact and self.stats.ctx > self.cfg.auto_compact * n_ctx \
                    and compactions < 2:
                compactions += 1
                # compact now, mid-task: waiting for the end of the turn can be too late
                await self._ui(self.ui.info, f"context {self.stats.ctx}/{n_ctx}: compacting history, "
                                             f"then continuing")
                if await self.compact():
                    self.messages.append({"role": "user", "content": CONTINUE})
            elif n_ctx and self.stats.ctx > 0.92 * n_ctx and self.prune():
                await self._ui(self.ui.info, "context almost full: pruned old tool outputs")
            msg, finish = await self._complete_retry()
            self.messages.append(msg)
            calls = msg.get("tool_calls") or []
            if calls and (finish == "length" or not all(valid_args(c["function"]["arguments"]) for c in calls)):
                # A cut-off or malformed call must never be run, nor stay in the history as broken JSON:
                # llama-server rejects every later request that contains it (HTTP 500).
                cut += 1
                self._reject_calls(calls, finish == "length")
                names = ", ".join(sorted({c["function"]["name"] for c in calls}))
                if finish == "length":
                    await self._ui(self.ui.info, f"the model's {names} call was cut off at max_tokens="
                                                 f"{self.cfg.max_tokens} and was not run; asked it to write "
                                                 f"in smaller parts")
                else:
                    await self._ui(self.ui.info, f"the model's {names} call had broken arguments; not run")
                if cut >= 3:
                    await self._ui(self.ui.info, "giving up on this step after 3 broken tool calls; "
                                                 "try asking for a smaller change")
                    break
                continue
            if not calls:
                if not msg.get("content", "").strip() and not nudged:
                    nudged = True
                    self.messages.append({"role": "user", "content": NUDGE})
                    continue
                if finish == "length":
                    await self._ui(self.ui.info, f"output hit max_tokens={self.cfg.max_tokens}; "
                                                 "say 'continue' to go on")
                break
            done = 0
            try:
                for call in calls:
                    name, args = normalize(call["function"]["name"], parse_args(call["function"]["arguments"]))
                    res = await self._run_tool(name, args, recent)
                    await self._ui(self.ui.tool_result, name, args, res)
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "name": call["function"]["name"], "content": res.text})
                    done += 1
            except asyncio.CancelledError:
                # Every tool call must get a result, or the next request has a dangling call.
                for call in calls[done:]:
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "name": call["function"]["name"],
                                          "content": "interrupted by the user before it finished"})
                self.save()
                raise
        else:
            await self._ui(self.ui.info, f"stopped after max_steps={self.cfg.max_steps}; say 'continue' to go on")

    def _reject_calls(self, calls: list[dict], cut_off: bool) -> None:
        """Answer each call with an error instead of running it; keep only valid JSON in the history."""
        for c in calls:
            f = c["function"]
            if not valid_args(f["arguments"]):
                f["arguments"] = "{}"
            text = (CUT_OFF if cut_off else BAD_JSON).format(name=f["name"], limit=self.cfg.max_tokens)
            self.messages.append({"role": "tool", "tool_call_id": c["id"], "name": f["name"], "content": text})

    def heal(self) -> bool:
        """Replace tool-call arguments that are not valid JSON with {} (llama-server refuses them)."""
        fixed = False
        for m in self.messages:
            for c in m.get("tool_calls") or []:
                if not valid_args(c["function"].get("arguments")):
                    c["function"]["arguments"] = "{}"
                    fixed = True
        return fixed

    async def _complete_retry(self) -> tuple[dict, str]:
        """Recover from the server errors we know: a tool call cut off mid-stream, a history the
        server cannot parse, and a prompt that is too long (one retry after pruning)."""
        try:
            return await self._complete(self.messages)
        except ServerError as e:
            low = str(e).lower()
            if e.partial is not None and e.partial.get("tool_calls"):
                return e.partial, "length"          # the stream died inside a tool call: treat as cut off
            if "tool call arguments" in low and self.heal():
                await self._ui(self.ui.info, "repaired a broken tool call in the history and retried")
                return await self._complete(self.messages)
            if not ("exceed" in low or "context size" in low or "too long" in low) or not self.prune():
                raise
            await self._ui(self.ui.info, "prompt exceeded the context: pruned old tool outputs and retrying")
            return await self._complete(self.messages)
        except RuntimeError as e:
            low = str(e).lower()
            if not ("exceed" in low or "context size" in low or "too long" in low) or not self.prune():
                raise
            await self._ui(self.ui.info, "prompt exceeded the context: pruned old tool outputs and retrying")
            return await self._complete(self.messages)

    def prune(self, keep_last: int = 6) -> bool:
        """Shrink old tool outputs and reasoning. Breaks the prefix cache once, so only near the limit."""
        changed = False
        for m in self.messages[1:-keep_last]:
            if m["role"] == "user" and images_of(m.get("content")):      # old images cost the most
                n = len(images_of(m["content"]))
                m["content"] = text_of(m["content"]) + f"\n[{n} image{'s' * (n != 1)} removed to save context]"
                changed = True
            if m["role"] == "tool" and len(m.get("content", "")) > 300:
                m["content"] = m["content"][:200] + "\n[output pruned to save context]"
                changed = True
            if m["role"] == "assistant" and m.get("reasoning_content"):
                m.pop("reasoning_content")
                changed = True
        return changed

    def undo(self) -> tuple[list[str], str]:
        """Rewind the last user turn: restore its file changes and drop its messages.
        Returns (restored files, the user's message so the UI can put it back in the input)."""
        if not self.turn_starts:
            return [], ""
        start = self.turn_starts.pop()
        files = self.tools.undo()
        removed = self.messages[start:]
        self.messages = self.messages[:start]
        if not any(m["role"] == "user" for m in self.messages):
            self.first_title = ""                # the session is empty again
        self.save()
        text = text_of(removed[0]["content"]).removeprefix(PLAN_NOTE) if removed else ""
        return files, text.split("\n\n<file path=")[0]

    async def summarize(self) -> str:
        """Summary of the session, appended to the CURRENT history (prefix is cached -> cheap).
        When the history is too full for even that request, old tool output is pruned and then the
        oldest exchanges are left out of the summary request (the first user message always stays)."""
        if len(self.messages) <= 2:
            return ""
        msgs = list(self.messages)
        for attempt in range(12):
            try:
                msg, _ = await self._complete(msgs + [{"role": "user", "content": COMPACT_PROMPT}],
                                              record_partial=False)
                return msg.get("content", "").strip() or "(summary unavailable)"
            except ServerError as e:
                if not is_overflow(e):
                    raise
                if attempt == 0 and self.prune(keep_last=4):
                    msgs = list(self.messages)
                    continue
                trimmed = drop_oldest(msgs)
                if trimmed is None:
                    raise
                msgs = trimmed
        return "(summary unavailable)"

    async def side_answer(self, prompt: str) -> str:
        """A one-off answer (e.g. a commit message) that does not stay in the history. It is appended to
        the current conversation for the request, so the cached prefix is reused."""
        msg, _ = await self._complete(self.messages + [{"role": "user", "content": prompt}], record_partial=False)
        return msg.get("content", "").strip()

    async def compact(self) -> str:
        """Summarize, then restart the history from the summary."""
        summary = await self.summarize()
        if not summary:
            return ""
        self.turn_starts.clear()
        self.tools.checkpoints.clear()
        self.messages = [self.messages[0],
                         {"role": "user", "content": f"Summary of the session so far:\n{summary}"},
                         {"role": "assistant", "content": "Understood. Continuing from the summary."}]
        self.stats.ctx = 0
        return summary

    async def close(self) -> None:
        await self.tools.lsp_pool.close()
        await self.client.close()

