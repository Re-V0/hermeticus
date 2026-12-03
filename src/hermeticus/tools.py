# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Agent tools.

Tuned for small local models:
  * few tools, one-line descriptions: the schemas sit in the prefix of EVERY request;
  * forgiving argument handling (aliases, string->int coercion) instead of hard failures;
  * short, actionable error messages that tell the model what to do next;
  * outputs clipped head+tail so one noisy command cannot flood a 16k context.
"""
from __future__ import annotations

import asyncio
import difflib
import json
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import lsp
from .sandbox import Sandbox, SandboxError

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "build", "dist", ".cache"}
READ_ONLY_TOOLS = {"read", "ls", "grep", "ask", "todo"}
# bash commands that never need approval in approve=ask mode (only when used without shell operators)
SAFE_CMDS = {"ls", "cat", "head", "tail", "wc", "pwd", "rg", "grep", "file", "stat", "tree", "du",
             "echo", "which", "uname", "diff", "sort", "uniq", "cut", "nl", "basename", "dirname", "realpath"}
SAFE_GIT = {"status", "diff", "log", "show", "branch", "blame"}
# Options that make a "safe" command write a file or run another program: (short letters, long names).
# Long names count in any abbreviation (--out=x is --output=x for GNU tools and git).
WRITING_OPTIONS = {
    "sort": ("o", ("output", "compress-program")),
    "tree": ("oR", ("output",)),             # -R with -H writes 00Tree.html into every directory
    "file": ("C", ("compile",)),
    "rg": ("", ("pre", "pre-glob")),
    "git diff": ("", ("output", "ext-diff")),
    "git log": ("", ("output", "ext-diff")),
    "git show": ("", ("output", "ext-diff")),
}
FIND_ACTIONS = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
GIT_BRANCH_LISTING = {"-a", "-r", "-v", "-vv", "-l", "--list", "--all", "--remotes", "--verbose", "--show-current"}

# Names small models commonly use instead of ours.
ARG_ALIASES = {
    "file": "path", "filepath": "path", "file_path": "path", "filename": "path", "dir": "path",
    "directory": "path", "command": "cmd", "script": "cmd", "query": "pattern", "regex": "pattern",
    "old_string": "old", "old_text": "old", "search": "old", "new_string": "new", "new_text": "new",
    "replace": "new", "text": "content", "data": "content", "replace_all": "all", "start": "offset",
    "lines": "limit", "choices": "options", "tasks": "items", "todos": "items",
    "changes": "edits", "replacements": "edits", "patches": "edits",
}
TOOL_ALIASES = {"read_file": "read", "cat": "read", "view": "read", "list": "ls", "list_dir": "ls",
                "glob": "ls", "search": "grep", "write_file": "write", "create": "write",
                "edit_file": "edit", "replace": "edit", "shell": "bash", "run": "bash", "exec": "bash",
                "question": "ask", "ask_user": "ask", "todowrite": "todo", "todo_write": "todo",
                "todos": "todo", "plan": "todo"}


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}

# Kept constant for the whole session (also in plan mode): the template renders tools at the very
# start of the prompt, so changing this list would invalidate the entire KV cache.
SCHEMAS = [
    _fn("read", "Read a text file with line numbers.", {"path": S, "offset": I, "limit": I}, ["path"]),
    _fn("ls", "List a directory, or a glob like src/**/*.py.", {"path": S}, []),
    _fn("grep", "Regex search in files. Returns file:line:text.", {"pattern": S, "path": S, "glob": S},
        ["pattern"]),
    _fn("edit", "Replace exact text in a file (old must be unique). Several changes to one file: "
        "edits=[{old,new}] in one call.",
        {"path": S, "old": S, "new": S, "all": {"type": "boolean"},
         "edits": {"type": "array", "items": {"type": "object", "properties": {"old": S, "new": S}}}},
        ["path"]),
    _fn("write", "Create or overwrite a file. append=true adds to its end: write long files in parts.",
        {"path": S, "content": S, "append": {"type": "boolean"}}, ["path", "content"]),
    _fn("bash", "Run a shell command in the workspace.", {"cmd": S, "timeout": I}, ["cmd"]),
    _fn("ask", "Ask the user a question.", {"question": S, "options": {"type": "array", "items": S}},
        ["question"]),
    _fn("todo", "Set the task list for multi-step work. One task per line: [ ] todo, [>] doing, [x] done.",
        {"items": S}, ["items"]),
]
TOOL_NAMES = [s["function"]["name"] for s in SCHEMAS]
INT_ARGS = {"offset", "limit", "timeout"}


def clip(text: str, limit: int) -> str:
    """Keep the head and the (usually more important) tail."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    return f"{text[:head]}\n…[{len(text) - limit} chars cut]…\n{text[-tail:]}"


def parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_invalid": str(raw)[:200]}
    return val if isinstance(val, dict) else {"_invalid": str(raw)[:200]}


def _as_int(v: Any) -> int | None:
    """5, "5", 5.0 or "5.0" as an int; None for anything that is not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return None
    try:
        return int(float(v))
    except (ValueError, OverflowError):
        return None


def normalize(name: str, args: dict) -> tuple[str, dict]:
    """Map near-miss tool/argument names and coerce simple types. Optional arguments that make no sense
    (offset "abc", options 5) are dropped, so the tool uses its default instead of ending the turn."""
    name = TOOL_ALIASES.get(name, name)
    out: dict[str, Any] = {}
    for k, v in args.items():
        k = ARG_ALIASES.get(k, k)
        if k in INT_ARGS:
            v = _as_int(v)
            if v is None or (k == "timeout" and v <= 0):
                continue
        if k in ("all", "append") and isinstance(v, str):
            v = v.lower() == "true"
        if k == "options" and isinstance(v, str):
            v = [o.strip() for o in v.split(",") if o.strip()]
        elif k == "options":
            v = [str(o) for o in v] if isinstance(v, (list, tuple)) else []
        if k == "edits" and isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
        if k == "edits" and isinstance(v, list):
            v = [{ARG_ALIASES.get(a, a): b for a, b in e.items()} if isinstance(e, dict) else e for e in v]
        out[k] = v
    return name, out


@dataclass
class ToolResult:
    text: str
    ok: bool = True


class Tools:
    def __init__(self, sandbox: Sandbox, max_chars: int, bash_timeout: int):
        self.sb = sandbox
        self.max_chars = max_chars
        self.bash_timeout = bash_timeout
        self.todos: list[tuple[str, str]] = []          # (status: todo|doing|done, text)
        self.changes: dict[str, list[int]] = {}         # rel path -> [added, removed] this session
        self.last_diff: list[str] = []                  # unified diff of the last write/edit (for the UI)
        self.last_change: tuple[Path, str | None, str] | None = None   # (file, before, after)
        self.checkpoints: list[dict[Path, str | None]] = []   # per user turn: file -> content before
        self.on_output: Callable[[str], None] | None = None   # live bash output (set by the UI)
        self.diagnostics = True                                # check files after write/edit
        self.lsp = True                                        # ... with a language server where installed
        self.lsp_pool = lsp.Pool()

    # ---- checkpoints (/undo) ----
    def begin_checkpoint(self) -> None:
        self.checkpoints.append({})
        del self.checkpoints[:-20]

    def undo(self) -> list[str]:
        """Restore every file changed during the last turn. Returns the restored paths."""
        if not self.checkpoints:
            return []
        frame = self.checkpoints.pop()
        for p, before in frame.items():
            if before is None:
                p.unlink(missing_ok=True)
            else:
                p.write_text(before)
            self.changes.pop(self.rel(p), None)
        return [self.rel(p) for p in frame]

    def _record(self, p: Path, before: str | None, after: str) -> tuple[int, int]:
        self.last_change = (p, before, after)          # for editors that show the change (ACP)
        if self.checkpoints and p not in self.checkpoints[-1]:
            self.checkpoints[-1][p] = before
        before = before or ""
        diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=1))[2:]
        add = sum(1 for l in diff if l.startswith("+"))
        rem = sum(1 for l in diff if l.startswith("-"))
        tot = self.changes.setdefault(self.rel(p), [0, 0])
        tot[0] += add
        tot[1] += rem
        self.last_diff = diff
        return add, rem

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.sb.root)) or "."
        except ValueError:
            return str(p)

    async def run(self, name: str, args: dict[str, Any]) -> ToolResult:
        if "_invalid" in args:
            return ToolResult("error: arguments were not valid JSON. Retry with a JSON object.", False)
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            close = difflib.get_close_matches(name, TOOL_NAMES, 1)
            hint = f" Did you mean {close[0]}?" if close else ""
            return ToolResult(f"error: no tool '{name}'. Tools: {', '.join(TOOL_NAMES)}.{hint}", False)
        try:
            return ToolResult(clip(await fn(**args), self.max_chars))
        except TypeError as e:
            params = SCHEMAS[TOOL_NAMES.index(name)]["function"]["parameters"]
            return ToolResult(f"error: {e}. Expected args: {', '.join(params['properties'])} "
                              f"(required: {', '.join(params['required'])}).", False)
        except FileNotFoundError as e:
            return ToolResult(f"error: not found: {e.filename}. Use ls or grep to locate it.", False)
        except (SandboxError, OSError, ValueError, re.error) as e:
            return ToolResult(f"error: {e}", False)

    # ---- tools ----
    async def t_read(self, path: str, offset: int = 1, limit: int = 200) -> str:
        p = self.sb.path(path, read=True)
        if p.is_dir():
            return await self.t_ls(path)
        data = p.read_bytes()
        if b"\0" in data[:4096]:
            return f"{self.rel(p)}: binary file, {len(data)} bytes"
        lines = data.decode("utf-8", "replace").splitlines()
        offset = max(1, int(offset))
        chunk = lines[offset - 1: offset - 1 + max(1, int(limit))]
        # Long lines (minified code) are cut: they burn tokens and rarely matter.
        body = "\n".join(f"{i}\t{l if len(l) <= 400 else l[:400] + '…'}" for i, l in enumerate(chunk, offset))
        end = offset + len(chunk) - 1
        if end < len(lines):
            body += f"\n[lines {offset}-{end} of {len(lines)}; read again with offset={end + 1} for more]"
        return body or "(empty file)"

    async def t_ls(self, path: str = ".") -> str:
        if any(c in path for c in "*?["):
            if path.startswith(("/", "~")) or ".." in Path(path).parts:
                raise SandboxError("glob must be relative to the workspace")
            base = self.sb.root
            items = []
            for p in base.glob(path):
                if set(p.relative_to(base).parts) & SKIP_DIRS or not self.sb.inside(p):
                    continue                      # symlinks pointing outside are invisible
                items.append(p)
                if len(items) >= 5000:
                    break
            items.sort()
            out = [self.rel(p) + ("/" if p.is_dir() else "") for p in items[:200]]
            more = f"\n[+{len(items) - 200} more]" if len(items) > 200 else ""
            return ("\n".join(out) or "(no matches)") + more
        p = self.sb.path(path, read=True)
        entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name))
        out = []
        for e in entries[:200]:
            if e.is_symlink() and not self.sb.inside(e, read=True):
                out.append(f"{e.name} -> (outside workspace, inaccessible)")
            elif e.is_dir():
                out.append(e.name + "/")
            else:
                try:
                    out.append(f"{e.name}  {e.stat().st_size}")
                except OSError:
                    out.append(e.name)
        more = f"\n[+{len(entries) - 200} more]" if len(entries) > 200 else ""
        return ("\n".join(out) or "(empty)") + more

    async def t_grep(self, pattern: str, path: str = ".", glob: str = "") -> str:
        p = self.sb.path(path, read=True)
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "-n", "--no-heading", "--color=never", "-M", "200", "--max-count", "30"]
            if glob:
                cmd += ["-g", glob]
            cmd += ["-e", pattern, str(p)]
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT, cwd=self.sb.root)
            out, _ = await proc.communicate()
            lines = out.decode("utf-8", "replace").replace(str(self.sb.root) + "/", "").splitlines()
            text = "\n".join(lines[:150])
            if len(lines) > 150:
                text += f"\n[+{len(lines) - 150} more matches; narrow the pattern or path]"
            return text or "(no matches)"
        rx = re.compile(pattern)
        hits: list[str] = []
        files = [p] if p.is_file() else (f for f in p.rglob(glob or "*") if f.is_file()
                                         and not (set(f.relative_to(p).parts) & SKIP_DIRS)
                                         and self.sb.inside(f, read=True))
        for f in files:
            try:
                for n, line in enumerate(f.read_text("utf-8").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(f)}:{n}:{line[:200]}")
                        if len(hits) >= 150:
                            return "\n".join(hits) + "\n[truncated; narrow the pattern or path]"
            except (UnicodeDecodeError, OSError):
                continue
        return "\n".join(hits) or "(no matches)"

    async def t_write(self, path: str, content: str, append: bool = False) -> str:
        p = self.sb.writable(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        existed = p.exists()
        before = p.read_text("utf-8", "replace") if existed else None
        after = (before or "") + content if append else content
        p.write_text(after)
        self._record(p, before, after)
        lines = after.count("\n") + (not after.endswith("\n") and bool(after))
        if append and existed:
            return f"appended {content.count(chr(10)) + 1} lines to {self.rel(p)} (now {lines} lines)"
        return f"{'overwrote' if existed else 'created'} {self.rel(p)} ({content.count(chr(10)) + 1} lines)"

    async def t_edit(self, path: str, old: str | None = None, new: str | None = None, all: bool = False,
                     edits: list | None = None) -> str:
        """One replacement (old/new), or several (edits) applied in order. All or nothing: when one of
        them does not match, the file is left as it was."""
        changes = edit_list(old, new, all, edits)
        p = self.sb.writable(path)
        text = after = p.read_text()
        count = 0
        for i, (o, n_, every) in enumerate(changes, 1):
            where = f"edit {i} of {len(changes)}: " if len(changes) > 1 else ""
            n = after.count(o)
            if n == 0:
                # Small models often get indentation/whitespace wrong: point at the closest line.
                first = o.strip().splitlines()[0] if o.strip() else ""
                near = difflib.get_close_matches(first, [l.strip() for l in after.splitlines()], 1, 0.6)
                hint = f" Closest line: {near[0]!r}. Read the file and copy text exactly." if near else \
                    " Read the file and copy the text exactly."
                undone = " Nothing was changed." if len(changes) > 1 else ""
                raise ValueError(f"{where}old text not found.{hint}{undone}")
            if n > 1 and not every:
                raise ValueError(f"{where}old text occurs {n} times; include more surrounding lines or set "
                                 f"all=true" + (". Nothing was changed." if len(changes) > 1 else ""))
            after = after.replace(o, n_) if every else after.replace(o, n_, 1)
            count += n if every else 1
        p.write_text(after)
        self._record(p, text, after)
        return f"edited {self.rel(p)} ({count} replacement{'s' * (count != 1)})"

    async def t_todo(self, items: str | list) -> str:
        lines = items if isinstance(items, list) else str(items).splitlines()
        todos = []
        for raw in lines:
            line = str(raw).strip().lstrip("-*").strip()
            if not line:
                continue
            status = "todo"
            for mark, st in (("[x]", "done"), ("[X]", "done"), ("[>]", "doing"), ("[~]", "doing"),
                             ("[-]", "doing"), ("[ ]", "todo"), ("[]", "todo")):
                if line.startswith(mark):
                    status, line = st, line[len(mark):].strip()
                    break
            todos.append((status, line))
        self.todos = todos
        done = sum(1 for s, _ in todos if s == "done")
        return f"todo list saved ({done}/{len(todos)} done)"

    async def diagnose(self, p: Path) -> str:
        """'[check: tool] no problems' or '[check: tool]' plus the first problems ('' if no checker)."""
        if not self.diagnostics:
            return ""
        if self.lsp:
            res = await self.lsp_pool.diagnose(self.sb, p)
            if res:
                name, lines = res
                if not lines:
                    return f"[check: {name}] no problems"
                more = f"\n[+{len(lines) - 12} more]" if len(lines) > 12 else ""
                return f"[check: {name}]\n" + "\n".join(l[:300] for l in lines[:12]) + more
        found = checker_for(p) if not self.sb.problem() else None
        if found:
            tool, template = found
            rel = shlex.quote(self.rel(p))
            out = await self.t_bash(template.format(f=rel), timeout=30)
            lines = [l for l in out.splitlines() if l.strip() and not l.startswith("[exit")]
            code = re.search(r"\[exit (\d+)", out)
            if code and code.group(1) == "0" and not lines:
                return f"[check: {tool}] no problems"
            if "command not found" in out:            # installed outside what the sandbox can see
                return ""
            more = f"\n[+{len(lines) - 12} more]" if len(lines) > 12 else ""
            return f"[check: {tool}]\n" + "\n".join(l[:300] for l in lines[:12]) + more
        res = parse_check(p)
        if not res:
            return ""
        tool, problem = res
        return f"[check: {tool}] " + (problem if problem else "no problems")

    async def t_bash(self, cmd: str, timeout: int | None = None, guard: bool = True) -> str:
        """Run a command in the sandbox. guard: a nested .git the command created is removed again
        (the user's own !commands pass guard=False)."""
        argv = self.sb.command(cmd, new_git=not guard)
        limit = timeout or self.bash_timeout
        proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT,
                                                    stdin=asyncio.subprocess.DEVNULL, env=self.sb.env(),
                                                    cwd=self.sb.root, start_new_session=True)
        chunks: list[str] = []
        size = 0

        async def pump() -> None:
            nonlocal size
            assert proc.stdout is not None
            while line := await proc.stdout.readline():
                text = line.decode("utf-8", "replace")
                if size < 2_000_000:                 # keep memory bounded on runaway output
                    chunks.append(text)
                    size += len(text)
                if self.on_output:
                    self.on_output(text)
            await proc.wait()

        try:
            await asyncio.wait_for(pump(), limit)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            chunks.append(f"\n[killed: timeout after {limit}s]")
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise
        text = "".join(chunks).rstrip()
        out = f"{text}\n[exit {proc.returncode}]" if text else f"[exit {proc.returncode}, no output]"
        if not self.sb.git_write:
            new = await asyncio.to_thread(self.sb.new_git_dirs)
            if guard and new:
                for g in new:
                    await asyncio.to_thread(_remove, g)
                self.sb.nested = None                # look again next time
                names = ", ".join(self.rel(g) for g in new)
                out += (f"\n[removed {names}: a git repository inside the project could run code outside "
                        f"the sandbox when the user runs git there. Ask the user to enable git_write if a "
                        f"nested repository is really needed.]")
        return out



def edit_list(old: str | None, new: str | None, all: bool = False,
              edits: list | None = None) -> list[tuple[str, str, bool]]:
    """The replacements of an edit call as (old, new, all), checked."""
    out: list[tuple[str, str, bool]] = []
    if old is not None or new is not None:
        out.append((old or "", new or "", bool(all)))
    for e in edits or []:
        if not isinstance(e, dict):
            raise ValueError("edits must be a list of {old, new} objects")
        out.append((str(e.get("old") or ""), str(e.get("new") or ""), bool(e.get("all", False))))
    if not out:
        raise ValueError("give old and new, or edits=[{old, new}, ...]")
    if any(not o for o, _, _ in out):
        raise ValueError("old text is empty: copy the exact text to replace")
    return out


def _remove(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)

# Syntax / lint checks run on a file right after write or edit, inside the same sandbox as bash (no
# network, nothing outside the workspace). The first available checker for the suffix wins; Python,
# JSON and TOML fall back to an in-process parse. Like an IDE's diagnostics: small models fix what they
# see in the same turn instead of leaving broken code behind.
CHECKERS: dict[tuple[str, ...], list[tuple[str, str]]] = {
    (".py",): [("ruff", "ruff check --no-cache --output-format concise --quiet {f}")],
    (".c", ".h"): [("gcc", "gcc -fsyntax-only -Wall -Wextra -I. -Iinclude -Isrc {f}"),
                   ("clang", "clang -fsyntax-only -Wall -Wextra -I. -Iinclude -Isrc {f}")],
    (".cpp", ".cc", ".cxx", ".hpp", ".hh"): [("g++", "g++ -std=c++20 -fsyntax-only -Wall -I. -Iinclude -Isrc {f}"),
                                             ("clang++", "clang++ -std=c++20 -fsyntax-only -Wall -I. -Iinclude -Isrc {f}")],
    (".js", ".mjs", ".cjs"): [("node", "node --check {f}")],
    (".sh", ".bash"): [("bash", "bash -n {f}")],
    (".go",): [("gofmt", "gofmt -e -l {f}")],
}


def checker_for(path: Path) -> tuple[str, str] | None:
    suffix = path.suffix.lower()
    for suffixes, options in CHECKERS.items():
        if suffix in suffixes:
            for tool, cmd in options:
                if shutil.which(tool):
                    return tool, cmd
    return None


def parse_check(path: Path) -> tuple[str, str] | None:
    """In-process syntax check for files without an external checker: (tool, problems or '')."""
    import ast
    import json as _json
    import tomllib
    suffix = path.suffix.lower()
    try:
        text = path.read_text("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        if suffix == ".py":
            ast.parse(text, str(path.name))
            return "python syntax", ""
        if suffix == ".json":
            _json.loads(text)
            return "json", ""
        if suffix == ".toml":
            tomllib.loads(text)
            return "toml", ""
    except SyntaxError as e:
        return "python syntax", f"{path.name}:{e.lineno}:{e.offset or 0}: {e.msg}"
    except ValueError as e:
        return suffix[1:], f"{path.name}: {e}"
    return None


def needs_approval(name: str, args: dict, allowed: set[str]) -> bool:
    """Does this call need user confirmation when approve=ask?"""
    if name in READ_ONLY_TOOLS:
        return False
    if name in ("write", "edit"):
        return "edit" not in allowed
    if name == "bash":
        cmd = str(args.get("cmd", "")).strip().replace("2>&1", "").replace("2>/dev/null", "")
        if not cmd:
            return False
        # Redirection, substitution or backgrounding: always confirm.
        if re.search(r"[<>`]|\$\(|(?<!&)&(?!&)|\n", cmd):
            return True
        # Pipelines/chains are fine when every segment is a safe read-only command.
        segments = _segments(cmd)
        if all(w is not None and (not w or _safe_words(w)) for w in segments):
            return False
        if len(segments) > 1 or not segments[0]:
            return True
        return f"bash:{segments[0][0]}" not in allowed
    return True


def _segments(cmd: str) -> list[list[str] | None]:
    """The commands of a pipeline or chain, each as the shell's words (quotes removed, so 'a;b' stays
    one word and '-o' is -o). [None] when the quoting cannot be told: then it is not safe."""
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|")
    lex.whitespace_split = True
    out: list[list[str] | None] = [[]]
    try:
        for tok in lex:
            if tok in (";", "&&", "||", "|", "&", ";;", "|&"):
                out.append([])
            else:
                out[-1].append(tok)
    except ValueError:
        return [None]
    return out


def _writes(words: list[str], short: str, longs: tuple[str, ...]) -> bool:
    for w in words:
        if w == "--":
            break
        if w.startswith("--"):
            name = w[2:].split("=", 1)[0]
            if name and any(n.startswith(name) for n in longs):
                return True
        elif w.startswith("-") and len(w) > 1 and set(w[1:]) & set(short):
            return True
    return False


def _safe_words(words: list[str]) -> bool:
    """A command that only reads: a safe program without options that make it write or run others."""
    cmd, rest = words[0], words[1:]
    if cmd == "git":
        if not rest or rest[0] not in SAFE_GIT:
            return False
        if rest[0] == "branch":                      # anything but listing creates, moves or deletes
            return set(rest[1:]) <= GIT_BRANCH_LISTING
        cmd, rest = f"git {rest[0]}", rest[1:]
    elif cmd == "find":
        return not (FIND_ACTIONS & set(rest))
    elif cmd not in SAFE_CMDS:
        return False
    if cmd == "uniq" and len([w for w in rest if not w.startswith("-") or w == "-"]) > 1:
        return False                                 # uniq IN OUT writes OUT
    short, longs = WRITING_OPTIONS.get(cmd, ("", ()))
    return not _writes(rest, short, longs)


def approval_key(name: str, args: dict) -> str:
    """What an 'always' answer whitelists: all file edits, or one bash program name."""
    if name == "bash":
        words = str(args.get("cmd", "")).split()
        return f"bash:{words[0] if words else ''}"
    return "edit"
