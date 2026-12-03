# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Textual front-end.

Look & feel: Claude Code-style transcript (● tool calls, ⎿ results, inline diffs, permission prompts,
whimsical spinner, mode cycling), OpenCode-style sidebar, LazyVim/lualine-style status line.
Default theme: tokyo-night (LazyVim's default colorscheme).
"""
from __future__ import annotations

import asyncio
import dataclasses
import difflib
import os
import random
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from textual import events, on, work
from textual.worker import get_current_worker
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from . import __version__, mascot, themes
from . import bench, gguf, setup, usage, zed
from . import server as srv
from .agent import Agent as _Agent
from .agent import INIT_PROMPT, INTERNAL, Agent, save_approval, saved_approvals
from .config import CONFIG_PATH, Config
from .llm import ServerError, Timings, images_of, text_of
from .logo import LOGO
from .markup import escape
from .picker import ProjectScreen, tilde
from .sandbox import MODES as SANDBOX_MODES
from .sandbox import SandboxError
from .tools import SKIP_DIRS, ToolResult, clip, normalize, parse_args

NUMBERED = re.compile(r"^\d+\t")                  # a line of read's output
EFFORTS = ("none", "minimal", "low", "medium", "high", "max")
SPIN = "·✢✳✶✻✽✻✶✳✢"
VERBS = ("Transmuting", "Distilling", "Brewing", "Calcinating", "Pondering", "Divining", "Conjuring",
         "Simmering", "Mulling", "Deciphering", "Scrying", "Steeping", "Kindling", "Tinkering")
# Nerd Font glyphs (Font Awesome range, present in every Nerd Font) with plain fallbacks.
NERD = {"read": "\uf15c", "ls": "\uf07b", "grep": "\uf002", "edit": "\uf044", "write": "\uf0c7",
        "bash": "\uf120", "todo": "\uf0ae", "ask": "\uf128", "ctx": "\uf080", "bolt": "\uf0e7",
        "clock": "\uf017", "files": "\uf0c5", "server": "\uf233", "branch": "\ue0a0", "folder": "\uf07c",
        "chip": "\uf2db", "build": "\uf0ad", "plan": "\uf0eb", "edits": "\uf040", "auto": "\uf0e7",
        "lock": "\uf023", "user": "\uf007", "think": "\uf0eb"}
PLAIN = {"branch": "⎇", "clock": "⏱"}
LABEL = {"read": "Read", "ls": "List", "grep": "Search", "edit": "Update", "write": "Write",
         "bash": "Bash", "todo": "Update Todos", "ask": "Ask"}

COMMANDS: list[tuple[str, str]] = [
    ("help", "Show commands and shortcuts"),
    ("clear", "Start a new session"),
    ("compact", "Summarize history to free context"),
    ("context", "Where the context window goes (grid like Claude Code)"),
    ("usage", "Tokens, time, VRAM and energy: this session, today, this week"),
    ("setup", "Find llama-server and models on this computer and make a server profile"),
    ("zed", "Open this project in Zed, with Hermeticus in its agent panel · /zed FILE[:LINE]"),
    ("ctx", "Context size: /ctx shows the VRAM cost · /ctx 48k restarts the server with it"),
    ("bench", "Speed per server config · /bench agent [--vs FLAGS] · /bench sweep [GRID]"),
    ("resume", "Resume a saved session (d deletes one)"),
    ("sessions", "Sessions of every project: resume or delete"),
    ("cd", "Switch project dir: /cd path · /cd - back · /cd picks · --carry"),
    ("add-dir", "Let the agent READ another directory: /add-dir PATH · --remove PATH"),
    ("init", "Generate AGENTS.md for this project"),
    ("memory", "Show AGENTS.md (add lines with #note)"),
    ("plan", "Plan mode: read-only"),
    ("build", "Build mode: edit and run"),
    ("approve", "ask | edits | auto"),
    ("sandbox", "strict (no network) | net"),
    ("undo", "Rewind the last turn and restore files it changed"),
    ("diff", "Changes in the working tree (git) or of this session"),
    ("image", "Attach the clipboard's image (or /image PATH) to your next message"),
    ("commit", "Commit everything with a message written by the model (you confirm) · /commit MSG"),
    ("hooks", "Hooks from hooks.toml: list · /hooks trust"),
    ("copy", "Copy the last answer to the clipboard"),
    ("effort", "Thinking budget: none … max"),
    ("theme", "Switch color theme"),
    ("model", "Pick a model: Ollama models and llama.cpp profiles · /model NAME"),
    ("server", "Model servers: start|stop|restart|logs|profile|enable|disable [name] · use N · save"),
    ("todos", "Show the task list"),
    ("export", "Save transcript as Markdown"),
    ("sidebar", "Toggle the sidebar (ctrl+b)"),
    ("verbose", "Toggle full tool output and thinking (ctrl+o)"),
    ("mascot", "Toggle the pixel angel in the sidebar"),
    ("exit", "Quit"),
]
ALIASES = {"tokens": "context", "cost": "usage", "stats": "usage", "new": "clear", "quit": "exit", "q": "exit",
           "h": "help", "?": "help", "think": "verbose", "rewind": "undo"}

HELP = """\
### Shortcuts
| key | action |
|---|---|
| `enter` / `ctrl+j` | send / new line |
| `shift+tab`, `tab` | cycle mode: build → accept edits → plan |
| `esc` | interrupt · close popup · clear input |
| `ctrl+o` | full tool output and thinking |
| `ctrl+b` | sidebar · `ctrl+l` clear screen · `ctrl+c` ×2 quit |
| `/cd path`, `/cd -` | switch project (tab completes folders; the session here is parked) |
| `@path` | attach a file · `!cmd` run shell (not sent to model) · `#note` remember in AGENTS.md |

Custom commands: put `name.md` in `.hermeticus/commands/` (project) or `~/.config/hermeticus/commands/`;
the first line is the description, `$ARGUMENTS` is replaced with what you type after `/name`.

### Commands
""" + "\n".join(f"- `/{n}`: {d}" for n, d in COMMANDS)


# ---------------------------------------------------------------- helpers
def k(n: float) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(int(n))


def kib(n: int) -> str:
    """Context sizes the way llama.cpp users write them: 32768 -> '32k'."""
    if n and n % (1 << 20) == 0:
        return f"{n >> 20}M"
    return f"{n // 1024}k" if n and n % 1024 == 0 else k(n)


def dur(s: float) -> str:
    """Short durations: 4s, 12m, 1h05m."""
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def parse_size(text: str) -> int:
    """'48k' -> 49152, '1m' -> 1048576, '32768' -> 32768 (0 if not a size)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kKmM]?)", text.strip())
    if not m:
        return 0
    mult = {"": 1, "k": 1024, "m": 1024 * 1024}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


def save_setting(key: str, value) -> str:
    """Set one top-level key in config.toml, keeping every other line (and comments) as they are.
    Returns the path, or '' if it could not be written."""
    line = f"{key} = {srv._toml_value(value)}"
    try:
        lines = CONFIG_PATH.read_text().splitlines() if CONFIG_PATH.exists() else []
        for i, l in enumerate(lines):
            if "=" in l and l.split("=", 1)[0].strip() == key and not l.lstrip().startswith("#"):
                lines[i] = line
                break
        else:                                   # top-level keys must come before any [table]
            idx = next((i for i, l in enumerate(lines) if l.strip().startswith("[")), len(lines))
            lines.insert(idx, line)
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text("\n".join(lines) + "\n")
        return str(CONFIG_PATH)
    except OSError:
        return ""


def answered(si) -> bool:
    """The server told us anything about its model (llama.cpp or any OpenAI-compatible server)."""
    return si.n_ctx > 0 or si.model not in ("", "?")


def same_url(a: str, b: str) -> bool:
    norm = lambda u: u.rstrip("/").replace("localhost", "127.0.0.1")  # noqa: E731
    return norm(a) == norm(b)


def dir_candidates(root: Path, partial: str, limit: int = 10) -> list[str]:
    """Folder completions for /cd: what the user typed so far, completed with subdirectory names."""
    if not partial or partial == "-":
        return []
    stem = "" if partial.endswith("/") else partial.rsplit("/", 1)[-1]
    if stem in ("~", ".", ".."):
        return []
    head = partial[:len(partial) - len(stem)]
    parent = Path(os.path.expanduser(head)) if head else root
    if not parent.is_absolute():
        parent = root / parent
    try:
        names = [e.name for e in os.scandir(parent)
                 if e.is_dir() and (stem.startswith(".") or not e.name.startswith("."))]
    except OSError:
        return []
    sl = stem.lower()
    hits = sorted((n for n in names if n.lower().startswith(sl)), key=lambda n: (n.lower() != sl, n.lower()))
    return [head + n for n in hits[:limit]]


def short_path(p: Path, width: int = 40) -> str:
    home = str(Path.home())
    s = str(p)
    s = "~" + s[len(home):] if s.startswith(home) else s
    return s if len(s) <= width else "…" + s[-(width - 1):]


def git_branch(root: Path) -> str:
    for d in (root, *root.parents):
        head = d / ".git" / "HEAD"
        if head.is_file():
            ref = head.read_text().strip()
            return ref.rsplit("/", 1)[-1] if ref.startswith("ref:") else ref[:7]
    return ""


def list_files(root: Path) -> list[str]:
    rg = shutil.which("rg")
    if rg:
        try:
            out = subprocess.run([rg, "--files", "--hidden", "-g", "!.git"], cwd=root, capture_output=True,
                                 text=True, timeout=3).stdout.splitlines()
            return sorted(out)[:20000]
        except (OSError, subprocess.TimeoutExpired):
            pass
    files: list[str] = []
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        files += [os.path.relpath(os.path.join(d, n), root) for n in names]
        if len(files) > 20000:
            break
    return sorted(files)


def fuzzy(query: str, items: list[str], limit: int = 8) -> list[str]:
    """Basename substring > path substring > subsequence; shorter paths first."""
    q = query.lower()
    scored = []
    for it in items:
        low = it.lower()
        base = low.rsplit("/", 1)[-1]
        if q in base:
            scored.append((0, base.index(q), len(it), it))
        elif q in low:
            scored.append((1, 0, len(it), it))
        else:
            pos = 0
            for ch in q:
                pos = low.find(ch, pos) + 1
                if not pos:
                    break
            else:
                scored.append((2, 0, len(it), it))
    return [s[-1] for s in sorted(scored)[:limit]]


def tool_args(name: str, args: dict) -> str:
    if name == "bash":
        cmd = str(args.get("cmd", "")).replace("\n", " ⏎ ")
        return cmd if len(cmd) <= 110 else cmd[:109] + "…"
    if name == "read":
        rng = ""
        if "offset" in args or "limit" in args:
            o, n = args.get("offset") or 1, args.get("limit") or 200
            if isinstance(o, int) and isinstance(n, int):
                rng = f" · lines {o}-{o + n - 1}"
        return f"{args.get('path', '')}{rng}"
    if name in ("write", "edit", "ls"):
        return str(args.get("path", "."))
    if name == "grep":
        where = f', path: "{args["path"]}"' if args.get("path") not in (None, "", ".") else ""
        return f'pattern: "{args.get("pattern", "")}"{where}'
    return ""


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
MAX_IMAGE = 10 << 20
# @shot.png, a bare path, a quoted path ('…/a b.png', as terminals paste dragged files) or one with
# escaped spaces (a\\ b.png); file:// URIs too
IMAGE_PATH = re.compile(
    r"""(?:^|(?<=\s))@?(?:(['"])((?:file://)?[^'"]+?\.(?:png|jpe?g|webp|gif|bmp))\1"""
    r"""|((?:file://)?(?:\\ |[^\s'"])+?\.(?:png|jpe?g|webp|gif|bmp)))(?=\s|$)""", re.IGNORECASE)


def image_paths(text: str) -> list[str]:
    return [(m.group(2) or m.group(3).replace("\\ ", " ")) for m in IMAGE_PATH.finditer(text)]


def image_mime(data: bytes) -> str:
    """The image type from its first bytes ('' if it is not an image we can send)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"BM":
        return "image/bmp"
    return ""


def image_uri(data: bytes) -> str:
    import base64
    mime = image_mime(data)
    if not mime:
        raise ValueError("not a PNG, JPEG, GIF, WebP or BMP image")
    if len(data) > MAX_IMAGE:
        raise ValueError(f"image too large ({len(data) >> 20} MB; the limit is {MAX_IMAGE >> 20} MB)")
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def clipboard_image() -> bytes:
    """An image from the clipboard (Wayland wl-paste, or X11 xclip); b'' if there is none."""
    for lister, getter in ((["wl-paste", "--list-types"], ["wl-paste", "--no-newline", "--type"]),
                           (["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
                            ["xclip", "-selection", "clipboard", "-o", "-t"])):
        if not shutil.which(lister[0]):
            continue
        try:
            types = subprocess.run(lister, capture_output=True, text=True, timeout=5).stdout.split()
            kind = next((t for t in ("image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp") if t in types), "")
            if kind:
                return subprocess.run(getter + [kind], capture_output=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
    return b""


def check_markup(text: str) -> str:
    """The [check: …] and [hook …] lines Hermeticus adds to an edit's result, for the transcript."""
    out, lines = [], text.splitlines()
    for i, line in enumerate(lines):
        if m := re.match(r"\[check: ([^\]]+)\]\s*(.*)", line):
            tool, rest = m.groups()
            if rest == "no problems":
                out.append(f"[$success]✓[/] [dim]{escape(tool)}: no problems[/]")
            else:
                problems = [l for l in ([rest] if rest else []) + lines[i + 1:i + 13]
                            if l.strip() and not l.startswith("[")]
                first = problems[0] if problems else "problems"
                more = f" [dim](+{len(problems) - 1})[/]" if len(problems) > 1 else ""
                out.append(f"[$error]✗[/] {escape(tool)}: {escape(first[:160])}{more}")
        elif m := re.match(r"\[hook (.+): (ok|exit -?\d+)\]", line):
            ok = m.group(2) == "ok"
            out.append(f"{'[$success]✓[/]' if ok else '[$warning]![/]'} [dim]hook {escape(m.group(1))}: "
                       f"{escape(m.group(2))}[/]")
    return ("\n" + "\n".join(out)) if out else ""


def user_file_path() -> Path:
    from .hooks import user_file
    return user_file()


def git(root: Path, *args: str, timeout: int = 20) -> subprocess.CompletedProcess:
    """git without the repository's external diff drivers, pagers or colour (it is Hermeticus that runs
    it, as you, outside the sandbox)."""
    return subprocess.run(["git", "-c", "core.pager=cat", "-c", "diff.external=", "-c", "color.ui=never",
                           *args], cwd=root, capture_output=True, text=True, timeout=timeout)


def diff_markup(lines: list[str], limit: int = 14) -> str:
    out = []
    for l in lines[:limit]:
        if l.startswith("@@"):
            out.append(f"[dim]{escape(l)}[/]")
        elif l.startswith("+"):
            out.append(f"[$success on $success 12%]{escape(l)}[/]")
        elif l.startswith("-"):
            out.append(f"[$error on $error 12%]{escape(l)}[/]")
        else:
            out.append(f"[dim]{escape(l)}[/]")
    if len(lines) > limit:
        out.append(f"[dim]… +{len(lines) - limit} lines[/]")
    return "\n".join(out)


def todo_markup(todos: list[tuple[str, str]]) -> str:
    rows = []
    for st, text in todos:
        t = escape(text)
        if st == "done":
            rows.append(f"[$success]✓[/] [dim strike]{t}[/]")
        elif st == "doing":
            rows.append(f"[$warning]◐[/] [b]{t}[/]")
        else:
            rows.append(f"[dim]○ {t}[/]")
    return "\n".join(rows) or "[dim](empty)[/]"


ICONS: dict[str, str] = dict(NERD)


def ic(key: str) -> str:
    return ICONS.get(key, "")


def tool_head(name: str, args: dict, color: str) -> str:
    arg = tool_args(name, args)
    icon = ICONS.get(name) or "●"
    return f"[{color}]{icon}[/] [b]{escape(LABEL.get(name, name))}[/]" + (f"([dim]{escape(arg)}[/])" if arg else "")


def elbow(body: str) -> Horizontal:
    """Claude Code-style result block: a '⎿' gutter column, so multi-line bodies stay aligned."""
    return Horizontal(Static("⎿ ", classes="elbow"), Static(body, classes="subbody"), classes="sub")


# ---------------------------------------------------------------- modals
class Box(ModalScreen[str]):
    """Base for bottom-anchored, Claude Code-like dialogs."""

    def action_cancel(self) -> None:
        self.dismiss("")


class PermissionScreen(Box):
    BINDINGS = [Binding("1", "choose(0)", show=False), Binding("2", "choose(1)", show=False),
                Binding("3", "choose(2)", show=False), Binding("4", "choose(3)", show=False)]

    def __init__(self, name: str, args: dict, sandbox: str):
        super().__init__()
        self.tool, self.args, self.sandbox = name, args, sandbox

    def compose(self) -> ComposeResult:
        a = self.args
        if self.tool == "edit":
            pairs = [(a.get("old"), a.get("new"))] if "old" in a or "new" in a else []
            pairs += [(e.get("old"), e.get("new")) for e in a.get("edits") or [] if isinstance(e, dict)]
            d = [l for o, n in pairs for l in list(difflib.unified_diff(
                str(o or "").splitlines(), str(n or "").splitlines(), lineterm="", n=0))[2:]]
            body = f"[b]{escape(str(a.get('path')))}[/]\n" + diff_markup([l for l in d if not l.startswith("@@")], 20)
            title, what = "Edit file", "file edits"
        elif self.tool == "write":
            lines = str(a.get("content", "")).splitlines()
            body = f"[b]{escape(str(a.get('path')))}[/] [dim]({len(lines)} lines)[/]\n" + "\n".join(
                f"[dim]{i:>3}[/] {escape(l)}" for i, l in enumerate(lines[:14], 1))
            if len(lines) > 14:
                body += f"\n[dim]… +{len(lines) - 14} lines[/]"
            title, what = "Create file", "file edits"
        else:
            cmd = str(a.get("cmd", ""))
            body = f"[b]{escape(cmd)}[/]\n[dim]sandbox: {self.sandbox}[/]"
            title, what = "Bash command", f"[b]{escape(cmd.split()[0]) if cmd.split() else ''}[/] commands"
        with Vertical(id="perm", classes="box warn") as box:
            box.border_title = title
            yield Static(body, id="perm-body")
            yield Static("Do you want to proceed?", classes="q")
            yield OptionList(Option("1. Yes"), Option(f"2. Yes, and don't ask again for {what} this session"),
                             Option(f"3. Yes, and always allow {what} in this project"),
                             Option("4. No, and tell Hermeticus what to do differently [dim](esc)[/]"),
                             id="perm-opts")
            yield Input(placeholder="What should it do instead? (enter sends, empty = just deny)", id="perm-fb")

    def on_mount(self) -> None:
        self.query_one("#perm-fb").display = False
        self.query_one("#perm-opts").focus()

    @on(OptionList.OptionSelected, "#perm-opts")
    def selected(self, ev: OptionList.OptionSelected) -> None:
        self.action_choose(ev.option_index)

    def action_choose(self, i: int) -> None:
        if i == 0:
            self.dismiss("y")
        elif i == 1:
            self.dismiss("a")
        elif i == 2:
            self.dismiss("p")
        else:
            fb = self.query_one("#perm-fb", Input)
            fb.display = True
            fb.focus()

    @on(Input.Submitted, "#perm-fb")
    def feedback(self, ev: Input.Submitted) -> None:
        self.dismiss("n:" + ev.value.strip() if ev.value.strip() else "n")

    def action_cancel(self) -> None:
        fb = self.query_one("#perm-fb", Input)
        self.dismiss("n:" + fb.value.strip() if fb.display and fb.value.strip() else "n")


class AskScreen(Box):
    def __init__(self, question: str, options: list[str]):
        super().__init__()
        self.question, self.options = question, options

    def compose(self) -> ComposeResult:
        with Vertical(id="ask", classes="box info") as box:
            box.border_title = "Question"
            yield Static(escape(self.question), classes="q")
            if self.options:
                yield OptionList(*[Option(f"{i}. {escape(o)}") for i, o in enumerate(self.options, 1)],
                                 id="ask-opts")
            yield Input(placeholder="Type an answer (or a number) · esc to skip", id="ask-in")

    def on_mount(self) -> None:
        (self.query_one("#ask-opts") if self.options else self.query_one("#ask-in")).focus()

    def on_key(self, ev: events.Key) -> None:
        if isinstance(self.focused, Input) or not ev.character:
            return
        if ev.character.isdigit() and 1 <= int(ev.character) <= len(self.options):
            self.dismiss(self.options[int(ev.character) - 1])
        elif ev.character.isprintable() and ev.character != " ":
            inp = self.query_one("#ask-in", Input)
            inp.focus()
            inp.insert_text_at_cursor(ev.character)
            ev.stop()

    @on(OptionList.OptionSelected, "#ask-opts")
    def selected(self, ev: OptionList.OptionSelected) -> None:
        self.dismiss(self.options[ev.option_index])

    @on(Input.Submitted, "#ask-in")
    def submitted(self, ev: Input.Submitted) -> None:
        v = ev.value.strip()
        if v.isdigit() and 1 <= int(v) <= len(self.options):
            v = self.options[int(v) - 1]
        self.dismiss(v)


class PickerScreen(Box):
    """Generic list picker (sessions, themes, effort) with optional live preview."""

    def __init__(self, title: str, items: list[tuple[str, str]], on_highlight=None, current: int = 0):
        super().__init__()
        self.title_text, self.items, self.on_hl, self.current = title, items, on_highlight, current

    def compose(self) -> ComposeResult:
        with Vertical(id="picker", classes="box info") as box:
            # a title longer than the frame would be cut: long questions go inside the box
            fits = len(self.title_text) <= min(90, self.app.size.width - 10)
            if fits:
                box.border_title = escape(self.title_text)
            else:
                yield Static(escape(self.title_text), classes="q")
            yield OptionList(*[Option(label) for label, _ in self.items], id="pick")
            yield Static(self.HINT, id="pick-hint")

    HINT = "[dim]↑↓ select · enter confirm · esc cancel[/]"

    def on_mount(self) -> None:
        ol = self.query_one("#pick", OptionList)
        ol.highlighted = self.current
        ol.focus()

    @on(OptionList.OptionHighlighted, "#pick")
    def hl(self, ev: OptionList.OptionHighlighted) -> None:
        if self.on_hl:
            self.on_hl(self.items[ev.option_index][1])

    @on(OptionList.OptionSelected, "#pick")
    def sel(self, ev: OptionList.OptionSelected) -> None:
        self.dismiss(self.items[ev.option_index][1])


class CountdownPicker(PickerScreen):
    """A picker that takes the highlighted item by itself after some seconds; any key stops the clock."""

    def __init__(self, title: str, items: list[tuple[str, str]], seconds: int, current: int = 0):
        super().__init__(title, items, current=current)
        self.left = seconds
        self.timer = None

    def on_mount(self) -> None:
        super().on_mount()
        if self.left > 0:
            self.timer = self.set_interval(1.0, self._tick)
            self._show()

    def _show(self) -> None:
        hint = self.query_one("#pick-hint", Static)
        if self.timer is None:
            hint.update(self.HINT)
            return
        ol = self.query_one("#pick", OptionList)
        label = re.sub(r"(?<!\\)\[[^\]]*\]", "", self.items[ol.highlighted or 0][0]).split("  ")[0].replace("\\[", "[")
        hint.update(f"[b]{escape(label)}[/] starts in {self.left} s [dim]· any key stops the countdown · "
                    f"enter now · esc cancel[/]")

    def stop(self) -> None:
        if self.timer is not None:
            self.timer.stop()
            self.timer = None
            self._show()

    def _tick(self) -> None:
        self.left -= 1
        if self.left > 0:
            self._show()
            return
        ol = self.query_one("#pick", OptionList)
        self.stop()
        self.dismiss(self.items[ol.highlighted or 0][1])

    def on_key(self, event) -> None:
        if event.key != "enter":
            self.stop()

    @on(OptionList.OptionHighlighted, "#pick")
    def moved(self, ev: OptionList.OptionHighlighted) -> None:
        if ev.option_index != self.current:
            self.stop()


class BenchUI:
    """Agent UI for /bench agent: progress goes to the spinner, approvals are automatic."""

    def __init__(self, app: "HermeticusApp", tag: str):
        self.app, self.tag, self.step, self.notes = app, tag, 0, []

    def _p(self, what: str) -> None:
        self.app.phase = f"bench {self.step}/3 · {what}"

    def reasoning(self, text: str) -> None:
        self.app.stream_tokens += 1
        self._p("thinking")

    def content(self, text: str) -> None:
        self.app.stream_tokens += 1
        self._p("writing")

    def tool_call(self, name: str, args: dict) -> None:
        self._p(f"running {name}")

    def tool_result(self, name: str, args: dict, result) -> None:
        self._p("prefill")

    def request_done(self, t) -> None:
        pass

    def info(self, text: str) -> None:
        self.notes.append(text)

    async def confirm(self, name: str, args: dict) -> str:
        return "y"

    async def ask(self, question: str, options: list[str]) -> str:
        return options[0] if options else "go ahead"


class SessionScreen(PickerScreen):
    """Saved sessions: enter resumes, d deletes the highlighted one (after a confirmation)."""
    HINT = "[dim]↑↓ select · enter resume · [b]d[/b] delete · esc cancel[/]"
    BINDINGS = [Binding("d", "delete", show=False), Binding("delete", "delete", show=False)]

    def __init__(self, title: str, items: list[tuple[str, str]], delete):
        super().__init__(title, items)
        self.delete = delete                      # path -> error text ('' when deleted)

    def action_delete(self) -> None:
        ol = self.query_one("#pick", OptionList)
        i = ol.highlighted
        if i is None or i >= len(self.items):
            return
        label, path = self.items[i]

        def confirmed(answer: str | None) -> None:
            if answer != "y":
                return
            if err := self.delete(path):
                self.notify(err, severity="error", markup=False)
                return
            del self.items[i]
            if not self.items:
                self.dismiss("")
                return
            ol.set_options([Option(lb) for lb, _ in self.items])
            ol.highlighted = min(i, len(self.items) - 1)
        self.app.push_screen(PickerScreen("Delete this session for good? It cannot be undone.",
                                          [("Keep it", ""), (f"[$error]Delete[/]  {label}", "y")]), confirmed)


# ---------------------------------------------------------------- prompt
class PromptArea(TextArea):
    class Submitted(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def __init__(self, **kw):
        super().__init__(soft_wrap=True, show_line_numbers=False, highlight_cursor_line=False, **kw)
        self.past: list[str] = []
        self.pos = 0

    def remember(self, text: str) -> None:
        if text and (not self.past or self.past[-1] != text):
            self.past.append(text)
        self.pos = len(self.past)

    def _hist(self, d: int) -> None:
        self.pos = max(0, min(len(self.past), self.pos + d))
        self.load_text(self.past[self.pos] if self.pos < len(self.past) else "")
        self.move_cursor(self.document.end)

    async def _on_key(self, event: events.Key) -> None:
        app: HermeticusApp = self.app  # type: ignore[assignment]
        key = event.key
        handled = True
        if app.popup_open and key in ("up", "down", "enter"):
            app.popup_key(key)
        elif key == "enter":
            self.post_message(self.Submitted(self.text))
        elif key in ("shift+enter", "ctrl+j", "alt+enter"):
            self.insert("\n")
        elif key == "up" and self.cursor_location[0] == 0 and self.past:
            self._hist(-1)
        elif key == "down" and self.cursor_location[0] == self.document.line_count - 1 \
                and self.pos < len(self.past):
            self._hist(1)
        else:
            handled = False
        if handled:
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)


# ---------------------------------------------------------------- app
class HermeticusApp(App):
    TITLE = "Hermeticus"
    CSS = """
    Screen { layout: vertical; background: $background; }
    #body { height: 1fr; }
    #main { width: 1fr; }
    #log { height: 1fr; padding: 0 2 0 1; scrollbar-size-vertical: 1; scrollbar-color: $panel; }
    #sidebar { width: 38; background: $surface; padding: 1 2; scrollbar-size-vertical: 0; }

    #welcome-logo { width: auto; padding: 0 2 0 0; }
    #welcome-text { width: auto; height: auto; }
    #welcome { border: round $primary; padding: 0 2; margin: 1 0 0 0; width: auto; max-width: 140;
               height: auto; }
    #tips { color: $foreground-muted; margin: 0 0 0 1; }
    .user { margin: 1 0 0 0; padding: 0 1; background: $surface; border-left: outer $primary; height: auto; }
    .msg { height: auto; margin: 1 0 0 0; }
    .dot { width: 2; color: $foreground; }
    .md { margin: 0; padding: 0; background: transparent; width: 1fr; height: auto; }
    .think { height: auto; margin: 1 0 0 0; color: $foreground-muted; }
    .tool { height: auto; margin: 1 0 0 0; }
    .sub { padding: 0 0 0 2; color: $foreground-muted; height: auto; }
    .elbow { width: 3; color: $foreground-muted; }
    .subbody { width: 1fr; height: auto; }
    .live { padding: 0 0 0 5; height: auto; }
    .detail { display: none; padding: 0 0 0 5; color: $foreground-muted; height: auto; }
    Screen.verbose .detail { display: block; }
    .info { margin: 1 0 0 0; height: auto; }
    .note { margin: 1 0 0 0; height: auto; }

    #status { height: auto; }
    #mini { width: 20; height: 7; padding: 0 0 0 2; display: none; }
    #spinner { height: 1; width: 1fr; padding: 0 2; display: none; }
    #spinner.on { display: block; }
    #status.mini #spinner { margin: 3 0 0 0; padding: 0 1; }
    #angel { dock: bottom; height: 13; width: 33; margin: 1 0 0 0; background: $surface; }
    #queue { height: auto; padding: 0 2; display: none; }
    PromptArea { height: auto; min-height: 3; max-height: 12; border: round $panel; padding: 0 1;
                 background: $background; margin: 0 1; border-title-color: $foreground-muted;
                 border-subtitle-color: $foreground-muted; }
    PromptArea:focus { border: round $primary; border-title-color: $primary; }
    PromptArea.plan, PromptArea.plan:focus { border: round $warning; border-title-color: $warning; }
    PromptArea.edits, PromptArea.edits:focus { border: round $success; border-title-color: $success; }
    PromptArea.bash, PromptArea.bash:focus { border: round $error; border-title-color: $error; }
    PromptArea.memory, PromptArea.memory:focus { border: round $secondary; border-title-color: $secondary; }
    #popup { display: none; height: auto; max-height: 10; margin: 0 1; border: round $panel;
             background: $surface; padding: 0; }
    #popup.on { display: block; }
    #hints { height: 1; padding: 0 2; }
    #hint-l { width: 1fr; }
    #hint-r { width: auto; color: $foreground-muted; }
    #lualine { height: 1; background: $surface; }
    #ll-l { width: 1fr; }
    #ll-r { width: auto; }

    Box { align: center bottom; background: $background 50%; }
    .box { width: 100%; height: auto; max-height: 80%; margin: 0 1 3 1; padding: 0 1; background: $surface; }
    .box.warn { border: round $warning; border-title-color: $warning; border-title-style: bold; }
    .box.info { border: round $secondary; border-title-color: $secondary; border-title-style: bold; }
    .box .q { margin: 1 0 0 0; text-style: bold; }
    .box OptionList { height: auto; max-height: 16; border: none; background: $surface; padding: 0; }
    .box Input { margin: 1 0 0 0; }
    #perm-body { max-height: 24; overflow-y: auto; }
    #picker { width: 100; max-width: 100%; margin: 0 0 6 0; }
    """
    BINDINGS = [
        Binding("shift+tab", "cycle_mode", "mode", priority=True),
        Binding("tab", "tab", "mode", priority=True),
        Binding("escape", "escape", "stop", priority=True),
        Binding("ctrl+c", "ctrl_c", "quit", priority=True),
        Binding("ctrl+o", "verbose", "verbose", priority=True),
        Binding("ctrl+b", "sidebar", "sidebar", priority=True),
        Binding("ctrl+l", "clear_log", "clear", priority=True),
    ]

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.agent = Agent(cfg, self)
        self.busy = False
        self.phase = ""
        self.verb = VERBS[0]
        self.spin = 0
        self.turn_started = 0.0
        self.stream_tokens = 0
        self.online = False
        self.worker = None
        self.queue: list[str] = []
        self.files: list[str] = []
        self.files_at = 0.0
        self.popup_items: list[str] = []
        self.popup_kind = ""
        self.branch = git_branch(self.agent.root)
        self.last_ctrl_c = 0.0
        self.servers: list[srv.Detected] = []        # last scan of local model servers
        self.detected: srv.Detected | None = None    # the one we talk to (flags, pid)
        self.gpu_list: list[srv.Gpu] = []
        self.tried = False                                # the first connection attempt is over
        self.started_pids: list[int] = []            # servers this TUI launched
        self._kv_pending = False                     # the conversation's cache was parked on disk: load it back
        self._kv_checked = False                     # startup: tried to restore the resumed session's cache
        self.pending_images: list[str] = []          # /image: data: URIs for the next message
        self._hooks_checked = False
        self._quitting = False
        self._kv_mark = 0                            # stats.requests when slot and cache file last agreed
        self.bench_key: dict = {}                     # profile + flags hash attached to measurements
        self.energy_j = 0.0                           # GPU/APU energy while the agent worked (this session)
        self.power_now: list[tuple[str, float]] = []
        self._p_last = 0.0
        # mascot state: pose shown after a turn ends (cheer/sad) or for /dance, until mascot_until
        self.mascot_pose = "cheer"
        self.mascot_until = 0.0
        self.m_pose, self.m_frame, self.m_tick, self.m_tok = "", 0, 0, 0
        # widgets of the response currently being streamed
        self.think_box: Vertical | None = None
        self.think_head: Static | None = None
        self.think_body: Static | None = None
        self.think_started = 0.0
        self.buf_think = ""
        self.md: Markdown | None = None
        self.tool_head: Static | None = None
        self.tool_box: Vertical | None = None
        self.live: Static | None = None
        self.resumed = False
        self.custom: dict[str, tuple[str, str]] = {}      # /name -> (description, prompt template)
        themes.register(self)
        if not cfg.nerd_font:
            ICONS.clear()
            ICONS.update(PLAIN)

    # ---- layout ----
    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with Vertical(id="main"):
                yield VerticalScroll(id="log")
                with Horizontal(id="status"):
                    yield Static(id="mini")
                    yield Static(id="spinner")
                yield Static(id="queue")
                yield PromptArea(id="prompt")
                yield OptionList(id="popup")
                with Horizontal(id="hints"):
                    yield Static(id="hint-l")
                    yield Static(id="hint-r")
            yield VerticalScroll(Static(id="side"), Static(id="angel"), id="sidebar")
        with Horizontal(id="lualine"):
            yield Static(id="ll-l")
            yield Static(id="ll-r")

    async def on_mount(self) -> None:
        if self.cfg.theme in self.available_themes:
            self.theme = self.cfg.theme
        self.query_one("#prompt").focus()
        self.load_custom_commands()
        await self._mount(self._welcome_box())
        if self.resumed:
            await self.replay(keep_welcome=True)
        await self._mount(Static("[dim]Tips: [b]@[/b] attach files · [b]![/b] shell · [b]#[/b] remember · "
                                 "[b]shift+tab[/b] modes · [b]/[/b] commands[/]", id="tips"))
        self.set_interval(0.12, self.tick_spinner)
        self.set_interval(1.0, self.refresh_bars)
        self.set_interval(3.0, self.poll_gpus)
        self.set_interval(2.0, self.sample_power)
        self.poll_gpus()
        self.apply_mode_style()
        self.refresh_bars()
        self.connect()

    def on_resize(self, ev: events.Resize) -> None:
        self.query_one("#sidebar").display = self.cfg.sidebar and ev.size.width >= 110
        self.refresh_bars()

    def _welcome_box(self) -> Horizontal:
        logo = Static(LOGO.strip("\n"), id="welcome-logo")
        logo.display = self.size.width >= 100        # hide the art on narrow terminals
        return Horizontal(logo, Static(self._welcome(), id="welcome-text"), id="welcome")

    def _welcome(self) -> str:
        si = self.agent.server
        if not self.online:
            model = "[dim]no model server[/]" if self.tried else "[dim]connecting…[/]"
        elif si.build:
            engine = escape(si.build) if si.backend == "ollama" else f"llama.cpp {escape(si.build)}"
            model = f"{escape(si.model)} · {escape(si.ftype)} · {k(si.n_ctx)} ctx · {engine}"
        else:
            model = f"{escape(si.model)} · [dim]OpenAI-compatible server (not llama.cpp)[/]"
        sandbox = (f"[$success]{ic('lock')} confined to this directory[/] [dim]· shell: {self.agent.sandbox.kind} "
                   f"{self.agent.sandbox.describe()}{' + network' if self.cfg.sandbox == 'net' else ', no network'}[/]")
        return (f"[b $primary]☿[/] [b]Welcome to Hermeticus[/]\n\n"
                f"  [dim]/help for help, /init to create AGENTS.md[/]\n\n"
                f"  [dim]cwd:  [/] {escape(short_path(self.agent.root, 60))}\n"
                f"  [dim]model:[/] {model}\n"
                f"  {sandbox}")

    @work(exclusive=False, group="connect")
    async def connect(self) -> None:
        try:
            si = await self.agent.connect()
            self.online = answered(si)
        except Exception as e:  # noqa: BLE001
            self.online = False
            await self.info(f"cannot reach {self.cfg.url}: {e}")
        if not self.online and await self._wait_if_loading():
            si = await self.agent.connect()
            self.online = answered(si)
        self.servers = await srv.scan(self.cfg.url, headers=self.cfg.auth(self.cfg.url))
        self.tried = True
        if not self.online:
            self._refresh_view()                          # the fallback may ask questions for a while
            await self._fallback_server()
        elif self.agent.server.backend == "openai":
            await self._generic_server_note()
        if self.online and self.agent.server.backend == "ollama":      # configured, or found by the fallback
            await self._ask_ollama_model()
        self._refresh_view()
        if not self._hooks_checked:
            self._hooks_checked = True
            await self._check_hooks()
        if self.resumed and self.online and not self._kv_checked:
            self._kv_checked = True
            if kv := await self._kv_restore():
                await self.info(kv)
        await self._unpark()
        await self._drain_queue()

    def _kv_dirty(self) -> bool:
        """Is there anything new in slot 0 worth saving for the current conversation?"""
        a = self.agent
        return bool(self.online and a.server.backend == "llama.cpp" and a.server.build and len(a.messages) > 1
                    and a.persist and self.cfg.kv_slots and a.stats.requests != self._kv_mark)

    async def _kv_save(self) -> str:
        """Save slot 0's prompt cache for the current conversation (llama-server with --slot-save-path)."""
        a = self.agent
        if not self._kv_dirty():
            return ""
        a.save()
        name = f"hermeticus-{a.session_file.stem}.bin"
        busy = self.busy
        self.phase, self.busy = "saving prompt cache", True
        try:
            res = await a.client.slot("save", name)
        finally:
            self.busy, self.phase = busy, ""
        if not res:
            return ""
        self._kv_mark = a.stats.requests
        srv.kv_remember(a.session_file.name, name, self.cfg.url, a.server.model)
        await asyncio.to_thread(srv.prune_kv, max(1, self.cfg.kv_keep))
        return name

    async def _park(self) -> None:
        """Before the connected server stops or another job takes its slot: keep this conversation's
        prompt cache on disk, so the next message does not re-read the whole conversation."""
        try:
            if await self._kv_save():
                self._kv_pending = True
        except Exception:  # noqa: BLE001 - a lost cache costs time, never the work
            pass

    async def _unpark(self) -> None:
        if not (self._kv_pending and self.online):
            return
        self._kv_pending = False
        try:
            if kv := await self._kv_restore():
                await self.info(kv)
        except Exception:  # noqa: BLE001
            pass

    async def _kv_restore(self) -> str:
        """Load the saved prompt cache of the current conversation, if this server and model made it."""
        a = self.agent
        if not (self.online and a.server.backend == "llama.cpp" and a.server.build and self.cfg.kv_slots):
            return ""
        name = srv.kv_lookup(a.session_file.name, self.cfg.url, a.server.model)
        if not name:
            return ""
        t0 = time.monotonic()
        res = await a.client.slot("restore", name)
        if not res:
            return ""
        self._kv_mark = a.stats.requests
        n = res.get("n_restored") or res.get("n_read") or 0
        return f"prompt cache restored ({k(n)} tokens in {time.monotonic() - t0:.1f}s)"

    async def _ask_ollama_model(self) -> None:
        """Nothing was loaded in Ollama and no model is configured: let the user pick instead of
        silently taking the first installed one (ollama_model_pick = "first" keeps the old way)."""
        c = self.agent.client
        if getattr(c, "source", "") != "first" or self.cfg.ollama_model_pick == "first":
            return
        try:
            ms = await c.models()
        except (httpx.HTTPError, ValueError):
            return
        if len(ms) < 2:
            return
        choice = await self.push_screen_wait(PickerScreen("Ollama: which model?", self._ollama_items(ms)))
        if choice and choice.startswith("ollama:") and choice[7:] != self.agent.server.model:
            await self._use_ollama_model(choice[7:], announce=False)
        elif choice:
            self._remember_model(self.agent.server.model)

    def _ollama_items(self, ms: list[dict]) -> list[tuple[str, str]]:
        cur = self.agent.server.model if self.agent.server.backend == "ollama" else ""
        items = []
        for m in ms:
            tags = " · ".join(x for x in (m["params"], m["quant"], gguf.human(m["size"]) if m["size"] else "") if x)
            state = (" [$success]● current[/]" if m["name"] == cur else "") + (" [$accent]loaded[/]" if m["loaded"] else "")
            last = " [dim]· last used[/]" if m["name"] == self.cfg.ollama_last_model and m["name"] != cur else ""
            items.append((f"{escape(m['name'])}  [dim]{escape(tags)}[/]{state}{last}", f"ollama:{m['name']}"))
        return items

    def _remember_model(self, name: str) -> None:
        if name and name != self.cfg.ollama_last_model:
            self.cfg.ollama_last_model = name
            save_setting("ollama_last_model", name)

    async def _use_ollama_model(self, name: str, announce: bool = True) -> None:
        """Switch the conversation to another Ollama model (the previous one is unloaded to free VRAM).
        Nothing is loaded here: Ollama loads the new model with the next message."""
        a = self.agent
        from .llm import OllamaClient
        if not isinstance(a.client, OllamaClient):
            url = next((d.url for d in self.servers if d.kind == "ollama"), "")
            if not url:
                await self.info("no Ollama found on this machine")
                return
            await a.use_server(url)
            a.cfg.model = name
            si = await a.connect()
        else:
            old = a.server.model
            si = await a.client.use_model(name)
            a.server, a.cfg.model = si, name
            if old and old != name:
                await a.client.unload(old)
            await a.refresh_base()
        self.online = answered(si)
        self._remember_model(name)
        self._remember_server(f"ollama:{name}")
        self.servers = await srv.scan(self.cfg.url, headers=self.cfg.auth(self.cfg.url))
        self._refresh_view()
        if announce:
            await self.info(f"model: {name} · context {kib(si.n_ctx)} · Ollama loads it with your next message "
                            f"(the prompt is read once from scratch)")

    async def model_command(self, arg: str) -> None:
        """/model: pick an Ollama model or a llama.cpp profile; /model NAME switches directly;
        /model reconnect re-reads the current server."""
        from .llm import OllamaClient
        arg = arg.strip()
        if arg in ("reconnect", "--reconnect", "-r"):
            self.connect()
            return
        if self.busy:
            await self.info("busy: press esc first")
            return
        client = self.agent.client if isinstance(self.agent.client, OllamaClient) else None
        url = next((d.url for d in self.servers if d.kind == "ollama"), "")
        ms: list[dict] = []
        try:
            if client:
                ms = await client.models()
            elif url:
                probe = OllamaClient(url, headers=self.cfg.auth(url))
                ms = await probe.models()
                await probe.close()
        except (httpx.HTTPError, ValueError):
            ms = []
        profs = {n: p for n, p in srv.profiles().items() if p.backend == "llama.cpp"}
        if arg:
            if any(m["name"] == arg for m in ms):
                await self._use_ollama_model(arg)
            elif arg in profs:
                self.worker = self.server_action("start", arg)
            else:
                await self.info(f"no Ollama model or llama.cpp profile named '{arg}'")
            return
        items = self._ollama_items(ms)
        items += [(f"[b]{escape(n)}[/]  [dim]llama.cpp profile · {escape(Path(p.model).name or '-hf')} · :{p.port}"
                   f"{' · up' if srv.running(n) else ''}[/]", f"profile:{n}") for n, p in profs.items()]
        if not items:
            self.connect()                             # nothing to choose from: just re-read the server
            return
        items.append(("[dim]Reconnect to the current server[/]", "reconnect"))
        self.push_screen(PickerScreen("Model", items), self._model_chosen)

    async def _model_chosen(self, value: str | None) -> None:
        if not value:
            return
        if value == "reconnect":
            self.connect()
        elif value.startswith("ollama:"):
            await self._use_ollama_model(value[7:])
        elif value.startswith("profile:"):
            self.worker = self.server_action("start", value[8:])

    def _refresh_view(self) -> None:
        """After (re)connecting: which detected server we talk to, measurement key, welcome, bars."""
        self.detected = next((d for d in self.servers if same_url(d.url, self.cfg.url)), None)
        self._set_bench_key()
        for w in self.query("#welcome-text"):
            if isinstance(w, Static):
                w.update(self._welcome())
        self.refresh_bars()

    async def _drain_queue(self) -> None:
        """Messages typed while a server was loading go out once it is connected."""
        if self.queue and self.online and not self.busy:
            text = self.queue.pop(0)
            self._show_queue()
            await self.start_turn(text)

    async def _wait_if_loading(self, timeout: float = 900) -> bool:
        """The configured llama-server may be up but still loading its model (it answers 503, or its
        port listens before HTTP is ready). Wait for it instead of falling back to another server."""
        url = self.cfg.url.rstrip("/")
        local = re.match(r"https?://(127\.0\.0\.1|localhost)(?::(\d+))?", url)
        port = int(local.group(2)) if local and local.group(2) else 0

        async def state(client) -> str:
            try:
                r = await client.get(f"{url}/health", headers=self.cfg.auth(url))
                return "ready" if r.status_code == 200 else "loading" if r.status_code == 503 else "other"
            except httpx.HTTPError:
                return "loading" if port and await asyncio.to_thread(srv.port_listening, port) else "down"
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=1.0)) as client:
            if await state(client) != "loading":
                return False
            await self.info(f"the llama-server at {url} is still loading its model: waiting for it "
                            f"(messages typed now are sent when it is ready; esc stops waiting)")
            self.worker = get_current_worker()
            self.busy, self.verb, self.phase, self.turn_started = True, "Waiting", "server loading", time.monotonic()
            try:
                t0 = time.monotonic()
                while time.monotonic() - t0 < timeout:
                    st = await state(client)
                    if st == "ready":
                        return True
                    if st in ("down", "other"):
                        return False
                    await asyncio.sleep(1.0)
                return False
            finally:
                self.busy, self.phase = False, ""

    async def _generic_server_note(self) -> None:
        """Connected to an OpenAI-compatible server that is not llama.cpp (vLLM, LM Studio, Ollama /v1…)."""
        si = self.agent.server
        ollama = any(d.kind == "ollama" and same_url(d.url, self.cfg.url) for d in self.servers) or \
            self.cfg.url.rstrip("/").endswith(":11434") or self.cfg.url.rstrip("/").endswith(":11434/v1")
        msg = (f"{self.cfg.url} is an OpenAI-compatible server but not llama-server ({si.model}): chat and tools "
               f"work, but the context size is unknown (no auto-compact), there are no prompt-cache timings, and "
               f"/ctx, /bench and /server need llama.cpp.")
        if ollama:
            msg += (" Ollama: its default context is small (4096 tokens) and it cuts longer prompts silently; "
                    "raise it with OLLAMA_CONTEXT_LENGTH or the model's num_ctx.")
        await self.info(msg)

    async def _fallback_server(self) -> None:
        """The configured URL is silent: use another llama-server running here, or say what we see."""
        others = [d for d in self.servers if not same_url(d.url, self.cfg.url)]
        llama = [d for d in others if d.kind == "llama.cpp"]
        if llama:
            old = self.cfg.url
            await self.agent.use_server(llama[0].url)
            si = await self.agent.connect()
            self.online = answered(si)
            if self.online:
                who = f" (pid {llama[0].pid})" if llama[0].pid else ""
                await self.info(f"{old} is not answering: connected to the llama-server at {llama[0].url}{who} "
                                f"for this session")
                return
        name = srv.default_profile()
        mode = self.cfg.server_autostart
        ollama = [d for d in others if d.kind == "ollama"]
        if name and mode != "never":
            choices = await self._startup_choices(ollama)
            if choices:
                choice = await self._pick_startup(choices, mode)
                if choice.startswith("profile:"):
                    self.worker = self.server_action("start", choice[8:])
                    return
                if choice.startswith("ollama:"):
                    await self._use_ollama_model(choice[7:])
                    return
                if choice == "setup":
                    await self._setup_wizard()
                    return
                await self.info(f"no llama-server answers at {self.cfg.url}. /model or /server start starts "
                                f"one, /setup finds other models.")
                return
        if ollama:
            old = self.cfg.url
            await self.agent.use_server(ollama[0].url)
            si = await self.agent.connect()
            self.online = answered(si)
            if self.online:
                await self.info(f"{old} is not answering: using Ollama {ollama[0].build} at {ollama[0].url} "
                                f"({si.model}, context {kib(si.n_ctx)}; /ctx changes it)")
                return
            await self.info(f"Ollama runs at {ollama[0].url} but has no models yet: `ollama pull MODEL`, then /model")
            return
        local = re.match(r"https?://(127\.0\.0\.1|localhost|\[::1\])(:|/|$)", self.cfg.url)
        if not name and local and mode != "never" and self.cfg.setup_offer:
            choice = await self.push_screen_wait(PickerScreen("No model server is running. What now?", [
                ("Set one up  [dim]look for llama-server and GGUF models on this computer[/]", "setup"),
                ("Connect to a server  [dim]type its address[/]", "url"),
                ("Not now", ""), ("Don't ask again  [dim]/setup stays available[/]", "never")]))
            if choice == "setup":
                await self._setup_wizard()
                return
            if choice == "url":
                await self._ask_server_url()
                return
            if choice == "never":
                self.cfg.setup_offer = False
                save_setting("setup_offer", False)
        hint = (f" /server start launches profile '{name}'." if name else
                " /setup makes a server profile, /server use URL connects to another server, and /model retries.")
        await self.info(f"no llama-server answers at {self.cfg.url}.{hint}")

    async def _startup_choices(self, ollama: list) -> list[setup.Choice]:
        """Profiles (with whether they fit, their measured speed) and the models of a running Ollama,
        best first."""
        from .llm import OllamaClient
        profs = srv.profiles()
        default, last = srv.default_profile(), self.cfg.last_server
        fast = setup.speeds(await asyncio.to_thread(bench.summary))
        choices = []
        for n, p in profs.items():
            fits, need, have = await asyncio.to_thread(setup.profile_fits, p)
            choices.append(setup.Choice(f"profile:{n}", n, Path(p.model).name or p.backend, fits, need, have,
                                        fast.get(n, 0.0), last == f"profile:{n}", n == default))
        if ollama:
            probe = OllamaClient(ollama[0].url, headers=self.cfg.auth(ollama[0].url))
            try:
                ms = await probe.models()
            except (httpx.HTTPError, ValueError):
                ms = []
            finally:
                await probe.close()
            used = last.removeprefix("ollama:") if last.startswith("ollama:") else self.cfg.ollama_last_model
            for m in ms:
                tags = " · ".join(x for x in (m["params"], m["quant"]) if x)
                choices.append(setup.Choice(f"ollama:{m['name']}", m["name"], f"Ollama · {tags}" if tags
                                            else "Ollama", True, last=not last.startswith("profile:")
                                            and m["name"] == used))
        return setup.rank(choices)

    async def _pick_startup(self, choices: list[setup.Choice], mode: str) -> str:
        """What to start when nothing answers: by itself (always; auto with one profile that fits) or
        from a menu whose first item starts after server_pick_seconds (auto)."""
        best = choices[0]
        if mode == "always" or (mode == "auto" and len(choices) == 1 and best.fits is True):
            return best.value
        items = []
        for c in choices:
            bits = [escape(c.detail)] if c.detail else []
            if c.need and c.have:
                bits.append(f"~{gguf.human(c.need)} of {gguf.human(c.have)} free")
            if c.speed:
                bits.append(f"{c.speed:.1f} t/s")
            if c.last:
                bits.append("last used")
            warn = "  [$warning]does not fit[/]" if c.fits is False else ""
            items.append((f"[b]{escape(c.name)}[/]  [dim]{' · '.join(bits)}[/]{warn}", c.value))
        items += [("Not now", ""), ("[dim]Look for other models  /setup[/]", "setup")]
        if len(choices) == 1:
            room = f" It needs about {gguf.human(best.need)}; {gguf.human(best.have)} is free." \
                if best.need and best.have else ""
            title = f"No model server is running. Start profile '{best.name}'?" + room
        else:
            title = "No model server is running. Which model?"
        seconds = self.cfg.server_pick_seconds if mode == "auto" and best.fits is True else 0
        return await self.push_screen_wait(CountdownPicker(title, items, max(0, int(seconds)))) or ""

    def _remember_server(self, value: str) -> None:
        if value != self.cfg.last_server:
            self.cfg.last_server = value
            save_setting("last_server", value)

    # ---- first-run setup ----
    @work(exclusive=True, group="setup")
    async def setup_action(self) -> None:
        await self._setup_wizard()

    async def _ask_server_url(self) -> None:
        url = (await self.push_screen_wait(AskScreen(
            "Address of the model server (llama-server, Ollama or another OpenAI-compatible one), "
            "e.g. http://192.168.1.20:8080", [])) or "").strip().rstrip("/")
        if not url:
            return
        if "://" not in url:
            url = "http://" + url
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
            d = await srv.probe(url, client, self.cfg.auth(url))
        old = self.cfg.url
        await self.agent.use_server(url)
        si = await self.agent.connect()
        self.online = answered(si)
        if self.online:
            await self.info(f"connected to {url} ({si.model})")
            if await self._confirm(f"Always connect to {url}?", "Yes, remember it", "Only now"):
                save_setting("url", url)
        else:
            await self.agent.use_server(old)
            await self.info(f"no model server answers at {url}" + (f" ({d.kind} without a model)" if d else ""))
        self._refresh_view()

    async def _setup_wizard(self) -> None:
        """Find llama-server and models, let the user pick, save a profile and (if wanted) start it."""
        await self.info("looking for llama-server and GGUF models under your home directory…")
        found = await asyncio.to_thread(setup.find)
        if not found.binaries:
            typed = await self._setup_path("No llama-server found. Full path to it? (esc: install it first)")
            if typed and setup.runnable(typed):
                found.binaries.append(typed)
            else:
                await self.info(("not an executable file: " + str(typed) + ". " if typed else "no llama-server found. ")
                                + setup.install_hint() + " Then run /setup again.")
                return
        binary = found.binaries[0]
        on_path = shutil.which("llama-server")
        if len(found.binaries) > 1 or not on_path or binary != Path(on_path):    # never run a stray binary unasked
            items = [(f"{escape(short_path(b, 70))}{'  [dim]from PATH[/]' if on_path and b == Path(on_path) else ''}",
                      str(b)) for b in found.binaries]
            picked = await self.push_screen_wait(PickerScreen("Which llama-server?", items))
            if not picked:
                return
            binary = Path(picked)
        help_text, problem = await asyncio.to_thread(setup.server_help, binary)
        if problem:
            await self.info(problem)
            return
        model = await self._setup_model(found)
        if not model:
            return
        available = await asyncio.to_thread(setup.available_memory)
        suggested = setup.suggested_ctx(model, available)
        sizes = setup.contexts(model)
        items = []
        for c in sizes:
            need = model.need(c)
            fit = "" if not available else "  [$success]fits[/]" if need <= available else "  [$warning]may not fit[/]"
            items.append((f"{kib(c):<6} [dim]about {gguf.human(need)}[/]{fit}"
                          f"{'  [dim]· suggested[/]' if c == suggested else ''}", str(c)))
        title = "Context size" + (f" ({gguf.human(available)} of memory free)" if available else "")
        ctx = await self.push_screen_wait(PickerScreen(title, items, current=sizes.index(suggested)))
        if not ctx:
            return
        local = re.match(r"https?://(?:127\.0\.0\.1|localhost):(\d+)", self.cfg.url)
        port = await asyncio.to_thread(setup.free_port, int(local.group(1)) if local else 8080)
        prof = setup.make_profile(binary, model, int(ctx), port, help_text)
        name = setup.profile_name(model, srv.profiles())
        cmd = shlex.join(srv.Profile.from_dict(name, prof).argv())
        warn = (" It may not fit in the free memory: close other programs first."
                if available and model.need(int(ctx)) > available else "")
        do = await self.push_screen_wait(PickerScreen(
            f"Profile '{name}':\n{cmd}\n\nEstimated memory: {gguf.human(model.need(int(ctx)))}.{warn} It is saved in "
            f"{short_path(srv.SERVERS_PATH, 60)}; a started server keeps running after you quit "
            f"(/server stop ends it).",
            [("Save and start", "start"), ("Save only", "save"), ("Cancel", "")]))
        if not do:
            return
        srv.save_profile(name, prof)
        await self.info(f"saved profile '{name}'" + ("" if do == "start" else f" (/server start {name} launches it)"))
        if do == "start":
            self.worker = self.server_action("start", name)

    async def _setup_path(self, question: str) -> Path | None:
        typed = (await self.push_screen_wait(AskScreen(question, [])) or "").strip()
        return Path(typed).expanduser().absolute() if typed else None

    async def _setup_model(self, found: "setup.Found") -> "setup.Model | None":
        picked = ""
        if found.models:
            items = [(f"{escape(m.path.name)}  [dim]{gguf.human(m.size)} · {escape(m.arch)}"
                      f"{f' · up to {kib(m.train_ctx)}' if m.train_ctx else ''} · {escape(short_path(m.path.parent, 40))}[/]",
                      str(i)) for i, m in enumerate(found.models[:50])]
            more = "" if found.complete else " (the search was cut short)"
            picked = await self.push_screen_wait(PickerScreen("Which model?" + more, items + [("Another file…", "other")])) or ""
            if not picked:
                return None
            if picked != "other":
                return found.models[int(picked)]
        typed = await self._setup_path("Full path to a GGUF model file?" if picked else
                                       "No GGUF models found. Full path to one? (esc: download one first)")
        if not typed:
            if not picked:
                await self.info("no GGUF models found. Download one (for example from https://huggingface.co, or let "
                                "llama-server do it: llama-server -hf USER/REPO:QUANT), then run /setup again.")
            return None
        model = await asyncio.to_thread(setup.load_model, typed)
        if not model:
            await self.info(f"not a usable chat model: {typed}")
        return model

    @work(exclusive=True, group="power")
    async def sample_power(self) -> None:
        """Integrate power draw while the agent works (idle time is not the agent's energy)."""
        if not self.busy:
            self._p_last = 0.0
            return
        watts = await asyncio.to_thread(srv.gpu_power)
        now = time.monotonic()
        if self._p_last:
            self.energy_j += sum(w for _, w in watts) * (now - self._p_last)
        self._p_last, self.power_now = now, watts

    @work(exclusive=True, group="gpu")
    async def poll_gpus(self) -> None:
        try:
            if not self.query_one("#sidebar").display:
                return
        except NoMatches:
            return
        self.gpu_list = await asyncio.to_thread(srv.gpus, self.busy)

    # ---- bars ----
    def tick_spinner(self) -> None:
        try:
            self._tick_spinner()
        except NoMatches:          # timer fired while the app is shutting down
            pass

    def _tick_spinner(self) -> None:
        sp = self.query_one("#spinner", Static)
        now = time.monotonic()
        if self.busy:
            self.spin = (self.spin + 1) % len(SPIN)
            secs = now - self.turn_started
            phase = {"prefill": "reading prompt", "thinking": "thinking",
                     "writing": "writing"}.get(self.phase, self.phase)
            sp.update(f"[$accent]{SPIN[self.spin]} {self.verb}…[/] [dim]({secs:.0f}s · {escape(phase)} · "
                      f"↓ {k(self.stream_tokens)} tokens · [b]esc[/b] to interrupt)[/]")
        sp.set_class(self.busy, "on")
        pose = (mascot.pose_for(self.phase) if self.busy
                else self.mascot_pose if now < self.mascot_until else "idle")
        self._tick_mascot(pose)

    def _tick_mascot(self, pose: str) -> None:
        """The pixel angel: at the bottom of the sidebar, or (no sidebar) a small one next to the spinner
        while the agent works. Hidden when there is no room."""
        big, mini = self.query_one("#angel", Static), self.query_one("#mini", Static)
        side = self.query_one("#sidebar").display
        show = self.cfg.mascot and side and self.size.height >= 34
        small = (self.cfg.mascot and not side and self.size.height >= 24 and self.size.width >= 60
                 and (self.busy or time.monotonic() < self.mascot_until))
        big.display = show
        if mini.display != small:
            mini.display = small
            self.query_one("#status").set_class(small, "mini")
            self.m_pose = ""                           # redraw the newly shown one
        if not (show or small):
            return
        angel, is_mini = (big, False) if show else (mini, True)
        if pose != self.m_pose:
            self.m_pose, self.m_frame, self.m_tick, self.m_tok = pose, 0, 0, self.stream_tokens
            angel.update(mascot.frame(pose, 0, is_mini))
            return
        self.m_tick += 1
        step = False
        if pose == "dance" and self.busy:
            if self.stream_tokens - self.m_tok >= 3:      # wing beats follow the token stream
                step, self.m_tok = True, self.stream_tokens
        elif self.m_tick % mascot.speed(pose) == 0:
            step = True
        if step:
            self.m_frame += 1
            angel.update(mascot.frame(pose, self.m_frame, is_mini))

    def mode_key(self) -> str:
        if self.cfg.mode == "plan":
            return "plan"
        return {"ask": "build", "edits": "edits", "auto": "auto"}.get(self.cfg.approve, "build")

    def refresh_bars(self) -> None:
        try:
            self._refresh_bars()
        except NoMatches:          # timer fired while the app is shutting down
            pass

    def _refresh_bars(self) -> None:
        c, si, st = self.cfg, self.agent.server, self.agent.stats
        frac = min(1.0, st.ctx / si.n_ctx) if si.n_ctx else 0.0      # unknown size (not llama.cpp): no bar
        mk = self.mode_key()

        # hints under the input (Claude Code style)
        left = {
            "build": "[dim]? /help · @ files · ! shell · # memory · shift+tab modes[/]",
            "edits": "[$success]⏵⏵ accept edits on[/] [dim](shift+tab to cycle)[/]",
            "plan": "[$warning]⏸ plan mode on[/] [dim](shift+tab to cycle)[/]",
            "auto": "[$error]⏵⏵⏵ auto-approve everything[/] [dim](shift+tab to cycle)[/]",
        }[mk]
        text = self.query_one("#prompt", PromptArea).text
        if text.startswith("!"):
            left = "[$error]! shell mode[/] [dim]· runs locally, output is not sent to the model[/]"
        elif text.startswith("#"):
            left = "[$secondary]# memory mode[/] [dim]· appends to AGENTS.md[/]"
        if self.pending_images:
            n = len(self.pending_images)
            left = f"[$accent]▣ {n} image{'s' * (n != 1)} attached[/] [dim]· sent with your next message · /image clear[/]"
        if time.monotonic() - self.last_ctrl_c < 1.5:
            left = "[$warning]Press ctrl+c again to exit[/]"
        self.query_one("#hint-l", Static).update(left)
        right = ""
        if c.auto_compact and frac > 0.5:
            right = f"Context left until auto-compact: {max(0.0, (c.auto_compact - frac) / c.auto_compact):.0%}"
        self.query_one("#hint-r", Static).update(right)

        # lualine
        sep, rsep, br = ("", "", ic("branch")) if c.nerd_font else ("▌", "▐", "⎇")
        mcol = {"build": "$secondary", "edits": "$success", "plan": "$warning", "auto": "$error"}[mk]
        mname = {"build": "BUILD", "edits": "EDITS", "plan": "PLAN", "auto": "AUTO"}[mk]
        branch = f" {br} {escape(self.branch)} " if self.branch else " "
        mi = f"{ic(mk)} " if ic(mk) else ""
        ll = (f"[b $background on {mcol}] {mi}{mname} [/][{mcol} on $panel]{sep}[/]"
              f"[on $panel]{branch}[/][$panel on $surface]{sep}[/]"
              f" [$foreground-muted]{ic('folder')}[/] {escape(short_path(self.agent.root, 36))}"
              f" [$success]{ic('lock')}[/]")
        changes = self.agent.tools.changes
        if changes:
            ll += (f"  [$success]+{sum(v[0] for v in changes.values())}[/] "
                   f"[$error]-{sum(v[1] for v in changes.values())}[/]")
        self.query_one("#ll-l", Static).update(ll)
        ccol = "$success" if frac < 0.6 else "$warning" if frac < 0.8 else "$error"
        model = escape(si.model) if self.online else "offline"
        speed = f"{st.last.gen_tps:.1f} t/s  " if st.requests else ""
        wide = self.size.width >= 100
        mini = lambda f: ("▰" * round(f * 5) + "▱" * (5 - round(f * 5)) + " ") if wide else ""  # noqa: E731
        vram = ""
        gpus = [g for g in self.gpu_list if g.total]
        if gpus and self.size.width >= 110:
            g = max(gpus, key=lambda g: g.frac)
            vcol = "$success" if g.frac < 0.75 else "$warning" if g.frac < 0.92 else "$error"
            vram = f"[{vcol}]vram {mini(g.frac)}[/][dim]{g.frac:.0%}[/]  "
        rr = (f"{vram}[dim]{speed}[/][$panel on $surface]{rsep}[/][on $panel] {ic('chip')} {model} [/]"
              f"[{ccol} on $panel]{rsep}[/][b $background on {ccol}] {ic('ctx')} {mini(frac)}{frac:.0%} [/]"
              f"[$secondary on {ccol}]{rsep}[/][b $background on $secondary] {ic('clock')} "
              f"{hms(time.monotonic() - st.started)} [/]")
        self.query_one("#ll-r", Static).update(rr)

        # sidebar (OpenCode style)
        if not self.query_one("#sidebar").display:
            return
        width = 32
        fill = round(frac * width)
        last = st.last
        s = [f"[b $primary]☿ Hermeticus[/] [dim]v{__version__}[/]", f"[b]{escape(self.agent.title[:33] + ('…' if len(self.agent.title) > 33 else ''))}[/]", "",
             f"[b $secondary]{ic('ctx')} Context[/]", f"[{ccol}]{'━' * fill}[/][$panel]{'━' * (width - fill)}[/]",
             f"{k(st.ctx)} / {k(si.n_ctx)} tokens [dim]({frac:.0%})[/]",
             f"[dim]cache hit[/] {st.cache_ratio:.0%}  [dim]base prompt[/] {self.agent.base_tokens}", "",
             f"[b $secondary]{ic('bolt')} Last request[/]"]
        if st.requests:
            s += [f"[dim]prefill[/] {k(last.prompt_n)} [dim]tok in {last.prompt_ms / 1000:.1f}s[/]",
                  f"[dim]cached [/] {k(last.cache_n)} [dim]tok[/]",
                  f"[dim]gen    [/] {k(last.predicted_n)} [dim]tok @ {last.gen_tps:.1f} t/s[/]"]
        else:
            s.append("[dim]—[/]")
        s += ["", f"[b $secondary]{ic('clock')} Session[/]",
              f"⏱ {hms(time.monotonic() - st.started)}  [dim]busy[/] {hms(st.busy_s)}",
              f"{st.requests} [dim]req ·[/] {st.tool_calls} [dim]tools ·[/] {k(st.gen_n)} [dim]out[/]"]
        todos = self.agent.tools.todos
        if todos:
            done = sum(1 for t in todos if t[0] == "done")
            s += ["", f"[b $secondary]{ic('todo')} Todo[/] [dim]{done}/{len(todos)}[/]", todo_markup(todos)]
        if changes:
            s += ["", f"[b $secondary]{ic('files')} Modified files[/]"]
            for path, (a, r) in list(changes.items())[-12:]:
                s.append(f"{escape(short_path(Path(path), 22))} [$success]+{a}[/] [$error]-{r}[/]")
        s += ["", f"[b $secondary]{ic('server')} Server[/]",
              f"{model} [dim]{escape(si.ftype)}[/]" if self.online else "[$error]offline[/]",
              (f"[dim]{escape(si.build)}[/]" if si.backend == "ollama" else
               f"[dim]llama.cpp[/] {escape(si.build or '?')}")]
        d = self.detected
        if d and d.argv:
            f = d.flags
            s.append(f"[dim]pid[/] {d.pid} [dim]·[/] {escape(Path(d.binary).name)}")
            kv = f"{f.get('--cache-type-k', 'f16')}/{f.get('--cache-type-v', 'f16')}"
            s.append(f"[dim]kv[/] {escape(kv)} [dim]· fa[/] {escape(str(f.get('--flash-attn', 'auto')))}"
                     + (" [dim]· swa-full[/]" if "--swa-full" in f else ""))
            if "--device" in f or "--fit" in f:
                s.append(f"[dim]dev[/] {escape(str(f.get('--device', 'auto')))}"
                         + (f" [dim]· fit[/] {escape(str(f['--fit']))}" if "--fit" in f else ""))
        for g in self.gpu_list:
            if not g.total:
                s.append(f"[dim]{escape(g.name)}[/]")
                continue
            n = round(g.frac * 10)
            col = "$success" if g.frac < 0.75 else "$warning" if g.frac < 0.92 else "$error"
            s.append(f"{escape(g.name[:11]):<11} [{col}]{'━' * n}[/][$panel]{'━' * (10 - n)}[/] "
                     f"{g.used / 2**30:.1f}/{g.total / 2**30:.0f}G")
        s += [f"[dim]effort[/] {c.effort} [dim]· theme[/] {escape(self.theme)}",
              "", f"[b $secondary]{ic('lock')} Sandbox[/]",
              "[$success]confined[/] [dim]to the workspace[/]",
              f"[dim]shell[/] {self.agent.sandbox.kind} {self.agent.sandbox.describe()} [dim]· net[/] "
              f"{'on' if c.sandbox == 'net' else 'off'}",
              f"[dim].git[/] {'writable' if c.git_write else 'read-only'}"]
        self.query_one("#side", Static).update("\n".join(s))

    def apply_mode_style(self) -> None:
        p = self.query_one("#prompt", PromptArea)
        mk = self.mode_key()
        text = p.text
        for cls in ("plan", "edits", "bash", "memory"):
            p.remove_class(cls)
        if text.startswith("!"):
            p.add_class("bash")
        elif text.startswith("#"):
            p.add_class("memory")
        elif mk in ("plan", "edits"):
            p.add_class(mk)
        p.border_title = {"build": "❯ build", "edits": "❯ build · accept edits", "plan": "❯ plan",
                          "auto": "❯ build · auto"}[mk]
        p.border_subtitle = "ctrl+j newline"

    # ---- transcript helpers ----
    async def _mount(self, w) -> None:
        log = self.query_one("#log", VerticalScroll)
        await log.mount(w)
        log.scroll_end(animate=False)

    def _follow(self) -> None:
        log = self.query_one("#log", VerticalScroll)
        if log.max_scroll_y - log.scroll_y < 8:
            log.scroll_end(animate=False)

    async def note(self, md: str) -> None:
        await self._mount(Markdown(md, classes="note md"))

    async def _end_think(self) -> None:
        if self.think_head is not None and self.think_body is not None:
            secs = time.monotonic() - self.think_started
            self.think_head.update(f"[$accent]✻[/] [i]Thought for {secs:.0f}s[/] "
                                   f"[dim]· {len(self.buf_think)} chars (ctrl+o)[/]")
            self.think_body.update(escape(self.buf_think.strip()))
        self.think_box = self.think_head = self.think_body = None
        self.buf_think = ""

    async def _end_stream(self) -> None:
        await self._end_think()
        self.md = None

    # ---- UI protocol used by Agent ----
    async def reasoning(self, text: str) -> None:
        self.phase = "thinking"
        self.stream_tokens += 1
        if self.think_box is None:
            self.think_started = time.monotonic()
            self.think_head = Static("")
            self.think_body = Static("", classes="detail")
            self.think_box = Vertical(self.think_head, self.think_body, classes="think")
            await self._mount(self.think_box)
        self.buf_think += text
        tail = self.buf_think[-140:].replace("\n", " ").strip()
        if self.think_head is not None:
            self.think_head.update(f"[$accent]✻[/] [i]{escape(tail)}[/]")
        self._follow()

    async def content(self, text: str) -> None:
        self.phase = "writing"
        self.stream_tokens += 1
        if self.md is None:
            if not text.strip():
                return
            await self._end_think()
            self.md = Markdown("", classes="md")
            await self._mount(Horizontal(Static("●", classes="dot"), self.md, classes="msg"))
            text = text.lstrip("\n")
        await self.md.append(text)
        self._follow()

    async def tool_call(self, name: str, args: dict) -> None:
        await self._end_stream()
        self.phase = f"running {name}"
        if name == "ask":
            return
        self.tool_head = Static(tool_head(name, args, "$accent"))
        self.tool_box = Vertical(self.tool_head, classes="tool")
        await self._mount(self.tool_box)
        if name == "bash":
            live = Static("", classes="live")
            await self.tool_box.mount(live)
            tail: list[str] = []

            def on_output(line: str) -> None:       # stream the last lines of long builds/tests
                tail.append(line.rstrip("\n"))
                del tail[:-5]
                live.update("[dim]" + "\n".join(escape(l[:200]) for l in tail) + "[/]")
                self._follow()
            self.live = live
            self.agent.tools.on_output = on_output

    async def tool_result(self, name: str, args: dict, result: ToolResult) -> None:
        self.phase = "prefill"
        self.agent.tools.on_output = None
        if self.live is not None:
            await self.live.remove()
            self.live = None
        if name == "ask" or self.tool_box is None or self.tool_head is None:
            return
        self.tool_head.update(tool_head(name, args, "$success" if result.ok else "$error"))
        text = result.text
        lines = text.splitlines()
        tools = self.agent.tools
        if not result.ok:
            body = f"[$error]{escape(lines[0] if lines else 'error')}[/]"
        elif name == "read":
            n = sum(1 for l in lines if NUMBERED.match(l))
            body = f"Read [b]{n}[/] line{'s' * (n != 1)}"
        elif name == "ls":
            body = f"Listed [b]{len(lines)}[/] {'entry' if len(lines) == 1 else 'entries'}"
        elif name == "grep":
            body = ("No matches" if text == "(no matches)" else
                    f"Found [b]{len(lines)}[/] match{'es' * (len(lines) != 1)}")
        elif name in ("edit", "write"):
            add = sum(1 for l in tools.last_diff if l.startswith("+"))
            rem = sum(1 for l in tools.last_diff if l.startswith("-"))
            verb = ("Appended to" if text.startswith("appended") else
                    "Updated" if name == "edit" or text.startswith("overwrote") else "Wrote")
            body = (f"{verb} [b]{escape(str(args.get('path')))}[/] with [$success]{add}[/] "
                    f"addition{'s' * (add != 1)} and [$error]{rem}[/] removal{'s' * (rem != 1)}\n"
                    + diff_markup([d for d in tools.last_diff if not d.startswith("@@")], 12)
                    + check_markup(text))
        elif name == "todo":
            body = todo_markup(tools.todos)
        elif name == "bash":
            body = "\n".join(escape(l) for l in lines[:4])
            if len(lines) > 4:
                body += f"\n[dim]… +{len(lines) - 4} lines (ctrl+o to expand)[/]"
        else:
            body = escape(lines[0] if lines else "")
        await self.tool_box.mount(elbow(body))
        if name not in ("todo", "edit", "write"):
            await self.tool_box.mount(Static(escape(clip(text, 6000)), classes="detail"))
        self.tool_box = self.tool_head = None
        self._follow()
        self.refresh_bars()

    async def request_done(self, t: Timings) -> None:
        bench.record("req", **self.bench_key, n_ctx=self.agent.server.n_ctx, prompt_n=t.prompt_n,
                     prompt_ms=round(t.prompt_ms, 1), cache_n=t.cache_n, predicted_n=t.predicted_n,
                     predicted_ms=round(t.predicted_ms, 1))
        await self._end_stream()
        self.phase = "prefill"
        self.refresh_bars()

    async def info(self, text: str) -> None:
        await self._end_stream()
        await self._mount(Static(f"[$warning]⚠[/] {escape(text)}", classes="info"))

    async def confirm(self, name: str, args: dict) -> str:
        self.phase = "waiting for you"
        return await self.push_screen_wait(PermissionScreen(name, args, self.agent.sandbox.describe())) or "n"

    async def ask(self, question: str, options: list[str]) -> str:
        await self._end_stream()
        self.phase = "waiting for you"
        answer = await self.push_screen_wait(AskScreen(question, options)) or ""
        await self._mount(Vertical(
            Static(f"[$secondary]?[/] [b]{escape(question)}[/]"),
            elbow(escape(answer) if answer else "[dim](skipped)[/]"), classes="tool"))
        return answer

    # ---- popup (slash commands, @files) ----
    @property
    def popup_open(self) -> bool:
        return self.query_one("#popup").has_class("on")

    def close_popup(self) -> None:
        self.query_one("#popup").remove_class("on")
        self.query_one("#hints").display = True

    @on(TextArea.Changed, "#prompt")
    def prompt_changed(self, ev: TextArea.Changed) -> None:
        self.apply_mode_style()
        self.refresh_bars()
        text = ev.text_area.text
        items: list[tuple[str, str]] = []
        if re.fullmatch(r"/\w*", text):
            q = text[1:]
            allc = COMMANDS + [(n, d) for n, (d, _) in self.custom.items()]
            cmds = [(n, d) for n, d in allc if n.startswith(q)] or [(n, d) for n, d in allc if q in n]
            items = [(f"/{n}", f"[b]/{escape(n):<10}[/] [dim]{escape(d)}[/]") for n, d in cmds]
            self.popup_kind = "cmd"
        elif m := re.fullmatch(r"/cd (?:--carry )?(\S*)", text):
            items = [(v, f"[$primary]{ic('folder') or '▸'}[/] {escape(v)}")
                     for v in dir_candidates(self.agent.root, m.group(1))]
            self.popup_kind = "dir"
        elif m := re.search(r"(?:^|\s)@([^\s]*)$", text):
            if time.monotonic() - self.files_at > 30:
                self.files, self.files_at = list_files(self.agent.root), time.monotonic()
            q = m.group(1)
            items = [(h, f"[$secondary]@[/]{escape(h)}") for h in (fuzzy(q, self.files) if q else self.files[:8])]
            self.popup_kind = "file"
        if not items:
            self.close_popup()
            return
        self.popup_items = [v for v, _ in items]
        popup = self.query_one("#popup", OptionList)
        popup.set_options([Option(label) for _, label in items])
        popup.highlighted = 0
        popup.add_class("on")
        self.query_one("#hints").display = False

    def popup_key(self, key: str) -> None:
        popup = self.query_one("#popup", OptionList)
        if key == "up":
            popup.action_cursor_up()
        elif key == "down":
            popup.action_cursor_down()
        else:
            self.popup_accept(submit=self.popup_kind in ("cmd", "dir"))

    def popup_accept(self, submit: bool = False) -> None:
        popup = self.query_one("#popup", OptionList)
        if not self.popup_items:
            return
        val = self.popup_items[min(popup.highlighted or 0, len(self.popup_items) - 1)]
        p = self.query_one("#prompt", PromptArea)
        self.close_popup()
        if self.popup_kind == "dir":
            prefix = re.match(r"/cd (?:--carry )?", p.text)
            head = prefix.group(0) if prefix else "/cd "
            if submit:
                p.post_message(PromptArea.Submitted(head + val))
                return
            p.load_text(head + val + "/")
        elif self.popup_kind == "cmd":
            # commands that take an argument get completed; the rest run immediately on enter
            if submit and val[1:] not in ("approve", "sandbox", "effort", "theme"):
                p.post_message(PromptArea.Submitted(val))
                return
            p.load_text(val + " ")
        else:
            p.load_text(re.sub(r"@([^\s]*)$", lambda _: "@" + val + " ", p.text))
        p.move_cursor(p.document.end)
        self.close_popup()

    # ---- actions ----
    def action_cycle_mode(self) -> None:
        if isinstance(self.screen, ModalScreen):
            self.screen.focus_next()
            return
        order = ["build", "edits", "plan"]
        mk = self.mode_key()
        self.set_mode(order[(order.index(mk) + 1) % 3] if mk in order else "build")

    def set_mode(self, mk: str) -> None:
        if mk == "plan":
            self.cfg.mode = "plan"
        else:
            self.cfg.mode = "build"
            self.cfg.approve = {"build": "ask", "edits": "edits", "auto": "auto"}[mk]
        self.apply_mode_style()
        self.refresh_bars()

    def action_tab(self) -> None:
        if self.popup_open:
            self.popup_accept()
        else:
            self.action_cycle_mode()

    def action_escape(self) -> None:
        if isinstance(self.screen, (Box, ProjectScreen)):
            self.screen.action_cancel()
        elif self.popup_open:
            self.close_popup()
        elif self.busy and self.worker is not None:
            self.queue.clear()
            self._show_queue()
            self.worker.cancel()
        else:
            self.query_one("#prompt", PromptArea).clear()

    def action_ctrl_c(self) -> None:
        if isinstance(self.screen, (Box, ProjectScreen)):
            self.screen.action_cancel()
            return
        if self._quitting:
            self.exit()                                # do not wait for the prompt cache
            return
        p = self.query_one("#prompt", PromptArea)
        if self.busy:
            self.action_escape()
        elif p.text:
            p.clear()
        elif time.monotonic() - self.last_ctrl_c < 1.5:
            self._quit()
        else:
            self.last_ctrl_c = time.monotonic()
            self.refresh_bars()

    async def action_quit(self) -> None:
        self._quit()

    def _quit(self) -> None:
        """Quit; first save the prompt cache for /resume and -c (gigabytes: it can take a while).
        Textual gives a closing app only a few seconds, so it must happen before exit()."""
        if self._quitting or self.busy or not self._kv_dirty():
            self._quitting = True
            self.exit()
            return
        self._quitting = True
        self._save_and_exit()

    @work(exclusive=True, group="quit")
    async def _save_and_exit(self) -> None:
        self.agent.save()
        await self.info("saving the prompt cache for next time… (ctrl+c again quits right away)")
        try:
            await asyncio.wait_for(self._kv_save(), 180)
        except Exception:  # noqa: BLE001 - never block quitting
            pass
        self.exit()

    def action_verbose(self) -> None:
        self.screen.toggle_class("verbose")

    def action_sidebar(self) -> None:
        self.cfg.sidebar = not self.cfg.sidebar
        self.query_one("#sidebar").display = self.cfg.sidebar and self.size.width >= 110
        self.refresh_bars()

    def action_clear_log(self) -> None:
        self.query_one("#log", VerticalScroll).remove_children()

    async def on_unmount(self) -> None:
        self.agent.save()
        if not self._quitting:                         # closed some other way: try, Textual allows ~5 s
            try:
                await asyncio.wait_for(self._kv_save(), 4)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001 - never block quitting
                pass
        if self.cfg.server_stop_on_exit:
            for pid in self.started_pids:
                srv.stop(pid)
        await self.agent.close()

    # ---- input ----
    def _show_queue(self) -> None:
        q = self.query_one("#queue", Static)
        q.display = bool(self.queue)
        q.update("\n".join(f"[dim]⏳ queued: {escape(t[:100])}[/]" for t in self.queue))

    @on(PromptArea.Submitted)
    async def submitted(self, ev: PromptArea.Submitted) -> None:
        text = ev.text.strip()
        p = self.query_one("#prompt", PromptArea)
        if not text:
            return
        p.remember(text)
        p.clear()
        self.close_popup()
        if text.startswith("/"):
            await self.command(text)
            return
        if text.startswith("!"):
            self.user_shell(text[1:].strip())
            return
        if text.startswith("#"):
            f = self.agent.remember(text[1:])
            await self._mount(Static(f"[$secondary]#[/] Remembered in [b]{escape(f.name)}[/] "
                                     f"[dim](applies from the next /clear, so this session's cache stays warm)[/]",
                                     classes="info"))
            return
        if self.busy:
            self.queue.append(text)
            self._show_queue()
            return
        await self.start_turn(text)

    async def start_turn(self, text: str) -> None:
        await self._mount(Static(escape(text), classes="user"))
        self.worker = self.run_turn(text)

    @work(exclusive=True, group="agent")
    async def run_turn(self, text: str) -> None:
        while True:
            st = self.agent.stats
            t0, e0 = time.monotonic(), self.energy_j
            s0 = (st.requests, st.prompt_n, st.cache_n, st.gen_n, st.gen_ms, st.tool_s, st.wait_s)
            images = await self._images_in(text) + self.pending_images
            if images and not await self._vision_ok():
                self.pending_images = []
                p = self.query_one("#prompt", PromptArea)
                if not p.text:
                    p.load_text(text)
                    p.move_cursor(p.document.end)
                if not self.queue:
                    break
                text = self.queue.pop(0)
                self._show_queue()
                continue
            self.pending_images = []
            self.refresh_bars()
            await self._guarded(self.agent.turn(await self.expand_mentions(text), images or None))
            secs = time.monotonic() - t0
            d = [b - a for a, b in zip(s0, (st.requests, st.prompt_n, st.cache_n, st.gen_n, st.gen_ms,
                                            st.tool_s, st.wait_s))]
            wh = (self.energy_j - e0) / 3600
            bench.record("turn", **self.bench_key, secs=round(secs, 1), requests=d[0], prompt_n=d[1],
                         cache_n=d[2], gen_n=d[3], tool_s=round(d[5], 1), wait_s=round(d[6], 1),
                         energy_wh=round(wh, 3))
            if d[0]:
                cache = d[2] / (d[1] + d[2]) if d[1] + d[2] else 0.0
                tps = d[3] / d[4] * 1000 if d[4] else 0.0
                await self._mount(Static(
                    f"[$accent]✻[/] {secs:.0f}s · {k(d[1])} read ({cache:.0%} from cache) · {k(d[3])} written · "
                    f"{tps:.1f} t/s · {d[0]} request{'s' * (d[0] != 1)}"
                    + (f" · tools {d[5]:.0f}s" if d[5] >= 1 else "") + (f" · {wh:.2f} Wh" if wh else ""),
                    classes="detail turnstat"))
            if not self.queue:
                break
            text = self.queue.pop(0)          # messages typed while busy run next, in order
            self._show_queue()
            await self._mount(Static(escape(text), classes="user"))

    async def _images_in(self, text: str) -> list[str]:
        """Images named in the message: @shot.png, or a pasted / dragged path (file:// too). Relative
        paths are in the workspace (or an /add-dir); a full path is yours to give, so it may be anywhere."""
        out = []
        for raw in image_paths(text):
            if raw.startswith("file://"):
                from urllib.parse import unquote
                raw = unquote(raw[7:])
            p = Path(raw).expanduser()
            try:
                p = p if p.is_absolute() else self.agent.sandbox.path(raw, read=True)
                uri = image_uri(p.read_bytes())
            except (OSError, ValueError, SandboxError) as e:
                if Path(raw).suffix.lower() in IMAGE_EXT and (p.exists() if isinstance(p, Path) else False):
                    await self._mount(elbow(f"[$warning]image {escape(raw)} not attached: {escape(str(e))}[/]"))
                continue
            out.append(uri)
            await self._mount(elbow(f"[dim]attached image [b]{escape(p.name)}[/b] "
                                    f"({len(uri) * 3 // 4 >> 10} KB)[/]"))
        return out

    async def _vision_ok(self) -> bool:
        si = self.agent.server
        if si.vision or (si.vision is None and si.backend == "openai"):
            return True
        if si.backend == "ollama":
            why = f"{si.model} cannot see images: pick a vision model with /model (e.g. qwen2.5vl, gemma3)"
        else:
            why = ("this llama-server has no vision: start it with --mmproj /path/to/mmproj-….gguf "
                   "(add it to the profile's args in servers.toml, then /server restart)")
        await self.info(f"not sent: {why}. Your message is back in the input.")
        return False

    def _menu(self, cmd: str) -> tuple[str, list[tuple[str, str]], int] | None:
        """(title, items, highlighted) for a command that takes a choice; None when it has no menu.
        The value of the first item may be " " (run the command without an argument)."""
        c, a = self.cfg, self.agent
        if cmd == "approve":
            opts = [("ask", "ask before edits and commands"), ("edits", "accept file edits, ask before commands"),
                    ("auto", "run everything without asking (still in the sandbox)")]
            items = [(f"{v:<6} [dim]{d}[/]{'  [$success]● now[/]' if c.approve == v else ''}", v) for v, d in opts]
            saved = saved_approvals(a.root)
            if saved:
                items.append((f"forget  [dim]{len(saved)} \"always in this project\" answer"
                              f"{'s' * (len(saved) != 1)}: {escape(', '.join(sorted(saved))[:60])}[/]", "forget"))
            return "Approvals", items, next((i for i, (_, v) in enumerate(opts) if v == c.approve), 0)
        if cmd == "sandbox":
            opts = [("strict", "no network"), ("net", "network on (the project can be sent anywhere)")]
            return ("Sandbox (the agent stays in this directory either way)",
                    [(f"{v:<7} [dim]{d}[/]{'  [$success]● now[/]' if c.sandbox == v else ''}", v) for v, d in opts],
                    0 if c.sandbox == "strict" else 1)
        if cmd == "server":
            names = list(srv.profiles())
            items = [("servers here  [dim]what runs, with which flags[/]", " "),
                     ("start  [dim]a profile[/]", "profile"), ("restart", "restart"), ("stop", "stop"),
                     ("logs", "logs"), ("save  [dim]the running server as a profile[/]", "save")]
            if names:
                items += [("enable  [dim]run the profile as a systemd service at login[/]", "enable"),
                          ("disable", "disable")]
            return "Model servers", items, 0
        if cmd == "ctx":
            items = [("show the cost  [dim]memory per context size[/]", " ")]
            items += [(f"{kib(n)}  [dim]restart the server with it[/]", kib(n)) for n in (8192, 16384, 32768, 65536, 131072)]
            return f"Context size (now {kib(a.server.n_ctx)})" if a.server.n_ctx else "Context size", items, 0
        if cmd == "bench":
            return "Benchmarks", [("results so far", " "), ("agent  [dim]a 3-turn task on a sample project[/]", "agent"),
                                  ("sweep  [dim]llama-bench over batch sizes and flags[/]", "sweep")], 0
        return None

    async def image_command(self, arg: str) -> None:
        """/image: attach the clipboard's image to the next message · /image PATH · /image clear."""
        arg = arg.strip()
        if arg == "clear":
            self.pending_images = []
            await self.info("no images attached")
        else:
            try:
                if arg:
                    p = Path(arg).expanduser()
                    p = p if p.is_absolute() else self.agent.sandbox.path(arg, read=True)
                    data, name = p.read_bytes(), p.name
                else:
                    data, name = await asyncio.to_thread(clipboard_image), "clipboard image"
                    if not data:
                        await self.info("no image in the clipboard (wl-paste / xclip found none)")
                        return
                uri = image_uri(data)
            except (OSError, ValueError, SandboxError) as e:
                await self.info(f"image not attached: {e}")
                return
            self.pending_images.append(uri)
            await self.info(f"{name} ({len(data) >> 10} KB) goes with your next message"
                            + ("" if self.agent.server.vision else " · note: the current server has no vision"))
        self.refresh_bars()

    async def expand_mentions(self, text: str) -> str:
        blocks = []
        for m in re.finditer(r"(?:^|\s)@([^\s]+)", text):
            rel = m.group(1)
            if rel.lower().endswith(IMAGE_EXT):
                continue                               # images go to the model as images (_images_in)
            try:
                full = self.agent.sandbox.path(rel)
            except Exception:  # noqa: BLE001
                continue
            if full.is_file():
                body = await self.agent.tools.t_read(rel)
            elif full.is_dir():
                body = await self.agent.tools.t_ls(rel)
            else:
                continue
            body = clip(body, self.cfg.tool_output_chars)
            blocks.append(f'<file path="{rel}">\n{body}\n</file>')
            await self._mount(elbow(f"[dim]attached [b]@{escape(rel)}[/b] ({body.count(chr(10)) + 1} lines)[/]"))
        return text + ("\n\n" + "\n".join(blocks) if blocks else "")

    @work(exclusive=True, group="agent")
    async def run_compact(self) -> None:
        summary = await self._guarded(self.agent.compact())
        if summary:
            await self.info("history compacted: the summary above replaces the conversation")

    async def _guarded(self, coro):
        self.busy, self.phase, self.turn_started = True, "prefill", time.monotonic()
        self.stream_tokens = 0
        self.verb = random.choice(VERBS)
        self.tick_spinner()
        self.mascot_pose = "sad"
        try:
            res = await coro
            self.mascot_pose = "cheer"
            return res
        except asyncio.CancelledError:
            await self._end_stream()
            await self._mount(elbow("[$error]Interrupted by user[/]"))
        except Exception as e:  # noqa: BLE001
            await self._end_stream()
            if isinstance(e, ServerError):
                hint = (" · if this repeats, /clear starts a fresh session" if e.status >= 500 else "")
                await self.info(f"llama-server error: {e}{hint}")
            else:
                hint = (" (server down or restarted? /model reconnects)"
                        if "connect" in type(e).__name__.lower() else "")
                await self.info(f"error: {type(e).__name__}: {e}{hint}")
        finally:
            if time.monotonic() - self.turn_started > 20:
                self.bell()                          # slow local model: tell the user it's their turn
            self.busy, self.phase = False, ""
            self.mascot_until = time.monotonic() + 1.6
            await self._end_stream()
            self.tick_spinner()
            self.refresh_bars()

    @work(exclusive=False, group="shell")
    async def user_shell(self, cmd: str) -> None:
        box = Vertical(Static(f"[$error]![/] [b]{escape(cmd)}[/]"), classes="tool")
        await self._mount(box)
        res = await self.agent.tools.t_bash(cmd, guard=False)
        await box.mount(elbow(escape(res)))
        self._follow()

    async def replay(self, keep_welcome: bool = False) -> None:
        """Render a loaded session compactly."""
        if not keep_welcome:
            await self.query_one("#log", VerticalScroll).remove_children()
        for m in self.agent.messages[1:]:
            if m["role"] == "user" and text_of(m["content"]).startswith(INTERNAL):
                text = text_of(m["content"])
                if text.startswith("Summary of the"):     # what compaction left of the earlier conversation
                    body = text.split("\n", 1)[1] if "\n" in text else text
                    await self._mount(Static(f"[dim]⤷ summary of the earlier conversation\n{escape(body[:1500])}[/]",
                                             classes="info"))
                continue                                  # Hermeticus's own nudges are not the user's words
            if m["role"] == "user":
                n = len(images_of(m["content"]))
                shown = text_of(m["content"]).split("\n\n<file")[0][:2000]
                await self._mount(Static(escape(shown) + (f"\n[dim]▣ {n} image{'s' * (n != 1)}[/]" if n else ""),
                                         classes="user"))
            elif m["role"] == "assistant":
                if m.get("content", "").strip():
                    await self._mount(Horizontal(Static("●", classes="dot"),
                                                 Markdown(m["content"], classes="md"), classes="msg"))
                for tc in m.get("tool_calls") or []:
                    n, a = normalize(tc["function"]["name"], parse_args(tc["function"]["arguments"]))
                    await self._mount(Static(tool_head(n, a, "$foreground-muted"), classes="tool"))

    async def command(self, text: str, menu: bool = True) -> None:
        cmd, _, arg = text[1:].partition(" ")
        cmd = ALIASES.get(cmd, cmd)
        arg = arg.strip()
        a = self.agent
        if cmd in ("compact", "clear", "init", "resume", "cd", "setup") and self.busy:
            await self.info("busy: press esc first")
            return
        if menu and not arg and (choices := self._menu(cmd)):   # a command with choices, typed alone: pick one
            title, items, current = choices
            self.push_screen(PickerScreen(title, items, current=current),
                             lambda v: bool(v) and self.run_worker(self.command(f"/{cmd} {v.strip()}", menu=False)))
            return
        match cmd:
            case "help":
                await self.note(HELP)
            case "plan" | "build":
                self.set_mode(cmd)
            case "approve":
                if arg in ("ask", "edits", "auto"):
                    self.cfg.mode = "build"
                    self.set_mode({"ask": "build"}.get(arg, arg))
                    a.allowed = saved_approvals(a.root)
                elif arg == "forget":
                    save_approval(a.root, None)
                    a.allowed = set()
                    await self.info("forgot every \"always\" answer for this project")
                    return
                await self.info(f"approve: {self.cfg.approve}")
            case "sandbox":
                if arg in SANDBOX_MODES:
                    self.cfg.sandbox = a.sandbox.mode = arg
                await self.info(f"sandbox: {a.sandbox.describe()} (strict = {a.sandbox.kind}: read-only system, "
                                f"writable workspace, no network)")
            case "effort":
                if arg in EFFORTS:
                    self._set_effort(arg)
                else:
                    cur = EFFORTS.index(self.cfg.effort) if self.cfg.effort in EFFORTS else 2
                    self.push_screen(PickerScreen("Thinking effort (changing it re-prefills after the system prompt)",
                                                  [(e, e) for e in EFFORTS], current=cur),
                                     lambda v: v and self._set_effort(v))
            case "theme":
                if arg in self.available_themes:
                    self.theme = self.cfg.theme = arg
                    themes.save_theme_choice(arg)
                else:
                    self.pick_theme()
            case "verbose":
                self.action_verbose()
            case "diff":
                await self.diff_command(arg)
            case "image" | "paste":
                await self.image_command(arg)
            case "commit":
                if self.busy:
                    await self.info("busy: press esc first")
                    return
                self.worker = self.commit_command(arg)
            case "hooks":
                await self.hooks_command(arg)
            case "add-dir":
                await self.add_dir_command(arg)
            case "cd" | "pwd":
                await self.cd_command(arg if cmd == "cd" else "?")
            case "mascot":
                self.cfg.mascot = not self.cfg.mascot
                await self.info(f"mascot {'on' if self.cfg.mascot else 'off'} (set mascot = false in "
                                f"{CONFIG_PATH} to keep it off)")
            case "dance":
                self.mascot_pose, self.mascot_until = "dance", time.monotonic() + 6
            case "sidebar":
                self.action_sidebar()
            case "context":
                await self.show_context()
            case "model":
                await self.model_command(arg)
            case "server":
                await self.server_command(arg)
            case "setup":
                self.setup_action()
            case "zed":
                for line in await asyncio.to_thread(zed.open_project, a.root, arg):
                    await self.info(line)
            case "ctx":
                await self.ctx_command(arg)
            case "usage":
                await self._mount(Static(self._usage_markup(), classes="note"))
            case "bench":
                await self.bench_command(arg)
            case "compact":
                self.worker = self.run_compact()
            case "init":
                await self.start_turn(INIT_PROMPT)
            case "memory":
                f = a.root / "AGENTS.md"
                await self.note(f"**{f}**\n\n" + (f.read_text()[:3000] if f.exists()
                                                 else "_(no AGENTS.md yet: use `/init` or `#note`)_"))
            case "todos":
                await self._mount(Static(todo_markup(a.tools.todos), classes="note"))
            case "clear":
                a.save()
                a.reset()
                a.tools.changes.clear()
                await self.query_one("#log", VerticalScroll).remove_children()
                await self._mount(self._welcome_box())
            case "resume" | "sessions":
                sessions = (a.sessions(a.root) if cmd == "resume" else []) or a.sessions()
                if not sessions:
                    await self.info("no saved sessions yet")
                    return
                items = [(f"[dim]{s['when']}[/]  {escape(s['title'])}  [dim]{s['n']} msgs · "
                          f"{escape(short_path(Path(s['workdir']), 30))}[/]"
                          + (" [$success]● open[/]" if s["path"] == a.session_file else ""), str(s["path"]))
                         for s in sessions[:200 if cmd == "sessions" else 40]]
                self.push_screen(SessionScreen("Sessions" if cmd == "sessions" else "Resume session", items,
                                               self._delete_session), self._resume)
            case "export":
                out = a.root / time.strftime("hermeticus-%Y%m%d-%H%M%S.md")
                parts = []
                for m in a.messages[1:]:
                    if m["role"] == "user":
                        parts.append(f"## > {text_of(m['content'])}\n")
                    elif m["role"] == "assistant" and m.get("content"):
                        parts.append(m["content"] + "\n")
                    elif m["role"] == "tool":
                        parts.append(f"```\n{m['content'][:1500]}\n```\n")
                out.write_text("\n".join(parts))
                await self.info(f"exported to {out}")
            case "save":
                await self.info(f"saved {a.save()}")
            case "undo":
                if self.busy:
                    await self.info("busy: press esc first")
                    return
                files, prev = a.undo()
                if not prev and not files:
                    await self.info("nothing to undo in this session")
                    return
                await self.replay()
                restored = ", ".join(files) if files else "no files changed"
                await self._mount(Static(f"[$secondary]↶[/] Rewound the last turn [dim]· restored: "
                                         f"{escape(restored)}[/]", classes="info"))
                p = self.query_one("#prompt", PromptArea)
                p.load_text(prev)
                p.move_cursor(p.document.end)
            case "copy":
                last = next((m["content"] for m in reversed(a.messages)
                             if m["role"] == "assistant" and m.get("content", "").strip()), "")
                if last:
                    self.copy_to_clipboard(last)
                    await self.info(f"copied {len(last)} chars")
                else:
                    await self.info("nothing to copy yet")
            case _ if cmd in self.custom:
                template = self.custom[cmd][1]
                prompt = template.replace("$ARGUMENTS", arg) if "$ARGUMENTS" in template else \
                    (template + ("\n\n" + arg if arg else ""))
                if self.busy:
                    self.queue.append(prompt)
                    self._show_queue()
                else:
                    await self.start_turn(prompt)
            case "exit":
                self._quit()
            case _:
                await self.info(f"unknown command /{cmd}: try /help")
        self.refresh_bars()

    async def show_context(self) -> None:
        a = self.agent
        try:
            b = await a.breakdown()
        except Exception as e:  # noqa: BLE001
            await self.info(f"token count failed: {e}")
            return
        st = a.stats
        g = usage.grid(b, a.messages[0]["content"], a.messages, self.cfg.auto_compact, self.cfg.nerd_font)
        n_ctx = max(1, b["n_ctx"])
        rows = [" ".join(f"[{c}]{sym}[/]" for sym, c in g.cells[r * 10:(r + 1) * 10]) for r in range(10)]
        sym = {True: ("⛁", "⛶", "⛝"), False: ("#", ".", "x")}[self.cfg.nerd_font]
        legend = [f"[b]Context usage[/]  {escape(a.server.model or '?')} · {k(b['total'])}/{kib(n_ctx)} tokens "
                  f"({b['total'] / n_ctx:.0%})", ""]
        for key, label, color in usage.CATEGORIES:
            v = g.parts.get(key, 0)
            if v:
                approx = "≈" if key in ("system", "notes", "user", "assistant", "reasoning", "results") else ""
                legend.append(f"[{color}]{sym[0]}[/] {label}: {approx}{k(v)} [dim]({v / n_ctx:.1%})[/]")
        legend.append(f"[$panel]{sym[1]}[/] Free space: {k(g.free)} [dim]({g.free / n_ctx:.1%})[/]")
        if g.buffer:
            legend.append(f"[$warning]{sym[2]}[/] Auto-compact buffer: {k(g.buffer)} "
                          f"[dim]({g.buffer / n_ctx:.1%})[/]")
        legend += [""] * (10 - len(legend))
        body = "\n".join(f"{rows[i]}   {legend[i] if i < len(legend) else ''}" for i in range(10))
        extra = legend[10:]
        await self._mount(Static(
            body + ("\n" + "\n".join(" " * 22 + x for x in extra) if extra else "")
            + f"\n\n[dim]≈ split by characters; system + tools + history totals are exact · session: "
              f"{st.requests} requests · prefilled {k(st.prompt_n)} in {st.prompt_ms / 1000:.0f}s · reused "
              f"{k(st.cache_n)} from cache ({st.cache_ratio:.0%}) · generated {k(st.gen_n)} in "
              f"{st.gen_ms / 1000:.0f}s[/]", classes="note"))

    def _set_effort(self, v: str) -> None:
        self.cfg.effort = v
        self.refresh_bars()

    def pick_theme(self) -> None:
        self.register_theme(themes.native_theme())      # re-read: the desktop palette may have changed
        ours = ["native"] + [t.name for t in themes.THEMES + themes.user_themes()]
        builtin = sorted(n for n in self.available_themes if n not in ours and n != "textual-ansi")
        names = ours + builtin
        before = self.theme

        def preview(name: str) -> None:
            self.theme = name

        def done(name: str | None) -> None:
            self.theme = name or before
            self.cfg.theme = self.theme
            if name:
                themes.save_theme_choice(name)
                self.notify(f"theme '{name}' saved to {CONFIG_PATH}", timeout=3, markup=False)

        tag = {"native": "· from your desktop palette (KDE/GNOME)"}
        labels = [(f"{n}  [dim]{tag.get(n, '· hermeticus' if n in ours else '')}[/]", n) for n in names]
        cur = names.index(before) if before in names else 0
        self.push_screen(PickerScreen("Theme  (live preview)", labels, preview, cur), done)

    def load_custom_commands(self) -> None:
        self.custom.clear()
        for folder in (CONFIG_PATH.parent / "commands", self.agent.root / ".hermeticus" / "commands"):
            if not folder.is_dir():
                continue
            for f in sorted(folder.glob("*.md")):
                text = f.read_text("utf-8", "replace").strip()
                if not text:
                    continue
                first, _, rest = text.partition("\n")
                desc = first.lstrip("# ").strip()[:60]
                self.custom[f.stem] = (desc, rest.strip() or first)

    def _delete_session(self, path: str) -> str:
        """Delete a saved session and its prompt cache. Returns why not, or ''."""
        a, p = self.agent, Path(path)
        if p == a.session_file:
            return "that is the open session: start a new one with /clear first"
        try:
            a.delete_session(p)
        except (OSError, ValueError) as e:
            return str(e)
        for root, snap in list(a.stash.items()):       # parked by /cd: it must not come back
            if snap.get("session_file") == p:
                del a.stash[root]
        srv.kv_forget(p.name)
        return ""

    async def _resume(self, path: str | None) -> None:
        if not path:
            return
        if self.busy:
            await self.info("busy: press esc first")
            return
        old = self.agent.root
        try:
            self.agent.load(Path(path))
        except (SandboxError, OSError, ValueError) as e:
            await self.info(f"cannot resume: {e}")
            return
        if self.agent.root != old:
            self._entered_dir()
        await self.replay()
        moved = f" in {tilde(self.agent.root)}" if self.agent.root != old else ""
        kv = await self._kv_restore()
        await self.info(f"resumed {len(self.agent.messages)} messages{moved} "
                        + (f"({kv})" if kv else "(the first request prefills them once)"))
        self.refresh_bars()

    # ---- /usage ----
    def _usage_markup(self) -> str:
        c, si, st = self.cfg, self.agent.server, self.agent.stats
        recs = bench.read(8)
        today, week = usage.aggregate(recs)
        W = 24

        def bar(frac: float, color: str) -> str:
            f, e = usage.bar(frac, W)
            return f"[{color}]{'━' * f}[/][$panel]{'━' * e}[/]"

        def col(frac: float) -> str:
            return "$success" if frac < 0.6 else "$warning" if frac < 0.85 else "$error"

        out = ["[b]Usage[/]"]
        frac = st.ctx / si.n_ctx if si.n_ctx else 0.0
        out.append(f" {'Context (this session)':<24}{bar(frac, col(frac / (c.auto_compact or 1)))} "
                   f"{frac:.0%} of {kib(si.n_ctx) if si.n_ctx else '?'}"
                   + (f" [dim]· auto-compact at {c.auto_compact:.0%}[/]" if c.auto_compact else ""))
        for p, budget in ((today, c.usage_daily_tokens), (week, c.usage_weekly_tokens)):
            nums = (f"{k(p.prompt_n)} read · {k(p.gen_n)} written · {k(p.cache_n)} cached · "
                    f"model {dur(p.model_s)} · {p.turns} turns")
            reset = f" [dim]· {p.resets}[/]" if p is week else ""
            if budget:
                fr = p.tokens / budget
                out.append(f" {p.label:<24}{bar(min(1.0, fr), col(fr))} {fr:.0%} of {k(budget)}{reset}")
                out.append(f" {'':<24}[dim]{nums}[/]")
            else:
                out.append(f" {p.label:<24}{nums}{reset}")
        if today.turn_s:
            other = max(0.0, today.turn_s - today.model_s - today.tool_s - today.wait_s)
            out.append(f" {'Time today':<24}model {dur(today.model_s)} · tools {dur(today.tool_s)} · "
                       f"waiting for you {dur(today.wait_s)}" + (f" · other {dur(other)}" if other >= 60 else ""))
        out.append(f" {'This session':<24}{k(st.prompt_n)} read · {k(st.gen_n)} written · {st.cache_ratio:.0%} cached · "
                   f"model {dur(st.model_s)} · tools {dur(st.tool_s)} · waiting {dur(st.wait_s)}")
        for g in self.gpu_list:
            if g.total:
                out.append(f" {('VRAM ' + g.name + (' (GTT)' if g.shared else ''))[:23]:<24}{bar(g.frac, col(g.frac))} "
                           f"{g.used / 2**30:.1f} / {g.total / 2**30:.1f} GB")
            else:
                out.append(f" {'VRAM ' + g.name:<24}[dim]asleep (not woken to measure)[/]")
        wh = self.energy_j / 3600
        now = " · ".join(f"{escape(n)} {w:.0f} W" for n, w in self.power_now)
        cost = (f" · ~{wh / 1000 * c.energy_price:.2f} {escape(c.energy_currency)}" if c.energy_price else "")
        out.append(f" {'Energy while working':<24}{wh:.1f} Wh this session · {today.energy_wh:.1f} Wh today{cost}")
        if now:
            out.append(f" {'':<24}[dim]last reading: {now}[/]")
        speeds = usage.recent_speeds(recs)
        if speeds:
            med = sorted(speeds)[len(speeds) // 2]
            out.append(f" {'Speed (last answers)':<24}[$accent]{usage.sparkline(speeds)}[/] "
                       f"{speeds[-1]:.1f} t/s now · median {med:.1f}")
        hints = []
        if not c.usage_daily_tokens:
            hints.append("usage_daily_tokens / usage_weekly_tokens draw budgets")
        if not c.energy_price:
            hints.append("energy_price (per kWh) adds a cost")
        if hints:
            out.append(f"\n[dim]in {escape(str(CONFIG_PATH))}: {' · '.join(hints)} · AMD APU power is the "
                       "whole chip (CPU too)[/]")
        return "\n".join(out)

    # ---- /bench ----
    def _set_bench_key(self) -> None:
        d = self.detected
        name = ""
        if d and d.pid:
            name = srv.owner_profile(d.pid) or next(
                (n for n, p in srv.profiles().items() if p.port == d.port), "")
        digest, label = bench.flags_key(d.argv) if d and d.argv else ("", "")
        si = self.agent.server
        if si.backend == "ollama":
            import hashlib
            n = getattr(self.agent.client, "num_ctx", 0)
            digest = hashlib.sha1(f"ollama {si.model} {n}".encode()).hexdigest()[:8]
            label = f"ollama {si.model} ctx={n}"
        self.bench_key = {"profile": name, "flags": digest, "label": label, "model": self.agent.server.model}

    async def bench_command(self, arg: str) -> None:
        try:
            words = shlex.split(arg)
        except ValueError as e:
            await self.info(f"/bench: {e}")
            return
        sub = words[0] if words else ""
        if sub in ("agent", "sweep") and self.busy:
            await self.info("busy: press esc first")
            return
        if sub == "agent":
            vs = []
            if "--vs" in words:
                i = words.index("--vs")
                vs = shlex.split(" ".join(words[i + 1:]))
                if not vs:
                    await self.info('usage: /bench agent --vs "--swa-full --cache-reuse 256"')
                    return
            self.worker = self.bench_agent(vs)
        elif sub == "sweep":
            self.worker = self.bench_sweep(words[1:])
        elif sub in ("", "show", "list"):
            await self._mount(Static(self._bench_markup(), classes="note"))
        else:
            await self.info('usage: /bench · /bench agent [--vs "FLAGS"] · /bench sweep [-ub 128,512 -fa on,off …]')

    def _bench_markup(self) -> str:
        rows = bench.summary()
        out = ["[b]Speed by server configuration[/] [dim](your own turns, last 30 days)[/]"]
        if not rows:
            out.append("[dim]nothing measured yet: every request is recorded from now on[/]")
        else:
            out.append(f"   [dim]{'profile':<10} {'req':>4} {'prefill':>9} {'gen':>8} {'cache':>6} {'turn':>6}  config[/]")
            cur = self.bench_key.get("flags")
            for r in rows[:12]:
                mark = "[$success]●[/]" if r["flags"] == cur and cur else " "
                out.append(f" {mark} {escape(r['profile'] or '?'):<10} {r['n']:>4} {r['pp']:>5.0f} t/s {r['tg']:>4.1f} t/s "
                           f"{r['cache']:>5.0%} {r['turn']:>5.0f}s  [dim]{escape(r['label'] or r['flags'] or '?')}[/]")
        agents = [r for r in bench.read() if r.get("kind") == "agent"][-6:]
        if agents:
            out.append("\n[b]/bench agent runs[/] [dim](3-turn task on a sample project)[/]")
            for r in agents:
                ok = ("[$success]✓[/]" if r.get("edited") else "[$error]✗ edit[/]") + \
                     (" [$success]✓[/]" if r.get("tests") else " [$warning]? tests[/]")
                out.append(f"   {time.strftime('%m-%d %H:%M', time.localtime(r['t']))}  {r.get('total', 0):>5.0f}s  "
                           f"prefill {k(r.get('prompt_n', 0))} · cache {r.get('cache', 0):.0%} · gen "
                           f"{r.get('tg', 0):.1f} t/s  {ok}  [dim]{escape(r.get('profile', ''))} "
                           f"{escape(r.get('label', ''))}[/]")
        sweeps = [r for r in bench.read() if r.get("kind") == "sweep"][-1:]
        for r in sweeps:
            out.append(f"\n[b]last sweep[/] [dim]{time.strftime('%m-%d %H:%M', time.localtime(r['t']))} · "
                       f"{escape(r.get('profile', ''))}[/]")
            for row in r.get("rows", [])[:12]:
                out.append(f"   {escape(bench.label(row['cfg'])):<28} pp {row['pp']:>6.0f} t/s  tg {row['tg']:>5.1f} t/s")
        out.append('\n[dim]/bench agent measures a real 3-turn task · /bench agent --vs "--swa-full --cache-reuse 256" '
                   "compares with other flags · /bench sweep runs llama-bench over -ub × -fa (or your grid)[/]")
        return "\n".join(out)

    def _stop_target(self, p: srv.Profile) -> int:
        rec = srv.running(p.name)
        d = self.detected
        return rec["pid"] if rec else (d.pid if d and d.pid and d.port == p.port else 0)

    async def _agent_run(self, tag: str) -> dict:
        """The scenario on a throw-away copy of the sample project, with its own agent and session."""
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "hermeticus" / "bench"
        base.mkdir(parents=True, exist_ok=True)
        root = bench.make_sample(Path(tempfile.mkdtemp(prefix="run-", dir=base)))
        # auto-approve is only safe because the run is confined to a throw-away copy with no network
        cfg = dataclasses.replace(self.cfg, workdir=str(root), approve="auto", mode="build", agents_md=False,
                                  sandbox="strict", git_write=False)
        ui = BenchUI(self, tag)
        cfg.key_url = self.cfg.key_url                  # the copy must not rebind the API key
        a = _Agent(cfg, ui)
        a.persist = False
        turns: list[float] = []
        try:
            await a.connect()
            for i, prompt in enumerate(bench.PROMPTS, 1):
                ui.step = i
                t0 = time.monotonic()
                await a.turn(prompt)
                turns.append(round(time.monotonic() - t0, 1))
        finally:
            await a.close()
            edited = bench.sample_ok(root)
            shutil.rmtree(root, ignore_errors=True)
        st = a.stats
        tests = any(m.get("role") == "tool" and "ok" in m.get("content", "") and "[exit 0]" in m.get("content", "")
                    for m in a.messages)
        res = {"tag": tag, "total": round(sum(turns), 1), "turns": turns, "prompt_n": st.prompt_n,
               "cache": st.cache_ratio, "gen_n": st.gen_n, "tg": st.gen_n / st.gen_ms * 1000 if st.gen_ms else 0.0,
               "requests": st.requests, "tool_calls": st.tool_calls, "edited": edited, "tests": tests}
        return res

    @work(exclusive=True, group="agent")
    async def bench_agent(self, vs: list[str]) -> None:
        name, p = self._ctx_target()
        if vs and not p:
            await self.info("--vs needs a server profile to restart: /server save [name] first")
            return
        what = ("Run the 3-turn benchmark task on a throw-away project? It takes a few minutes and replaces "
                "the model's prompt cache, so your next message re-reads this conversation once.")
        pid0 = self._stop_target(p) if (vs and p) else 0
        unit = await asyncio.to_thread(srv.unit_of, pid0) if pid0 and not srv.running(name) else ""
        if vs:
            what += (f" Then '{name}' is restarted with {' '.join(vs)} for a second run"
                     + (f" (this stops systemd unit {unit}; it is started again afterwards)." if unit else
                        ", and restored afterwards."))
        if not await self._confirm(what, "Run it"):
            return
        await self._park()
        self.verb = "Benchmarking"
        results: list[dict] = []
        r = await self._guarded(self._agent_run("as is"))
        if r:
            results.append(r)
            bench.record("agent", **self.bench_key, **r)
        if vs and p and r:
            alt = srv.Profile(p.name, p.backend, p.bin, p.model, p.ctx, p.host, p.port, p.args + vs)
            try:
                if pid := self._stop_target(p):
                    await asyncio.to_thread(srv.stop, pid)
                if await self._guarded(self._start_and_wait(alt)):
                    await self.agent.use_server(alt.url)
                    await self.agent.connect()
                    digest, label = bench.flags_key(alt.argv())
                    self.verb = "Benchmarking"
                    r2 = await self._guarded(self._agent_run(" ".join(vs)))
                    if r2:
                        results.append(r2)
                        bench.record("agent", **{**self.bench_key, "flags": digest, "label": label}, **r2)
            finally:
                if pid := self._stop_target(alt):
                    await asyncio.to_thread(srv.stop, pid)
                await self._bring_back(p, unit)
        if not vs:
            await self._unpark()
        if results:
            lines = ["[b]Agent benchmark[/] [dim](3 turns: read, edit, run tests)[/]"]
            for r in results:
                ok = ("[$success]edit ✓[/]" if r["edited"] else "[$error]edit ✗[/]") + \
                     (" [$success]tests ✓[/]" if r["tests"] else " [$warning]tests ?[/]")
                lines.append(f"   [b]{escape(r['tag']):<28}[/] {r['total']:>5.0f}s  turns "
                             f"{' / '.join(f'{t:.0f}' for t in r['turns'])}s · prefill {k(r['prompt_n'])} · cache "
                             f"{r['cache']:.0%} · gen {r['tg']:.1f} t/s · {r['requests']} req  {ok}")
            if len(results) == 2 and results[0]["total"]:
                d = results[1]["total"] / results[0]["total"] - 1
                lines.append(f"   [dim]{escape(results[1]['tag'])}: {abs(d):.0%} {'slower' if d > 0 else 'faster'}"
                             " end to end[/]")
            await self._mount(Static("\n".join(lines), classes="note"))

    @work(exclusive=True, group="agent")
    async def bench_sweep(self, grid: list[str]) -> None:
        name, p = self._ctx_target()
        if not p:
            await self.info("/bench sweep needs a server profile: /server save [name] first")
            return
        if err := p.problem():
            await self.info(err)
            return
        if p.backend != "llama.cpp":
            await self.info("/bench sweep runs llama-bench, so it needs a llama.cpp profile (/bench agent works "
                            "with any backend)")
            return
        if not bench.bench_binary(p):
            await self.info(f"llama-bench not found next to {p.bin} or in PATH")
            return
        if grid and len(grid) % 2:
            await self.info("grid: pairs of llama-bench flags and comma lists, e.g. -ub 128,256,512 -fa on,off")
            return
        argv = bench.sweep_argv(p, grid or None)
        g = grid or bench.DEFAULT_GRID
        n_cfg = 1
        for vals in g[1::2]:
            n_cfg *= len(vals.split(","))
        pid = self._stop_target(p)
        unit = await asyncio.to_thread(srv.unit_of, pid) if pid and not srv.running(name) else ""
        how = (f"systemd unit {unit} is stopped for it and started again afterwards" if unit else
               "server is stopped for it (VRAM) and started again afterwards")
        if not await self._confirm(
                f"Benchmark {n_cfg} configurations of '{name}' with llama-bench? The {how}; Esc stops the "
                f"benchmark.", "Run it"):
            return
        if pid:
            await self._park()
            await asyncio.to_thread(srv.stop, pid)
            self.online = False
        box = Static(f"[b]llama-bench[/] [dim]{escape(clip(bench.command(argv), 300))}[/]", classes="note")
        await self._mount(box)
        results: list[dict] = []
        log = srv.STATE_DIR / "bench.log"

        async def run() -> bool:
            self.verb, self.phase = "Benchmarking", "loading model"
            srv.STATE_DIR.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as err:
                proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=err,
                                                            stdin=asyncio.subprocess.DEVNULL, start_new_session=True)
            t0 = time.monotonic()
            try:
                assert proc.stdout is not None
                async for raw in proc.stdout:
                    r = bench.parse_result(raw.decode("utf-8", "replace"))
                    if not r:
                        continue
                    results.append(r)
                    done, total = len(results), n_cfg * 2
                    eta = (time.monotonic() - t0) / done * (total - done)
                    self.phase = f"sweep {done}/{total} · ~{eta:.0f}s left"
                    box.update(self._sweep_markup(argv, results))
                await proc.wait()
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if proc.returncode and not results:
                tail = srv.tail(log, 12)
                await self._mount(Static("[$error]✗[/] llama-bench failed\n" + "\n".join(
                    f"[dim]{escape(l[:220])}[/]" for l in tail), classes="info"))
                return False
            return True

        finished = await self._guarded(run())
        rows = bench.table(results)
        winners = bench.best(rows)
        if rows:
            bench.record("sweep", **{**self.bench_key, "profile": name}, argv=argv, rows=[
                {"cfg": r["cfg"], "pp": round(r["pp"], 1), "tg": round(r["tg"], 2)} for r in rows])
        if not finished and rows:
            await self.info("benchmark stopped early: the profile is left as it was")
        if finished and winners and len(rows) > 1:
            items = [(f"{what}: {escape(bench.label(w['cfg']))}  [dim]pp {w['pp']:.0f} t/s · tg {w['tg']:.1f} t/s[/]", key)
                     for key, what, w in [(k_, k_.capitalize(), winners[k_]) for k_ in ("balanced", "prefill", "generation")]]
            choice = await self.push_screen_wait(PickerScreen(
                f"Write the winner into profile '{name}'?", items + [("Keep the profile as it is", "")]))
            if choice:
                args = bench.apply(p, winners[choice]["cfg"])
                srv.update_profile(name, args=args)
                p = srv.profiles()[name]
                await self.info(f"profile '{name}' updated: {bench.label(winners[choice]['cfg'])}"
                                + (f" · {unit} runs its own command: copy these flags into it, or run the "
                                   f"profile as a service with /server enable {name}" if unit else ""))
        await self._bring_back(p, unit)

    async def _bring_back(self, p: srv.Profile, unit: str) -> None:
        """After a benchmark: start what ran before: the user's systemd unit, or the profile."""
        if unit:
            async def run() -> bool:
                self.verb, self.phase = "Summoning", f"starting {unit}"
                try:
                    await srv.start_unit(unit, p.url, on_progress=lambda line, s: setattr(self, "phase", line))
                except srv.ServerStartError as e:
                    await self.info(str(e))
                    return False
                await self.info(f"{unit} is running again")
                return True
            ok = await self._guarded(run())
        else:
            ok = await self._guarded(self._start_and_wait(p))
        if ok:
            if not same_url(p.url, self.cfg.url):
                await self.agent.use_server(p.url)
            self.connect()

    def _sweep_markup(self, argv: list[str], results: list[dict]) -> str:
        rows = bench.table(results)
        w = bench.best(rows)
        top_pp = w["prefill"]["pp"] if w else 0
        top_tg = w["generation"]["tg"] if w else 0
        out = [f"[b]llama-bench[/] [dim]{escape(clip(bench.command(argv), 300))}[/]",
               f"   [dim]{'configuration':<30} {'prefill':>10} {'generate':>10}[/]"]
        for r in rows:
            pp = f"{r['pp']:.0f} t/s" if r["pp"] else "…"
            tg = f"{r['tg']:.1f} t/s" if r["tg"] else "…"
            out.append(f"   {escape(bench.label(r['cfg'])):<30} "
                       + (f"[b $success]{pp:>10}[/]" if r["pp"] and r["pp"] == top_pp else f"{pp:>10}") + " "
                       + (f"[b $success]{tg:>10}[/]" if r["tg"] and r["tg"] == top_tg else f"{tg:>10}"))
        return "\n".join(out)

    # ---- /ctx ----
    def _ctx_target(self) -> tuple[str, srv.Profile | None]:
        name = self._profile_for_current()
        return name, srv.profiles().get(name)

    def _shape(self, p: srv.Profile | None) -> gguf.ModelShape | None:
        si = self.agent.server
        if si.backend == "ollama" and si.meta:
            try:
                return gguf.shape_from(si.meta)
            except (ValueError, TypeError, KeyError):
                return None
        model = (p.model if p and p.model else
                 str(self.detected.flags.get("--model", "")) if self.detected else "")
        try:
            return gguf.shape(model) if model else None
        except (OSError, ValueError):
            return None

    async def ctx_command(self, arg: str) -> None:
        words = arg.split()
        size = next((w for w in words if not w.startswith("-")), "")
        if not size:
            await self._mount(Static(self._ctx_markup(), classes="note"))
            return
        n = parse_size(size)
        if not n or n < 2048:
            await self.info("usage: /ctx 48k  (or 49152; at least 2k) · --swa-full / --no-swa-full · --once")
            return
        if self.agent.server.backend == "ollama":
            await self._ollama_ctx(n, "--once" in words)
            return
        if self.busy:
            await self.info("busy: press esc first")
            return
        swa = True if "--swa-full" in words else False if "--no-swa-full" in words else None
        self.worker = self.ctx_change(n, swa, "--once" in words)

    def _ctx_markup(self) -> str:
        si, st = self.agent.server, self.agent.stats
        name, p = self._ctx_target()
        f = srv.parse_flags(p.args) if p else (self.detected.flags if self.detected else {})
        ck, cv = str(f.get("--cache-type-k", "f16")), str(f.get("--cache-type-v", "f16"))
        ub = int(str(f.get("--ubatch-size", "512"))) if str(f.get("--ubatch-size", "512")).isdigit() else 512
        swa_on = "--swa-full" in f
        out = [f"[b]Context[/]  {kib(si.n_ctx) if si.n_ctx else '?'} on the server · this session uses "
               f"{k(st.ctx)}" + (f" · profile [b]{escape(name)}[/] ctx {kib(p.ctx) if p.ctx else 'auto'}" if p else "")]
        sh = self._shape(p)
        if sh:
            loops = f" · {escape(sh.loop_note)}" if sh.loop_note else ""
            out.append(f"[dim]{escape(sh.name)} ({escape(sh.arch)}) · {sh.layers} KV layers"
                       + (f", {sh.swa_layers} sliding-window ({sh.window})" if sh.window else "")
                       + f" · trained {kib(sh.train_ctx)}{loops}[/]")
            sizes = sorted({x for x in (8192, 16384, 32768, 49152, 65536, 98304, 131072, si.n_ctx)
                            if x and (not sh.train_ctx or x <= sh.train_ctx)})
            out.append(f"\n[b]KV cache estimate[/] [dim](k {escape(ck)} / v {escape(cv)}, ubatch {ub})[/]")
            out.append(f"   [dim]{'ctx':>6}   {'default':>9}   {'--swa-full':>10}[/]")
            for x in sizes:
                cur = " [$success]●[/]" if x == si.n_ctx else ""
                a, b = sh.kv_bytes(x, ck, cv, False, ub), sh.kv_bytes(x, ck, cv, True, ub)
                mark = lambda on: "[b]" if on and x == si.n_ctx else ""  # noqa: E731
                out.append(f"   {kib(x):>6}   {mark(not swa_on)}{gguf.human(a):>9}{'[/]' if mark(not swa_on) else ''}"
                           f"   {mark(swa_on)}{gguf.human(b):>10}{'[/]' if mark(swa_on) else ''}{cur}")
            if not sh.window:
                out.append("   [dim](no sliding window: --swa-full changes nothing)[/]")
            measured = srv.kv_from_log(name) if p else 0
            if measured:
                out.append(f"   [dim]measured at the last start of {escape(name)}: {gguf.human(measured)}[/]")
            if sh.loop_note:
                out.append("   [dim]looped layers are counted once per pass, so this is an upper bound[/]")
        else:
            out.append("[dim](model file not readable here: no KV estimate)[/]")
        if self.gpu_list:
            free = " · ".join(f"{escape(g.name)} {gguf.human(max(0, g.total - g.used))} free"
                              for g in self.gpu_list if g.total)
            out.append(f"\n[dim]GPU: {free}[/]")
        if si.backend == "ollama":
            out.append("\n[dim]/ctx 32k sets Ollama's context (num_ctx) from the next message on: no restart, "
                       "Ollama reloads the model by itself · --once: this session only[/]")
            return "\n".join(out)
        out.append(f"\n[dim]/ctx 48k restarts {escape(name) if p else 'the server'} with that context and saves it "
                   f"in the profile · --swa-full / --no-swa-full · --once (this time only)[/]")
        if not p:
            out.append("[$warning]![/] [dim]the connected server has no profile: /server save \\[name] first[/]")
        return "\n".join(out)

    async def _ollama_ctx(self, n: int, once: bool) -> None:
        a, si = self.agent, self.agent.server
        sh = self._shape(None)
        a.client.num_ctx = n
        si.n_ctx = a.client.ctx                       # capped to the model's trained context
        capped = f" (capped from {kib(n)}: the model was trained for {kib(si.n_ctx)})" if si.n_ctx < n else ""
        n = si.n_ctx
        saved = ""
        if not once:
            self.cfg.ollama_ctx = n
            name, p = self._ctx_target()
            if p and p.backend == "ollama":
                srv.update_profile(name, ctx=n)
                saved = f" · saved in profile '{name}'"
            else:
                themes_saved = save_setting("ollama_ctx", n)
                saved = f" · saved in {themes_saved}" if themes_saved else ""
        est = ""
        if sh:
            est = f" · KV cache about {gguf.human(sh.kv_bytes(n, 'f16', 'f16', True))} (Ollama default f16)"
        await self.info(f"Ollama context is now {kib(n)}{capped} from the next message (the model reloads once)"
                        f"{est}{saved}")
        self._set_bench_key()
        self.refresh_bars()

    @work(exclusive=True, group="agent")
    async def ctx_change(self, n: int, swa: bool | None, once: bool) -> None:
        name, p = self._ctx_target()
        if not p:
            await self.info("the connected server has no profile, so it cannot be restarted with another "
                             "context: /server save [name] first")
            return
        if err := p.problem():
            await self.info(err)
            return
        newp = srv.with_ctx(p, n, swa)
        f = srv.parse_flags(newp.args)
        sh = self._shape(p)
        est = ""
        if sh:
            ub = str(f.get("--ubatch-size", "512"))
            est = gguf.human(sh.kv_bytes(n, str(f.get("--cache-type-k", "f16")), str(f.get("--cache-type-v", "f16")),
                                         "--swa-full" in f, int(ub) if ub.isdigit() else 512))
            if sh.train_ctx and n > sh.train_ctx:
                await self.info(f"note: {sh.name} was trained for {kib(sh.train_ctx)} tokens; more may degrade it")
        used = self.agent.stats.ctx
        if used and used > 0.85 * n:
            choice = await self.push_screen_wait(PickerScreen(
                f"This conversation already uses {k(used)} tokens, close to {kib(n)}.",
                [("Compact the conversation first", "compact"), ("Restart anyway", "go"), ("Cancel", "")]))
            if not choice:
                return
            if choice == "compact":
                await self._guarded(self.agent.compact())
        rec = srv.running(name)
        d = self.detected
        pid = rec["pid"] if rec else (d.pid if d and d.pid and d.port == p.port else 0)
        unit = await asyncio.to_thread(srv.unit_of, pid) if pid and not rec else ""
        stops = (f" Stops pid {pid}" + (f" (systemd unit {unit}; it stays off, the new server is run by "
                                        f"Hermeticus)" if unit else "") + "." if pid else "")
        swa_txt = " with --swa-full" if "--swa-full" in f else ""
        keep = ("The prompt cache is saved first and loaded back if it fits." if self._kv_dirty() else
                "The prompt cache is lost.")
        if not await self._confirm(f"Restart '{name}' with context {kib(n)}{swa_txt}? {keep}"
                                   + (f" Estimated KV cache: {est}." if est else "") + stops, "Restart"):
            return
        if pid:
            await self._park()
            await asyncio.to_thread(srv.stop, pid)
            self.online = False
        if not once:
            srv.update_profile(name, ctx=n, args=newp.args)
        ok = await self._guarded(self._start_and_wait(newp))
        if not ok:
            self.mascot_pose = "sad"
            if not once:
                await self.info(f"the profile now says ctx {kib(n)}; /ctx {kib(p.ctx) if p.ctx else ''} puts it back")
            return
        if not same_url(newp.url, self.cfg.url):
            await self.agent.use_server(newp.url)
        si = await self.agent.connect()
        self.online = answered(si)
        await self._unpark()
        measured = srv.kv_from_log(name)
        msg = f"context is now {kib(si.n_ctx)}"
        if si.n_ctx and si.n_ctx < n:
            msg += f" (asked for {kib(n)}: the server chose less, probably to fit in VRAM)"
        if measured:
            msg += f" · KV cache {gguf.human(measured)}" + (f" (estimated {est})" if est else "")
        await self.info(msg + ("" if once else f" · saved in profile '{name}'"))
        self.connect()

    # ---- /server ----
    async def server_command(self, arg: str) -> None:
        parts = arg.split()
        sub = parts[0] if parts else "list"
        if sub in ("list", "ls", "scan"):
            self.servers = await srv.scan(self.cfg.url, headers=self.cfg.auth(self.cfg.url))
            self.detected = next((d for d in self.servers if same_url(d.url, self.cfg.url)), None)
            await self._mount(Static(self._servers_markup(), classes="note"))
        elif sub == "save":
            d = self.detected
            if not d:
                await self.info("no server detected at the current URL (try /server first)")
                return
            name = parts[1] if len(parts) > 1 else srv.default_name(d)
            path = await asyncio.to_thread(srv.save_profile, name, srv.profile_from(d))
            await self.info(f"saved server profile '{name}' to {path}")
        elif sub in ("enable", "disable"):
            name = parts[1] if len(parts) > 1 else self._profile_for_current()
            if not name:
                await self.info("no profile: /server save [name] first")
                return
            ok, msg = await asyncio.to_thread(srv.enable if sub == "enable" else srv.disable, name)
            await self.info(msg)
        elif sub in ("start", "stop", "restart", "profile", "profiles"):
            if self.busy:
                await self.info("busy: press esc first")
                return
            self.worker = self.server_action(sub, parts[1] if len(parts) > 1 else "")
        elif sub in ("logs", "log"):
            name = parts[1] if len(parts) > 1 else self._profile_for_current()
            lines = srv.tail(srv.log_file(name), 30) if name else []
            if not lines:
                await self.info(f"no log for {name or 'this server'}: only servers started by Hermeticus "
                                f"have one ({srv.STATE_DIR})")
                return
            await self._mount(Static(f"[b]{escape(name)}[/] [dim]{escape(str(srv.log_file(name)))}[/]\n"
                                     + "\n".join(f"[dim]{escape(l[:220])}[/]" for l in lines), classes="note"))
        elif sub == "use":
            if self.busy:
                await self.info("busy: press esc first")
                return
            target = parts[1] if len(parts) > 1 else ""
            if target.isdigit() and 1 <= int(target) <= len(self.servers):
                d = self.servers[int(target) - 1]
            else:
                url = target if "://" in target else f"http://127.0.0.1:{target}" if target.isdigit() else ""
                d = None
                if url:                    # a client of its own: the agent's one carries the API key
                    async with httpx.AsyncClient(timeout=httpx.Timeout(3.0, connect=1.0)) as client:
                        d = await srv.probe(url, client, self.cfg.auth(url))
            if not d:
                await self.info("usage: /server use N (from /server) or /server use http://host:port")
                return
            await self.agent.use_server(d.url)
            await self.info(f"switched to {d.url} for this session (the first request prefills the "
                            f"whole conversation once)")
            self.connect()
        else:
            await self.info("usage: /server · start|stop|restart|logs|profile [name] · use N|URL · save [name]")

    def _profile_for_current(self) -> str:
        """The profile behind the connected server: the one that started it, else one on its port."""
        d = self.detected
        if d and d.pid and (owner := srv.owner_profile(d.pid)):
            return owner
        port = d.port if d else 0
        for name, p in srv.profiles().items():
            if p.port == port:
                return name
        return srv.default_profile()

    async def _confirm(self, title: str, yes: str, no: str = "Cancel") -> bool:
        return await self.push_screen_wait(PickerScreen(title, [(yes, "y"), (no, "")])) == "y"

    @work(exclusive=True, group="agent")
    async def server_action(self, sub: str, name: str) -> None:
        """start / stop / restart / profile (pick one to start). Asks before stopping a server that
        Hermeticus did not start; loading the model shows in the spinner (prompts typed meanwhile queue)."""
        profs = srv.profiles()
        if sub in ("profile", "profiles"):
            if not profs:
                await self.info(f"no profiles yet: /server save [name] stores the running server in "
                                f"{srv.SERVERS_PATH}")
                return
            items = [(f"{escape(n)}  [dim]{escape(Path(p.model).name or p.backend)} · :{p.port}"
                      f"{' · up' if srv.running(n) else ''}[/]", n) for n, p in profs.items()]
            name = await self.push_screen_wait(PickerScreen("Start a server profile", items)) or ""
            if not name:
                return
            sub = "start"
        explicit = bool(name)
        name = name or self._profile_for_current()
        if explicit and name not in profs:
            await self.info(f"no profile '{name}' in {srv.SERVERS_PATH} (profiles: {', '.join(profs) or 'none'})")
            return
        live = self.detected if (self.detected and self.detected.pid) else None
        if sub in ("stop", "restart") and name in profs and profs[name].backend == "ollama" \
                and not srv.running(name):
            ok = await asyncio.to_thread(srv.ollama_unload, profs[name])
            await self.info(f"unloaded {profs[name].model} from Ollama (VRAM freed; Ollama itself keeps running)"
                            if ok else f"Ollama did not unload {profs[name].model}")
            if sub == "stop":
                return
            sub = "start"                              # restart of an Ollama we did not launch: reload
        if sub in ("stop", "restart"):
            rec = srv.running(name) if name else None
            # the connected server counts only if no profile was named, or it runs on that profile's port
            same = live and (not explicit or (name in profs and profs[name].port == live.port))
            pid = rec["pid"] if rec else (live.pid if same and (sub == "stop" or name not in profs
                                                                or profs[name].port == live.port) else 0)
            if not pid and explicit and sub == "stop":
                await self.info(f"profile '{name}' is not running")
                return
            if not pid:
                if sub == "stop":
                    await self.info("nothing to stop: no server started by Hermeticus, and the pid of the "
                                    "connected one is not visible (system service?)")
                    return
            else:
                unit = await asyncio.to_thread(srv.unit_of, pid)
                how = (f" It runs as systemd unit {unit}: it will be stopped with systemctl --user stop "
                       f"and stays off until you start it again." if unit else "")
                if not srv.owner_profile(pid) and not await self._confirm(
                        f"Stop llama-server pid {pid}? It was not started by Hermeticus.{how}", "Stop it"):
                    return
                if live and live.pid == pid:
                    await self._park()
                ok = await asyncio.to_thread(srv.stop, pid)
                self.online = self.online and not (live and live.pid == pid)
                await self.info(f"stopped pid {pid}" if ok else f"pid {pid} did not stop")
                self.refresh_bars()
                if sub == "stop":
                    self.servers = await srv.scan(self.cfg.url, headers=self.cfg.auth(self.cfg.url))
                    self.detected = None
                    return
        if name not in profs:
            await self.info(f"no profile '{name}' in {srv.SERVERS_PATH} (/server save [name] creates one)"
                            if name else "no profiles yet: /server save [name] stores the running server")
            return
        p = profs[name]
        if err := p.problem():
            await self.info(err)
            return
        others = [d for d in await srv.scan() if d.kind == "llama.cpp" and d.pid and not srv.running(name)]
        clash = next((d for d in others if d.port == p.port), None)
        if clash:
            if not await self._confirm(f"Port {p.port} is used by llama-server pid {clash.pid}. Stop it and "
                                       f"start '{name}'?", "Stop it and start"):
                return
            await asyncio.to_thread(srv.stop, clash.pid)
        elif others and sub == "start" and not await self._confirm(
                f"Another llama-server runs (pid {others[0].pid}); two models may not fit in VRAM. "
                f"Start '{name}' anyway?", "Start anyway"):
            return
        ok = await self._guarded(self._start_and_wait(p))
        if not ok:
            self.mascot_pose = "sad"
            return
        self._remember_server(f"profile:{name}")
        if not same_url(p.url, self.cfg.url) or p.backend == "ollama":
            await self.agent.use_server(p.url)
        if p.backend == "ollama":
            self.cfg.model, self.cfg.ollama_ctx = p.model, p.ctx or self.cfg.ollama_ctx
        # connect here (not in a background worker): queued prompts must go to the new client
        si = await self.agent.connect()
        self.online = answered(si)
        await self._unpark()
        self.servers = await srv.scan(self.cfg.url, headers=self.cfg.auth(self.cfg.url))
        self._refresh_view()
        await self._drain_queue()

    async def _start_and_wait(self, p: srv.Profile) -> bool:
        self.verb, self.phase = "Summoning", "starting server"
        rec = srv.running(p.name)
        try:
            if rec:
                pid = rec["pid"]
            else:
                pid = await asyncio.to_thread(srv.start, p, self.cfg.kv_slots)
                if pid:
                    self.started_pids.append(pid)
                    await self._mount(Static(f"[$primary]{ic('server') or '▸'}[/] starting [b]{escape(p.name)}[/] "
                                             f"[dim]pid {pid} · {escape(str(srv.log_file(p.name)))}[/]",
                                             classes="info"))
                else:
                    await self._mount(Static(f"[$primary]{ic('server') or '▸'}[/] Ollama already runs at "
                                             f"{escape(p.url)}: loading [b]{escape(p.model)}[/]", classes="info"))

            def progress(line: str, secs: float) -> None:
                self.phase = "loading model" + (f" · {line.strip()[-70:]}" if line.strip() else "")
            t0 = time.monotonic()
            await srv.wait_ready(p, pid, on_progress=progress)
        except srv.ServerStartError as e:
            first, _, rest = str(e).partition("\n")
            await self._mount(Static(f"[$error]✗[/] {escape(first)}" + (
                "\n" + "\n".join(f"[dim]{escape(l[:220])}[/]" for l in rest.splitlines()) if rest else ""),
                classes="info"))
            return False
        await self.info(f"{p.name} is ready at {p.url} ({time.monotonic() - t0:.0f}s)")
        return True

    def _servers_markup(self) -> str:
        if not self.servers:
            return ("[b]Model servers[/]  [dim]none answering on 127.0.0.1:8080-8090 or :11434[/]\n"
                    f"[dim]configured: {escape(self.cfg.url)}[/]")
        out = ["[b]Model servers[/]"]
        for i, d in enumerate(self.servers, 1):
            cur = same_url(d.url, self.cfg.url)
            mark = "[$success]● connected[/]" if cur else "[dim]○[/]"
            out.append(f"\n[b]{i}.[/] {mark} [b]{d.kind}[/] {escape(d.url)} [dim]{escape(d.build)}[/]")
            if d.model or d.n_ctx:
                out.append(f"   {escape(d.model or '?')} [dim]· ctx {k(d.n_ctx) if d.n_ctx else '?'}[/]")
            if d.kind == "ollama" and d.models:
                out.append(f"   [dim]models: {escape(', '.join(d.models[:6]))}[/]")
            if d.argv:
                out.append(f"   [dim]pid {d.pid}{' · systemd ' + escape(d.unit) if d.unit else ''} · "
                           f"{escape(clip(srv.command_line(d), 400))}[/]")
            elif d.kind == "llama.cpp":
                out.append("   [dim](started by another user or a system service: flags not visible)[/]")
            sh = None
            try:
                sh = gguf.shape(str(d.flags["--model"])) if "--model" in d.flags else None
            except (OSError, ValueError):
                pass
            for t in srv.tips(d, bool(sh.window) if sh else None):
                out.append(f"   [$warning]![/] [dim]{escape(t)}[/]")
        profs = srv.profiles()
        if profs:
            out.append("\n[b]Profiles[/] [dim]" + escape(str(srv.SERVERS_PATH)) + "[/]")
            busy_ports = {d.port: d for d in self.servers}
            dflt = srv.default_profile()
            for name, p in profs.items():
                rec = srv.running(name)
                if rec:
                    st = f"[$success]up[/] [dim]pid {rec['pid']}[/]"
                elif p.port in busy_ports:
                    other = busy_ports[p.port]
                    st = f"[$warning]port {p.port} in use[/] [dim]{other.kind} pid {other.pid or '?'}[/]"
                else:
                    st = "[dim]stopped[/]"
                why = p.problem()
                out.append(f"   {escape(name)}{' [dim](default)[/]' if name == dflt else ''}  {st}  "
                           f"[dim]{escape(Path(p.model).name or p.backend)} · ctx {k(p.ctx) if p.ctx else 'auto'} · "
                           f":{p.port}[/]" + (f"\n     [$error]{escape(why)}[/]" if why else ""))
        out.append("\n[dim]/server start|stop|restart|logs|profile \\[name] · /server use N · "
                   "/server save \\[name] writes the connected one to "
                   f"{escape(str(srv.SERVERS_PATH))}[/]")
        return "\n".join(out)

    # ---- /hooks, /diff, /commit ----
    async def hooks_command(self, arg: str) -> None:
        h = self.agent.hooks
        if arg.strip() == "trust":
            if h.project:
                h.allow_project()
                await self.info("project hooks trusted")
            else:
                await self.info("this project has no .hermeticus/hooks.toml")
            return
        rows = []
        for hk in h.user + h.project:
            on = hk.source == "user" or h.project_ok
            extra = " · ".join(x for x in (f"glob {hk.glob}" if hk.glob else "", f"match {hk.match}" if hk.match else "",
                                           "feedback" if hk.feedback else "") if x)
            rows.append(f"  {'[$success]●[/]' if on and h.enabled else '[dim]○[/]'} [b]{hk.event}[/] {escape(hk.run)} "
                        f"[dim]{escape(extra)} · {hk.source}[/]")
        head = f"[b]Hooks[/] [dim]{escape(str(user_file_path()))} · .hermeticus/hooks.toml[/]"
        if not rows:
            rows = ["  [dim]none: see the example at the top of hooks.py (after_edit, after_turn, before_bash)[/]"]
        if h.pending_trust:
            rows.append("  [$warning]![/] [dim]project hooks are not trusted yet: /hooks trust[/]")
        await self._mount(Static(head + "\n" + "\n".join(rows), classes="note"))

    async def diff_command(self, arg: str) -> None:
        root = self.agent.root
        r = await asyncio.to_thread(git, root, "rev-parse", "--is-inside-work-tree")
        if r.returncode != 0:
            ch = self.agent.tools.changes
            if not ch:
                await self.info("not a git repository, and no files were changed in this session")
                return
            rows = [f"  {escape(p)} [$success]+{a}[/] [$error]-{d}[/]" for p, (a, d) in ch.items()]
            await self._mount(Static("[b]Changed in this session[/] [dim](not a git repository)[/]\n"
                                     + "\n".join(rows), classes="note"))
            return
        status = (await asyncio.to_thread(git, root, "status", "--short")).stdout.rstrip()
        if not status:
            await self.info("working tree clean")
            return
        diff = (await asyncio.to_thread(git, root, "diff", "--no-ext-diff", "--no-textconv", "HEAD"
                                        if (await asyncio.to_thread(git, root, "rev-parse", "HEAD")).returncode == 0
                                        else "--cached")).stdout
        lines = [l for l in diff.splitlines() if not l.startswith(("index ", "--- ", "+++ "))]
        limit = 400 if arg.strip() in ("all", "--all") else 80
        body = []
        for l in lines[:limit]:
            if l.startswith("diff --git"):
                body.append(f"\n[b $primary]{escape(l.split(' b/', 1)[-1])}[/]")
            else:
                body.append(diff_markup([l], 1))
        more = f"\n[dim]… +{len(lines) - limit} lines (/diff all)[/]" if len(lines) > limit else ""
        await self._mount(Static(f"[b]git status[/]\n[dim]{escape(status)}[/]\n" + "\n".join(body) + more,
                                 classes="note"))

    @work(exclusive=True, group="agent")
    async def commit_command(self, arg: str) -> None:
        """Stage everything and commit after you confirm the message. Hermeticus runs git as you
        (the agent's sandbox keeps .git read-only), so your git hooks and identity apply."""
        root, a = self.agent.root, self.agent
        if (await asyncio.to_thread(git, root, "rev-parse", "--is-inside-work-tree")).returncode != 0:
            await self.info("not a git repository (git init first)")
            return
        if not (await asyncio.to_thread(git, root, "status", "--porcelain")).stdout.strip():
            await self.info("nothing to commit")
            return
        msg = arg.strip()
        if not msg:
            stat = (await asyncio.to_thread(git, root, "diff", "HEAD", "--stat")).stdout
            if (await asyncio.to_thread(git, root, "rev-parse", "HEAD")).returncode != 0:
                stat = (await asyncio.to_thread(git, root, "status", "--short")).stdout
            diff = (await asyncio.to_thread(git, root, "diff", "--no-ext-diff", "--no-textconv", "HEAD")).stdout
            untracked = (await asyncio.to_thread(git, root, "ls-files", "--others", "--exclude-standard")).stdout
            prompt = ("Do not call tools. Write a git commit message for these changes: a summary line of at "
                      "most 72 characters in the imperative mood, then (only if useful) a blank line and up to "
                      "5 short bullet points. Reply with the message only.\n\n"
                      f"{stat}\nNew files:\n{untracked or '(none)'}\n\n{clip(diff, 12000)}")
            self.verb = "Composing"
            msg = await self._guarded(a.side_answer(prompt)) or ""
            msg = msg.strip().strip("`").strip()
            if not msg:
                await self.info("no message from the model: use /commit YOUR MESSAGE")
                return
        first, _, rest = msg.partition("\n")
        choice = await self.push_screen_wait(PickerScreen(
            f"Commit all changes with: {first[:100]}" + (f" (+{len(rest.splitlines())} lines)" if rest.strip() else ""),
            [("Commit", "y"), ("Cancel (use /commit YOUR MESSAGE to write your own)", "")]))
        if choice != "y":
            return
        add = await asyncio.to_thread(git, root, "add", "-A")
        r = await asyncio.to_thread(git, root, "commit", "-m", msg, timeout=120)
        if add.returncode or r.returncode:
            await self.info(f"git commit failed: {(r.stderr or r.stdout or add.stderr).strip()[:600]}")
            return
        head = (await asyncio.to_thread(git, root, "log", "-1", "--format=%h %s")).stdout.strip()
        self.branch = git_branch(root)
        await self.info(f"committed {head}")

    # ---- /add-dir ----
    def _note(self, line: str) -> None:
        a = self.agent
        a.pending_note = f"{a.pending_note}\n{line}" if a.pending_note else line
    async def add_dir_command(self, arg: str) -> None:
        sb = self.agent.sandbox
        words = arg.split()
        if not words:
            if not sb.extra:
                await self.info("no extra directories: /add-dir PATH lets the agent read one (never write)")
            else:
                await self.info("read-only for the agent: " + ", ".join(tilde(d) for d in sb.extra))
            return
        if words[0] in ("--remove", "-r", "rm"):
            target = " ".join(words[1:])
            if sb.remove_ro(target if target.startswith(("/", "~")) else sb.root / target):
                self._note(f"[Directory {target} is no longer available.]")
                await self.info(f"removed {target}")
            else:
                await self.info(f"{target} was not added")
            return
        try:
            d = sb.add_ro(" ".join(words))
        except SandboxError as e:
            await self.info(str(e))
            return
        self._note(f"[You may now READ files in {d} (absolute paths; read-only, outside the workspace).]")
        await self.info(f"the agent can now read {tilde(d)} (read-only; file tools and the shell). "
                        f"It is told with your next message.")
        self.refresh_bars()

    # ---- /cd ----
    async def cd_command(self, arg: str) -> None:
        a = self.agent
        words = arg.split()
        carry = "--carry" in words
        target = " ".join(w for w in words if w != "--carry")
        if target == "?":
            await self.info(f"workspace: {a.root}")
            return
        if target == "-":
            if not a.prev_root:
                await self.info("no previous directory yet")
                return
            self._go(str(a.prev_root), carry)
            return
        if not target:
            self.push_screen(ProjectScreen(self.cfg, current=a.root),
                             lambda p: p and self._go(p, carry))
            return
        p = Path(target).expanduser()
        if not p.is_absolute():
            p = a.root / p
        if p.is_dir():
            self._go(str(p), carry)
            return
        # not there yet: open the picker with the path filled in, so "+ Create" is one enter away
        self.push_screen(ProjectScreen(self.cfg, current=a.root, initial=tilde(os.path.normpath(p))),
                         lambda q: q and self._go(q, carry))

    def _go(self, path: str, carry: bool) -> None:
        self.worker = self.change_dir(path, carry)

    async def _check_hooks(self) -> None:
        """Project hooks run commands: ask once per hooks.toml content before using them."""
        h = self.agent.hooks
        for err in h.errors:
            await self.info(f"hooks: {err}")
        h.errors.clear()
        if not h.pending_trust:
            return
        listing = "; ".join(x.label() for x in h.project[:6]) + (" …" if len(h.project) > 6 else "")
        ok = await self.push_screen_wait(PickerScreen(
            f"This project defines hooks (.hermeticus/hooks.toml): {listing}. They run inside the sandbox. "
            f"Allow them?", [("Allow (remembered until the file changes)", "y"), ("Not now", "")])) == "y"
        if ok:
            h.allow_project()
            await self.info(f"project hooks on: {listing}")
        else:
            await self.info("project hooks are off for now (/hooks trust turns them on)")

    def _entered_dir(self) -> None:
        root = self.agent.root
        self.branch = git_branch(root)
        self.files, self.files_at = [], 0.0
        self.load_custom_commands()
        try:
            os.chdir(root)
        except OSError:
            pass

    @work(exclusive=True, group="agent")
    async def change_dir(self, target: str, carry: bool = False) -> None:
        a = self.agent
        old = a.root
        summary = ""
        if carry and len(a.messages) > 2:
            summary = await self._guarded(a.summarize()) or ""
        if not summary:
            await self._kv_save()                      # park this conversation's prompt cache on disk
        try:
            restored = a.chdir(target)
        except SandboxError as e:
            await self.info(str(e))
            return
        if a.root == old:
            await self.info(f"already in {tilde(old)}")
            return
        self._entered_dir()
        await self._check_hooks()
        if restored:
            how = "back to the session you left here (/undo still works)"
            if restored_kv := await self._kv_restore():
                how += f"; {restored_kv}"
        elif summary:
            a.seed(summary, old)
            how = f"new session with a summary carried over from {old.name}"
        else:
            how = "new session"
            sessions = a.sessions(a.root)
            choice = None
            if sessions and self.cfg.cd_resume == "last":
                choice = str(sessions[0]["path"])
            elif sessions and self.cfg.cd_resume == "ask":
                items = [("[$success]＋ New session[/]", "")] + [
                    (f"[dim]{s['when']}[/]  {escape(s['title'])}  [dim]{s['n']} msgs[/]", str(s["path"]))
                    for s in sessions[:20]]
                choice = await self.push_screen_wait(PickerScreen(f"Sessions in {tilde(a.root)}", items))
            if choice:
                try:
                    a.load(Path(choice))
                    how = "resumed a saved session"
                    if restored_kv := await self._kv_restore():
                        how += f"; {restored_kv}"
                except (OSError, ValueError) as e:
                    await self.info(f"cannot resume: {e}")
        await self.query_one("#log", VerticalScroll).remove_children()
        await self._mount(self._welcome_box())
        if len(a.messages) > 1:
            await self.replay(keep_welcome=True)
        await self._mount(Static(
            f"[$primary]{ic('folder') or '▸'}[/] [b]{escape(tilde(a.root))}[/] [dim]· {how} · the agent is "
            f"confined here now · /cd - goes back to {escape(tilde(old))}[/]", classes="info"))
        self.refresh_bars()
        await a.refresh_base()
        self.refresh_bars()
