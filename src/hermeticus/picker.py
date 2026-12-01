# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Project picker: shown at startup when Hermeticus starts somewhere it may not work (e.g. $HOME from
the menu), and as a modal for /cd. It can also create a new project folder."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from . import themes
from .agent import Agent
from .config import Config
from .logo import LOGO
from .markup import escape
from .sandbox import same_file, too_broad

PROJECT_ROOTS = ("Projects", "projects", "src", "code", "dev", "repos", "git", "work", "Documents/Projects")


def _usable(p: Path) -> bool:
    try:
        p = p.resolve()
    except OSError:
        return False
    return p.is_dir() and not too_broad(p)


def tilde(p: str | Path) -> str:
    home, s = str(Path.home()), str(p)
    return "~" + s[len(home):] if s == home or s.startswith(home + "/") else s


def new_project_target(typed: str, projects_dir: str) -> tuple[Path | None, str]:
    """Where a new project for what the user typed would go: (path, "") or (None, reason).
    A bare name goes into projects_dir; '~/x' or '/x' is taken as is. Only inside $HOME."""
    typed = typed.strip().rstrip("/")
    if not typed or typed in ("~", "."):
        return None, ""
    if any(ord(c) < 32 for c in typed):
        return None, "control characters in the name"
    raw = Path(typed).expanduser()
    if not raw.is_absolute():
        raw = Path(projects_dir).expanduser() / raw
    if ".." in raw.parts:
        return None, "'..' is not allowed in a new project path"
    home = Path.home().resolve()
    target = raw.resolve()
    if target == home or not target.is_relative_to(home):
        return None, "new projects must be inside your home directory"
    if target.exists():
        return None, "already exists"
    return target, ""


# Built-in starters; ~/.config/hermeticus/templates/<name>/ adds more (or replaces these). In file names
# and contents {{name}} becomes the folder name and {{module}} a Python-safe version of it.
BUILTIN_TEMPLATES: dict[str, dict[str, str]] = {
    "python": {
        "pyproject.toml": '[project]\nname = "{{name}}"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
                          'dependencies = []\n\n[build-system]\nrequires = ["hatchling"]\n'
                          'build-backend = "hatchling.build"\n\n[tool.hatch.build.targets.wheel]\n'
                          'packages = ["src/{{module}}"]\n',
        "src/{{module}}/__init__.py": '"""{{name}}."""\n\n\ndef main() -> None:\n    print("hello from {{name}}")\n',
        "tests/test_{{module}}.py": "from {{module}} import main\n\n\ndef test_main(capsys):\n    main()\n"
                                    "    assert \"{{name}}\" in capsys.readouterr().out\n",
        "README.md": "# {{name}}\n",
        ".gitignore": "__pycache__/\n.venv/\ndist/\n.pytest_cache/\n",
        "AGENTS.md": "# {{name}}\n- Python package in src/{{module}}, tests in tests/ (pytest).\n",
    },
    "c": {
        "Makefile": "CFLAGS ?= -std=c17 -Wall -Wextra -O2\n\n{{name}}: src/main.c\n\t$(CC) $(CFLAGS) -o $@ $^\n\n"
                    "run: {{name}}\n\t./{{name}}\n\nclean:\n\trm -f {{name}}\n\n.PHONY: run clean\n",
        "src/main.c": '#include <stdio.h>\n\nint main(void) {\n    puts("hello from {{name}}");\n    return 0;\n}\n',
        "README.md": "# {{name}}\n\n`make run`\n",
        ".gitignore": "{{name}}\n*.o\n",
        "AGENTS.md": "# {{name}}\n- C17, build with `make`, run with `make run`.\n",
    },
}


def templates_dir() -> Path:
    from .config import CONFIG_PATH
    return CONFIG_PATH.parent / "templates"


def templates() -> list[str]:
    """Template names: '' (empty project), the built-ins, then the user's own."""
    user = sorted(d.name for d in templates_dir().iterdir() if d.is_dir()) if templates_dir().is_dir() else []
    return [""] + [t for t in BUILTIN_TEMPLATES if t not in user] + user


def _fill(text: str, name: str) -> str:
    module = re.sub(r"\W", "_", name).lower().lstrip("0123456789_") or "app"
    return text.replace("{{name}}", name).replace("{{module}}", module)


def apply_template(target: Path, template: str) -> list[str]:
    """Copy a template into a new project folder. Returns the files written."""
    written: list[str] = []
    user = templates_dir() / template
    if template and user.is_dir():
        for src in sorted(user.rglob("*")):
            if src.is_dir() or src.is_symlink():
                continue
            rel = _fill(str(src.relative_to(user)), target.name)
            dst = target / rel
            if not dst.resolve().is_relative_to(target.resolve()):
                continue                         # a template cannot write outside the new project
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = src.read_bytes()
            try:
                dst.write_text(_fill(data.decode("utf-8"), target.name))
            except UnicodeDecodeError:
                dst.write_bytes(data)
            dst.chmod(src.stat().st_mode & 0o777)
            written.append(rel)
    elif template in BUILTIN_TEMPLATES:
        for rel, text in BUILTIN_TEMPLATES[template].items():
            rel = _fill(rel, target.name)
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(_fill(text, target.name))
            written.append(rel)
    return written


def create_project(target: Path, git: bool, template: str = "") -> None:
    target.mkdir(parents=True)
    apply_template(target, template)
    if git:
        try:
            subprocess.run(["git", "init", "-q", str(target)], check=False, timeout=10,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass


def find_projects() -> list[tuple[str, str]]:
    """(path, note): recent sessions first, then folders in usual project roots and git repos in $HOME."""
    home = Path.home()
    found: dict[str, str] = {}
    for s in Agent.sessions():
        w = s["workdir"]
        if w not in found and _usable(Path(w)):
            found[w] = f"recent · {s['title'][:40]}"
    extra: dict[str, str] = {}
    seen: list[Path] = []
    for root in [home / r for r in PROJECT_ROOTS] + [home]:
        if not root.is_dir() or any(same_file(root, s) for s in seen):     # projects is Projects on macOS
            continue
        seen.append(root)
        try:
            entries = sorted(os.scandir(root), key=lambda e: e.name.lower())
        except OSError:
            continue
        for e in entries:
            if e.name.startswith(".") or not e.is_dir(follow_symlinks=False):
                continue
            is_git = os.path.isdir(os.path.join(e.path, ".git"))
            if root == home and not is_git:
                continue                         # in $HOME itself only list real repositories
            if e.path not in found and e.path not in extra:
                extra[e.path] = "git" if is_git else ""
    return list(found.items()) + list(extra.items())[:400]


class ProjectScreen(ModalScreen[str | None]):
    """Pick (or create) a project folder. Dismisses with the absolute path, or None."""
    DEFAULT_CSS = """
    ProjectScreen { align: center middle; background: $background 60%; }
    ProjectScreen #box { width: 100; max-width: 100%; height: auto; max-height: 95%; border: round $primary;
           background: $surface; padding: 1 2; }
    ProjectScreen #head { height: auto; margin-bottom: 1; }
    ProjectScreen #logo { width: auto; padding-right: 3; }
    ProjectScreen #title { width: 1fr; height: auto; }
    ProjectScreen #filter { margin-bottom: 1; }
    ProjectScreen #list { height: auto; max-height: 20; border: none; background: $surface; }
    ProjectScreen #hint { color: $foreground-muted; margin-top: 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "quit", priority=True),
                Binding("ctrl+c", "cancel", "quit", priority=True),
                Binding("ctrl+n", "new", "new project", priority=True),
                Binding("ctrl+g", "toggle_git", "git init", priority=True),
                Binding("ctrl+t", "next_template", "template", priority=True),
                Binding("up", "move(-1)", show=False, priority=True),
                Binding("down", "move(1)", show=False, priority=True)]

    def __init__(self, cfg: Config, reason: str = "", current: Path | None = None, initial: str = ""):
        super().__init__()
        self.cfg, self.reason, self.current, self.initial = cfg, reason, current, initial
        self.projects = [(p, n) for p, n in find_projects() if not current or p != str(current)]
        self.rows: list[tuple[str, str]] = []        # (action: open|create|new, path)
        self.git = cfg.new_project_git
        self.templates = templates()
        self.template = cfg.new_project_template if cfg.new_project_template in self.templates else ""
        self.confirm_parent: Path | None = None

    def compose(self) -> ComposeResult:
        home = escape(str(Path.home()))
        if self.current:
            title = (f"[b $primary]☿ Switch project[/]  [dim]now: {escape(tilde(self.current))}[/]\n\n"
                     "[dim]The session here is saved; /cd - brings it back. The agent will only see "
                     "the folder you pick.[/]")
        else:
            title = ("[b $primary]☿ Hermeticus[/]\n\n[b]Open a project[/]\n\n"
                     "[dim]The agent is confined to the folder you pick: it cannot read or write "
                     f"anything outside it, so it does not run in {home} itself.[/]")
        with Vertical(id="box"):
            with Horizontal(id="head"):
                yield Static(LOGO.strip("\n"), id="logo")
                yield Static(title, id="title")
            yield Input(value=self.initial, placeholder="type to filter, a path like ~/Projects/foo, "
                                                        "or a name for a new project", id="filter")
            yield OptionList(id="list")
            yield Static(id="hint")

    def on_mount(self) -> None:
        self.query_one("#logo").display = self.app.size.width >= 90 and not self.current
        self.refilter(self.initial)
        self.query_one("#filter", Input).focus()

    def _hint(self) -> None:
        self.query_one("#hint", Static).update(
            f"[dim]↑↓ choose · enter open · ctrl+n new project · ctrl+g git init: "
            f"[b]{'on' if self.git else 'off'}[/b] · ctrl+t template: [b]{escape(self.template or 'empty')}[/b] · "
            f"esc {'back' if self.current else 'quit'}[/]")

    def refilter(self, q: str) -> None:
        self.confirm_parent = None
        ql = q.lower().strip()
        opts: list[Option] = []
        self.rows = []
        typed = Path(q.strip()).expanduser() if q.strip() else None
        if typed and ("/" in q or q.strip().startswith("~")) and _usable(typed):
            path = str(typed.resolve())
            if not self.current or path != str(self.current):
                self.rows.append(("open", path))
                opts.append(Option(f"[$primary]→[/] {escape(tilde(path))}  [dim]open this folder[/]"))
        for p, n in self.projects:
            if (not ql or ql in p.lower() or ql in n.lower()) and ("open", p) not in self.rows:
                self.rows.append(("open", p))
                opts.append(Option(f"{escape(tilde(p))}  [dim]{escape(n)}[/]"))
        target, _ = new_project_target(q, self.cfg.projects_dir)
        if target:
            self.rows.append(("create", str(target)))
            extras = (f" · {self.template} template" if self.template else "") + (" + git init" if self.git else "")
            opts.append(Option(f"[$success]＋ Create {escape(tilde(target))}[/]  [dim]new project{escape(extras)}[/]"))
        elif not ql:
            self.rows.append(("new", ""))
            opts.append(Option(f"[$success]＋ New project…[/]  [dim]type a name (goes to "
                               f"{escape(self.cfg.projects_dir)}) or a path[/]"))
        ol = self.query_one("#list", OptionList)
        ol.set_options(opts or [Option("[dim](no matches: type a full path, or a name for a new project)[/]",
                                       disabled=True)])
        if self.rows:
            ol.highlighted = 0
        self._hint()

    @on(Input.Changed, "#filter")
    def changed(self, ev: Input.Changed) -> None:
        self.refilter(ev.value)

    @on(Input.Submitted, "#filter")
    def submitted(self, ev: Input.Submitted) -> None:
        ol = self.query_one("#list", OptionList)
        if self.rows and ol.highlighted is not None:
            self.activate(ol.highlighted)
            return
        typed = ev.value.strip()
        if typed:
            _, why = new_project_target(typed, self.cfg.projects_dir)
            self.notify(f"not a usable project folder: {typed}" + (f" ({why})" if why else ""), severity="error", markup=False)

    @on(OptionList.OptionSelected, "#list")
    def selected(self, ev: OptionList.OptionSelected) -> None:
        if ev.option_index < len(self.rows):
            self.activate(ev.option_index)

    def activate(self, i: int) -> None:
        action, path = self.rows[i]
        if action == "open":
            self.dismiss(path)
        elif action == "new":
            self.action_new()
        else:
            target = Path(path)
            if not target.parent.exists() and self.confirm_parent != target:
                self.confirm_parent = target
                self.notify(f"{tilde(target.parent)} does not exist either: press enter again to create both",
                            severity="warning", markup=False)
                return
            try:
                create_project(target, self.git, self.template)
            except OSError as e:
                self.notify(f"cannot create {tilde(target)}: {e}", severity="error", markup=False)
                return
            self.dismiss(str(target))

    def action_new(self) -> None:
        inp = self.query_one("#filter", Input)
        inp.value = ""
        inp.placeholder = f"name of the new project (created in {self.cfg.projects_dir}) or a full path"
        inp.focus()

    def action_next_template(self) -> None:
        i = self.templates.index(self.template) if self.template in self.templates else 0
        self.template = self.templates[(i + 1) % len(self.templates)]
        self.refilter(self.query_one("#filter", Input).value)

    def action_toggle_git(self) -> None:
        self.git = not self.git
        self.refilter(self.query_one("#filter", Input).value)

    def action_move(self, d: int) -> None:
        ol = self.query_one("#list", OptionList)
        (ol.action_cursor_down if d > 0 else ol.action_cursor_up)()

    def action_cancel(self) -> None:
        self.dismiss(None)


class ProjectPicker(App[str]):
    """Standalone picker run before the main app (startup in $HOME or /)."""
    CSS = "Screen { background: $background; }"

    def __init__(self, cfg: Config, reason: str = ""):
        super().__init__()
        self.cfg, self.reason = cfg, reason
        themes.register(self)

    def on_mount(self) -> None:
        if self.cfg.theme in self.available_themes:
            self.theme = self.cfg.theme
        self.push_screen(ProjectScreen(self.cfg, self.reason), self.exit)
