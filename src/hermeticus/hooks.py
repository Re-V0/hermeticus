# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Hooks: your own commands around the agent's work, like Claude Code's hooks.

~/.config/hermeticus/hooks.toml (yours, always trusted) and <project>/.hermeticus/hooks.toml
(asked once per content: a cloned repository must not run commands on its own):

    [[after_edit]]            # after write/edit succeeded; {file} = the changed file
    glob = "*.py"
    run = "ruff format {file}"

    [[after_turn]]            # when the agent has finished answering
    run = "make test"
    feedback = true           # on failure, the output goes back to the agent (up to 2 rounds)

    [[before_bash]]           # before the agent's shell command; a non-zero exit blocks it
    match = "rm -rf|git push" # regex on {cmd}
    run = "false"

Every hook runs in the same sandbox as the agent's bash (no network, only the workspace)."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shlex
import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import config

EVENTS = ("after_edit", "after_turn", "before_bash")


@dataclass
class Hook:
    event: str
    run: str
    glob: str = ""
    match: str = ""
    feedback: bool = False
    timeout: int = 120
    source: str = "user"

    def label(self) -> str:
        return f"{self.event} `{self.run}`"


def parse(text: str, source: str) -> list[Hook]:
    data = tomllib.loads(text)
    out = []
    for event in EVENTS:
        for h in data.get(event) or []:
            if isinstance(h, dict) and str(h.get("run", "")).strip():
                out.append(Hook(event, str(h["run"]), str(h.get("glob", "")), str(h.get("match", "")),
                                bool(h.get("feedback", False)), int(h.get("timeout", 120)), source))
    return out


def user_file() -> Path:
    return config.CONFIG_PATH.parent / "hooks.toml"


def project_file(root: Path) -> Path:
    return root / ".hermeticus" / "hooks.toml"


def _trust_path() -> Path:
    return config.DATA_DIR / "trusted_hooks.json"


def fingerprint(root: Path) -> str:
    f = project_file(root)
    try:
        return hashlib.sha256(str(root).encode() + b"\0" + f.read_bytes()).hexdigest()
    except OSError:
        return ""


def trusted(root: Path) -> bool:
    fp = fingerprint(root)
    try:
        return bool(fp) and fp in json.loads(_trust_path().read_text())
    except (OSError, ValueError):
        return False


def trust(root: Path) -> None:
    fp = fingerprint(root)
    try:
        known = json.loads(_trust_path().read_text())
    except (OSError, ValueError):
        known = []
    if fp and fp not in known:
        known.append(fp)
        _trust_path().parent.mkdir(parents=True, exist_ok=True)
        _trust_path().write_text(json.dumps(known[-200:]))


class Hooks:
    def __init__(self, tools, root: Path, enabled: bool = True):
        self.tools, self.root, self.enabled = tools, root, enabled
        self.errors: list[str] = []
        self.user = self._load(user_file(), "user")
        self.project = self._load(project_file(root), "project")
        self.project_ok = trusted(root)

    def _load(self, f: Path, source: str) -> list[Hook]:
        if not f.is_file():
            return []
        try:
            return parse(f.read_text(), source)
        except (tomllib.TOMLDecodeError, ValueError, TypeError) as e:
            self.errors.append(f"{f}: {e}")
            return []

    @property
    def pending_trust(self) -> bool:
        return bool(self.project) and not self.project_ok

    def allow_project(self) -> None:
        trust(self.root)
        self.project_ok = True

    def active(self, event: str) -> list[Hook]:
        sb = getattr(self.tools, "sb", None)
        if not self.enabled or (sb is not None and sb.problem()):    # no sandbox, no commands
            return []
        hooks = self.user + (self.project if self.project_ok else [])
        return [h for h in hooks if h.event == event]

    async def _run(self, h: Hook, **values: str) -> tuple[int, str]:
        cmd = h.run
        for k, v in values.items():
            cmd = cmd.replace("{" + k + "}", shlex.quote(v))
        out = await self.tools.t_bash(cmd, timeout=h.timeout)
        m = re.search(r"\[exit (-?\d+)", out)
        code = int(m.group(1)) if m else 1
        body = re.sub(r"\n?\[exit -?\d+(, no output)?\]$", "", out).strip()
        return code, body

    async def after_edit(self, path: Path) -> str:
        """Run matching after_edit hooks; a short report for the tool result ('' if none ran)."""
        rel = self.tools.rel(path)
        lines = []
        for h in self.active("after_edit"):
            if h.glob and not (fnmatch.fnmatch(rel, h.glob) or fnmatch.fnmatch(path.name, h.glob)):
                continue
            code, body = await self._run(h, file=rel)
            tail = ("\n" + "\n".join(body.splitlines()[-8:])) if body and code else ""
            lines.append(f"[hook {h.run!r}: {'ok' if code == 0 else f'exit {code}'}]{tail}")
        return "\n".join(lines)

    async def before_bash(self, cmd: str) -> str:
        """A message explaining the block, or '' to let the command run."""
        for h in self.active("before_bash"):
            if h.match:
                try:
                    if not re.search(h.match, cmd):
                        continue
                except re.error:
                    continue
            code, body = await self._run(h, cmd=cmd)
            if code != 0:
                return f"blocked by hook {h.run!r} (exit {code})" + (f": {body[-500:]}" if body else "")
        return ""

    async def after_turn(self) -> tuple[list[str], str]:
        """(report lines for the user, feedback for the agent or '')."""
        report, feedback = [], []
        for h in self.active("after_turn"):
            code, body = await self._run(h)
            report.append(f"hook {h.run}: {'ok' if code == 0 else f'exit {code}'}")
            if code != 0 and h.feedback:
                feedback.append(f"[after_turn hook `{h.run}` failed with exit {code}]\n{body[-3000:]}")
        text = ("\n\n".join(feedback) + "\n\nFix this, then finish.") if feedback else ""
        return report, text
