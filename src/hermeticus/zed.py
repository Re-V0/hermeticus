# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Zed from Hermeticus: `/zed` and `hermeticus zed` open the project in Zed, with Hermeticus already
registered as an agent in Zed's settings (agent_servers), so its agent panel offers it right away.

Zed's settings.json is JSON with comments and trailing commas. It is changed by inserting text (the
user's comments and layout stay), checked afterwards, and put back if the result does not read."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

NAME = "Hermeticus"
BINARIES = ("zeditor", "zed", "zedit", "zed-editor")      # Arch packages it as zeditor


def find() -> str:
    for b in BINARIES:
        if path := shutil.which(b):
            return path
    return ""


def settings_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "zed" / "settings.json"


def agent_command() -> tuple[str, list[str]]:
    """How Zed should start this Hermeticus: the same installation that is running now."""
    me = Path(sys.argv[0])
    if me.name == "hermeticus" and me.exists():
        return str(me.resolve()), ["acp"]
    if found := shutil.which("hermeticus"):
        return found, ["acp"]
    return sys.executable, ["-m", "hermeticus", "acp"]


def loads_jsonc(text: str):
    """Zed's settings: JSON plus // and /* */ comments and trailing commas (strings left alone)."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        else:
            out.append(c)
        i += 1
    return json.loads(re.sub(r",(\s*[}\]])", r"\1", "".join(out)) or "{}")


def _entry(indent: str) -> str:
    cmd, args = agent_command()
    inner = indent + "  "
    return (f'{indent}"{NAME}": {{\n{inner}"type": "custom",\n{inner}"command": {json.dumps(cmd)},\n'
            f'{inner}"args": {json.dumps(args)},\n{inner}"env": {{}}\n{indent}}}')


def register(path: Path | None = None) -> str:
    """Add Hermeticus to Zed's agent_servers. Returns what was done ('' when it was already there).
    Raises ValueError when the settings file cannot be read as JSON (it is then left as it was)."""
    path = path or settings_path()
    text = path.read_text() if path.exists() else ""
    data = loads_jsonc(text) if text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    servers = data.get("agent_servers")
    if isinstance(servers, dict) and NAME in servers:
        return ""
    if not text.strip():
        new = "{\n  \"agent_servers\": {\n" + _entry("    ") + "\n  }\n}\n"
    elif isinstance(servers, dict):
        m = re.search(r'"agent_servers"\s*:\s*\{', text)
        if not m:
            raise ValueError(f"cannot find agent_servers in {path}")
        comma = "," if servers else ""
        new = text[:m.end()] + "\n" + _entry("    ") + comma + text[m.end():]
    else:
        end = text.rstrip().rfind("}")
        before = text[:end].rstrip()
        # a comma after the previous setting, unless there is one already (Zed allows trailing ones)
        sep = "" if before.endswith(("{", ",")) else ","
        new = (before + sep + "\n  \"agent_servers\": {\n" + _entry("    ") + "\n  }\n" + text[end:])
    loads_jsonc(new)                                  # never leave a file Zed cannot read
    path.parent.mkdir(parents=True, exist_ok=True)
    if text:
        backup = path.with_name(path.name + ".bak-hermeticus")
        if not backup.exists():
            backup.write_text(text)
    path.write_text(new)
    return f"added {NAME} to Zed's agents in {path}"


def open_in_zed(root: Path, target: str = "") -> str:
    """Open the project (and a file, path:line) in Zed, detached from Hermeticus. '' or why not."""
    binary = find()
    if not binary:
        return "Zed is not installed (no zeditor or zed on PATH)"
    argv = [binary, str(root)] + ([target] if target else [])
    try:
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True, cwd=str(root))
    except OSError as e:
        return f"cannot start {binary}: {e}"
    return ""


def open_project(root: Path, target: str = "") -> list[str]:
    """Register if needed, then open. Lines to show the user."""
    out = []
    try:
        if done := register():
            out.append(done + ": in Zed's agent panel, + then " + NAME)
    except (ValueError, OSError) as e:
        out.append(f"Zed settings not changed: {e}")
    out.append(open_in_zed(root, target) or f"opened {root}" + (f" ({target})" if target else "") + " in Zed")
    return out
