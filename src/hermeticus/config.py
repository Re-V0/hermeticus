# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Settings: defaults < ~/.config/hermeticus/config.toml < HERMETICUS_* env vars < CLI flags."""
from __future__ import annotations

import locale
import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from .sandbox import DEFAULT_RO_PATHS

CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "hermeticus" / "config.toml"
DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "hermeticus"


# ---------------------------------------------------------------- defaults taken from this system
def default_projects_dir() -> str:
    """The desktop's projects folder (xdg-user-dirs), else the first usual one that exists."""
    try:
        text = (CONFIG_PATH.parent.parent / "user-dirs.dirs").read_text()
        if (m := re.search(r'^XDG_PROJECTS_DIR="\$HOME/([^"]+)"', text, re.M)) and (Path.home() / m.group(1)).is_dir():
            return f"~/{m.group(1)}"
    except OSError:
        pass
    for name in ("Projects", "projects", "Code", "code", "src", "dev", "Developer", "repos"):
        if (Path.home() / name).is_dir():
            return f"~/{name}"
    return "~/Projects"


def default_currency() -> str:
    """The locale's currency symbol ('' for the C locale)."""
    old = locale.setlocale(locale.LC_MONETARY)
    try:
        locale.setlocale(locale.LC_MONETARY, "")
        return str(locale.localeconv()["currency_symbol"])
    except locale.Error:
        return ""
    finally:
        locale.setlocale(locale.LC_MONETARY, old)


@lru_cache(maxsize=1)
def default_nerd_font() -> bool:
    """Can this terminal probably draw Nerd Font glyphs? Some terminals bundle them; otherwise look for
    an installed Nerd/Powerline font. Over ssh the fonts are the client's, so plain glyphs are safer."""
    term, prog = os.environ.get("TERM", ""), os.environ.get("TERM_PROGRAM", "").lower()
    if term in ("xterm-kitty", "xterm-ghostty", "wezterm") or prog in ("ghostty", "wezterm"):
        return True
    if term == "linux" or os.environ.get("SSH_CONNECTION"):
        return False
    if shutil.which("fc-list"):
        try:
            out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, errors="replace",
                                 timeout=3).stdout.lower()
            return "nerd font" in out or "powerline" in out
        except (OSError, subprocess.SubprocessError):
            pass
    return any(True for d in ("Library/Fonts", ".local/share/fonts", ".fonts")
               for _ in (Path.home() / d).rglob("*[Nn]erd*"))


@dataclass
class Config:
    url: str = "http://127.0.0.1:8080"
    api_key: str = ""                # sent as a Bearer token, only to `url` (better: HERMETICUS_API_KEY)
    model: str = ""                  # empty = first model reported by /v1/models
    backend: str = "auto"            # auto (detect Ollama) | llama.cpp | ollama
    ollama_ctx: int = 16384          # Ollama: context size sent with every request (its own default is 4096)
    ollama_model_pick: str = "ask"   # nothing loaded in Ollama at startup: ask | last (last chosen) | first
    ollama_last_model: str = ""      # written when you pick a model (/model or the startup question)
    workdir: str = "."
    mode: str = "build"              # build | plan
    sandbox: str = "strict"          # strict (bwrap, no network) | net (bwrap + network). Always confined.
    git_write: bool = False          # allow the agent to write .git (needed for commits; see sandbox.py)
    ro_paths: list[str] = field(default_factory=lambda: list(DEFAULT_RO_PATHS))  # toolchains visible to bash
    approve: str = "ask"             # ask | edits (auto-accept file edits) | auto (everything)
    effort: str = "low"              # none|minimal|low|medium|high|max, passed to the chat template.
                                     # Thinking tokens are the most expensive part at ~15 tok/s.
    temperature: float | None = None # None = keep the server's setting
    max_tokens: int = 8192           # generation cap per request (reasoning + answer + tool call)
    max_steps: int = 25              # model calls per user message
    tool_output_chars: int = 4000    # ~1000 tokens; longer results are clipped (head + tail)
    keep_reasoning: bool = True      # send reasoning_content back -> prompt prefix stays byte-identical
                                     # -> KV cache is reused (critical for SWA models without --swa-full)
    auto_compact: float = 0.80       # compact history above this fraction of n_ctx (0 = off)
    agents_md: bool = True           # include AGENTS.md / CLAUDE.md from workdir (max 3 KB)
    bash_timeout: int = 120
    lsp: bool = True                 # diagnostics from a language server (clangd, pyright, rust-analyzer, …) if installed
    diagnostics: bool = True         # check a file (ruff, gcc -fsyntax-only, node --check, …) after each edit
    hooks: bool = True               # run hooks from hooks.toml (see hooks.py)
    theme: str = "native"            # desktop palette (KDE/GNOME); /theme lists hermeticus, tokyonight-moon, ...
    nerd_font: bool = field(default_factory=default_nerd_font)   # powerline glyphs (default: detected)
    sidebar: bool = True
    server_autostart: str = "auto"   # no server answering at startup: auto = a menu of profiles and Ollama models,
                                     # the best one starts by itself after server_pick_seconds (one profile that
                                     # fits starts without a menu) | ask (menu, no countdown) | always (the best
                                     # one, no menu) | never
    server_pick_seconds: int = 5     # the startup menu's countdown (0 = wait for a choice)
    last_server: str = ""            # written when a profile is started or an Ollama model picked: the startup
                                     # menu puts it first ("profile:NAME" | "ollama:MODEL")
    setup_offer: bool = True         # offer /setup when there is no model server and no profile yet
    kv_slots: bool = True            # servers started by Hermeticus get --slot-save-path: the prompt cache is
                                     # saved on exit and /cd, and restored by /resume, -c and /cd -
    kv_keep: int = 2                 # saved prompt caches to keep (each can be several GB)
    server_stop_on_exit: bool = False  # stop servers this TUI started when it exits (default: keep the model loaded)
    usage_daily_tokens: int = 0      # /usage: draw "Today" against this budget (0 = just count)
    usage_weekly_tokens: int = 0     # /usage: same for the week (Monday 00:00 to Sunday)
    energy_price: float = 0.0        # price per kWh for the energy estimate in /usage (0 = hide cost)
    energy_currency: str = field(default_factory=default_currency)      # default: from the locale
    mascot: bool = True              # the dancing angel next to the spinner (/mascot toggles it)
    cd_resume: str = "ask"           # /cd into a dir with saved sessions: ask | last | new
    projects_dir: str = field(default_factory=default_projects_dir)     # new projects given just a name
    new_project_git: bool = True     # git init new projects created from the picker
    new_project_template: str = ""   # default template for new projects: "", python, c, or one of yours

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        if CONFIG_PATH.exists():
            cfg.update(tomllib.loads(CONFIG_PATH.read_text()))
        cfg.update({f.name: os.environ[f"HERMETICUS_{f.name.upper()}"]
                    for f in fields(cls) if f"HERMETICUS_{f.name.upper()}" in os.environ})
        return cfg

    def __post_init__(self) -> None:
        self.key_url = ""                # the server api_key belongs to (fixed by bind_key)

    def bind_key(self) -> None:
        """Tie api_key to the configured server: switching to another one never sends it the key."""
        self.key_url = self.key_url or self.url

    def auth(self, url: str) -> dict[str, str]:
        """HTTP headers for a server: the API key, only for the server it was configured for."""
        def origin(u: str) -> tuple:
            p = urlsplit(u)
            return p.scheme, p.hostname, p.port
        if self.api_key and self.key_url and origin(url) == origin(self.key_url):
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def update(self, data: dict) -> None:
        names = {f.name for f in fields(self)}
        for key, value in data.items():
            if key not in names or value is None:
                continue
            cur = getattr(self, key)
            if isinstance(value, str) and not isinstance(cur, str):
                if isinstance(cur, bool):
                    value = value.lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int):
                    value = int(value)
                else:
                    value = float(value)
            setattr(self, key, value)
