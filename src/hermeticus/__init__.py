# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Hermeticus: a token-frugal terminal coding agent for local llama.cpp models."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .config import Config

try:
    from importlib.metadata import version as _version
    __version__ = _version("hermeticus")
except Exception:  # noqa: BLE001 - running from a source tree without metadata
    __version__ = "0+unknown"


def parse(argv: list[str] | None = None) -> tuple[Config, argparse.Namespace]:
    cfg = Config.load()
    ap = argparse.ArgumentParser(prog="hermeticus", description=__doc__,
                                 epilog="in Zed: hermeticus zed [DIR] (opens it, Hermeticus in the agent panel) · ACP: hermeticus acp · model servers: hermeticus serve [PROFILE] · "
                                        "hermeticus server status|start|stop|restart|logs [PROFILE]")
    ap.add_argument("dir", nargs="?", help="workspace directory (default: current)")
    ap.add_argument("-u", "--url", help=f"llama-server URL (default {cfg.url})")
    ap.add_argument("-m", "--model", help="model name/alias (default: first from server)")
    ap.add_argument("-s", "--sandbox", choices=["strict", "net"], help="strict = no network (default)")
    ap.add_argument("--git-write", action="store_true", help="let the agent write .git (commits)")
    ap.add_argument("-a", "--approve", choices=["ask", "edits", "auto"])
    ap.add_argument("-e", "--effort", choices=["none", "minimal", "low", "medium", "high", "max"])
    ap.add_argument("--plan", action="store_true", help="start in plan (read-only) mode")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--drop-reasoning", action="store_true",
                    help="do not send reasoning back (smaller context, but breaks prefix cache on SWA models)")
    ap.add_argument("-p", "--prompt", help="headless: run one prompt, print the answer, exit")
    ap.add_argument("--resume", type=Path, metavar="FILE", help="load a saved session JSON")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true",
                    help="continue the most recent session in this directory")
    ap.add_argument("-V", "--version", action="version", version=__version__)
    ns = ap.parse_args(argv)
    cfg.update({"url": ns.url, "model": ns.model, "sandbox": ns.sandbox, "approve": ns.approve,
                "effort": ns.effort, "temperature": ns.temperature, "max_steps": ns.max_steps})
    cfg.workdir = str(Path(ns.dir or ".").expanduser().resolve())
    if ns.plan:
        cfg.mode = "plan"
    if ns.git_write:
        cfg.git_write = True
    if ns.drop_reasoning:
        cfg.keep_reasoning = False
    return cfg, ns


class HeadlessUI:
    """Plain stdout UI for scripting and tests. Approvals are denied unless --approve auto."""

    def reasoning(self, text): sys.stderr.write(f"\033[2m{text}\033[0m"); sys.stderr.flush()
    def content(self, text): sys.stdout.write(text); sys.stdout.flush()  # noqa: E702
    def tool_call(self, name, args): sys.stderr.write(f"\n⚙ {name} {json.dumps(args, ensure_ascii=False)[:200]}\n")
    def tool_result(self, name, args, r): sys.stderr.write(("  " if r.ok else "  ✗ ") + r.text[:300].replace("\n", "\n  ") + "\n")
    def info(self, text): sys.stderr.write(f"• {text}\n")

    def request_done(self, t):
        sys.stderr.write(f"\n\033[2m[prefill {t.prompt_n} (cached {t.cache_n}) {t.prompt_ms / 1000:.1f}s · "
                         f"gen {t.predicted_n} @{t.gen_tps:.1f} t/s · ctx {t.ctx}]\033[0m\n")

    async def confirm(self, name, args):
        sys.stderr.write(f"• denied {name} (headless; use --approve auto)\n")
        return "n"

    async def ask(self, question, options):
        sys.stderr.write(f"\n? {question} {options or ''}\n")
        return "" if not sys.stdin.isatty() else input("> ")


async def headless(cfg: Config, ns: argparse.Namespace) -> int:
    from .agent import Agent
    agent = Agent(cfg, HeadlessUI())
    try:
        si = await agent.connect()
        sys.stderr.write(f"• {si.model} {si.ftype} · {si.build} · ctx {si.n_ctx} · base {agent.base_tokens} tok\n")
        if ns.resume:
            agent.load(ns.resume)
        elif ns.cont and (prev := Agent.sessions(agent.root)):
            agent.load(prev[0]["path"])
        try:
            await agent.turn(ns.prompt)
        except Exception as e:  # noqa: BLE001 - report server/network errors without a traceback
            sys.stderr.write(f"\n• error: {type(e).__name__}: {e} (is llama-server at {cfg.url} up?)\n")
            return 1
        st = agent.stats
        sys.stderr.write(f"\n• {st.requests} req · prefill {st.prompt_n} · cached {st.cache_n} "
                         f"({st.cache_ratio:.0%}) · gen {st.gen_n} · {st.busy_s:.1f}s\n")
        return 0
    finally:
        await agent.close()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "zed":                 # open a project in Zed, Hermeticus registered
        from . import zed
        root = Path(sys.argv[2] if len(sys.argv) > 2 else ".").expanduser().resolve()
        lines = zed.open_project(root, sys.argv[3] if len(sys.argv) > 3 else "")
        print("\n".join(lines))
        raise SystemExit(0 if lines and lines[-1].startswith("opened") else 1)
    if len(sys.argv) > 1 and sys.argv[1] == "acp":                 # inside an editor (Zed): stdio JSON-RPC
        from . import acp
        raise SystemExit(acp.main())
    if len(sys.argv) > 1 and sys.argv[1] in ("serve", "server"):
        from . import server            # model server profiles: no TUI needed
        raise SystemExit(server.cli(sys.argv[1:]))
    from .sandbox import SandboxError
    cfg, ns = parse()
    if ns.prompt:
        try:
            raise SystemExit(asyncio.run(headless(cfg, ns)))
        except SandboxError as e:
            sys.stderr.write(f"hermeticus: {e}\n")
            raise SystemExit(2) from None
    from .agent import Agent
    from .tui import HermeticusApp
    try:
        app = HermeticusApp(cfg)
    except SandboxError as e:
        # Started in $HOME or / (typical from the desktop menu): let the user pick a project.
        if not sys.stdout.isatty():
            sys.stderr.write(f"hermeticus: {e}\n")
            raise SystemExit(2) from None
        from .picker import ProjectPicker
        chosen = ProjectPicker(cfg, str(e)).run()
        if not chosen:
            raise SystemExit(0) from None
        cfg.workdir = chosen
        os.chdir(chosen)
        app = HermeticusApp(cfg)
    try:
        if ns.resume:
            app.agent.load(ns.resume)         # follows the session to its own directory
            app.resumed = True
        elif ns.cont and (prev := Agent.sessions(app.agent.root)):
            app.agent.load(prev[0]["path"])
            app.resumed = True
    except SandboxError as e:
        sys.stderr.write(f"hermeticus: cannot resume: {e}\n")
        raise SystemExit(2) from None
    if app.resumed:
        app._entered_dir()
    app.run()
