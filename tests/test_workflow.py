# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Prompt cache across exits, diagnostics after edits, hooks, /diff and /commit (mock server only)."""
import asyncio
import json
import shutil
import subprocess

import mock_server
import pytest
from conftest import requires_sandbox

from hermeticus import hooks as hooks_mod
from hermeticus import server as srv
from hermeticus.agent import Agent
from hermeticus.config import Config
from hermeticus.sandbox import Sandbox
from hermeticus.tools import Tools


class UI:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a: self.events.append((name, a))

    async def confirm(self, *a):
        return "y"

    async def ask(self, *a):
        return ""


async def until(pilot, cond, t=8.0):
    for _ in range(int(t / 0.1)):
        if cond():
            return True
        await pilot.pause(0.1)
    return False


async def send(app, pilot, text, wait=0.3):
    p = app.query_one("#prompt")
    p.load_text(text)
    p.move_cursor(p.document.end)
    await pilot.pause(0.1)
    await pilot.press("enter")
    await pilot.pause(wait)


def infos(app) -> str:
    return " ".join(str(w.render()) for w in app.query(".info"))


# 1 ---------------------------------------------------------------- prompt cache on exit / resume / -c
def test_prompt_cache_survives_exit_and_comes_back_on_resume(ws, server):
    from hermeticus.tui import HermeticusApp
    mock_server.STATE["slots"] = True
    saved = {}

    async def first():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            saved["file"] = app.agent.session_file
    asyncio.run(first())                                           # quitting saves the slot
    assert [a for a, _ in mock_server.STATE["slot_calls"]] == ["save"]
    index = json.loads((srv.kv_dir() / "index.json").read_text())
    assert index[saved["file"].name]["file"] == f"hermeticus-{saved['file'].stem}.bin"
    mock_server.STATE["cached"] = "something else entirely"       # the slot was reused meanwhile

    async def second():                                            # like `hermeticus -c`
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        app.agent.load(saved["file"])
        app.resumed = True
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: "prompt cache restored" in infos(app))
            await send(app, pilot, "look again")
            assert await until(pilot, lambda: not app.busy)
            assert app.agent.stats.requests and app.agent.stats.cache_n > 0
    asyncio.run(second())
    assert ("restore", f"hermeticus-{saved['file'].stem}.bin") in mock_server.STATE["slot_calls"]


def test_restore_is_skipped_for_another_model_or_server(ws):
    srv.kv_remember("s.json", "hermeticus-s.bin", "http://127.0.0.1:8080/", "inkling")
    assert srv.kv_lookup("s.json", "http://127.0.0.1:8080", "inkling") == "hermeticus-s.bin"
    assert srv.kv_lookup("s.json", "http://127.0.0.1:8081", "inkling") == ""
    assert srv.kv_lookup("s.json", "http://127.0.0.1:8080", "qwen") == ""


# 2 ---------------------------------------------------------------- diagnostics after edits
def run(t, name, **args):
    return asyncio.run(t.run(name, args))


def test_diagnostics_in_process_checks(ws):
    t = Tools(Sandbox(ws), 4000, 20)
    t.sb.runner = None                                     # force the in-process fallbacks
    r = asyncio.run(t.diagnose((lambda p: (p.write_text("def f(:\n"), p)[1])(ws / "bad.py")))
    assert r.startswith("[check: python syntax] bad.py:1")
    assert asyncio.run(t.diagnose((lambda p: (p.write_text("x = 1\n"), p)[1])(ws / "ok.py"))) == \
        "[check: python syntax] no problems"
    assert "json" in asyncio.run(t.diagnose((lambda p: (p.write_text("{oops"), p)[1])(ws / "c.json")))
    assert asyncio.run(t.diagnose(ws / "a.txt")) == ""
    t.diagnostics = False
    assert asyncio.run(t.diagnose(ws / "bad.py")) == ""


@requires_sandbox
@pytest.mark.skipif(not shutil.which("gcc"), reason="gcc not installed")
def test_edit_result_carries_compiler_errors(ws, server):
    a = Agent(Config(url=server, workdir=str(ws), lsp=False), UI())
    res = asyncio.run(a._run_tool("write", {"path": "m.c", "content": "int main(void) { return 0 }\n"}, []))
    assert res.ok and "[check: gcc]" in res.text and "error" in res.text
    res = asyncio.run(a._run_tool("write", {"path": "m.c", "content": "int main(void) { return 0; }\n"}, []))
    assert "[check: gcc] no problems" in res.text
    assert not (ws / "m.o").exists() and not (ws / "a.out").exists()


# 3 ---------------------------------------------------------------- hooks
HOOKS = """
[[after_edit]]
glob = "*.txt"
run = "sed -i.bak 's/TODO/DONE/' {file}"

[[before_bash]]
match = "rm -rf"
run = "echo 'no deleting here'; exit 3"

[[after_turn]]
run = "test -f finished.flag"
feedback = true
"""


@requires_sandbox
def test_hooks_run_in_the_sandbox_and_need_trust_for_projects(ws, server):
    (ws / ".hermeticus").mkdir()
    (ws / ".hermeticus" / "hooks.toml").write_text(HOOKS)
    a = Agent(Config(url=server, workdir=str(ws)), UI())
    assert a.hooks.pending_trust and a.hooks.active("after_edit") == []   # untrusted: nothing runs
    res = asyncio.run(a._run_tool("write", {"path": "n.txt", "content": "TODO\n"}, []))
    assert (ws / "n.txt").read_text() == "TODO\n" and "[hook" not in res.text
    a.hooks.allow_project()
    assert hooks_mod.trusted(ws.resolve())
    res = asyncio.run(a._run_tool("write", {"path": "n.txt", "content": "TODO\n"}, []))
    assert (ws / "n.txt").read_text() == "DONE\n" and "[hook \"sed -i" in res.text.replace("'", '"')
    blocked = asyncio.run(a._run_tool("bash", {"cmd": "rm -rf src"}, []))
    assert not blocked.ok and "no deleting here" in blocked.text and (ws / "src").exists()
    assert asyncio.run(a._run_tool("bash", {"cmd": "echo fine"}, [])).ok
    # the file changed: trust is asked again
    (ws / ".hermeticus" / "hooks.toml").write_text(HOOKS + "\n# changed\n")
    assert Agent(Config(url=server, workdir=str(ws)), UI()).hooks.pending_trust


@requires_sandbox
def test_after_turn_feedback_goes_back_to_the_agent_twice_at_most(ws, server, tmp_path, monkeypatch):
    cfg_dir = tmp_path / "xdg-config" / "hermeticus"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "hooks.toml").write_text('[[after_turn]]\nrun = "echo tests failing; exit 1"\nfeedback = true\n')
    ui = UI()
    a = Agent(Config(url=server, workdir=str(ws)), ui)
    asyncio.run(a.turn("look around"))
    fb = [m for m in a.messages if m["role"] == "user" and m["content"].startswith("[after_turn hook")]
    assert len(fb) == 2 and "tests failing" in fb[0]["content"]
    assert a.messages[-1]["role"] == "assistant"
    assert sum(1 for e in ui.events if e[0] == "info" and "exit 1" in e[1][0]) == 3


def test_project_hooks_trust_prompt_in_the_tui(ws, server):
    from hermeticus.tui import HermeticusApp, PickerScreen
    (ws / ".hermeticus").mkdir()
    (ws / ".hermeticus" / "hooks.toml").write_text(HOOKS)

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            assert "defines hooks" in app.screen.title_text and "after_edit" in app.screen.title_text
            await pilot.press("enter")
            assert await until(pilot, lambda: app.agent.hooks.project_ok)
            await send(app, pilot, "/hooks")
            assert "after_turn" in str(app.query(".note").last().render())
    asyncio.run(main())


# 4 ---------------------------------------------------------------- /diff and /commit
@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    r = tmp_path / "repo"
    r.mkdir()
    g = lambda *a: subprocess.run(["git", *a], cwd=r, check=True, capture_output=True)  # noqa: E731
    g("init", "-q")
    g("config", "user.name", "Test")
    g("config", "user.email", "test@example.invalid")
    (r / "a.txt").write_text("one\n")
    g("add", "-A")
    g("commit", "-qm", "init")
    return r


def test_diff_and_commit(repo, server):
    from hermeticus.tui import HermeticusApp, PickerScreen
    (repo / "a.txt").write_text("one\ntwo\n")
    (repo / "hello.txt").write_text("hi\n")

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(repo)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "/diff")
            note = str(app.query(".note").last().render())
            assert "a.txt" in note and "+two" in note and "?? hello.txt" in note
            await send(app, pilot, "/commit")                       # the model writes the message
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            assert "Add hello.txt" in app.screen.title_text
            await pilot.press("enter")
            assert await until(pilot, lambda: "committed" in infos(app))
            log = subprocess.run(["git", "log", "-1", "--format=%s%n%b"], cwd=repo, capture_output=True,
                                 text=True).stdout
            assert log.startswith("Add hello.txt") and "greet the world" in log
            assert not subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True,
                                      text=True).stdout.strip()
            assert all(m["content"] != "" for m in app.agent.messages if m["role"] == "user")
            assert not any("commit message" in m.get("content", "") for m in app.agent.messages)
            await send(app, pilot, "/commit")
            assert await until(pilot, lambda: "nothing to commit" in infos(app))
            (repo / "a.txt").write_text("three\n")
            await send(app, pilot, "/commit Fix the counting")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("escape")                             # cancelled: nothing committed
            await pilot.pause(0.3)
            assert subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True,
                                  text=True).stdout.strip()
    asyncio.run(main())


def test_diff_outside_git_lists_session_changes(ws, server):
    from hermeticus.tui import HermeticusApp
    shutil.rmtree(ws / ".git")

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws), approve="edits"))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "please edit")
            assert await until(pilot, lambda: not app.busy)
            await send(app, pilot, "/diff")
            assert "hello.txt" in str(app.query(".note").last().render())
    asyncio.run(main())


@requires_sandbox
def test_plan_mode_blocks_read_only_commands_that_write(ws, server):
    """sort -o, git diff --output and friends looked read-only to plan mode and to approvals."""
    (ws / "in.txt").write_text("b\na\n")
    a = Agent(Config(url=server, workdir=str(ws), mode="plan", approve="auto"), UI())
    for cmd in ("sort -o out.txt in.txt", "sort --out=out.txt in.txt", "uniq in.txt out.txt", "sort '-o' out.txt in.txt"):
        res = asyncio.run(a._run_tool("bash", {"cmd": cmd}, []))
        assert not res.ok and "PLAN mode" in res.text, cmd
    assert not (ws / "out.txt").exists()
    assert asyncio.run(a._run_tool("bash", {"cmd": "sort in.txt"}, [])).ok
