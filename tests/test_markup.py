# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Whatever the model, a tool or a server log writes must never break the transcript's markup."""
import asyncio
import random

import pytest
from rich.cells import cell_len
from textual.content import Content

from hermeticus.config import Config
from hermeticus.markup import escape

NASTY = ["arr[x=", "[dim", "[A=/]", "a[b=c/]", "[/]", "[/", "[$error on", "x\\[y]", "C:\\", "[@click=app.quit]", "[[",
         "if [ -z \"$x\" ]", "[^/]+", "\\", "regex [a-z=", "[link='", "[bold=("]


@pytest.mark.parametrize("text", NASTY)
def test_nasty_text_shows_as_is(text):
    for markup in (escape(text), f"[dim]{escape(text)}[/]", f"[b]a [$accent]{escape(text)}[/] z[/]"):
        assert text in Content.from_markup(markup).plain
    assert cell_len(escape("C:\\")) == 3                        # the separator takes no room


def test_random_text_never_raises_and_is_unchanged():
    rnd = random.Random(7)
    parts = list("[]/\\=$ aAxZ#@\"'(),.^-\n1") + ["[/", "[/]", "[x=", "[$", "\\[", "on ", "dim"]
    for _ in range(4000):
        t = "".join(rnd.choice(parts) for _ in range(rnd.randint(1, 14)))
        assert Content.from_markup(f"[b]a [dim]{escape(t)}[/] z[/]").plain.replace("\u200b", "") == f"a {t} z"


def test_the_whole_transcript_survives_nasty_text(ws, server):
    from hermeticus.tools import ToolResult
    from hermeticus.tui import HermeticusApp, PickerScreen, check_markup

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            for t in NASTY:
                await app.reasoning(t)                          # streamed, cut anywhere
                await app.content("answer " + t)
                await app._end_stream()
                await app.info(t)
                app.busy, app.phase = True, f"running {t}"      # an invented tool name, or a log line
                app.tick_spinner()
                app.busy = False
                for name, args in (("bash", {"cmd": t}), ("grep", {"pattern": t, "path": t}), ("edit", {"path": t}),
                                   ("todo", {"items": t}), (t, {})):
                    await app.tool_call(name, args)
                    if app.agent.tools.on_output:
                        app.agent.tools.on_output(t + "\n")
                    app.agent.tools.last_diff = ["+" + t, "-" + t]
                    app.agent.tools.todos = [("doing", t)]
                    await app.tool_result(name, args, ToolResult(f"{t}\n[check: gcc]\n{t}", False))
                    await app.tool_call(name, args)
                    await app.tool_result(name, args, ToolResult(f"{t}\n[check: gcc]\n{t}", True))
                Content.from_markup("[dim]" + check_markup(f"[check: ruff]\n{t}") + "[/]")
                app.agent.messages.append({"role": "user", "content": t})
                app.refresh_bars()
                app.push_screen(PickerScreen(f"Commit: {t}", [("Commit", "y")]))
                await pilot.pause(0.05)
                await pilot.press("escape")
            await pilot.pause(0.3)
            app.action_verbose()
            await pilot.pause(0.2)
    asyncio.run(main())


WEIRD = ["abc", None, [], ["a"], {"x": 1}, 5, 1.5, True, "", "12.0", -3, float("inf")]


def test_malformed_tool_arguments_never_end_the_turn(ws, server):
    """Whatever JSON type a small model puts into an argument: an error result at worst, no exception."""
    from hermeticus.agent import Agent
    from hermeticus.tools import normalize
    from hermeticus.tui import tool_head

    class UI:
        def __getattr__(self, name):
            return lambda *a: None

        async def confirm(self, *a):
            return "y"

        async def ask(self, q, opts):
            assert all(isinstance(o, str) for o in opts)
            return ""
    good = {"path": "a.txt", "offset": 1, "limit": 1, "pattern": "x", "glob": "*", "old": "zz", "new": "y", "all": False,
            "content": "x", "append": False, "cmd": "true", "timeout": 2, "items": "[ ] a", "question": "q",
            "options": ["a"], "edits": [{"old": "zz", "new": "y"}]}
    tools = {"read": ["path", "offset", "limit"], "ls": ["path"], "grep": ["pattern", "path", "glob"],
             "edit": ["path", "old", "new", "all", "edits"], "write": ["path", "content", "append"], "bash": ["cmd", "timeout"],
             "todo": ["items"], "ask": ["question", "options"]}

    async def main():
        a = Agent(Config(url=server, workdir=str(ws), approve="auto", diagnostics=False), UI())
        for name, keys in tools.items():
            for key in keys:
                for v in WEIRD:
                    n, args = normalize(name, {**{k: good[k] for k in keys}, key: v})
                    tool_head(n, args, "$accent")
                    res = await a._run_tool(n, args, [])
                    assert isinstance(res.text, str), (name, key, v)
        assert (await a._run_tool(*normalize("read", {"path": "a.txt", "offset": "abc"}), [])).ok   # default used
    asyncio.run(main())


def test_long_questions_are_shown_in_full(ws, server):
    from textual.widgets import Static

    from hermeticus.tui import HermeticusApp, PickerScreen
    long = ("Benchmark 6 configurations of 'noumen' with llama-bench? The systemd unit noumen.service is stopped for "
            "it and started again afterwards; Esc stops the benchmark. LAST-WORDS")

    async def main(size):
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.5)
            app.push_screen(PickerScreen(long, [("Run it", "y"), ("Cancel", "")]))
            await pilot.pause(0.3)
            q = app.screen.query_one(".q", Static)
            shown = " ".join("".join(s.text for s in q.render_line(y)).strip() for y in range(q.size.height))
            assert "LAST-WORDS" in shown and q.region.bottom <= size[1] and q.region.y >= 0
            assert app.screen.query_one("#pick").region.height >= 2     # the answers stay visible
            await pilot.press("escape")
            app.push_screen(PickerScreen("Model", [("a", "a")]))
            await pilot.pause(0.2)
            assert not app.screen.query(".q") and "Model" in str(app.screen.query_one("#picker").border_title)
    asyncio.run(main((150, 44)))
    asyncio.run(main((70, 24)))
