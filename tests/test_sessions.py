# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Deleting sessions, titles that survive compaction, and saving the prompt cache when quitting."""
import asyncio
import json

import mock_server
import pytest

from hermeticus import agent as agent_mod
from hermeticus import server as srv
from hermeticus.agent import Agent, saved_title
from hermeticus.config import Config


class UI:
    def __getattr__(self, name):
        return lambda *a: None


async def until(pilot, cond, t=10.0):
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


def make_session(ws, stem, title, cache=True):
    a = Agent(Config(workdir=str(ws)), UI())
    a.session_file = agent_mod.DATA_DIR / "sessions" / f"{stem}.json"
    a.messages.append({"role": "user", "content": title})
    a.save()
    if cache:
        srv.kv_dir().mkdir(parents=True, exist_ok=True)
        (srv.kv_dir() / f"hermeticus-{stem}.bin").write_bytes(b"x" * 100)
        srv.kv_remember(f"{stem}.json", f"hermeticus-{stem}.bin", "http://127.0.0.1:1", "mock")
    return a.session_file


def test_delete_from_resume_list_asks_first_and_removes_the_cache(ws, server):
    from hermeticus.tui import HermeticusApp, PickerScreen, SessionScreen
    old = make_session(ws, "20260101-000000", "old [x= task")
    new = make_session(ws, "20260102-000000", "new task")

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "/resume")
            assert isinstance(app.screen, SessionScreen) and len(app.screen.items) == 2
            await pilot.press("d")
            await pilot.pause(0.2)
            assert type(app.screen) is PickerScreen and "for good" in app.screen.title_text
            await pilot.press("enter")                       # "Keep it" is the default
            await pilot.pause(0.2)
            assert new.exists() and isinstance(app.screen, SessionScreen)
            await pilot.press("d")
            await pilot.pause(0.2)
            await pilot.press("escape")                      # esc keeps it too
            await pilot.pause(0.2)
            assert new.exists() and isinstance(app.screen, SessionScreen)
            await pilot.press("d")
            await pilot.pause(0.2)
            await pilot.press("down", "enter")
            await pilot.pause(0.3)
            assert not new.exists() and old.exists() and len(app.screen.items) == 1
            assert not (srv.kv_dir() / "hermeticus-20260102-000000.bin").exists()
            assert (srv.kv_dir() / "hermeticus-20260101-000000.bin").exists()
            assert list(json.loads((srv.kv_dir() / "index.json").read_text())) == ["20260101-000000.json"]
            await pilot.press("delete")                      # the last one: the list closes
            await pilot.pause(0.2)
            await pilot.press("down", "enter")
            await pilot.pause(0.3)
            assert not old.exists() and not isinstance(app.screen, SessionScreen)
            assert Agent.sessions() == []
    asyncio.run(main())


def test_sessions_lists_every_project_and_protects_the_open_one(ws, server, tmp_path):
    from hermeticus.tui import HermeticusApp, SessionScreen
    other = tmp_path / "other"
    other.mkdir()
    make_session(other, "20260101-000000", "elsewhere")

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            await send(app, pilot, "/sessions")
            assert isinstance(app.screen, SessionScreen) and len(app.screen.items) == 2
            assert "open" in app.screen.items[0][0]
            assert "open session" in app._delete_session(str(app.agent.session_file))
            assert app.agent.session_file.exists()
            await pilot.press("escape")
    asyncio.run(main())


def test_only_session_files_can_be_deleted(ws, tmp_path):
    (tmp_path / "keep.json").write_text("{}")
    link = agent_mod.DATA_DIR / "sessions" / "link.json"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / "keep.json")
    for bad in (tmp_path / "keep.json", agent_mod.DATA_DIR / "sessions" / "index.cache", link,
                agent_mod.DATA_DIR / "sessions" / ".." / "x.json"):
        with pytest.raises(ValueError):
            Agent.delete_session(bad)
    assert (tmp_path / "keep.json").exists()
    srv.kv_dir().mkdir(parents=True, exist_ok=True)
    (tmp_path / "victim.bin").write_text("x")
    srv.kv_remember("s.json", "../../../victim.bin", "u", "m")        # a tampered index
    srv.kv_forget("s.json")
    assert (tmp_path / "victim.bin").exists()


def test_parked_session_does_not_come_back_after_deletion(ws, server, tmp_path):
    from hermeticus.tui import HermeticusApp
    other = tmp_path / "other"
    other.mkdir()

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws), cd_resume="new"))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            f = app.agent.session_file
            await send(app, pilot, f"/cd {other}", 0.6)
            assert await until(pilot, lambda: app.agent.root == other.resolve())
            assert app._delete_session(str(f)) == "" and not f.exists()
            await send(app, pilot, "/cd -", 0.6)
            assert await until(pilot, lambda: app.agent.root == ws.resolve())
            assert len(app.agent.messages) == 1
    asyncio.run(main())


def test_title_stays_the_first_request_after_compaction(ws, server):
    a = Agent(Config(url=server, workdir=str(ws), auto_compact=0.01), UI())
    asyncio.run(a.connect())
    asyncio.run(a.turn("look around the parser"))
    assert a.title == "look around the parser"
    assert json.loads(a.save().read_text())["title"] == "look around the parser"
    b = Agent(Config(url=server, workdir=str(ws)), UI())
    b.load(a.session_file)
    assert b.title == "look around the parser"
    b.reset()
    assert b.title == "New session"


def test_old_badly_titled_sessions_show_their_summary():
    bad = {"title": "Continue the task from the summary above. Do not r", "messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Summary of the session so far:\n- **Goal**: write a shell in C\n- state: ok"}]}
    assert "write a shell in C" in saved_title(bad)
    assert saved_title({"title": "fix it", "messages": []}) == "fix it"


def test_quitting_waits_for_a_slow_prompt_cache(ws, server):
    """Textual allows ~5 s while closing; a multi-GB cache needs longer, so it is saved before."""
    from hermeticus.tui import HermeticusApp
    mock_server.STATE.update(slots=True, save_delay=7)

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            await send(app, pilot, "/exit")
            assert "saving the prompt cache" in " ".join(str(w.render()) for w in app.query(".info"))
            assert await until(pilot, lambda: not app.is_running or app._exit, 12)
        return app.agent.session_file.name
    name = asyncio.run(main())
    assert json.loads((srv.kv_dir() / "index.json").read_text())[name]["file"].endswith(".bin")


def test_second_ctrl_c_quits_at_once_and_nothing_new_is_not_saved(ws, server):
    from hermeticus.tui import HermeticusApp
    mock_server.STATE.update(slots=True, save_delay=0)

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            await app._kv_save()
            calls = len(mock_server.STATE["slot_calls"])
            assert not app._kv_dirty()                       # saved already: no second multi-GB write
            await app._kv_save()
            assert len(mock_server.STATE["slot_calls"]) == calls
            app._kv_mark = -1
            mock_server.STATE["save_delay"] = 6
            app._quit()
            await pilot.pause(0.5)
            app.action_ctrl_c()
            assert await until(pilot, lambda: app._exit, 2)
    asyncio.run(main())


def test_titles_of_old_compacted_sessions_drop_markdown_and_labels():
    from hermeticus.agent import saved_title
    msg = "Summary of the session so far:\n# Session Summary — Kybalion\n\n**Goal**: Finish Kybalion, a POSIX shell\n"
    assert saved_title({"title": "Summary of the session so far:",
                        "messages": [{"role": "user", "content": msg}]}) == "Finish Kybalion, a POSIX shell"
    assert saved_title({"title": "Fix the parser", "messages": []}) == "Fix the parser"
