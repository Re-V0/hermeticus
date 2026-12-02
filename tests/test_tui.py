# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""TUI smoke tests with Textual's pilot against the mock server."""
import asyncio
from pathlib import Path

from hermeticus.config import Config
from hermeticus.tui import AskScreen, HermeticusApp, PermissionScreen, PickerScreen


def run_app(ws, server, test, size=(150, 44), **cfg):
    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws), **cfg))
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.5)
            await test(app, pilot)
    asyncio.run(main())


async def send(app, pilot, text, wait=1.0):
    p = app.query_one("#prompt")
    p.load_text(text)
    p.move_cursor(p.document.end)
    await pilot.press("enter")
    await pilot.pause(wait)


async def until(pilot, cond, timeout=5.0):
    for _ in range(int(timeout / 0.1)):
        if cond():
            return True
        await pilot.pause(0.1)
    return False


def test_full_flow(ws, server):
    async def t(app, pilot):
        assert app.online and app.query_one("#welcome-logo").display
        await pilot.press("/", "c", "o")
        assert app.popup_open and "/compact" in app.popup_items
        await pilot.press("escape")
        app.query_one("#prompt").clear()
        await send(app, pilot, "please edit", 0.5)
        assert await until(pilot, lambda: isinstance(app.screen, PermissionScreen))
        await pilot.press("2")                                   # yes, don't ask again for edits
        assert await until(pilot, lambda: not app.busy)
        assert (ws / "hello.txt").exists() and "edit" in app.agent.allowed
        await send(app, pilot, "ask me", 0.5)
        assert await until(pilot, lambda: isinstance(app.screen, AskScreen))
        await pilot.press("1")
        assert await until(pilot, lambda: not app.busy)
        await send(app, pilot, "/undo", 0.5)
        assert app.query_one("#prompt").text == "ask me"
        app.query_one("#prompt").clear()
        await send(app, pilot, "/undo", 0.5)
        assert not (ws / "hello.txt").exists()
        for cmd in ("/context", "/help", "/todos", "/memory", "/sidebar", "/sidebar", "/verbose", "/copy"):
            await send(app, pilot, cmd, 0.3)
        assert app.agent.server.n_ctx == 16384
    run_app(ws, server, t)


def test_mode_cycle_and_queue(ws, server):
    async def t(app, pilot):
        modes = []
        for _ in range(3):
            await pilot.press("shift+tab")
            modes.append(app.mode_key())
        assert modes == ["edits", "plan", "build"]
        await send(app, pilot, "look around", 0.05)
        await send(app, pilot, "look again", 0.05)              # typed while busy -> queued
        assert await until(pilot, lambda: not app.busy and not app.queue, 8)
        assert sum(1 for m in app.agent.messages if m["role"] == "user") == 2
    run_app(ws, server, t)


def test_theme_picker_native_and_persist(ws, server, tmp_path):
    async def t(app, pilot):
        assert "native" in app.available_themes
        await send(app, pilot, "/theme", 0.3)
        assert isinstance(app.screen, PickerScreen)
        await pilot.press("home")
        await pilot.pause(0.2)
        assert app.theme == "native"                             # live preview
        await pilot.press("enter")
        await pilot.pause(0.2)
        cfg = tmp_path / "xdg-config" / "hermeticus" / "config.toml"
        assert 'theme = "native"' in cfg.read_text()
    run_app(ws, server, t)


def test_narrow_terminal_hides_sidebar_and_logo(ws, server):
    async def t(app, pilot):
        assert not app.query_one("#sidebar").display
        assert not app.query_one("#welcome-logo").display
        await send(app, pilot, "look around", 1.0)
        assert await until(pilot, lambda: not app.busy)
    run_app(ws, server, t, size=(80, 30))


def test_mentions_attach_files_but_not_outside(ws, server):
    async def t(app, pilot):
        text = await app.expand_mentions("check @a.txt and @linkfile and @../outside/secret.txt")
        assert "beta" in text and "SECRET" not in text
    run_app(ws, server, t)


def test_custom_command(ws, server):
    (ws / ".hermeticus" / "commands").mkdir(parents=True)
    (ws / ".hermeticus" / "commands" / "fix.md").write_text("# Fix things\nPlease edit $ARGUMENTS\n")

    async def t(app, pilot):
        await send(app, pilot, "/fix a.txt", 0.3)
        assert await until(pilot, lambda: isinstance(app.screen, PermissionScreen))
        await pilot.press("escape")
        assert await until(pilot, lambda: not app.busy)
        assert any("Please edit a.txt" == m.get("content") for m in app.agent.messages)
    run_app(ws, server, t)


def test_project_picker(tmp_path, monkeypatch, server):
    from hermeticus.picker import ProjectPicker, find_projects
    home = tmp_path / "home"
    (home / "Projects" / "alpha").mkdir(parents=True)
    (home / "Projects" / "beta").mkdir()
    (home / "repo" / ".git").mkdir(parents=True)
    (home / "notarepo").mkdir()
    monkeypatch.setenv("HOME", str(home))
    paths = [p for p, _ in find_projects()]
    assert str(home / "Projects" / "alpha") in paths and str(home / "repo") in paths
    assert str(home / "notarepo") not in paths and str(home) not in paths

    async def pick(keys):
        app = ProjectPicker(Config(url=server))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.2)
            await pilot.press(*keys)
            await pilot.pause(0.2)
        return app.return_value
    assert asyncio.run(pick(list("bet") + ["enter"])) == str(home / "Projects" / "beta")
    assert asyncio.run(pick(["down", "enter"])) == paths[1]
    assert asyncio.run(pick(list("~/repo") + ["enter"])) == str(home / "repo")
    assert asyncio.run(pick(list("~") + ["enter", "escape"])) is None      # $HOME itself is refused


def test_new_project_target_rules(tmp_path, monkeypatch):
    from hermeticus.picker import new_project_target
    home = tmp_path / "home"
    (home / "Projects" / "old").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    ok = lambda t: new_project_target(t, "~/Projects")[0]  # noqa: E731
    assert ok("snake") == home / "Projects" / "snake"
    assert ok("~/code/foo") == home / "code" / "foo"
    assert ok(str(home / "x" / "y")) == home / "x" / "y"
    for bad in ("", "~", "old", "../escape", "~/../etc", "/tmp/foo", str(home), "a\x07b"):
        assert ok(bad) is None, bad


def test_picker_creates_a_project(tmp_path, monkeypatch, server):
    from hermeticus.picker import ProjectPicker
    home = tmp_path / "home"
    (home / "Projects" / "snakeskin").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))

    async def pick(keys):
        app = ProjectPicker(Config(url=server))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.2)
            await pilot.press(*keys)
            await pilot.pause(0.3)
        return app.return_value
    # "snake" matches snakeskin first; the "+ Create" row is last
    assert asyncio.run(pick(list("snake") + ["enter"])) == str(home / "Projects" / "snakeskin")
    got = asyncio.run(pick(list("snake") + ["down", "enter"]))
    assert got == str(home / "Projects" / "snake") and (home / "Projects" / "snake" / ".git").is_dir()
    # a missing parent needs a second enter; ctrl+g turns git init off
    got = asyncio.run(pick(["ctrl+g"] + list("~/code/foo") + ["enter", "enter"]))
    assert got == str(home / "code" / "foo") and not (home / "code" / "foo" / ".git").exists()


def test_cd_command_switches_and_goes_back(ws, server, tmp_path):
    other = tmp_path / "other"
    (other / "sub" / "deep").mkdir(parents=True)

    async def t(app, pilot):
        await send(app, pilot, "look around", 0.2)
        assert await until(pilot, lambda: not app.busy)
        n = len(app.agent.messages)
        await send(app, pilot, f"/cd {other}", 0.5)
        assert await until(pilot, lambda: app.agent.root == other.resolve())
        assert len(app.agent.messages) == 1 and app.agent.sandbox.root == other.resolve()
        p = app.query_one("#prompt")
        p.load_text("/cd su")
        p.move_cursor(p.document.end)
        await pilot.pause(0.2)
        assert app.popup_open and app.popup_items == ["sub"]
        await pilot.press("tab")                               # complete -> "/cd sub/" lists deeper
        await pilot.pause(0.2)
        assert p.text == "/cd sub/" and app.popup_items == ["sub/deep"]
        p.clear()
        await pilot.pause(0.2)
        assert not app.popup_open
        await send(app, pilot, "/cd -", 0.5)
        assert await until(pilot, lambda: app.agent.root == ws.resolve())
        assert len(app.agent.messages) == n
        await send(app, pilot, "/cd ~", 0.3)                   # $HOME is refused, nothing changes
        assert app.agent.root == ws.resolve()
        await send(app, pilot, "/cd", 0.3)                     # no argument: the project picker
        from hermeticus.picker import ProjectScreen
        assert isinstance(app.screen, ProjectScreen)
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert not isinstance(app.screen, ProjectScreen) and app.agent.root == ws.resolve()
    run_app(ws, server, t)


def test_mascot_sprite_frames():
    from rich.cells import cell_len

    from hermeticus import mascot
    assert mascot.pose_for("writing") == "dance" and mascot.pose_for("running bash") == "hammer"
    assert mascot.pose_for("running read") == "search" and mascot.pose_for("waiting for you") == "wave"
    assert mascot.pose_for("") == "idle" and mascot.pose_for("prefill") == "read"
    for pose, (_, frames) in mascot.POSES.items():
        for i in range(len(frames)):
            g = mascot.grid(pose, i)
            assert len(g) == mascot.H and {len(r) for r in g} == {mascot.W}
            assert set("".join(g)) <= set(mascot.PALETTE) | {"."}, pose
            lines = mascot.frame(pose, i).plain.split("\n")
            assert len(lines) == mascot.H // 2 and {cell_len(l) for l in lines} == {mascot.W}
    assert mascot.grid("dance", 0) != mascot.grid("dance", 1)          # the wing moves


def test_mascot_follows_the_phase(ws, server):
    async def t(app, pilot):
        angel = app.query_one("#angel")
        app.tick_spinner()
        assert angel.display and app.m_pose == "idle"
        app.busy, app.phase = True, "thinking"
        app.tick_spinner()
        assert app.m_pose == "think"
        app.phase = "writing"
        for _ in range(5):
            app.stream_tokens += 3
            app.tick_spinner()
        assert app.m_pose == "dance" and app.m_frame >= 3        # one wing beat per few tokens
        app.busy = False
        await send(app, pilot, "/mascot", 0.2)
        app.tick_spinner()
        assert not angel.display
    run_app(ws, server, t)


def test_mascot_hidden_without_sidebar(ws, server):
    async def t(app, pilot):
        app.tick_spinner()
        assert not app.query_one("#angel").display
    run_app(ws, server, t, size=(150, 30))                        # too short for the sprite
    run_app(ws, server, t, size=(90, 44))                         # no sidebar


def test_generic_openai_server_works_with_honest_status(ws, server):
    import mock_server
    mock_server.STATE["generic"] = True
    try:
        async def t(app, pilot):
            assert app.online and app.agent.server.model == "generic-7b" and not app.agent.server.build
            infos = " ".join(str(w.render()) for w in app.query(".info"))
            assert "not llama-server" in infos and "no llama-server answers" not in infos
            await send(app, pilot, "look around", 0.3)
            assert await until(pilot, lambda: not app.busy)
            assert app.agent.messages[-1]["role"] == "assistant"
            st = app.agent.stats
            assert st.requests == 2 and st.ctx > 0 and st.cache_n > 0      # from OpenAI "usage"
            app.refresh_bars()
            assert "100%" not in str(app.query_one("#ll-r").render())     # unknown n_ctx: no fake full bar
        run_app(ws, server, t)
    finally:
        mock_server.STATE["generic"] = False


def test_cd_parks_and_restores_the_prompt_cache(ws, server, tmp_path):
    import mock_server
    other = tmp_path / "other"
    other.mkdir()
    mock_server.STATE["slots"] = True

    async def t(app, pilot):
        await send(app, pilot, "look around", 0.2)
        assert await until(pilot, lambda: not app.busy)
        await send(app, pilot, f"/cd {other}", 0.5)
        assert await until(pilot, lambda: app.agent.root == other.resolve())
        assert [a for a, _ in mock_server.STATE["slot_calls"]] == ["save"]
        await send(app, pilot, "look here", 0.2)                   # the slot now holds another prompt
        assert await until(pilot, lambda: not app.busy)
        await send(app, pilot, "/cd -", 0.5)
        assert await until(pilot, lambda: app.agent.root == ws.resolve())
        assert await until(pilot, lambda: any(a == "restore" for a, _ in mock_server.STATE["slot_calls"]))
        infos = " ".join(str(w.render()) for w in app.query(".info"))
        assert "prompt cache restored" in infos
        before = app.agent.stats.cache_n
        await send(app, pilot, "look again", 0.2)
        assert await until(pilot, lambda: not app.busy)
        assert app.agent.stats.last.cache_n > 0 and app.agent.stats.cache_n > before   # prefix was warm
    run_app(ws, server, t)


def test_cd_without_slot_support_just_works(ws, server, tmp_path):
    import mock_server
    other = tmp_path / "other"
    other.mkdir()

    async def t(app, pilot):
        await send(app, pilot, "look around", 0.2)
        assert await until(pilot, lambda: not app.busy)
        await send(app, pilot, f"/cd {other}", 0.5)
        assert await until(pilot, lambda: app.agent.root == other.resolve())
        await send(app, pilot, "/cd -", 0.5)
        assert await until(pilot, lambda: app.agent.root == ws.resolve())
        assert "prompt cache restored" not in " ".join(str(w.render()) for w in app.query(".info"))
    run_app(ws, server, t)


def test_picker_templates(tmp_path, monkeypatch, server):
    from hermeticus import config
    from hermeticus.picker import ProjectPicker, templates
    home = tmp_path / "home"
    (home / "Projects").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    tpl = config.CONFIG_PATH.parent / "templates" / "web"
    (tpl / "static").mkdir(parents=True)
    (tpl / "{{name}}.html").write_text("<title>{{name}}</title>\n")
    (tpl / "static" / "logo.bin").write_bytes(b"\x00\xffPNG")
    (tpl / "run.sh").write_text("#!/bin/sh\necho {{module}}\n")
    (tpl / "run.sh").chmod(0o755)
    assert templates() == ["", "python", "c", "web"]

    async def pick(keys):
        app = ProjectPicker(Config(url=server))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.2)
            await pilot.press(*keys)
            await pilot.pause(0.3)
        return app.return_value
    got = asyncio.run(pick(["ctrl+t", "ctrl+t"] + list("hello-c") + ["enter"]))   # empty -> python -> c
    root = Path(got)
    assert (root / "Makefile").is_file() and "hello-c" in (root / "src" / "main.c").read_text()
    got = asyncio.run(pick(["ctrl+t"] * 3 + list("my-site") + ["enter"]))          # -> web
    root = Path(got)
    assert (root / "my-site.html").read_text() == "<title>my-site</title>\n"
    assert (root / "static" / "logo.bin").read_bytes() == b"\x00\xffPNG"
    assert "my_site" in (root / "run.sh").read_text() and (root / "run.sh").stat().st_mode & 0o111


def test_small_angel_without_sidebar(ws, server):
    async def t(app, pilot):
        mini = app.query_one("#mini")
        app.tick_spinner()
        assert not mini.display                                   # idle: nothing next to the input
        app.busy, app.phase = True, "writing"
        for _ in range(3):
            app.stream_tokens += 3
            app.tick_spinner()
        assert mini.display and not app.query_one("#angel").display
        assert len(mini.render().plain.splitlines()) == 7 and app.m_pose == "dance"
        app.busy, app.mascot_until = False, 0
        app.tick_spinner()
        assert not mini.display
    run_app(ws, server, t, size=(90, 40))


def test_commands_with_choices_open_a_menu(ws, server):
    from hermeticus import agent as agent_mod
    from hermeticus.tui import HermeticusApp, PickerScreen

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)

            async def send(text):
                p = app.query_one("#prompt")
                p.load_text(text)
                p.move_cursor(p.document.end)
                await pilot.press("enter")
                await pilot.pause(0.4)
            await send("/approve")
            assert isinstance(app.screen, PickerScreen) and app.screen.title_text == "Approvals"
            await pilot.press("down", "enter")
            await pilot.pause(0.4)
            assert app.cfg.approve == "edits"
            await send("/sandbox")
            assert isinstance(app.screen, PickerScreen)
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert app.cfg.sandbox == "strict"
            await send("/ctx")
            await pilot.press("enter")                               # "show the cost": no restart, no loop
            await pilot.pause(0.5)
            assert not isinstance(app.screen, PickerScreen)
            await send("/approve ask")                               # with an argument: no menu
            assert not isinstance(app.screen, PickerScreen) and app.cfg.approve == "ask"
            agent_mod.save_approval(app.agent.root, "bash:cargo")
            await send("/approve")
            assert any(v == "forget" for _, v in app.screen.items)
            await pilot.press("end", "enter")
            await pilot.pause(0.4)
            assert agent_mod.saved_approvals(app.agent.root) == set()
    asyncio.run(main())


def test_always_in_this_project_is_remembered(ws, server):
    from hermeticus.agent import Agent
    from hermeticus.tools import needs_approval

    class UI:
        def __getattr__(self, name):
            return lambda *a, **k: None

        async def confirm(self, name, args):
            return "p"
    a = Agent(Config(url=server, workdir=str(ws)), UI())
    asyncio.run(a._run_tool("bash", {"cmd": "true"}, []))
    assert "bash:true" in Agent(Config(url=server, workdir=str(ws)), UI()).allowed
    assert not needs_approval("bash", {"cmd": "true"}, Agent(Config(url=server, workdir=str(ws)), UI()).allowed)
