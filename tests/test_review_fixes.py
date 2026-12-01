# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Regression tests for the code review of 0.8.0 (one per finding)."""
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import mock_ollama
import pytest

from hermeticus import server as srv
from hermeticus.agent import Agent
from hermeticus.config import Config
from hermeticus.llm import OllamaClient

MOCK = str(Path(__file__).parent / "mock_server.py")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, t: float = 5.0) -> None:
    for _ in range(int(t / 0.05)):
        try:
            socket.create_connection(("127.0.0.1", port), 0.1).close()
            return
        except OSError:
            time.sleep(0.05)


@pytest.fixture
def ollama():
    s = mock_ollama.start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(srv, "gpus", lambda *a: [])
    yield
    for f in (tmp_path / "state").glob("server-*.json"):
        srv.stop(json.loads(f.read_text())["pid"])


async def until(pilot, cond, t=15.0):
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


# 1 ------------------------------------------------------------------------------------------------
def test_prompt_typed_while_an_ollama_profile_loads_goes_to_ollama(ws, ollama, monkeypatch):
    from hermeticus.tui import HermeticusApp
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(f'[profiles.qwen]\nbackend = "ollama"\nurl = "{ollama}"\nmodel = "qwen-mock:7b"\n')
    real_ready = srv._ollama_ready

    async def slow_ready(*a, **k):
        await asyncio.sleep(3.0)
        await real_ready(*a, **k)
    monkeypatch.setattr(srv, "_ollama_ready", slow_ready)

    async def main():
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{free_port()}", workdir=str(ws), server_autostart="never"))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.8)
            await send(app, pilot, "/server start qwen")
            assert await until(pilot, lambda: app.busy)
            await send(app, pilot, "look around")                     # typed while the model loads
            assert app.queue == ["look around"]
            assert await until(pilot, lambda: not app.busy and not app.queue and
                               any(m["role"] == "assistant" and "Done" in (m.get("content") or "")
                                   for m in app.agent.messages))
            assert isinstance(app.agent.client, OllamaClient)
            assert any(m.get("content") == "look around" for r in mock_ollama.STATE["requests"] for m in r["messages"])
            assert "closed" not in infos(app) and "error" not in infos(app)
    asyncio.run(main())


# 2 ------------------------------------------------------------------------------------------------
def test_waits_for_a_loading_llama_server_instead_of_switching_to_ollama(ws, ollama, monkeypatch):
    from hermeticus.tui import HermeticusApp
    port = free_port()
    proc = subprocess.Popen([sys.executable, MOCK, str(port), "--mock-delay", "2.5"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_port(port)
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "OLLAMA_PORT", int(ollama.rsplit(":", 1)[1]))
    try:
        async def main():
            app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
            async with app.run_test(size=(150, 44)) as pilot:
                assert await until(pilot, lambda: app.busy and app.phase == "server loading", 5)
                assert "still loading its model" in infos(app)
                await send(app, pilot, "look around")                 # queued until the model is ready
                assert app.queue == ["look around"]
                assert await until(pilot, lambda: app.online and not app.busy and not app.queue, 10)
                assert app.agent.server.backend == "llama.cpp" and app.cfg.url == f"http://127.0.0.1:{port}"
                assert "using Ollama" not in infos(app)
                assert await until(pilot, lambda: not app.busy
                                   and any(m["role"] == "assistant" for m in app.agent.messages))
        asyncio.run(main())
    finally:
        proc.kill()
        proc.wait()


# 3 ------------------------------------------------------------------------------------------------
def test_enable_refuses_ports_held_by_invisible_or_ollama_services(ollama, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(srv, "_systemctl", lambda *a: calls.append(a) or type("R", (), {"returncode": 0,
                                                                                        "stdout": "", "stderr": ""})())
    model = tmp_path / "m.gguf"
    model.write_text("x")
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(f'[profiles.llm]\nbin = "/bin/sh"\nmodel = "{model}"\nport = 9333\n'
                                f'[profiles.qwen]\nbackend = "ollama"\nurl = "{ollama}"\nmodel = "qwen-mock:7b"\n')
    monkeypatch.setattr(srv, "pid_for_port", lambda port: 0)
    monkeypatch.setattr(srv, "port_listening", lambda port: True)              # e.g. root's ollama.service
    ok, msg = srv.enable("llm")
    assert not ok and "another user" in msg
    monkeypatch.setattr(srv, "port_listening", lambda port: False)
    ok, msg = srv.enable("qwen")
    assert not ok and "already runs" in msg
    assert not any(c[0] == "enable" for c in calls)


# 4 ------------------------------------------------------------------------------------------------
def test_bench_sweep_names_and_restarts_the_users_systemd_unit(ws, tmp_path, monkeypatch):
    from hermeticus.tui import HermeticusApp, PickerScreen
    port = free_port()
    model = tmp_path / "tiny.gguf"
    model.write_text("gguf")
    b = tmp_path / "bin" / "llama-server"
    b.parent.mkdir()
    b.write_text(f"#!/bin/sh\nexec {sys.executable} {MOCK} \"$@\"\n")
    b.chmod(0o755)
    lb = b.with_name("llama-bench")
    lb.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'fake_llama_bench.py'} \"$@\"\n")
    lb.chmod(0o755)
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(f'[profiles.noumen]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n')
    procs = [subprocess.Popen([sys.executable, MOCK, "--port", str(port)], stdout=subprocess.DEVNULL)]
    wait_port(port)
    unit_calls = []
    # the external server stands in for noumen.service; nothing here may reach the real systemctl
    monkeypatch.setattr(srv, "unit_of", lambda pid: "noumen.service" if pid == procs[0].pid else "")
    monkeypatch.setattr(srv, "_systemctl", lambda *a: pytest.fail(f"real systemctl {a}"))
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))

    def fake_stop(pid, timeout=15):
        os.kill(pid, signal.SIGTERM)
        for p in procs:
            if p.pid == pid:
                p.wait()
        return True

    async def fake_start_unit(unit, url, timeout=600, on_progress=None):
        unit_calls.append((unit, url))
        procs.append(subprocess.Popen([sys.executable, MOCK, "--port", str(port)], stdout=subprocess.DEVNULL))
        await asyncio.to_thread(wait_port, port)
    monkeypatch.setattr(srv, "stop", fake_stop)
    monkeypatch.setattr(srv, "start_unit", fake_start_unit)
    try:
        async def main():
            app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
            async with app.run_test(size=(150, 44)) as pilot:
                assert await until(pilot, lambda: app.online and app.detected is not None)
                await send(app, pilot, "/bench sweep")
                assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
                assert "systemd unit noumen.service" in app.screen.title_text
                await pilot.press("enter")
                assert await until(pilot, lambda: isinstance(app.screen, PickerScreen) and "winner" in app.screen.title_text)
                await pilot.press("escape")                          # keep the profile as it is
                assert await until(pilot, lambda: unit_calls and app.online and not app.busy)
                assert unit_calls == [("noumen.service", f"http://127.0.0.1:{port}")]
                assert srv.running("noumen") is None                 # the profile was not started instead
                assert "noumen.service is running again" in infos(app)
        asyncio.run(main())
    finally:
        for p in procs:
            p.kill()
            p.wait()


# 5 ------------------------------------------------------------------------------------------------
def test_restart_of_an_ollama_profile_reloads_without_touching_processes(ws, ollama, monkeypatch):
    from hermeticus.tui import HermeticusApp, PickerScreen
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(f'[profiles.qwen]\nbackend = "ollama"\nurl = "{ollama}"\nmodel = "qwen-mock:7b"\n')
    monkeypatch.setattr(srv, "stop", lambda *a, **k: pytest.fail("no process may be stopped"))

    async def main():
        app = HermeticusApp(Config(url=ollama, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: app.online)
            await send(app, pilot, "/server restart qwen")
            assert await until(pilot, lambda: not app.busy and mock_ollama.STATE["loaded"] == ["qwen-mock:7b"])
            keep = [g.get("keep_alive") for g in mock_ollama.STATE["generate"]]
            assert keep[0] == 0 and keep[-1] == "30m"                  # unload, then load
            assert not isinstance(app.screen, PickerScreen)
    asyncio.run(main())


# 6 ------------------------------------------------------------------------------------------------
def test_profile_writes_keep_comments_tables_and_floats(tmp_path):
    p = tmp_path / "servers.toml"
    p.write_text('# my notes\ndefault = "a"\n\n[defaults]\nx = 1\n\n[profiles.a]\n# keep me\nctx = 4096\n'
                 'temp = 0.7\n\n[profiles.b]\nmodel = "m"\n')
    srv.update_profile("a", p, ctx=8192, args=["-fa", "on"])
    srv.save_profile("c", {"backend": "ollama", "model": "q"}, p)
    text = p.read_text()
    data = tomllib.loads(text)
    assert "# my notes" in text and "# keep me" in text and data["defaults"] == {"x": 1}
    assert data["profiles"]["a"] == {"ctx": 8192, "temp": 0.7, "args": ["-fa", "on"]}
    assert data["profiles"]["b"] == {"model": "m"} and data["profiles"]["c"]["model"] == "q"
    with pytest.raises(KeyError):
        srv.update_profile("nosuch", p, ctx=1)


# 7 + 8 --------------------------------------------------------------------------------------------
def test_two_add_dirs_are_both_told_and_notes_never_become_the_title(ws, tmp_path):
    from hermeticus.tui import HermeticusApp
    sys.path.insert(0, str(Path(__file__).parent))
    import mock_server
    srv_ = mock_server.start()
    a_dir, b_dir = tmp_path / "liba", tmp_path / "libb"
    a_dir.mkdir()
    b_dir.mkdir()
    try:
        async def main():
            app = HermeticusApp(Config(url=f"http://127.0.0.1:{srv_.server_address[1]}", workdir=str(ws)))
            async with app.run_test(size=(150, 44)) as pilot:
                await pilot.pause(0.5)
                await send(app, pilot, f"/add-dir {a_dir}")
                await send(app, pilot, f"/add-dir {b_dir}")
                await send(app, pilot, "look around")
                assert await until(pilot, lambda: not app.busy)
                first = next(m["content"] for m in app.agent.messages if m["role"] == "user")
                assert str(a_dir) in first and str(b_dir) in first
                assert app.agent.title == "look around"
        asyncio.run(main())
    finally:
        srv_.shutdown()


# 9 ------------------------------------------------------------------------------------------------
def test_ollama_context_is_capped_the_same_everywhere(ws, ollama):
    class UI:
        def __getattr__(self, name):
            return lambda *a: None

        async def confirm(self, *a):
            return "y"

        async def ask(self, *a):
            return ""
    a = Agent(Config(url=ollama, workdir=str(ws), ollama_ctx=65536), UI())
    si = asyncio.run(a.connect())
    assert si.n_ctx == 32768 == a.client.ctx                         # trained for 32k
    asyncio.run(a.turn("look around"))
    assert {r["options"]["num_ctx"] for r in mock_ollama.STATE["requests"]} == {32768}
    asyncio.run(a.close())


# 10 -----------------------------------------------------------------------------------------------
def test_sessions_index_reads_each_file_once(ws, monkeypatch):
    from hermeticus import agent as agent_mod

    class UI:
        def __getattr__(self, name):
            return lambda *a: None
    a = Agent(Config(workdir=str(ws)), UI())
    folder = agent_mod.DATA_DIR / "sessions"
    for i in range(3):
        a.reset()
        a.session_file = folder / f"2026010{i}-000000.json"
        a.messages.append({"role": "user", "content": f"task {i}"})
        a.save()
    assert [s["title"] for s in Agent.sessions()] == ["task 2", "task 1", "task 0"]
    assert (folder / "index.cache").is_file()
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(self.name) or real(self, *a, **k))
    Agent.sessions(ws.resolve())
    assert reads == ["index.cache"]                                   # no session file parsed again
    time.sleep(0.01)
    d = json.loads(real(folder / "20260101-000000.json"))
    d["title"] = "renamed"
    (folder / "20260101-000000.json").write_text(json.dumps(d))
    (folder / "20260100-000000.json").unlink()
    titles = [s["title"] for s in Agent.sessions()]
    assert titles == ["task 2", "renamed"]
