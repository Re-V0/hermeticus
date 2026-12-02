# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Ollama as a full backend (native API): tools, context size per request, thinking, profiles."""
import asyncio
import json

import mock_ollama
import pytest

from hermeticus import server as srv
from hermeticus.agent import Agent
from hermeticus.config import Config
from hermeticus.llm import OllamaClient, to_ollama


@pytest.fixture
def ollama():
    s = mock_ollama.start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


class UI:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *a: self.events.append((name, a))

    async def confirm(self, name, args):
        return "y"

    async def ask(self, q, opts):
        return "ok"


def test_history_conversion():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "reasoning_content": "hmm",
             "tool_calls": [{"id": "c0", "function": {"name": "ls", "arguments": '{"path": "src"}'}},
                            {"id": "c1", "function": {"name": "read", "arguments": "{broken"}}]},
            {"role": "tool", "tool_call_id": "c0", "name": "ls", "content": "a.py"}]
    out = to_ollama(msgs)
    assert out[2]["tool_calls"][0]["function"]["arguments"] == {"path": "src"}
    assert out[2]["tool_calls"][1]["function"]["arguments"] == {} and out[2]["thinking"] == "hmm"
    assert out[3] == {"role": "tool", "content": "a.py", "tool_name": "ls"}


def test_agent_runs_tools_over_ollama(ws, ollama):
    a = Agent(Config(url=ollama + "/v1", workdir=str(ws), ollama_ctx=8192, effort="low"), UI())
    si = asyncio.run(a.connect())
    assert isinstance(a.client, OllamaClient) and si.backend == "ollama" and si.model == "qwen-mock:7b"
    assert si.n_ctx == 8192 and si.build == "ollama 0.40.17" and si.meta["qwen2.block_count"] == 4
    asyncio.run(a.turn("look around"))
    reqs = mock_ollama.STATE["requests"]
    assert all(r["options"]["num_ctx"] == 8192 for r in reqs) and len(reqs) >= 2
    assert "think" not in reqs[-1]                            # model without thinking: never sent
    tool_msg = next(m for m in reqs[-1]["messages"] if m["role"] == "tool")
    assert tool_msg["tool_name"] == "ls" and "a.txt" in tool_msg["content"]
    assert a.messages[-1]["role"] == "assistant" and "Done" in a.messages[-1]["content"]
    assert a.stats.prompt_n == 80 and a.stats.gen_n == 24 and a.stats.ctx > 0
    asyncio.run(a.close())


def test_thinking_models_get_think_and_fallback_works(ws, ollama):
    mock_ollama.STATE["thinking"] = True
    a = Agent(Config(url=ollama, workdir=str(ws), effort="high"), UI())
    asyncio.run(a.connect())
    asyncio.run(a.turn("look around"))
    assert mock_ollama.STATE["requests"][0]["think"] is True
    assert any(m.get("reasoning_content") for m in a.messages if m["role"] == "assistant")
    mock_ollama.STATE["thinking"] = False                    # model swapped for one without thinking
    a.client.think_ok = True
    asyncio.run(a.turn("look again"))                         # 400 -> retried without think
    assert a.messages[-1]["role"] == "assistant" and a.client.think_ok is False
    asyncio.run(a.close())


def test_tui_ollama_ctx_profile_and_fallback(ws, ollama, monkeypatch):
    from hermeticus.tui import HermeticusApp
    port = int(ollama.rsplit(":", 1)[1])
    monkeypatch.setattr(srv, "OLLAMA_PORT", port)
    monkeypatch.setattr(srv, "gpus", lambda *a: [])
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(f'[profiles.qwen]\nbackend = "ollama"\nurl = "{ollama}"\nmodel = "qwen-mock:7b"\n'
                                f'ctx = 12288\n')

    async def until(pilot, cond, t=10.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def send(app, pilot, text, wait=0.4):
        p = app.query_one("#prompt")
        p.load_text(text)
        p.move_cursor(p.document.end)
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(wait)

    async def main():
        app = HermeticusApp(Config(url="http://127.0.0.1:1", workdir=str(ws), server_autostart="never"))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: app.online and app.agent.server.backend == "ollama")
            infos = " ".join(str(w.render()) for w in app.query(".info"))
            assert "using Ollama 0.40.17" in infos
            assert await until(pilot, lambda: "ollama 0.40.17" in str(app.query_one("#welcome-text").render()))
            await send(app, pilot, "/ctx")
            await pilot.press("enter")                       # the menu's first item: show
            await pilot.pause(0.5)
            assert "KV cache estimate" in str(app.query(".note").last().render())
            await send(app, pilot, "/ctx 32k")
            assert app.agent.server.n_ctx == 32768 and app.cfg.ollama_ctx == 32768
            assert srv.load_profiles()["profiles"]["qwen"]["ctx"] == 32768     # saved in its profile
            await send(app, pilot, "look around", 0.2)
            assert await until(pilot, lambda: not app.busy)
            assert mock_ollama.STATE["requests"][-1]["options"]["num_ctx"] == 32768
            await send(app, pilot, "/server stop qwen")
            assert await until(pilot, lambda: any(g.get("keep_alive") == 0 for g in mock_ollama.STATE["generate"]))
            assert mock_ollama.STATE["loaded"] == []
            await send(app, pilot, "/server start qwen")
            assert await until(pilot, lambda: mock_ollama.STATE["loaded"] == ["qwen-mock:7b"] and not app.busy)
            load = [g for g in mock_ollama.STATE["generate"] if g.get("keep_alive") != 0][-1]
            assert load["options"]["num_ctx"] == 32768
            assert await until(pilot, lambda: app.online and app.agent.server.backend == "ollama")
    asyncio.run(main())


def test_missing_ollama_model_explains_pull(ollama):
    p = srv.Profile("x", backend="ollama", bin="ollama", model="nope:1b", host="127.0.0.1",
                    port=int(ollama.rsplit(":", 1)[1]))
    assert p.url == ollama and srv.start(p) == 0             # already running: nothing launched
    with pytest.raises(srv.ServerStartError, match="ollama pull nope:1b"):
        asyncio.run(srv.wait_ready(p, 0))


# ---------------------------------------------------------------- choosing a model
def run_ollama_app(ws, url, test, **cfg):
    from hermeticus.tui import HermeticusApp

    async def main():
        app = HermeticusApp(Config(url=url, workdir=str(ws), **cfg))
        async with app.run_test(size=(150, 44)) as pilot:
            await test(app, pilot)
    asyncio.run(main())


async def until(pilot, cond, t=8.0):
    for _ in range(int(t / 0.1)):
        if cond():
            return True
        await pilot.pause(0.1)
    return False


def test_startup_asks_which_model_when_nothing_is_loaded(ws, ollama):
    from hermeticus import config
    from hermeticus.tui import PickerScreen
    mock_ollama.STATE["models"] = ["qwen-mock:7b", "llama-mock:3b"]

    async def t(app, pilot):
        assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
        assert "which model" in app.screen.title_text and len(app.screen.items) == 2
        await pilot.press("down", "enter")
        assert await until(pilot, lambda: app.agent.server.model == "llama-mock:3b")
        assert app.cfg.ollama_last_model == "llama-mock:3b"
        assert 'ollama_last_model = "llama-mock:3b"' in config.CONFIG_PATH.read_text()
        assert not any(g.get("keep_alive") == "30m" for g in mock_ollama.STATE["generate"])   # nothing loaded
        p = app.query_one("#prompt")
        p.load_text("look around")
        p.move_cursor(p.document.end)
        await pilot.press("enter")
        assert await until(pilot, lambda: not app.busy and mock_ollama.STATE["requests"])
        assert mock_ollama.STATE["requests"][-1]["model"] == "llama-mock:3b"
    run_ollama_app(ws, ollama, t)


def test_no_question_when_loaded_configured_last_or_first(ws, ollama):
    from hermeticus.tui import PickerScreen
    mock_ollama.STATE["models"] = ["qwen-mock:7b", "llama-mock:3b"]
    cases = [({}, ["llama-mock:3b"], "llama-mock:3b", "loaded"),                    # already in VRAM
             ({"model": "qwen-mock:7b"}, [], "qwen-mock:7b", "config"),              # -m / config
             ({"ollama_model_pick": "last", "ollama_last_model": "llama-mock:3b"}, [], "llama-mock:3b", "last"),
             ({"ollama_model_pick": "first"}, [], "qwen-mock:7b", "first")]
    for cfg, loaded, want, source in cases:
        mock_ollama.STATE["loaded"] = list(loaded)

        async def t(app, pilot):
            assert await until(pilot, lambda: app.online)
            await pilot.pause(0.5)
            assert not isinstance(app.screen, PickerScreen), cfg
            assert app.agent.server.model == want and app.agent.client.source == source
        run_ollama_app(ws, ollama, t, **cfg)


def test_model_command_picks_and_switches(ws, ollama):
    from hermeticus.tui import PickerScreen
    mock_ollama.STATE["models"] = ["qwen-mock:7b", "llama-mock:3b"]
    mock_ollama.STATE["loaded"] = ["qwen-mock:7b"]

    async def t(app, pilot):
        assert await until(pilot, lambda: app.online and app.agent.server.model == "qwen-mock:7b")
        p = app.query_one("#prompt")
        p.load_text("/model")
        p.move_cursor(p.document.end)
        await pilot.press("enter")
        assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
        labels = " ".join(label for label, _ in app.screen.items)
        assert "current" in labels and "loaded" in labels and "Reconnect" in labels
        await pilot.press("down", "enter")                          # llama-mock:3b
        assert await until(pilot, lambda: app.agent.server.model == "llama-mock:3b")
        # the previous model was unloaded (VRAM), the new one is NOT loaded until the next message
        assert {"model": "qwen-mock:7b", "keep_alive": 0} in mock_ollama.STATE["generate"]
        assert not any(g.get("keep_alive") == "30m" for g in mock_ollama.STATE["generate"])
        assert "Ollama loads it with your next message" in " ".join(str(w.render()) for w in app.query(".info"))
        p.load_text("/model qwen-mock:7b")
        p.move_cursor(p.document.end)
        await pilot.press("enter")
        assert await until(pilot, lambda: app.agent.server.model == "qwen-mock:7b")
        p.load_text("/model nope")
        p.move_cursor(p.document.end)
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert "no Ollama model or llama.cpp profile named 'nope'" in " ".join(
            str(w.render()) for w in app.query(".info"))
    run_ollama_app(ws, ollama, t)


def test_first_run_with_only_ollama_asks_which_model(ws, ollama, monkeypatch):
    """Default settings, no llama-server, no profile: Ollama is found by the fallback, and the question
    must come there too (it used to take the first installed model silently)."""
    from hermeticus import server as srv
    from hermeticus.tui import PickerScreen
    mock_ollama.STATE["models"] = ["big-mock:30b", "llama-mock:3b"]
    monkeypatch.setattr(srv, "OLLAMA_PORT", int(ollama.rsplit(":", 1)[1]))

    async def t(app, pilot):
        assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
        assert "which model" in app.screen.title_text
        await pilot.press("down", "enter")
        assert await until(pilot, lambda: app.agent.server.model == "llama-mock:3b" and app.online)
        assert not any(g.get("keep_alive") == "30m" for g in mock_ollama.STATE["generate"])
    run_ollama_app(ws, "http://127.0.0.1:1", t)


def test_first_run_without_any_server_stops_saying_connecting(ws, ollama):
    async def t(app, pilot):
        assert await until(pilot, lambda: app.tried)
        await pilot.pause(0.2)
        assert "no model server" in app._welcome() and "connecting" not in app._welcome() and not app.online
    run_ollama_app(ws, "http://127.0.0.1:1", t)
