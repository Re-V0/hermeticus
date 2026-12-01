# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""First-run setup: searching for binaries and models, the profile it builds, and the screens.
fake binaries only; nothing real is started."""
import asyncio
import os
import struct
import sys
import time
from pathlib import Path

import pytest

from hermeticus import gguf, server as srv, setup
from hermeticus.config import Config
from test_server import free_port

HELP = "-c, --ctx-size N\n-np, --parallel N\n--jinja, --no-jinja\n-cram, --cache-ram N\n"


def gguf_file(path: Path, arch: str = "llama", size: int = 60 << 20, ctx: int = 65536) -> Path:
    def s(t: str) -> bytes:
        return struct.pack("<Q", len(t)) + t.encode()

    def kv(key: str, value) -> bytes:
        return s(key) + (struct.pack("<I", 8) + s(value) if isinstance(value, str) else struct.pack("<II", 4, value))
    items = [("general.architecture", arch), ("general.name", path.stem), (f"{arch}.block_count", 4),
             (f"{arch}.context_length", ctx), (f"{arch}.embedding_length", 1024),
             (f"{arch}.attention.head_count", 16), (f"{arch}.attention.head_count_kv", 4)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(kv(k, v) for k, v in items))
        f.truncate(size)                                   # sparse: takes no disk space
    return path


def fake_server(path: Path, body: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body or f"#!/bin/sh\n/bin/cat <<'X'\n{HELP}X\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("PATH", f"{h / 'bin'}:/usr/local/empty")
    monkeypatch.setattr(setup, "available_memory", lambda: 64 << 30)
    monkeypatch.setattr(setup, "BIN_PATHS", ())           # never the real llama-server of this computer
    gguf.metadata.cache_clear()
    return h


# ---------------------------------------------------------------- searching
def test_find_models_and_binaries(home):
    good = gguf_file(home / "models" / "coder.gguf")
    hf = home / ".cache/huggingface/hub/models--x/blobs/abc"
    gguf_file(hf)
    snap = home / ".cache/huggingface/hub/models--x/snapshots/1/hf-model.gguf"
    snap.parent.mkdir(parents=True)
    snap.symlink_to(hf)
    gguf_file(home / "a/split-00001-of-00002.gguf")
    gguf_file(home / "a/split-00002-of-00002.gguf")
    gguf_file(home / "b/partial-00001-of-00002.gguf")                     # second part missing
    gguf_file(home / "a/mmproj-f16.gguf", arch="clip")
    gguf_file(home / "a/projector.gguf", arch="clip")
    gguf_file(home / "a/embed.gguf", arch="bert")
    gguf_file(home / "a/tiny.gguf", size=1 << 20)
    gguf_file(home / ".secret/hidden.gguf")
    gguf_file(home / "a/node_modules/x.gguf")
    broken = home / "a/broken.gguf"
    broken.write_bytes(b"nope")
    os.truncate(broken, 60 << 20)
    (home / "loop").symlink_to(home)
    fake_server(home / "src/llama.cpp/build/bin/llama-server")
    (home / "src/llama-server").mkdir()                                   # a directory is no binary
    f = setup.find(home)
    assert f.complete and [b.parent.name for b in f.binaries] == ["bin"]
    by_name = {m.path.name: m for m in f.models}
    assert set(by_name) == {"coder.gguf", "hf-model.gguf", "split-00001-of-00002.gguf"}
    assert by_name["split-00001-of-00002.gguf"].size == 120 << 20 and by_name["coder.gguf"].path == good
    on_path = fake_server(home / "bin" / "llama-server")
    assert setup.find(home).binaries[0] == on_path                         # PATH comes first


def test_search_has_a_time_limit(home):
    gguf_file(home / "models" / "m.gguf")
    assert not setup.find(home, seconds=-1).complete


# ---------------------------------------------------------------- the profile
def test_context_suggestion_follows_memory_and_training(home):
    m = setup.load_model(gguf_file(home / "m.gguf", ctx=65536))
    assert setup.contexts(m) == [8192, 16384, 32768, 65536]
    assert setup.suggested_ctx(m, 0) == 32768 and setup.suggested_ctx(m, 1 << 40) == 32768
    assert setup.suggested_ctx(m, m.need(16384)) == 16384
    assert setup.suggested_ctx(m, 1) == 8192                              # nothing fits: the smallest
    small = setup.load_model(gguf_file(home / "s.gguf", ctx=4096))
    assert setup.contexts(small) == [4096] and setup.suggested_ctx(small, 0) == 4096


def test_profile_uses_only_flags_the_server_knows(home):
    m = setup.load_model(gguf_file(home / "My Model.Q4_K_M.gguf"))
    b = fake_server(home / "bin/llama-server")
    text, problem = setup.server_help(b)
    assert not problem
    p = setup.make_profile(b, m, 8192, 8085, text)
    assert p["args"] == ["-np", "1", "--jinja", "--cache-ram", "1024"] and p["port"] == 8085
    assert setup.make_profile(b, m, 8192, 8085, "--ctx-size")["args"] == ["-np", "1"]
    assert setup.profile_name(m, {"my-model-q4_k_m"}) == "my-model-q4_k_m-2"
    srv.save_profile("x", p)
    loaded = srv.profiles()["x"]
    assert loaded.problem() == "" and str(m.path) in loaded.argv()


def test_broken_binary_is_reported(home):
    b = fake_server(home / "bin/llama-server", "#!/bin/sh\necho 'error while loading shared libraries: libx' >&2\nexit 127\n")
    assert "libx" in setup.server_help(b)[1]
    assert "cannot run" in setup.server_help(home / "none")[1]


def test_free_port_skips_a_used_one():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert setup.free_port(port) != port


# ---------------------------------------------------------------- the screens
def run_app(ws, test, **cfg):
    from hermeticus.tui import HermeticusApp

    async def main():
        app = HermeticusApp(Config(**{"url": f"http://127.0.0.1:{free_port()}", "workdir": str(ws), **cfg}))
        async with app.run_test(size=(150, 44)) as pilot:
            await test(app, pilot)
    asyncio.run(main())


async def until(pilot, cond, t=10.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        await pilot.pause(0.1)
    return False


def title(app) -> str:
    return getattr(app.screen, "title_text", "") or getattr(app.screen, "question", "")


def infos(app) -> str:
    return " ".join(str(w.render()) for w in app.query(".info"))


def test_wizard_from_start_to_a_running_server(ws, home):
    """Every screen, then a (fake) llama-server started from the saved profile and connected."""
    here = Path(__file__).parent
    body = (f"#!/bin/sh\ncase \"$*\" in *--help*) /bin/cat <<'X'\n{HELP}X\nexit 0;; esac\n"
            f"exec {sys.executable} {here / 'mock_server.py'} \"$@\"\n")
    fake_server(home / "bin" / "llama-server", body)
    gguf_file(home / "models" / "coder.gguf")

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("enter")                                        # set one up
        assert await until(pilot, lambda: "Which model" in title(app))    # one binary, from PATH: not asked
        await pilot.press("enter")
        assert await until(pilot, lambda: "Context size" in title(app))
        assert app.screen.items[app.screen.current][1] == "32768" and "fits" in app.screen.items[0][0]
        await pilot.press("enter")
        assert await until(pilot, lambda: "Profile 'coder'" in title(app))
        assert not srv.SERVERS_PATH.exists() and not app.started_pids     # nothing happened yet
        await pilot.press("enter")
        try:
            assert await until(pilot, lambda: app.online, 20), infos(app)
            p = srv.profiles()["coder"]
            assert p.ctx == 32768 and srv.default_profile() == "coder" and app.started_pids
        finally:
            for pid in app.started_pids:
                await asyncio.to_thread(srv.stop, pid, 5)
    run_app(ws, t)


def test_stray_binary_is_never_run_without_being_picked(ws, home):
    mark = home / "ran"
    fake_server(home / "repo" / "llama-server", f"#!/bin/sh\n/bin/touch {mark}\n")
    gguf_file(home / "models" / "coder.gguf")

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("enter")
        assert await until(pilot, lambda: "Which llama-server" in title(app))
        await pilot.press("escape")
        await pilot.pause(0.5)
        assert not mark.exists() and not srv.SERVERS_PATH.exists()
    run_app(ws, t)


def test_nothing_installed_gives_instructions(ws, home):
    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("enter")
        assert await until(pilot, lambda: "No llama-server found" in title(app))
        await pilot.press("escape")
        assert await until(pilot, lambda: "ollama.com" in infos(app) and "/setup" in infos(app))
        assert "No model server" not in title(app) and not srv.SERVERS_PATH.exists()
    run_app(ws, t)


def test_no_models_and_a_typed_path(ws, home):
    fake_server(home / "bin" / "llama-server")
    other = gguf_file(home / ".hidden" / "x.gguf")

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("enter")
        assert await until(pilot, lambda: "No GGUF models" in title(app))
        app.screen.query_one("#ask-in").value = str(other)
        await pilot.press("enter")
        assert await until(pilot, lambda: "Context size" in title(app))
        await pilot.press("enter")
        assert await until(pilot, lambda: "Profile 'x'" in title(app))
        await pilot.press("down", "enter")                                # save only
        assert await until(pilot, lambda: "x" in srv.profiles())
        assert not app.started_pids
    run_app(ws, t)


def test_connect_to_an_address(ws, home, server):
    from hermeticus import tui

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("down", "enter")
        assert await until(pilot, lambda: "Address" in title(app))
        app.screen.query_one("#ask-in").value = server.removeprefix("http://") + "/"
        await pilot.press("enter")
        assert await until(pilot, lambda: "Always connect" in title(app))
        await pilot.press("enter")
        assert await until(pilot, lambda: tui.CONFIG_PATH.exists() and f'url = "{server}"' in tui.CONFIG_PATH.read_text())
        assert app.online and app.cfg.url == server
    run_app(ws, t)


def test_a_wrong_address_keeps_the_old_one(ws, home):
    url = f"http://127.0.0.1:{free_port()}"

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("down", "enter")
        assert await until(pilot, lambda: "Address" in title(app))
        app.screen.query_one("#ask-in").value = "127.0.0.1:1"
        await pilot.press("enter")
        assert await until(pilot, lambda: "no model server answers" in infos(app))
        assert app.cfg.url == url and not app.online
    run_app(ws, t, url=url)


def test_the_offer_can_be_turned_off_for_good(ws, home):
    from hermeticus import tui

    async def t(app, pilot):
        assert await until(pilot, lambda: "What now" in title(app))
        await pilot.press("down", "down", "down", "enter")
        assert await until(pilot, lambda: tui.CONFIG_PATH.exists())
        assert "setup_offer = false" in tui.CONFIG_PATH.read_text()
    run_app(ws, t)

    async def quiet(app, pilot):
        assert await until(pilot, lambda: app.tried)
        await pilot.pause(0.3)
        assert not title(app) and "/setup" in infos(app)
    run_app(ws, quiet, setup_offer=False)
    run_app(ws, quiet, server_autostart="never")
    run_app(ws, quiet, url=f"http://127.0.0.2:{free_port()}")         # not this computer: its owner starts it


def test_ollama_without_models_says_what_to_do(ws, home, monkeypatch):
    import mock_ollama
    s = mock_ollama.start()
    monkeypatch.setattr(srv, "OLLAMA_PORT", s.server_address[1])
    mock_ollama.STATE["models"] = []

    async def t(app, pilot):
        assert await until(pilot, lambda: "ollama pull" in infos(app))
        assert not title(app)
    run_app(ws, t)
    s.shutdown()


def test_setup_command_works_any_time_but_not_while_busy(ws, home, server):
    fake_server(home / "bin" / "llama-server")
    gguf_file(home / "models" / "coder.gguf")

    async def t(app, pilot):
        assert await until(pilot, lambda: app.online)
        p = app.query_one("#prompt")
        p.load_text("/setup")
        p.move_cursor(p.document.end)
        await pilot.press("enter")
        assert await until(pilot, lambda: "Which model" in title(app))
        await pilot.press("escape")
        app.busy = True
        p.load_text("/setup")
        await pilot.pause(0.2)
        await pilot.press("enter")
        await pilot.pause(0.6)
        assert not title(app)
        app.busy = False
    run_app(ws, t, url=server)
