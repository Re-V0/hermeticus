# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Model server discovery: flags, /proc, GPUs, profiles, and the TUI around them."""
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from hermeticus import server as srv
from hermeticus.config import Config

REAL = ("/home/u/noumen/build-zen4/bin/llama-server -m /home/u/models/Inkling-2-Mini-AD-Q4_K.gguf "
        "--alias noumen --device Vulkan0,Vulkan1 --split-mode layer --fit on --fit-target 1024,1024 "
        "-c 32768 -np 1 -ctk q8_0 -ctv q8_0 -fa auto -b 256 -ub 128 --temp 1.0 --jinja "
        "--host 127.0.0.1 --port 8080").split()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_parse_flags_of_a_real_command_line():
    f = srv.parse_flags(REAL[1:])
    assert f["--model"].endswith("Q4_K.gguf") and f["--ctx-size"] == "32768"
    assert f["--cache-type-k"] == "q8_0" and f["--fit"] == "on" and f["--jinja"] is True
    assert f["--device"] == "Vulkan0,Vulkan1" and f["--parallel"] == "1"
    assert srv.parse_flags(["-ngl", "-1", "--swa-full", "--cache-reuse=256"]) == {
        "--n-gpu-layers": "-1", "--swa-full": True, "--cache-reuse": "256"}
    d = srv.Detected("http://127.0.0.1:8080", "llama.cpp", argv=REAL)
    t = " ".join(srv.tips(d))
    assert "--cache-reuse" in t and "--swa-full" in t and "--parallel" not in t
    assert srv.default_name(d) == "noumen"


def test_profile_roundtrip_reproduces_the_command(tmp_path):
    d = srv.Detected("http://127.0.0.1:8080", "llama.cpp", argv=REAL)
    prof = srv.profile_from(d)
    assert prof["bin"] == REAL[0] and prof["ctx"] == 32768 and prof["port"] == 8080
    assert prof["model"].endswith(".gguf") and "-c" not in prof["args"] and "--fit" in prof["args"]
    path = srv.save_profile("noumen", prof, tmp_path / "servers.toml")
    srv.save_profile('my "odd" name', {"backend": "ollama", "model": "qwen2.5:14b", "ctx": 16384}, path)
    data = tomllib.loads(path.read_text())
    assert data["default"] == "noumen" and data["profiles"]["noumen"] == prof
    assert data["profiles"]['my "odd" name']["model"] == "qwen2.5:14b"
    # args + extracted fields rebuild an equivalent argv
    p = data["profiles"]["noumen"]
    rebuilt = [p["bin"], *p["args"], "-m", p["model"], "-c", str(p["ctx"]), "--host", p["host"],
               "--port", str(p["port"])]
    assert srv.parse_flags(rebuilt[1:]) == srv.parse_flags(REAL[1:])


def test_listening_inodes_parses_proc_net_tcp(tmp_path):
    t = tmp_path / "tcp"
    t.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 31568\n"
        "   1: 0100007F:1F90 0100007F:D2F0 01 00000000:00000000 00:00000000 00000000  1000        0 99999\n"
        "   2: 0100007F:2CAA 00000000:0000 0A 00000000:00000000 00:00000000 00000000   960        0 4242\n")
    assert srv.listening_inodes(8080, (str(t),)) == {"31568"}
    assert srv.listening_inodes(11434, (str(t),)) == {"4242"}
    assert srv.listening_inodes(9999, (str(t),)) == set()


def test_gpu_readers(tmp_path):
    g = srv.parse_nvidia("NVIDIA GeForce RTX 4050 Laptop GPU, 5161, 6141\n")
    assert g[0].name == "RTX 4050" and g[0].used == 5161 << 20 and 0.8 < g[0].frac < 0.9
    drm = tmp_path / "drm"
    amd = drm / "card0" / "device"
    amd.mkdir(parents=True)
    for k, v in {"vendor": "0x1002", "mem_info_vram_used": 72 << 20, "mem_info_vram_total": 512 << 20,
                 "mem_info_gtt_used": 4 << 30, "mem_info_gtt_total": 16 << 30}.items():
        (amd / k).write_text(str(v))
    (drm / "card0-DP-1").mkdir()
    nv = drm / "card1" / "device"
    (nv / "power").mkdir(parents=True)
    (nv / "vendor").write_text("0x10de")
    (nv / "power" / "runtime_status").write_text("suspended\n")
    a = srv.amd_gpus(str(drm))
    assert len(a) == 1 and a[0].shared and a[0].total == (512 << 20) + (16 << 30)
    assert srv.nvidia_asleep(str(drm))
    (nv / "power" / "runtime_status").write_text("active\n")
    assert not srv.nvidia_asleep(str(drm))


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = {"/api/version": {"version": "0.40.17"},
                "/api/tags": {"models": [{"name": "qwen2.5:14b-instruct-q6_K"}]},
                "/api/ps": {"models": []}}.get(self.path)
        data = json.dumps(body or {}).encode()
        self.send_response(200 if body else 404)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def llama_proc():
    """The mock llama-server in its own process, so pid/cmdline detection has something to find."""
    port = free_port()
    p = subprocess.Popen([sys.executable, str(Path(__file__).parent / "mock_server.py"), str(port)])
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.1).close()
            break
        except OSError:
            time.sleep(0.1)
    yield p, port
    p.kill()
    p.wait()


@pytest.fixture
def ollama():
    s = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1]
    s.shutdown()


def test_scan_finds_both_kinds_with_pid_and_flags(llama_proc, ollama, monkeypatch):
    proc, port = llama_proc
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port, free_port()))
    monkeypatch.setattr(srv, "OLLAMA_PORT", ollama)
    found = asyncio.run(srv.scan())
    kinds = {d.kind: d for d in found}
    assert set(kinds) == {"llama.cpp", "ollama"}
    ll = kinds["llama.cpp"]
    assert ll.pid == proc.pid and ll.argv[-1] == str(port) and "mock_server.py" in srv.command_line(ll)
    assert ll.n_ctx == 16384 and ll.build == "b0-mock"
    assert kinds["ollama"].build == "0.40.17" and kinds["ollama"].models == ["qwen2.5:14b-instruct-q6_K"]


def test_tui_falls_back_to_a_running_server_and_lists_it(ws, llama_proc, ollama, monkeypatch):
    from hermeticus.tui import HermeticusApp
    proc, port = llama_proc
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "OLLAMA_PORT", ollama)
    monkeypatch.setattr(srv, "gpus", lambda *a: [srv.Gpu("RTX 4050", 5 << 30, 6 << 30)])
    dead = f"http://127.0.0.1:{free_port()}"

    async def main():
        app = HermeticusApp(Config(url=dead, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            for _ in range(80):                       # online first, then the view learns the pid
                await pilot.pause(0.1)
                if app.online and app.detected:
                    break
            assert app.online and app.cfg.url == f"http://127.0.0.1:{port}"
            assert app.detected and app.detected.pid == proc.pid
            await pilot.pause(0.3)
            app.refresh_bars()
            side = str(app.query_one("#side").render())
            assert f"pid {proc.pid}" in side and "RTX 4050" in side
            p = app.query_one("#prompt")
            for cmd in ("/server", "/server save mock"):
                p.load_text(cmd)
                p.move_cursor(p.document.end)
                await pilot.press("enter")
                await pilot.pause(0.6)
                if cmd == "/server":
                    await pilot.press("enter")                        # the menu's first item: servers here
                    await pilot.pause(0.6)
            text = " ".join(str(w.render()) for w in app.query(".note, .info"))
            assert "ollama" in text and "connected" in text and "saved server profile 'mock'" in text
            prof = tomllib.loads(srv.SERVERS_PATH.read_text())["profiles"]["mock"]
            assert prof["port"] == port and prof["backend"] == "llama.cpp"
    asyncio.run(main())


# ---------------------------------------------------------------- phase 2: profiles and lifecycle
@pytest.fixture
def mock_bin(tmp_path):
    """An executable that behaves like llama-server (the mock, with a 1 s 'model load')."""
    b = tmp_path / "fake-llama-server"
    b.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'mock_server.py'} "
                 f"--mock-delay 1 \"$@\"\n")
    b.chmod(0o755)
    model = tmp_path / "tiny.gguf"
    model.write_text("gguf")
    return b, model


def write_profiles(text: str) -> None:
    srv.SERVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    srv.SERVERS_PATH.write_text(text)


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "STATE_DIR", tmp_path / "state")
    yield
    for f in (tmp_path / "state").glob("server-*.json"):       # never leave a server behind
        srv.stop(json.loads(f.read_text())["pid"])


def test_profile_problems_and_argv(mock_bin, tmp_path):
    b, model = mock_bin
    p = srv.Profile.from_dict("x", {"bin": str(b), "model": str(model), "ctx": 4096, "url": "http://127.0.0.1:9123",
                                    "args": ["-fa", "on"]})
    assert p.port == 9123 and p.problem() == ""
    assert p.argv() == [str(b), "-m", str(model), "-c", "4096", "--host", "127.0.0.1", "--port", "9123", "-fa", "on"]
    assert "binary not found" in srv.Profile("y", bin="/nope/llama-server", model=str(model)).problem()
    assert "model file not found" in srv.Profile("y", bin=str(b), model="/nope.gguf").problem()
    assert "has no model" in srv.Profile("y", backend="ollama").problem()
    assert srv.Profile("y", backend="ollama", model="qwen2.5:14b").problem() == ""
    assert "unknown backend" in srv.Profile("y", backend="vllm").problem()
    assert srv.Profile("y", bin=str(b), args=["-hf", "org/repo:Q4_K_M"]).problem() == ""


def test_start_wait_stop_and_cli(mock_bin, capsys):
    b, model = mock_bin
    port, false = free_port(), shutil.which("false")
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n'
                   f'args = ["--jinja"]\n[profiles.broken]\nbin = "{false}"\nmodel = "{model}"\nport = {free_port()}\n')
    profs = srv.profiles()
    assert srv.default_profile() == "mock" and set(profs) == {"mock", "broken"}
    pid = srv.start(profs["mock"])
    t0 = time.monotonic()
    asyncio.run(srv.wait_ready(profs["mock"], pid))
    assert time.monotonic() - t0 >= 0.8                     # waited for /health, not just the port
    assert srv.running("mock")["pid"] == pid and srv.owner_profile(pid) == "mock"
    assert "--jinja" in srv.cmdline(pid) and any("loading model" in l for l in srv.tail(srv.log_file("mock")))
    assert srv.cli(["server", "status"]) == 0
    out = capsys.readouterr().out
    assert f"up, pid {pid}" in out and "(default)" in out
    assert srv.stop(pid) and not srv.alive(pid) and srv.running("mock") is None
    with pytest.raises(srv.ServerStartError, match="exited while starting"):
        asyncio.run(srv.wait_ready(profs["broken"], srv.start(profs["broken"])))
    assert srv.cli(["server", "start", "mock"]) == 0 and srv.running("mock")
    assert srv.cli(["server", "stop"]) == 0 and srv.running("mock") is None
    assert srv.cli(["server", "start", "nosuch"]) == 2


def test_tui_autostarts_the_default_profile_and_restarts_it(ws, mock_bin, monkeypatch):
    from hermeticus.tui import HermeticusApp, PickerScreen
    b, model = mock_bin
    port = free_port()
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [])

    async def until(pilot, cond, t=15.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def main():
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))   # "Start profile?"
            await pilot.press("enter")
            assert await until(pilot, lambda: app.busy)                              # loading spinner
            p = app.query_one("#prompt")
            p.load_text("look around")                                               # typed while loading
            p.move_cursor(p.document.end)
            await pilot.press("enter")
            assert app.queue == ["look around"]
            assert await until(pilot, lambda: app.online and not app.busy and not app.queue)
            first = srv.running("mock")["pid"]
            assert first in app.started_pids
            assert await until(pilot, lambda: not app.busy
                               and any(m["role"] == "assistant" for m in app.agent.messages))
            p.load_text("/server restart")
            p.move_cursor(p.document.end)
            await pilot.press("enter")
            assert await until(pilot, lambda: (srv.running("mock") or {}).get("pid") not in (None, first))
            assert await until(pilot, lambda: app.online and not app.busy)
            assert not srv.alive(first)
            # the conversation's prompt cache was saved before the stop and loaded into the new server
            assert await until(pilot, lambda: "prompt cache restored" in
                               " ".join(str(w.render()) for w in app.query(".info")))
    asyncio.run(main())


# ---------------------------------------------------------------- phase 3: /ctx
def write_gguf(path: Path, arch: str = "testarch", layers: int = 4, swa: list | int | None = None,
               window: int = 0, loops: tuple[int, int, int] | None = None) -> None:
    """A minimal GGUF v3 header (no tensors) with the keys gguf.shape() reads, plus a tokenizer array."""
    import struct

    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv: list[bytes] = []

    def put(key: str, t: int, payload: bytes) -> None:
        kv.append(s(key) + struct.pack("<I", t) + payload)
    put("general.architecture", 8, s(arch))
    put("general.name", 8, s("Tiny"))
    put(f"{arch}.block_count", 4, struct.pack("<I", layers))
    put(f"{arch}.context_length", 4, struct.pack("<I", 131072))
    put(f"{arch}.embedding_length", 4, struct.pack("<I", 1024))
    put(f"{arch}.attention.head_count", 4, struct.pack("<I", 16))
    put(f"{arch}.attention.head_count_kv", 9, struct.pack("<IQ", 4, layers) + struct.pack(f"<{layers}I", *[2] * layers))
    put(f"{arch}.attention.key_length", 4, struct.pack("<I", 64))
    if window:
        put(f"{arch}.attention.sliding_window", 4, struct.pack("<I", window))
    if isinstance(swa, list):
        put(f"{arch}.attention.sliding_window_pattern", 9, struct.pack("<IQ", 7, len(swa)) + bytes(swa))
    elif isinstance(swa, int):
        put(f"{arch}.attention.sliding_window_pattern", 4, struct.pack("<I", swa))
    if loops:
        for key, v in zip(("loop.count", "loop.start", "loop.end"), loops):
            put(f"{arch}.{key}", 4, struct.pack("<I", v))
    put("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + s("a") + s("bb") + s("ccc"))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))


def test_gguf_shape_and_kv_estimate(tmp_path):
    from hermeticus import gguf
    plain = tmp_path / "plain.gguf"
    write_gguf(plain)
    sh = gguf.shape(plain)
    assert (sh.layers, sh.swa_layers, sh.kv_heads, sh.key_len, sh.value_len) == (4, 0, 2, 64, 64)
    # 4 layers * 2 heads * (64 + 64) dims * 2 bytes = 2048 bytes per token in f16
    assert sh.kv_bytes(1000) == 2048 * 1000 and sh.kv_bytes(1000, "q8_0", "q8_0") == int(2048 * 1000 * 17 / 32)
    swa = tmp_path / "swa.gguf"
    write_gguf(swa, layers=6, swa=[1, 1, 0, 1, 1, 0], window=256, loops=(3, 0, 3))
    sh = gguf.shape(swa)
    assert (sh.layers, sh.swa_layers, sh.window) == (12, 8, 256) and "loop 3x" in sh.loop_note
    per = 2 * 128 * 2                                   # bytes per token per layer
    assert sh.kv_bytes(8192, ubatch=128) == per * (4 * 8192 + 8 * (256 + 128))
    assert sh.kv_bytes(8192, swa_full=True) == per * 12 * 8192
    gemma = tmp_path / "gemma.gguf"
    write_gguf(gemma, layers=12, swa=6, window=512)      # every 6th layer is global
    assert gguf.shape(gemma).swa_layers == 10
    with pytest.raises(ValueError):
        (tmp_path / "bad.gguf").write_bytes(b"NOPE")
        gguf.metadata(str(tmp_path / "bad.gguf"))


def test_with_ctx_and_log_measurement(tmp_path):
    p = srv.Profile("n", args=["--fit", "on", "-fitc", "4096", "-ctk", "q8_0", "--swa-full"])
    q = srv.with_ctx(p, 49152)
    assert q.ctx == 49152 and q.args == ["--fit", "on", "-ctk", "q8_0", "--swa-full", "--fit-ctx", "49152"]
    assert "--swa-full" not in srv.with_ctx(p, 8192, False).args
    assert "--fit-ctx" not in srv.with_ctx(srv.Profile("m", args=["-ngl", "99"]), 8192).args
    srv.STATE_DIR.mkdir(parents=True, exist_ok=True)
    srv.log_file("n").write_text("--- hermeticus: starting a\nllama_kv_cache: Vulkan0 KV buffer size = 100.00 MiB\n"
                                 "--- hermeticus: starting b\nllama_kv_cache: Vulkan0 KV buffer size = 64.00 MiB\n"
                                 "llama_kv_cache:   Vulkan1 KV buffer size = 32.00 MiB\n")
    assert srv.kv_from_log("n") == 96 << 20
    assert srv.unit_of(os.getpid()) == ""               # a test process is no systemd service's main pid


def test_tui_ctx_restarts_with_a_new_context(ws, mock_bin, tmp_path, monkeypatch):
    from hermeticus.tui import HermeticusApp, PickerScreen
    b, model = mock_bin
    write_gguf(model, layers=6, swa=[1, 1, 0, 1, 1, 0], window=256)
    port = free_port()
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n'
                   f'ctx = 16384\nargs = ["--fit", "on", "-ctk", "q8_0", "-ctv", "q8_0"]\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [srv.Gpu("RTX 4050", 5 << 30, 6 << 30)])
    p0 = srv.profiles()["mock"]
    pid0 = srv.start(p0)
    asyncio.run(srv.wait_ready(p0, pid0))

    async def until(pilot, cond, t=15.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def send(app, pilot, text):
        p = app.query_one("#prompt")
        p.load_text(text)
        p.move_cursor(p.document.end)
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.3)

    async def main():
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: app.online and app.detected is not None)
            await send(app, pilot, "/ctx")
            await pilot.press("enter")                       # the menu's first item: show
            await pilot.pause(0.5)
            note = str(app.query(".note").last().render())
            assert "KV cache estimate" in note and "16k" in note and "sliding-window" in note and "free" in note
            await send(app, pilot, "/ctx 8k")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("enter")                                   # Restart
            assert await until(pilot, lambda: app.online and app.agent.server.n_ctx == 8192 and not app.busy)
            assert not srv.alive(pid0)
            prof = srv.load_profiles()["profiles"]["mock"]
            assert prof["ctx"] == 8192 and prof["args"][-2:] == ["--fit-ctx", "8192"]
            infos = " ".join(str(w.render()) for w in app.query(".info"))
            assert "context is now 8k" in infos and "KV cache 128 MB" in infos
            await send(app, pilot, "/ctx 4k --once --swa-full")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            assert "--swa-full" in app.screen.title_text
            await pilot.press("enter")
            assert await until(pilot, lambda: app.online and app.agent.server.n_ctx == 4096 and not app.busy)
            assert srv.load_profiles()["profiles"]["mock"]["ctx"] == 8192      # --once did not save
            assert "--swa-full" in srv.cmdline(srv.running("mock")["pid"])
            app.agent.stats.ctx = 7500                                   # a long conversation
            await send(app, pilot, "/ctx 8k")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            assert "already uses" in app.screen.title_text
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert app.agent.server.n_ctx == 4096                       # cancelled: nothing restarted
    asyncio.run(main())


# ---------------------------------------------------------------- phase 4: benchmarks
def test_bench_summary_and_flag_keys(tmp_path):
    from hermeticus import bench
    h1, label = bench.flags_key(REAL)
    assert len(h1) == 8 and "ub=128" in label and "fit=on" in label and "--temp" not in label
    h2, _ = bench.flags_key(REAL[:-2] + ["--port", "9999"])                # port does not change speed
    h3, _ = bench.flags_key(REAL + ["--swa-full"])
    assert h1 == h2 != h3
    for i in range(5):
        bench.record("req", profile="noumen", flags=h1, label=label, prompt_n=1000, prompt_ms=10000.0,
                     cache_n=9000, predicted_n=100, predicted_ms=8000.0)
        bench.record("req", profile="noumen", flags=h1, prompt_n=10, prompt_ms=900.0, cache_n=0,
                     predicted_n=2, predicted_ms=500.0)                    # tiny: ignored for medians
    bench.record("turn", profile="noumen", flags=h1, secs=42.0)
    bench.record("req", profile="noumen", flags=h3, prompt_n=2000, prompt_ms=10000.0, cache_n=0,
                 predicted_n=100, predicted_ms=5000.0)
    rows = {r["flags"]: r for r in bench.summary()}
    a = rows[h1]
    assert a["n"] == 10 and a["pp"] == 100.0 and a["tg"] == 12.5 and a["turn"] == 42.0
    assert abs(a["cache"] - 45000 / (45000 + 5050)) < 1e-9
    assert rows[h3]["pp"] == 200.0 and rows[h3]["tg"] == 20.0


def test_sweep_command_table_and_apply(tmp_path):
    from hermeticus import bench
    lb = tmp_path / "bin" / "llama-bench"
    lb.parent.mkdir()
    lb.write_text("#!/bin/sh\n")
    lb.chmod(0o755)
    d = srv.Detected("http://127.0.0.1:8080", "llama.cpp", argv=[str(tmp_path / "bin" / "llama-server")] + REAL[1:])
    p = srv.Profile.from_dict("noumen", srv.profile_from(d))
    argv = bench.sweep_argv(p)
    assert argv[0] == str(lb) and argv[argv.index("-dev") + 1] == "Vulkan0/Vulkan1"
    assert argv[argv.index("-fitt") + 1] == "1024" and argv[argv.index("-fitc") + 1] == "32768"
    assert argv[argv.index("-b") + 1] == "512" and argv.count("-b") == 1    # raised to the largest ubatch
    assert argv[-4:] == ["-ub", "128,256,512", "-fa", "on,off"] and "-ctk" in argv and "--jinja" not in argv
    out = subprocess.run([sys.executable, str(Path(__file__).parent / "fake_llama_bench.py"), *argv[1:]],
                         capture_output=True, text=True).stdout.splitlines()
    results = [r for r in map(bench.parse_result, out) if r]
    rows = bench.table(results)
    assert len(rows) == 6 and set(bench.varied(results)) == {"n_ubatch", "flash_attn"}
    w = bench.best(rows)
    assert w["prefill"]["cfg"] == {"n_ubatch": "512", "flash_attn": "1"}
    assert w["generation"]["cfg"] == {"n_ubatch": "256", "flash_attn": "1"}
    args = bench.apply(p, w["prefill"]["cfg"])
    f = srv.parse_flags(args)
    assert f["--ubatch-size"] == "512" and f["--flash-attn"] == "on" and f["--batch-size"] == "512"
    assert "-ub" not in args and "-fa" not in args and "--jinja" in args
    assert bench.label(w["prefill"]["cfg"]) == "ub=512 fa=on"


@pytest.fixture
def bench_bin(mock_bin):
    b, model = mock_bin
    lb = b.with_name("llama-bench")
    lb.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'fake_llama_bench.py'} \"$@\"\n")
    lb.chmod(0o755)
    return b, model


def test_tui_records_turns_and_runs_benchmarks(ws, bench_bin, tmp_path, monkeypatch):
    from hermeticus import bench
    from hermeticus.tui import HermeticusApp, PickerScreen
    b, model = bench_bin
    port = free_port()
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n'
                   f'ctx = 16384\nargs = ["-b", "256", "-ub", "128", "-fa", "auto", "--jinja"]\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [])
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    p0 = srv.profiles()["mock"]
    asyncio.run(srv.wait_ready(p0, srv.start(p0)))

    async def until(pilot, cond, t=20.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def send(app, pilot, text):
        p = app.query_one("#prompt")
        p.load_text(text)
        p.move_cursor(p.document.end)
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.3)

    async def main():
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: app.online and app.bench_key.get("profile") == "mock")
            await send(app, pilot, "look around")
            assert await until(pilot, lambda: not app.busy)
            kinds = [r["kind"] for r in bench.read()]
            assert kinds.count("req") == 2 and kinds.count("turn") == 1
            assert all(r["profile"] == "mock" and r["flags"] for r in bench.read())
            await send(app, pilot, "/bench")
            await pilot.press("enter")                       # the menu's first item: show
            await pilot.pause(0.5)
            assert "Speed by server configuration" in str(app.query(".note").last().render())
            # agent scenario: own throw-away agent, no session files, the user's conversation untouched
            mine = list(app.agent.messages)
            await send(app, pilot, "/bench agent")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("enter")
            assert await until(pilot, lambda: any(r["kind"] == "agent" for r in bench.read()) and not app.busy)
            run = [r for r in bench.read() if r["kind"] == "agent"][-1]
            assert run["requests"] >= 3 and len(run["turns"]) == 3 and run["profile"] == "mock"
            assert app.agent.messages == mine
            assert not list((tmp_path / "cache" / "hermeticus" / "bench").iterdir())
            from hermeticus import config
            sessions = list((config.DATA_DIR / "sessions").glob("*.json")) if (config.DATA_DIR / "sessions").exists() else []
            assert all("run-" not in s.read_text() for s in sessions)
            # sweep: server stopped, llama-bench grid, winner written to the profile, server back up
            first = srv.running("mock")["pid"]
            await send(app, pilot, "/bench sweep")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("enter")                                    # run it
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen) and "winner" in app.screen.title_text)
            assert not srv.alive(first)
            await pilot.press("enter")                                    # balanced
            assert await until(pilot, lambda: app.online and not app.busy and srv.running("mock"))
            f = srv.parse_flags(srv.load_profiles()["profiles"]["mock"]["args"])
            assert f["--ubatch-size"] in ("256", "512") and f["--flash-attn"] == "on"
            assert int(f["--batch-size"]) >= int(f["--ubatch-size"])
            assert f"-ub {f['--ubatch-size']}" in " ".join(srv.cmdline(srv.running("mock")["pid"])).replace(
                "--ubatch-size", "-ub")
            sweep = [r for r in bench.read() if r["kind"] == "sweep"][-1]
            assert len(sweep["rows"]) == 6
    asyncio.run(main())


# ---------------------------------------------------------------- review fixes
def test_idle_gpu_polling_does_not_keep_the_dgpu_awake(monkeypatch):
    calls = []

    class R:
        stdout = "NVIDIA GeForce RTX 4050 Laptop GPU, 100, 6141\n"
    monkeypatch.setattr(srv, "nvidia_asleep", lambda *a: False)
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(srv.subprocess, "run", lambda *a, **k: calls.append(a) or R())
    monkeypatch.setattr(srv, "amd_gpus", lambda *a: [])
    monkeypatch.setattr(srv, "_nv_cache", (0.0, []))
    for _ in range(5):
        assert srv.gpus(busy=False)[0].name == "RTX 4050"
    assert len(calls) == 1                                  # idle: one nvidia-smi per 30 s
    srv.gpus(busy=True)
    srv.gpus(busy=True)
    assert len(calls) == 3                                  # working: every poll


def test_bench_log_is_trimmed(monkeypatch):
    from hermeticus import bench
    monkeypatch.setattr(bench, "MAX_LOG", 4000)
    for i in range(200):
        bench.record("req", i=i, pad="x" * 40)
    size = bench.log_path().stat().st_size
    rows = bench.read()
    assert size <= 4000 + 200 and rows[-1]["i"] == 199 and rows[0]["i"] > 0
    assert all("kind" in r for r in rows)                   # no half lines after a trim


def test_tips_know_when_a_model_has_no_sliding_window():
    d = srv.Detected("http://127.0.0.1:8080", "llama.cpp", argv=REAL)
    assert any("--swa-full" in t for t in srv.tips(d))
    assert not any("--swa-full" in t for t in srv.tips(d, swa=False))



def test_pid_lookup_without_proc_does_not_crash(monkeypatch):
    monkeypatch.setattr(srv, "listening_inodes", lambda port: {"12345"})
    assert srv.pid_for_port(8080, proc="/nonexistent") == 0


def test_server_commands_respect_named_profiles_and_esc_stops_a_sweep(ws, bench_bin, monkeypatch):
    from hermeticus.tui import HermeticusApp, PickerScreen
    b, model = bench_bin
    port, other = free_port(), free_port()
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n'
                   f'args = ["-ub", "128"]\n[profiles.other]\nbin = "{b}"\nmodel = "{model}"\nport = {other}\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [])
    monkeypatch.setenv("FAKE_BENCH_DELAY", "1.0")
    p0 = srv.profiles()["mock"]
    asyncio.run(srv.wait_ready(p0, srv.start(p0)))

    async def until(pilot, cond, t=20.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def send(app, pilot, text):
        p = app.query_one("#prompt")
        p.load_text(text)
        p.move_cursor(p.document.end)
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.4)

    async def main():
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: app.online and app.detected is not None)
            pid = srv.running("mock")["pid"]
            await send(app, pilot, "/server stop nosuch")
            await send(app, pilot, "/server stop other")             # not running: must not touch mock
            await pilot.pause(0.5)
            infos = " ".join(str(w.render()) for w in app.query(".info"))
            assert "no profile 'nosuch'" in infos and "profile 'other' is not running" in infos
            assert srv.alive(pid)
            await send(app, pilot, "/bench sweep")
            assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
            await pilot.press("enter")
            assert await until(pilot, lambda: app.busy and "sweep 1/" in app.phase)
            await pilot.press("escape")                              # stop the benchmark
            assert await until(pilot, lambda: app.online and not app.busy and srv.running("mock"))
            assert srv.load_profiles()["profiles"]["mock"]["args"] == ["-ub", "128"]
            assert not isinstance(app.screen, PickerScreen)
    asyncio.run(main())


# ---------------------------------------------------------------- systemd service per profile
def test_enable_writes_a_unit_for_pip_installs_and_respects_other_servers(mock_bin, monkeypatch, tmp_path):
    b, model = mock_bin
    write_profiles(f'[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = 9177\n')
    calls = []

    class R:
        returncode, stdout, stderr = 0, "", ""
    monkeypatch.setattr(srv, "SYSTEM_UNIT", tmp_path / "nope.service")
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(srv, "_systemctl", lambda *a: calls.append(a) or R())
    monkeypatch.setattr(srv, "pid_for_port", lambda port: 0)
    ok, msg = srv.enable("mock")
    unit = srv.SERVERS_PATH.parent.parent / "systemd" / "user" / "hermeticus-server@.service"
    assert ok and "wrote" in msg and unit.is_file()
    assert f"{sys.executable} -m hermeticus serve %i" in unit.read_text()
    assert calls == [("daemon-reload",), ("enable", "--now", "hermeticus-server@mock.service")]
    calls.clear()
    assert srv.enable("mock")[0] and calls == [("enable", "--now", "hermeticus-server@mock.service")]
    # the port is taken by the user's own service: never touch it, explain instead
    monkeypatch.setattr(srv, "pid_for_port", lambda port: 4242)
    monkeypatch.setattr(srv, "unit_of", lambda pid: "noumen.service")
    calls.clear()
    ok, msg = srv.enable("mock")
    assert not ok and "systemctl --user disable --now noumen.service" in msg and calls == []
    assert not srv.enable("nosuch")[0]
    assert srv.disable("mock") == (True, "hermeticus-server@mock.service stopped and disabled")


def test_packaged_unit_runs_serve():
    text = (Path(__file__).parent.parent / "packaging" / "hermeticus-server@.service").read_text()
    assert "ExecStart=/usr/bin/hermeticus serve %i" in text and "WantedBy=default.target" in text


def test_autostart_is_seamless_when_the_model_fits(ws, mock_bin, monkeypatch):
    """server_autostart = auto: no question when the profile fits in free memory; a question with the
    numbers when it does not."""
    from hermeticus import setup
    from hermeticus.tui import HermeticusApp, PickerScreen
    b, model = mock_bin
    port = free_port()
    write_profiles(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [])

    async def until(pilot, cond, t=15.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def main(fits):
        monkeypatch.setattr(setup, "profile_fits", lambda p: (fits, 19 << 30, 17 << 30))
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            if fits:
                assert await until(pilot, lambda: app.online)
                assert not isinstance(app.screen, PickerScreen)
            else:
                assert await until(pilot, lambda: isinstance(app.screen, PickerScreen))
                assert "19.0 GB" in app.screen.title_text and "17.0 GB is free" in app.screen.title_text
                await pilot.press("down", "enter")                   # not now
            for pid in app.started_pids:
                await asyncio.to_thread(srv.stop, pid, 5)
    asyncio.run(main(True))
    asyncio.run(main(False))


def test_startup_choices_rank_last_used_fitting_fast_first():
    from hermeticus.setup import Choice, rank, speeds
    c = [Choice("profile:a", "a", fits=True, default=True), Choice("profile:b", "b", fits=True, speed=20.0),
         Choice("profile:big", "big", fits=False, last=True), Choice("ollama:q", "q", fits=True),
         Choice("profile:c", "c", fits=None, speed=50.0)]
    assert [x.name for x in rank(c)] == ["b", "a", "q", "c", "big"]   # last used but too big: not first
    c[1].last, c[2].last = True, False
    c[1].fits = None
    assert rank(c)[0].name == "b"                                       # last used and maybe fits
    assert speeds([{"profile": "a", "tg": 10.0}, {"profile": "a", "tg": 14.0}, {"profile": "", "tg": 9.0},
                   {"profile": "b", "tg": 0.0}]) == {"a": 14.0}


def test_startup_menu_counts_down_to_the_best_choice(ws, mock_bin, monkeypatch):
    """Several profiles: a menu whose best item (here the last used one) starts by itself; a key stops
    the countdown and the choice is remembered for the next start."""
    from hermeticus import config, setup
    from hermeticus.tui import CountdownPicker, HermeticusApp
    b, model = mock_bin
    port = free_port()
    write_profiles(f'default = "first"\n[profiles.first]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n'
                   f'[profiles.second]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\nargs = ["--jinja"]\n')
    monkeypatch.setattr(srv, "LLAMA_PORTS", (port,))
    monkeypatch.setattr(srv, "gpus", lambda *a: [])
    monkeypatch.setattr(srv, "OLLAMA_PORT", free_port())
    monkeypatch.setattr(setup, "profile_fits", lambda p: (True, 2 << 30, 30 << 30))
    saved = {}
    monkeypatch.setattr("hermeticus.tui.save_setting", lambda k, v: saved.__setitem__(k, v))

    async def until(pilot, cond, t=15.0):
        for _ in range(int(t / 0.1)):
            if cond():
                return True
            await pilot.pause(0.1)
        return False

    async def main(wait):
        app = HermeticusApp(Config(url=f"http://127.0.0.1:{port}", workdir=str(ws), server_pick_seconds=1,
                                   last_server="profile:second"))
        async with app.run_test(size=(150, 44)) as pilot:
            assert await until(pilot, lambda: isinstance(app.screen, CountdownPicker))
            menu = app.screen
            assert [v for _, v in menu.items] == ["profile:second", "profile:first", "", "setup"]
            assert "last used" in menu.items[0][0]
            assert await until(pilot, lambda: "second" in str(menu.query_one("#pick-hint").render()))
            if not wait:
                await pilot.press("down")                         # stops the clock, highlights 'first'
                await pilot.pause(1.5)
                assert app.screen is menu
                await pilot.press("enter")
            assert await until(pilot, lambda: app.online and not app.busy)
            want = "second" if wait else "first"
            assert srv.running(want)
            assert app.cfg.last_server == f"profile:{want}"
            assert saved.get("last_server") == (None if wait else "profile:first")   # written only on change
            for pid in app.started_pids:
                await asyncio.to_thread(srv.stop, pid, 5)
    asyncio.run(main(True))
    asyncio.run(main(False))


def test_profile_need_counts_model_kv_and_caches(tmp_path):
    from hermeticus import setup
    m = tmp_path / "m.gguf"
    write_gguf(m, layers=4)
    os.truncate(m, 3 << 30)
    p = srv.Profile("x", model=str(m), ctx=8192, args=["--cache-ram", "1024"])
    need = setup.profile_need(p)
    assert (3 << 30) + (1 << 30) + (1 << 30) < need < (3 << 30) + (3 << 30)
    assert setup.profile_need(srv.Profile("o", backend="ollama", model="q")) == 0
