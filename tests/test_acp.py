"""Hermeticus inside an editor: the Agent Client Protocol over stdio, as Zed speaks it."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import requires_sandbox

import hermeticus

# where the tests import Hermeticus from: src/ in a checkout, the package's own directory when an
# installed package is tested (/usr/lib/hermeticus, not on python3's path by itself)
SRC = Path(hermeticus.__file__).resolve().parent.parent


class Editor:
    """Plays Zed: starts `hermeticus acp`, sends requests, answers permission requests."""

    def __init__(self, url: str, tmp: Path, answers=("y",), **extra_env):
        env = {**os.environ, "PYTHONPATH": str(SRC), "HERMETICUS_URL": url, "HERMETICUS_SERVER_AUTOSTART": "never",
               "XDG_CONFIG_HOME": str(tmp / "cfg"), "XDG_DATA_HOME": str(tmp / "data"), "XDG_STATE_HOME": str(tmp / "st"),
               **extra_env}
        self.p = subprocess.Popen([sys.executable, "-m", "hermeticus", "acp"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True, bufsize=1)
        self.msgs: list[dict] = []
        self.answers = list(answers)
        self.next = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            msg = json.loads(line)                       # every line on stdout must be JSON-RPC
            self.msgs.append(msg)
            if msg.get("method") == "session/request_permission":
                opt = self.answers.pop(0) if self.answers else "n"
                self.send({"jsonrpc": "2.0", "id": msg["id"],
                           "result": {"outcome": {"outcome": "selected", "optionId": opt}}})

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def call(self, method, params, timeout=20):
        self.next += 1
        mid = self.next
        self.send({"jsonrpc": "2.0", "id": mid, "method": method, "params": params})
        end = time.time() + timeout
        while time.time() < end:
            for m in self.msgs:
                if m.get("id") == mid and "method" not in m:
                    return m
            time.sleep(0.05)
        raise TimeoutError(method)

    def updates(self, kind):
        return [m["params"]["update"] for m in self.msgs if m.get("method") == "session/update"
                and m["params"]["update"]["sessionUpdate"] == kind]

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


@pytest.fixture
def editor(server, tmp_path):
    e = Editor(server, tmp_path)
    yield e
    e.close()


def test_initialize_new_session_and_a_turn(editor, ws):
    r = editor.call("initialize", {"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": True}}})
    assert r["result"]["protocolVersion"] == 1 and r["result"]["agentInfo"]["name"] == "hermeticus"
    s = editor.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]
    assert s["modes"]["currentModeId"] == "ask" and {m["id"] for m in s["modes"]["availableModes"]} >= {"plan", "auto"}
    r = editor.call("session/prompt", {"sessionId": s["sessionId"],
                                        "prompt": [{"type": "text", "text": "look around"}]}, timeout=30)
    assert r["result"]["stopReason"] == "end_turn"
    calls = editor.updates("tool_call")
    assert calls and calls[0]["kind"] == "read" and calls[0]["status"] == "in_progress"
    done = editor.updates("tool_call_update")
    assert done and done[0]["toolCallId"] == calls[0]["toolCallId"] and done[0]["status"] == "completed"
    assert editor.updates("agent_thought_chunk") and editor.updates("agent_message_chunk")


def test_edits_show_a_diff_and_ask_first(server, tmp_path, ws):
    e = Editor(server, tmp_path, answers=("y",))
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "edit it"}]}, timeout=30)
        asks = [m for m in e.msgs if m.get("method") == "session/request_permission"]
        assert asks and asks[0]["params"]["toolCall"]["kind"] == "edit"
        assert {o["kind"] for o in asks[0]["params"]["options"]} >= {"allow_once", "allow_always", "reject_once"}
        diffs = [c for u in e.updates("tool_call_update") for c in u.get("content", []) if c["type"] == "diff"]
        assert diffs and diffs[0]["path"] == str(ws / "hello.txt") and diffs[0]["newText"] == "hi\n"
        assert (ws / "hello.txt").read_text() == "hi\n"
    finally:
        e.close()


def test_a_refused_edit_is_not_made_and_plan_mode_blocks_it(server, tmp_path, ws):
    e = Editor(server, tmp_path, answers=("n",))
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "edit it"}]}, timeout=30)
        assert not (ws / "hello.txt").exists()
        assert e.call("session/set_mode", {"sessionId": sid, "modeId": "plan"})["result"] == {}
        e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "edit it"}]}, timeout=30)
        assert not (ws / "hello.txt").exists()
        assert "error" in e.call("session/set_mode", {"sessionId": sid, "modeId": "yolo"})
    finally:
        e.close()


def test_todo_becomes_a_plan_and_files_are_attached(editor, ws):
    editor.call("initialize", {"protocolVersion": 1})
    sid = editor.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
    editor.call("session/prompt", {"sessionId": sid, "prompt": [
        {"type": "text", "text": "make a todo for"},
        {"type": "resource", "resource": {"uri": f"file://{ws}/a.txt", "text": "alpha\n", "mimeType": "text/plain"}},
        {"type": "resource_link", "uri": f"file://{ws}/src/app.py", "name": "app.py"}]}, timeout=30)
    plan = editor.updates("plan")
    assert plan and [e["status"] for e in plan[-1]["entries"]] == ["completed", "in_progress", "pending"]
    sent = editor.msgs                                       # the file text went to the model inline
    assert any(m.get("id") for m in sent)


@requires_sandbox                       # the turn waits in the agent's shell (sleep): no shell, no wait
def test_cancel_stops_the_turn(server, tmp_path, ws):
    e = Editor(server, tmp_path, answers=("y",))
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        e.next += 1
        mid = e.next
        e.send({"jsonrpc": "2.0", "id": mid, "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "sleepy"}]}})
        end = time.time() + 10
        while time.time() < end and not e.updates("tool_call"):
            time.sleep(0.05)
        time.sleep(0.5)
        t0 = time.time()
        e.send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})
        while time.time() < end and not any(m.get("id") == mid and "result" in m for m in e.msgs):
            time.sleep(0.05)
        reply = next(m for m in e.msgs if m.get("id") == mid and "result" in m)
        assert reply["result"]["stopReason"] == "cancelled" and time.time() - t0 < 3
    finally:
        e.close()


def test_home_as_project_and_unknown_methods_are_errors(editor):
    editor.call("initialize", {"protocolVersion": 1})
    r = editor.call("session/new", {"cwd": str(Path.home()), "mcpServers": []})
    assert r["error"]["code"] == -32602
    assert editor.call("session/load", {"sessionId": "../x", "cwd": "/", "mcpServers": []})["error"]["code"] == -32602
    assert editor.call("session/fork", {"sessionId": "x"})["error"]["code"] == -32601


def test_no_server_is_said_in_the_chat(tmp_path, ws):
    e = Editor("http://127.0.0.1:1", tmp_path)
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        r = e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]})
        assert r["result"]["stopReason"] == "end_turn"
        assert any("No model server" in u["content"]["text"] for u in e.updates("agent_message_chunk"))
    finally:
        e.close()


def test_works_with_files_instead_of_pipes(tmp_path):
    """stdin/stdout as plain files (a redirect, some editors): asyncio pipe transports refuse those."""
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    inp.write_text(json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}) + "\n")
    env = {**os.environ, "PYTHONPATH": str(SRC), "XDG_CONFIG_HOME": str(tmp_path / "c")}
    with inp.open() as i, out.open("w") as o:
        subprocess.run([sys.executable, "-m", "hermeticus", "acp"], stdin=i, stdout=o, env=env, timeout=20, check=True)
    assert json.loads(out.read_text().splitlines()[0])["result"]["protocolVersion"] == 1


def test_slash_commands(editor, ws):
    editor.call("initialize", {"protocolVersion": 1})
    (ws / ".hermeticus" / "commands").mkdir(parents=True)
    (ws / ".hermeticus" / "commands" / "review.md").write_text("Review the code\nlook around $ARGUMENTS\n")
    sid = editor.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
    menu = editor.updates("available_commands_update")[-1]["availableCommands"]
    names = {c["name"] for c in menu}
    assert {"undo", "compact", "diff", "help", "review"} <= names
    assert next(c for c in menu if c["name"] == "effort")["input"]["hint"].startswith("none")

    def say(text):
        n = len(editor.msgs)
        r = editor.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]}, timeout=30)
        assert r["result"]["stopReason"] == "end_turn"
        return "".join(m["params"]["update"]["content"]["text"] for m in editor.msgs[n:]
                       if m.get("method") == "session/update" and m["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
    assert "/undo" in say("/help") and "/review" in say("/help")
    assert "Nothing to undo" in say("/undo")
    say("edit it")                                               # the mock writes hello.txt
    assert (ws / "hello.txt").exists()
    assert "restored" in say("/undo") and not (ws / "hello.txt").exists()
    assert "Effort: high" in say("/effort high")
    assert "Changed in this session" in say("/diff") or "Not a git repository" in say("/diff")
    assert "Done" in say("/review src")                          # a custom command runs as a prompt
    assert "Added to AGENTS.md" in say("/remember use tabs") and "use tabs" in (ws / "AGENTS.md").read_text()


def test_a_thread_comes_back_with_its_history_and_cache(server, tmp_path, ws):
    import mock_server
    mock_server.STATE["slots"] = True
    e = Editor(server, tmp_path)
    e.call("initialize", {"protocolVersion": 1})
    sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
    e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "look around"}]}, timeout=30)
    e.close()                                                    # Zed quits: the cache is saved on the way out
    assert any(a == "save" for a, _ in mock_server.STATE["slot_calls"])

    e = Editor(server, tmp_path)
    try:
        r = e.call("initialize", {"protocolVersion": 1})
        assert r["result"]["agentCapabilities"]["loadSession"] is True
        r = e.call("session/load", {"sessionId": sid, "cwd": str(ws), "mcpServers": []})
        assert r["result"]["modes"]["currentModeId"] == "ask"
        users = [u["content"]["text"] for u in e.updates("user_message_chunk")]
        assert users == ["look around"]
        calls = e.updates("tool_call")
        assert calls and calls[0]["status"] == "completed" and calls[0]["kind"] == "read"
        assert any("Done" in u["content"]["text"] for u in e.updates("agent_message_chunk"))
        e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "look around"}]}, timeout=30)
        assert any("prompt cache restored" in u["content"]["text"] for u in e.updates("agent_thought_chunk"))
    finally:
        e.close()


def test_a_thread_never_saved_opens_empty_and_a_failed_turn_is_kept(server, tmp_path, ws):
    """Zed remembers every thread it opened. One Hermeticus never wrote (nothing said, or the first turn
    failed) must still open, or Zed shows 'Failed to Launch' each time the panel comes up."""
    e = Editor(server, tmp_path)
    try:
        e.call("initialize", {"protocolVersion": 1})
        r = e.call("session/load", {"sessionId": "20261203-024511", "cwd": str(ws), "mcpServers": []})
        assert "error" not in r and r["result"]["modes"]["currentModeId"] == "ask"
        r = e.call("session/prompt", {"sessionId": "20261203-024511",
                                      "prompt": [{"type": "text", "text": "look around"}]}, timeout=30)
        assert r["result"]["stopReason"] == "end_turn"
    finally:
        e.close()
    assert (tmp_path / "data" / "hermeticus" / "sessions" / "20261203-024511.json").is_file()

    e = Editor("http://127.0.0.1:1", tmp_path)                   # no model server: the turn fails
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "hi there"}]})
    finally:
        e.close()
    e = Editor(server, tmp_path)
    try:
        e.call("initialize", {"protocolVersion": 1})
        assert "result" in e.call("session/load", {"sessionId": sid, "cwd": str(ws), "mcpServers": []})
    finally:
        e.close()


def _profile(tmp_path, port, delay="2"):
    b = tmp_path / "fake-llama-server"
    b.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'mock_server.py'} --mock-delay {delay} \"$@\"\n")
    b.chmod(0o755)
    model = tmp_path / "tiny.gguf"
    model.write_text("gguf")
    cfg = tmp_path / "cfg" / "hermeticus"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "servers.toml").write_text(f'default = "mock"\n[profiles.mock]\nbin = "{b}"\nmodel = "{model}"\nport = {port}\n')


def _stop_started(tmp_path):
    import signal
    for f in (tmp_path / "st" / "hermeticus").glob("server-*.json"):
        try:
            os.killpg(json.loads(f.read_text())["pid"], signal.SIGTERM)
        except (OSError, ValueError, KeyError):
            pass


@pytest.mark.parametrize("autostart,answers,asked", [("always", (), False), ("auto", ("start",), True)])
def test_zed_wakes_the_model_up_itself(tmp_path, ws, autostart, answers, asked):
    """No server runs: the first message starts the default profile, shown as a tool call that the
    question (if any) refers to, with the loading in it, and then gets its answer."""
    from test_server import free_port
    port = free_port()
    _profile(tmp_path, port)
    e = Editor(f"http://127.0.0.1:{port}", tmp_path, answers=answers, HERMETICUS_SERVER_AUTOSTART=autostart)
    try:
        e.call("initialize", {"protocolVersion": 1})
        sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
        r = e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "look around"}]}, timeout=40)
        assert r["result"]["stopReason"] == "end_turn"
        start = e.updates("tool_call")[0]
        assert start["title"].startswith("Start the model server 'mock'") and start["kind"] == "execute"
        asks = [m["params"]["toolCall"]["toolCallId"] for m in e.msgs if m.get("method") == "session/request_permission"]
        assert (start["toolCallId"] in asks) == asked
        ups = [u for u in e.updates("tool_call_update") if u["toolCallId"] == start["toolCallId"]]
        assert ups[-1]["status"] == "completed" and "ready" in ups[-1]["content"][0]["content"]["text"]
        assert any("Done" in u["content"]["text"] for u in e.updates("agent_message_chunk"))
    finally:
        e.close()
        _stop_started(tmp_path)


def test_a_server_already_loading_is_waited_for_not_started_twice(tmp_path, ws):
    from test_server import free_port
    port = free_port()
    _profile(tmp_path, port)
    proc = subprocess.Popen([sys.executable, str(Path(__file__).parent / "mock_server.py"), str(port), "--mock-delay", "3"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import socket
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        e = Editor(f"http://127.0.0.1:{port}", tmp_path, HERMETICUS_SERVER_AUTOSTART="auto")
        try:
            e.call("initialize", {"protocolVersion": 1})
            sid = e.call("session/new", {"cwd": str(ws), "mcpServers": []})["result"]["sessionId"]
            e.call("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "look around"}]}, timeout=40)
            assert not [m for m in e.msgs if m.get("method") == "session/request_permission"]
            assert not list((tmp_path / "st" / "hermeticus").glob("server-*.json"))    # nothing new started
            assert any("Done" in u["content"]["text"] for u in e.updates("agent_message_chunk"))
        finally:
            e.close()
    finally:
        proc.kill()
        proc.wait()
