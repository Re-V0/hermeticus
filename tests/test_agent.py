# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Agent loop against the mock llama-server."""
import asyncio
import json

import mock_server
import pytest
from conftest import requires_sandbox

from hermeticus.agent import Agent
from hermeticus.config import Config


class UI:
    def __init__(self, confirm="y", answer="blue"):
        self.events, self._confirm, self._answer = [], confirm, answer

    def __getattr__(self, name):
        return lambda *a: self.events.append((name, a))

    async def confirm(self, name, args):
        self.events.append(("confirm", name))
        return self._confirm

    async def ask(self, q, opts):
        return self._answer


def make(ws, server, **cfg):
    ui = cfg.pop("ui", None) or UI()
    a = Agent(Config(url=server, workdir=str(ws), **cfg), ui)
    asyncio.run(a.connect())
    return a, ui


def test_turn_runs_tools_and_keeps_prefix_append_only(ws, server):
    a, ui = make(ws, server)
    asyncio.run(a.turn("look around"))
    asyncio.run(a.turn("look again"))
    reqs = mock_server.STATE["requests"]
    assert len(reqs) == 4
    # every request's message list must extend the previous one (prefix cache stays valid)
    for prev, cur in zip(reqs, reqs[1:]):
        assert cur["messages"][:len(prev["messages"])] == prev["messages"]
    assert a.stats.requests == 4 and a.stats.cache_n > 0
    assert any(m.get("reasoning_content") for m in a.messages if m["role"] == "assistant")


def test_alias_tool_and_confirm_denial_with_feedback(ws, server):
    a, ui = make(ws, server, ui=UI(confirm="n:use a.txt instead"))
    asyncio.run(a.turn("please edit"))
    tool_msgs = [m for m in a.messages if m["role"] == "tool"]
    assert "use a.txt instead" in tool_msgs[0]["content"] and not (ws / "hello.txt").exists()


def test_approve_edits_mode_skips_confirm(ws, server):
    a, ui = make(ws, server, approve="edits")
    asyncio.run(a.turn("please edit"))
    assert (ws / "hello.txt").exists() and ("confirm", "write") not in ui.events


def test_plan_mode_blocks_writes(ws, server):
    a, _ = make(ws, server, approve="auto", mode="plan")
    asyncio.run(a.turn("please edit"))
    assert not (ws / "hello.txt").exists()
    assert "PLAN mode" in [m for m in a.messages if m["role"] == "tool"][0]["content"]


def test_ask_tool(ws, server):
    a, _ = make(ws, server)
    asyncio.run(a.turn("ask me"))
    assert any("user answered: blue" in m.get("content", "") for m in a.messages if m["role"] == "tool")


def test_undo_restores_files_and_messages(ws, server):
    a, _ = make(ws, server, approve="auto")
    asyncio.run(a.turn("look around"))
    n = len(a.messages)
    asyncio.run(a.turn("please edit"))
    assert (ws / "hello.txt").exists()
    files, text = a.undo()
    assert files == ["hello.txt"] and text == "please edit"
    assert not (ws / "hello.txt").exists() and len(a.messages) == n


@requires_sandbox
def test_cancel_mid_tool_leaves_no_dangling_call(ws, server):
    a, _ = make(ws, server, approve="auto")

    async def go():
        task = asyncio.create_task(a.turn("sleepy"))
        await asyncio.sleep(1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    calls = [c["id"] for m in a.messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    answered = [m["tool_call_id"] for m in a.messages if m["role"] == "tool"]
    assert calls and set(calls) == set(answered)
    assert "interrupted" in a.messages[-1]["content"]


def test_context_overflow_prunes_and_retries(ws, server):
    a, ui = make(ws, server, approve="auto")
    big = "x" * 5000
    for i in range(4):
        a.messages += [{"role": "user", "content": f"q{i}"},
                       {"role": "assistant", "content": "", "reasoning_content": "r",
                        "tool_calls": [{"id": f"c{i}", "type": "function",
                                        "function": {"name": "ls", "arguments": "{}"}}]},
                       {"role": "tool", "tool_call_id": f"c{i}", "name": "ls", "content": big}]
    asyncio.run(a.turn("overflow please"))
    assert any("pruned" in str(e) for e in ui.events)
    assert a.messages[-1]["role"] == "assistant"


def test_session_save_load_and_title(ws, server):
    a, _ = make(ws, server)
    asyncio.run(a.turn("look around the repo"))
    f = a.save()
    b, _ = make(ws, server)
    b.load(f)
    assert b.messages == a.messages and b.title == "look around the repo"
    assert Agent.sessions(ws)[0]["path"] == f


def test_compact(ws, server):
    a, _ = make(ws, server)
    asyncio.run(a.turn("look around"))
    summary = asyncio.run(a.compact())
    assert "goal" in summary and len(a.messages) == 3 and a.turn_starts == []


def test_remember_appends_agents_md(ws, server):
    a, _ = make(ws, server)
    a.remember("use tabs")
    a.remember("no emojis")
    assert (ws / "AGENTS.md").read_text() == "- use tabs\n- no emojis\n"


@requires_sandbox
def test_chdir_moves_the_sandbox_and_parks_the_session(ws, server, tmp_path):
    from pathlib import Path

    from hermeticus.sandbox import SandboxError
    other = tmp_path / "other"
    other.mkdir()
    (other / "b.txt").write_text("bravo\n")
    a, ui = make(ws, server, approve="edits")
    asyncio.run(a.turn("please edit"))                  # writes hello.txt: one undoable turn
    n = len(a.messages)
    assert a.chdir(other) is False                     # nothing parked there: fresh session
    assert a.root == other.resolve() and len(a.messages) == 1 and a.prev_root == ws.resolve()
    assert str(other.resolve()) in a.messages[0]["content"] and not a.tools.changes
    run = lambda name, **kw: asyncio.run(a.tools.run(name, kw))  # noqa: E731
    assert "bravo" in run("read", path="b.txt").text
    for path in (str(ws / "a.txt"), "../ws/a.txt"):
        r = run("read", path=path)
        assert not r.ok and "alpha" not in r.text
    out = run("bash", cmd=f"cat {ws}/a.txt; ls {ws}; pwd").text
    assert "alpha" not in out and str(other.resolve()) in out
    assert a.chdir(ws) is True and len(a.messages) == n   # /cd - brings the parked session back
    files, _ = a.undo()                                 # ... with its checkpoints
    assert files and not (ws / "hello.txt").exists()
    for bad in (Path.home(), Path("/"), tmp_path / "missing"):
        with pytest.raises(SandboxError):
            a.chdir(bad)
    assert a.root == ws.resolve()


def test_resume_follows_the_session_to_its_directory(ws, server, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    a, _ = make(other, server)
    asyncio.run(a.turn("look around"))
    saved = a.save()
    b, _ = make(ws, server)
    b.load(saved)
    assert b.root == other.resolve() and b.sandbox.root == other.resolve() and b.prev_root == ws.resolve()


@pytest.mark.parametrize("trigger", ["longwrite", "streamerr"])
def test_cut_off_tool_call_is_not_run_and_does_not_poison_the_session(ws, server, trigger):
    import json
    a, ui = make(ws, server, approve="auto")
    asyncio.run(a.turn(f"{trigger} a big C file"))
    assert not (ws / "big.c").exists() and not (ws / "x.c").exists()      # never executed
    for m in a.messages:
        for c in m.get("tool_calls") or []:
            json.loads(c["function"]["arguments"])                          # history stays valid JSON
    cut = [m for m in a.messages if m["role"] == "tool" and "cut off" in m["content"]]
    assert cut and "append=true" in cut[0]["content"]
    assert any(e[0] == "info" and "cut off" in e[1][0] for e in ui.events)
    asyncio.run(a.turn("look around"))                                       # the next turn still works
    assert a.messages[-1]["role"] == "assistant" and "Done" in a.messages[-1]["content"]


def test_poisoned_history_is_repaired_and_retried(ws, server):
    a, ui = make(ws, server)
    a.messages += [{"role": "user", "content": "old"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c9", "type": "function",
                        "function": {"name": "bash", "arguments": '{"cmd": "cat > a << EOF\\nint'}}]},
                   {"role": "tool", "tool_call_id": "c9", "name": "bash", "content": "error"}]
    asyncio.run(a.turn("look around"))
    assert a.messages[-1]["role"] == "assistant" and "Done" in a.messages[-1]["content"]
    assert any(e[0] == "info" and "repaired" in e[1][0] for e in ui.events)
    saved = a.save()
    raw = saved.read_text().replace('"arguments": "{}"', '"arguments": "{\\"cmd\\": \\"cat"')
    saved.write_text(raw)                                                    # a session saved by 0.2.1
    b, _ = make(ws, server)
    b.load(saved)
    assert all(c["function"]["arguments"] == "{}" for m in b.messages for c in m.get("tool_calls") or []
               if c["id"] == "c9")


def test_server_error_message_is_readable(ws, server):
    from hermeticus.llm import ServerError
    a, _ = make(ws, server)
    a.messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "z", "type": "function", "function": {"name": "ls", "arguments": "{bad"}}]})
    with pytest.raises(ServerError) as e:
        asyncio.run(a._complete(a.messages))
    assert e.value.status == 500 and str(e.value).startswith("HTTP 500: Failed to parse tool call")


def test_compaction_fits_even_when_the_history_overflows(ws, server):
    from hermeticus.agent import drop_oldest
    a, ui = make(ws, server)
    a.messages.append({"role": "user", "content": "build the parser"})
    for i in range(30):                                   # a long single turn: 30 tool rounds
        a.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}]})
        a.messages.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read", "content": "x" * 900})
    size = len(json.dumps(a.messages))
    mock_server.STATE["max_chars"] = size // 3            # the summary request does not fit as it is
    summary = asyncio.run(a.compact())
    assert summary and mock_server.STATE["rejected"] >= 1
    assert len(a.messages) == 3 and a.messages[1]["content"].startswith("Summary of the session")
    ok = mock_server.STATE["requests"][-1]["messages"]
    assert ok[1]["content"] == "build the parser"           # the goal always stays
    for i, m in enumerate(ok):                              # every tool result follows its call
        if m["role"] == "tool":
            assert ok[i - 1]["role"] in ("assistant", "tool")
    assert drop_oldest([{"role": "system", "content": "s"}]) is None


def test_auto_compact_happens_mid_turn(ws, server):
    a, ui = make(ws, server, auto_compact=0.01)            # ~160 tokens of a 16k mock context
    asyncio.run(a.turn("look around"))
    infos = [e[1][0] for e in ui.events if e[0] == "info"]
    assert any("compacting history, then continuing" in i for i in infos)
    sent = [m for r in mock_server.STATE["requests"] for m in r["messages"]]
    assert any(m["role"] == "user" and str(m["content"]).startswith("Continue the task") for m in sent)
    assert a.messages[-1]["role"] == "assistant"
    assert not any("max_steps" in i for i in infos)          # it finished instead of looping
