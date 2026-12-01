# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
import asyncio

from hermeticus.sandbox import Sandbox
from hermeticus.tools import Tools, clip, needs_approval, normalize, parse_args


def T(ws):
    return Tools(Sandbox(ws), 4000, 20)


def run(t, name, **args):
    return asyncio.run(t.run(name, args))


def test_read_offset_limit(ws):
    r = run(T(ws), "read", path="a.txt", offset=2, limit=1)
    assert r.text.startswith("2\tbeta") and "offset=3" in r.text


def test_read_binary(ws):
    (ws / "b.bin").write_bytes(b"\0\1\2")
    assert "binary" in run(T(ws), "read", path="b.bin").text


def test_edit_unique_and_hints(ws):
    t = T(ws)
    assert run(t, "edit", path="a.txt", old="beta", new="BETA").ok
    assert "BETA" in (ws / "a.txt").read_text()
    miss = run(t, "edit", path="a.txt", old="  gamma", new="x")
    assert not miss.ok and "Closest line" in miss.text
    (ws / "d.txt").write_text("x\nx\n")
    dup = run(t, "edit", path="d.txt", old="x", new="y")
    assert not dup.ok and "2 times" in dup.text
    assert run(t, "edit", path="d.txt", old="x", new="y", all=True).ok
    assert (ws / "d.txt").read_text() == "y\ny\n"


def test_write_records_changes_and_undo(ws):
    t = T(ws)
    t.begin_checkpoint()
    run(t, "write", path="new/n.txt", content="1\n2\n")
    run(t, "edit", path="a.txt", old="alpha", new="ALPHA")
    assert t.changes["new/n.txt"] == [2, 0] and t.changes["a.txt"] == [1, 1]
    restored = t.undo()
    assert sorted(restored) == ["a.txt", "new/n.txt"]
    assert not (ws / "new" / "n.txt").exists() and (ws / "a.txt").read_text().startswith("alpha")
    assert t.undo() == []


def test_todo_parsing(ws):
    t = T(ws)
    run(t, "todo", items="[x] one\n- [>] two\n[ ] three\nfour")
    assert t.todos == [("done", "one"), ("doing", "two"), ("todo", "three"), ("todo", "four")]
    run(t, "todo", items=["[x] a", "[~] b"])
    assert t.todos == [("done", "a"), ("doing", "b")]


def test_normalize_aliases():
    name, args = normalize("write_file", {"file_path": "x", "text": "y"})
    assert name == "write" and args == {"path": "x", "content": "y"}
    name, args = normalize("read_file", {"filename": "x", "start": "5", "lines": "10"})
    assert name == "read" and args == {"path": "x", "offset": 5, "limit": 10}
    assert normalize("ask_user", {"choices": "a, b"})[1] == {"options": ["a", "b"]}


def test_bad_args_and_unknown_tool(ws):
    t = T(ws)
    assert "Did you mean read" in run(t, "raed", path="x").text
    assert "Expected args" in run(t, "read", wrong=1).text
    assert "not valid JSON" in asyncio.run(t.run("read", parse_args("{nope"))).text
    assert "not found" in run(t, "read", path="missing.txt").text


def test_approval_rules():
    ok = lambda c: not needs_approval("bash", {"cmd": c}, set())  # noqa: E731
    assert ok("ls -la") and ok("git status") and ok("ls && grep -r x . | head") and ok("find . -name '*.py'")
    assert not ok("rm -rf x") and not ok("cat a > b") and not ok("echo $(id)") and not ok("sleep 1 &")
    assert not ok("find . -delete") and not ok("git push") and not ok("ls; rm x")
    assert not needs_approval("bash", {"cmd": "cargo build"}, {"bash:cargo"})
    assert needs_approval("edit", {}, set()) and not needs_approval("edit", {}, {"edit"})
    assert not needs_approval("read", {}, set()) and not needs_approval("todo", {}, set())


def test_clip_keeps_head_and_tail():
    text = "H" * 100 + "M" * 1000 + "T" * 100
    c = clip(text, 300)
    assert c.startswith("H") and c.endswith("T") and "chars cut" in c and len(c) < 400


def test_write_append_builds_a_file_in_parts(ws):
    import asyncio

    from hermeticus.sandbox import Sandbox
    from hermeticus.tools import Tools, normalize
    t = Tools(Sandbox(ws), 4000, 20)
    t.begin_checkpoint()
    r1 = asyncio.run(t.run("write", {"path": "big.c", "content": "int a;\n"}))
    name, args = normalize("write", {"path": "big.c", "content": "int b;\n", "append": "true"})
    r2 = asyncio.run(t.run(name, args))
    assert r1.ok and r2.ok and "appended" in r2.text
    assert (ws / "big.c").read_text() == "int a;\nint b;\n"
    t.undo()
    assert not (ws / "big.c").exists()
