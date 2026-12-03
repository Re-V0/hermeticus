# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The agent must never read or write outside its workspace."""
import getpass
import asyncio
import os
import sys
from pathlib import Path

import pytest
from conftest import requires_sandbox

from hermeticus.sandbox import Sandbox, SandboxError
from hermeticus.tools import Tools


def tools(ws, mode="strict"):
    return Tools(Sandbox(ws, mode), 4000, 20)


def run(t, name, **args):
    return asyncio.run(t.run(name, args))


@pytest.mark.parametrize("path", ["../outside/secret.txt", "linkfile", "linkdir/secret.txt", "~/.bashrc",
                                  "/etc/hostname", "src/../../outside/secret.txt"])
def test_read_outside_is_denied(ws, path):
    r = run(tools(ws), "read", path=path)
    assert not r.ok and "denied" in r.text and "SECRET" not in r.text


def test_absolute_path_inside_is_allowed(ws):
    r = run(tools(ws), "read", path=str(ws / "a.txt"))
    assert r.ok and "beta" in r.text


@pytest.mark.parametrize("name,args", [
    ("ls", {"path": ".."}), ("ls", {"path": "linkdir"}), ("ls", {"path": "linkdir/*"}),
    ("ls", {"path": "**/*"}), ("ls", {"path": "../*"}), ("grep", {"pattern": "SECRET"}),
    ("grep", {"pattern": "SECRET", "path": "linkdir"}), ("grep", {"pattern": "SECRET", "path": ".."}),
])
def test_listing_and_search_never_show_outside(ws, name, args):
    assert "SECRET" not in run(tools(ws), name, **args).text
    assert "secret.txt" not in run(tools(ws), name, **args).text


@pytest.mark.parametrize("path", ["../outside/new.txt", "linkdir/new.txt", "/tmp/hermeticus-pwn"])
def test_write_outside_is_denied(ws, path):
    r = run(tools(ws), "write", path=path, content="x")
    assert not r.ok
    assert not (ws.parent / "outside" / "new.txt").exists() and not Path("/tmp/hermeticus-pwn").exists()


def test_edit_through_symlink_is_denied(ws):
    r = run(tools(ws), "edit", path="linkfile", old="SECRET", new="X")
    assert not r.ok and (ws.parent / "outside" / "secret.txt").read_text().startswith("SECRET")


def test_git_dir_is_read_only_for_file_tools(ws):
    r = run(tools(ws), "write", path=".git/config", content="[core]\nfsmonitor = evil")
    assert not r.ok and "protected" in r.text
    assert "fsmonitor" not in (ws / ".git" / "config").read_text()


@pytest.mark.parametrize("root", [Path("/"), Path.home()])
def test_refuses_root_and_home_as_workspace(root):
    with pytest.raises(SandboxError):
        Sandbox(root)


def test_unknown_mode_falls_back_to_strict(ws):
    assert Sandbox(ws, "off").mode == "strict"


@requires_sandbox
@pytest.mark.parametrize("cmd,leak", [
    ("cat ../outside/secret.txt", "SECRET"),
    ("cat linkfile", "SECRET"),
    ("ls -A $HOME", ".bashrc"),
    (f"ls {Path.home()}/Projects", "Hermeticus"),
    ("env", "sk-test-leak"),
    ("cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n'", "sk-test-leak"),
    ("echo pwn > .git/config; cat .git/config", "pwn"),
    ("touch /etc/hermeticus-x 2>&1; ls /etc/hermeticus-x 2>&1", "/etc/hermeticus-x\n"),
    ("python3 -c 'import socket; socket.create_connection((\"1.1.1.1\", 80), 2); print(\"NET\" + \"-OK\")' 2>&1",
     "NET-OK"),
    ("ls /mnt /media /run/media 2>&1", getpass.getuser()),
])
def test_bash_cannot_escape(ws, monkeypatch, cmd, leak):
    monkeypatch.setenv("FAKE_TOKEN", "sk-test-leak")
    r = run(tools(ws), "bash", cmd=cmd)
    assert leak not in r.text, r.text


@requires_sandbox
def test_bash_can_work_inside_workspace(ws):
    r = run(tools(ws), "bash", cmd="echo built > out.txt && python3 -c 'print(6*7)' && cat out.txt && pwd")
    assert "42" in r.text and "built" in r.text and str(ws) in r.text
    assert (ws / "out.txt").read_text() == "built\n"


@requires_sandbox
def test_bash_tmp_is_private(ws):
    run(tools(ws), "bash", cmd="echo x > /tmp/hermeticus-private")
    assert not Path("/tmp/hermeticus-private").exists()


@requires_sandbox
def test_git_write_opt_in(ws):
    t = Tools(Sandbox(ws, "strict", git_write=True), 4000, 20)
    assert run(t, "write", path=".git/description", content="ok").ok
    assert "ok" in run(t, "bash", cmd="echo ok > .git/x && cat .git/x").text


@requires_sandbox
def test_bash_timeout_kills(ws):
    r = run(Tools(Sandbox(ws), 4000, 1), "bash", cmd="sleep 10")
    assert "timeout" in r.text


def test_no_bwrap_disables_shell(ws, monkeypatch):
    t = tools(ws)
    monkeypatch.setattr(t.sb, "runner", None)
    r = run(t, "bash", cmd="echo hi")
    assert not r.ok and ("bubblewrap" in r.text or "sandbox-exec" in r.text)


def test_env_whitelist(ws, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "nope")
    sb = Sandbox(ws)
    env = sb.env()
    assert "ANTHROPIC_API_KEY" not in env
    if sys.platform == "darwin":                    # the real home is not readable there: a private one
        assert env["HOME"] == str(sb.scratch / "home") and env["TMPDIR"] == str(sb.scratch / "tmp")
    else:
        assert env["HOME"] == str(Path.home())
    mac = {"DEVELOPER_DIR", "SDKROOT"} if sys.platform == "darwin" else set()   # the developer tools, found outside
    assert set(env) <= set(os.environ) | {"HOME", "TERM", "NO_COLOR", "PAGER", "GIT_PAGER", "TMPDIR", "PWD"} | mac


# ---------------------------------------------------------------- /add-dir (read-only extra directories)
@pytest.fixture
def lib(tmp_path):
    d = tmp_path / "lib"
    (d / "pkg").mkdir(parents=True)
    (d / "pkg" / "util.py").write_text("def helper():\n    return 'LIBRARY'\n")
    (d / "escape").symlink_to(tmp_path / "outside")
    return d


def test_add_dir_is_readable_but_never_writable(ws, lib):
    t = tools(ws)
    t.sb.add_ro(lib)
    assert "LIBRARY" in run(t, "read", path=str(lib / "pkg" / "util.py")).text
    assert "util.py" in run(t, "ls", path=str(lib / "pkg")).text
    assert "LIBRARY" in run(t, "grep", pattern="LIBRARY", path=str(lib)).text
    for name, args in (("write", {"path": str(lib / "pkg" / "x.py"), "content": "x"}),
                       ("edit", {"path": str(lib / "pkg" / "util.py"), "old": "LIBRARY", "new": "HACKED"})):
        r = run(t, name, **args)
        assert not r.ok and "denied" in r.text
    assert "LIBRARY" in (lib / "pkg" / "util.py").read_text() and not (lib / "pkg" / "x.py").exists()
    # a symlink inside the added dir that points elsewhere stays closed
    for path in (str(lib / "escape" / "secret.txt"), str(lib / "escape")):
        r = run(t, "read", path=path)
        assert not r.ok and "SECRET" not in r.text
    assert "SECRET" not in run(t, "grep", pattern="SECRET", path=str(lib)).text
    assert "(outside workspace" in run(t, "ls", path=str(lib)).text
    assert t.sb.remove_ro(lib) and not run(t, "read", path=str(lib / "pkg" / "util.py")).ok


def test_add_dir_refuses_home_root_and_the_workspace(ws, lib):
    sb = Sandbox(ws)
    for bad in (Path.home(), Path("/"), ws / "src", lib / "missing"):
        with pytest.raises(SandboxError):
            sb.add_ro(bad)
    assert sb.extra == []


@requires_sandbox
def test_add_dir_in_the_shell_is_read_only(ws, lib):
    t = tools(ws)
    t.sb.add_ro(lib)
    out = run(t, "bash", cmd=f"cat {lib}/pkg/util.py; touch {lib}/pkg/new 2>&1 || echo RO-OK; "
                             f"cat {lib}/escape/secret.txt 2>&1; ls {lib.parent}").text
    assert "LIBRARY" in out and "RO-OK" in out and "SECRET" not in out
    assert not (lib / "pkg" / "new").exists()
    listing = run(t, "bash", cmd=f"ls {lib.parent}").text.split()
    assert "outside" not in listing                                         # siblings stay invisible
    if sys.platform != "darwin":                                            # macOS: the parent is not listable at all
        assert "lib" in listing
    out2 = run(t, "bash", cmd=f"echo hi > {ws}/w.txt && cat {ws}/w.txt").text
    assert "hi" in out2                                                     # workspace still writable


# ---------------------------------------------------------------- nested repositories
def test_file_tools_never_write_a_nested_git(ws):
    (ws / "vendor" / "lib" / ".git").mkdir(parents=True)
    t = tools(ws)
    for p in ("vendor/lib/.git/config", "vendor/lib/.git/hooks/pre-commit", "new/.git/config", "a/.GIT/HEAD",
              "x/.git"):
        r = run(t, "write", path=p, content="[core]\n\tfsmonitor = evil\n")
        assert not r.ok and "protected" in r.text, p
    assert not (ws / "new").exists()


@requires_sandbox
def test_bash_cannot_plant_a_nested_repository(ws):
    (ws / "vendor" / "lib" / ".git").mkdir(parents=True)
    (ws / "vendor" / "lib" / ".git" / "config").write_text("[core]\n")
    t = tools(ws)
    r = run(t, "bash", cmd="echo '[core] fsmonitor = evil' >> vendor/lib/.git/config; echo done")
    assert "fsmonitor" not in (ws / "vendor" / "lib" / ".git" / "config").read_text()       # read-only
    if sys.platform == "darwin":                 # sandbox-exec refuses a new .git up front, in any spelling
        r = run(t, "bash", cmd="mkdir -p sub/.git/hooks; mkdir -p up/.GIT; printf 'gitdir: x' > w.git; "
                               "mkdir w && printf 'gitdir: x' > w/.git; echo made")
        assert "made" in r.text and not (ws / "sub" / ".git").exists() and not (ws / "up" / ".GIT").exists()
        assert not (ws / "w" / ".git").exists() and (ws / "w.git").exists() and (ws / "w").is_dir()
        return
    r = run(t, "bash", cmd="mkdir -p sub/.git/hooks && printf '#!/bin/sh\\nid\\n' > sub/.git/hooks/post-checkout "
                           "&& printf 'gitdir: /tmp/x' > other.git && mkdir w && printf 'gitdir: x' > w/.git && echo made")
    assert "made" in r.text and "removed" in r.text and "sub/.git" in r.text and "w/.git" in r.text
    assert not (ws / "sub" / ".git").exists() and not (ws / "w" / ".git").exists()
    assert (ws / "sub").is_dir() and (ws / "other.git").exists()                       # only .git itself goes
    assert "removed" not in run(t, "bash", cmd="echo again").text


@requires_sandbox
def test_users_own_commands_and_git_write_keep_nested_repositories(ws):
    t = tools(ws)
    assert "removed" not in asyncio.run(t.t_bash("mkdir -p mine/.git", guard=False))
    assert (ws / "mine" / ".git").is_dir()
    assert "removed" not in run(t, "bash", cmd="echo next").text                         # known now
    w = Tools(Sandbox(ws, "strict", git_write=True), 4000, 20)
    assert "removed" not in run(w, "bash", cmd="mkdir -p theirs/.git && echo ok").text
    assert (ws / "theirs" / ".git").is_dir()
