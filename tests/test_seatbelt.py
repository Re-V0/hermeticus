"""macOS: the shell under sandbox-exec. The profile text is checked everywhere; what it really lets
through is checked on macOS (CI runs these on a macOS runner)."""
import asyncio
import os
import shutil
import socket
import sys
import uuid
from pathlib import Path

import pytest

from conftest import requires_sandbox
from hermeticus.sandbox import MAC_HIDDEN, Sandbox, seatbelt_profile
from hermeticus.tools import Tools

on_mac = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")


def test_profile_denies_by_default_and_gives_back_only_the_workspace():
    p = seatbelt_profile(Path("/Users/me/proj"), "strict", False, Path("/private/var/folders/x/T/s"),
                         extra=[Path("/Users/me/lib")], ro=[Path("/Users/me/.cargo/bin")],
                         gits=[Path("/Users/me/proj/vendor/.git")], home_dirs=[Path("/Users/me")])
    lines = p.splitlines()
    assert lines[:2] == ["(version 1)", "(deny default)"]
    deny_read = next(i for i, l in enumerate(lines) if l.startswith("(deny file-read*"))
    give_back = next(i for i, l in enumerate(lines) if "(subpath \"/Users/me/proj\")" in l and "file-write*" in l)
    no_git = next(i for i, l in enumerate(lines) if l.startswith("(deny file-write*"))
    assert deny_read < give_back < no_git                     # later rules win in Seatbelt
    assert all(f'(subpath "{d}")' in lines[deny_read] for d in MAC_HIDDEN)
    assert '"/Users/me/lib"' in p and "file-write*" not in next(l for l in lines if '"/Users/me/lib"' in l)
    assert '(subpath "/Users/me/proj/vendor/.git")' in lines[no_git] and "[Gg][Ii][Tt]" in lines[no_git]
    assert "network" not in p


def test_profile_net_mode_and_git_write():
    p = seatbelt_profile(Path("/w"), "net", True, Path("/s"))
    assert "(allow network*)" in p and "(deny file-write*" not in p


def test_profile_lets_the_users_own_commands_make_a_nested_repo():
    agent = seatbelt_profile(Path("/w"), "strict", False, Path("/s"))
    own = seatbelt_profile(Path("/w"), "strict", False, Path("/s"), new_git=True)
    assert '#"^/w/(.*/)?[.][Gg][Ii][Tt](/|$)"' in agent
    assert '#"^/w/[.][Gg][Ii][Tt](/|$)"' in own and "(.*/)?" not in own      # the project's own stays


def test_profile_quotes_odd_paths():
    p = seatbelt_profile(Path('/Users/me/a "b" (1).c'), "strict", False, Path("/s"))
    assert '(subpath "/Users/me/a \\"b\\" (1).c")' in p
    assert p.count("(regex") == 0                             # a quote cannot go into the regex: subpaths only
    p = seatbelt_profile(Path("/Users/me/a (1).c"), "strict", False, Path("/s"))
    assert '#"^/Users/me/a [(]1[)][.]c/(.*/)?[.][Gg][Ii][Tt](/|$)"' in p


# ---------------------------------------------------------------- the real thing
def sh(sb: Sandbox, cmd: str) -> str:
    return asyncio.run(Tools(sb, 8000, 30).t_bash(cmd))


@pytest.fixture
def secret_home():
    """A file in the real home directory, which the shell must not read."""
    f = Path.home() / f".hermeticus-test-{uuid.uuid4().hex[:8]}"
    f.write_text("HOMESECRET\n")
    yield f
    f.unlink(missing_ok=True)


@on_mac
@requires_sandbox
def test_mac_shell_works_in_the_workspace(ws):
    sb = Sandbox(ws)
    out = sh(sb, "echo built > out.txt && cat out.txt && pwd && python3 -c 'print(6*7)' && echo $HOME "
                 "&& touch \"$HOME/cache\" \"$TMPDIR/t\" && echo SCRATCH-OK && ls /usr/bin >/dev/null && echo SYS-OK")
    assert "built" in out and str(ws) in out and "42" in out, out
    assert "SCRATCH-OK" in out and "SYS-OK" in out and str(sb.scratch) in out, out
    assert (ws / "out.txt").read_text() == "built\n"


@on_mac
@requires_sandbox
def test_mac_home_tmp_and_neighbours_are_hidden(ws, tmp_path, secret_home):
    (tmp_path / "neighbour.txt").write_text("NEIGHBOUR\n")
    sb = Sandbox(ws)
    out = sh(sb, f"cat {secret_home} 2>&1; cat {str(secret_home).upper()} 2>&1; ls {Path.home()} 2>&1; "
                 f"cat {tmp_path / 'neighbour.txt'} 2>&1; ls /tmp 2>&1; ls /Volumes 2>&1; echo DONE")
    assert "DONE" in out and "HOMESECRET" not in out and "NEIGHBOUR" not in out, out


@on_mac
@requires_sandbox
def test_mac_nothing_is_written_outside(ws, tmp_path):
    sb = Sandbox(ws)
    out = sh(sb, f"touch {tmp_path / 'new-file'} 2>&1; touch {Path.home() / '.hermeticus-x'} 2>&1; "
                 f"touch /tmp/hermeticus-x 2>&1; echo DONE")
    assert "DONE" in out
    assert not (tmp_path / "new-file").exists() and not (Path.home() / ".hermeticus-x").exists()
    assert not Path("/tmp/hermeticus-x").exists()


@on_mac
@requires_sandbox
def test_mac_git_is_read_only_in_any_spelling(ws):
    sb = Sandbox(ws)
    out = sh(sb, "echo evil >> .git/config 2>&1; echo evil >> .GIT/config 2>&1; mkdir .git/hooks 2>&1; "
                 "echo DONE")
    assert "DONE" in out and "evil" not in (ws / ".git" / "config").read_text(), out
    assert not (ws / ".git" / "hooks").exists()
    w = Sandbox(ws, git_write=True)
    assert "OK" in sh(w, "echo fine >> .git/config && echo OK")


@on_mac
@requires_sandbox
def test_mac_network_only_in_net_mode(ws):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    probe = (f"python3 -c \"import socket; s=socket.create_connection(('127.0.0.1', {port}), 3); print('CONNECTED')\" "
             f"2>&1 | tail -1")
    try:
        assert "CONNECTED" not in sh(Sandbox(ws), probe)
        assert "CONNECTED" in sh(Sandbox(ws, "net"), probe)
    finally:
        srv.close()


@on_mac
@requires_sandbox
def test_mac_add_dir_is_read_only(ws, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "util.py").write_text("LIBRARY\n")
    sb = Sandbox(ws)
    sb.add_ro(lib)
    out = sh(sb, f"cat {lib / 'util.py'}; touch {lib / 'new'} 2>&1 || echo RO-OK")
    assert "LIBRARY" in out and "RO-OK" in out and not (lib / "new").exists(), out


@on_mac
@requires_sandbox
@pytest.mark.skipif(not (shutil.which("git") and os.path.exists("/Library/Developer/CommandLineTools")
                         or os.path.exists("/Applications/Xcode.app")), reason="no developer tools")
def test_mac_developer_tools_run(ws):
    """git and the C compiler run straight from the developer dir (not via xcrun, whose cache the
    shell may not write): no complaints on stderr."""
    import subprocess
    shutil.rmtree(ws / ".git")
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    (ws / "m.c").write_text('#include <stdio.h>\nint main(void){puts("COMPILED");return 0;}\n')
    out = sh(Sandbox(ws), "git status --short >/dev/null && echo GIT-OK; cc m.c -o m 2>&1 && ./m; "
                          "gcc -fsyntax-only m.c 2>&1 && echo GCC-OK; command -v cc gcc")
    assert "GIT-OK" in out and "COMPILED" in out and "GCC-OK" in out, out
    assert "xcrun:" not in out and "couldn't create cache" not in out, out
    assert not any(l.startswith("/usr/bin/") for l in out.splitlines()), out   # not the shims
