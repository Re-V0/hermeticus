# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Other distributions and systems: home directories outside /home, no /bin/bash, blocked user
namespaces, no /proc, other GPUs, servers with an API key. Nothing here needs the real systems."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import linux_only, requires_sandbox
from hermeticus import config, sandbox, server as srv
from hermeticus.config import Config
from hermeticus.llm import LlamaClient
from hermeticus.sandbox import Sandbox, SandboxError
from hermeticus.tools import Tools

SRC = Path(sandbox.__file__).resolve().parent.parent
PROBE = """
import subprocess, sys
from pathlib import Path
from hermeticus.sandbox import Sandbox
home = Path.home()
(home / "proj").mkdir(parents=True, exist_ok=True)
(home / ".ssh").mkdir(exist_ok=True)
(home / ".ssh" / "id").write_text("TOPSECRET")
sb = Sandbox(home / "proj")
r = subprocess.run(sb.command(sys.argv[1]), capture_output=True, text=True, env=sb.env())
print(r.stdout + r.stderr)
"""


def nested(home: str, cmd: str, *extra: str) -> str:
    """Run a sandboxed command on a pretend system (an outer bwrap) whose home directory is `home`."""
    outer = ["bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc", "--ro-bind", "/sys", "/sys",
             "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var", "--tmpfs", "/run",
             "--tmpfs", "/opt"]
    for d in ("/bin", "/sbin", "/lib", "/lib64"):
        if os.path.islink(d):
            outer += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            outer += ["--ro-bind", d, d]
    outer += [*extra, "--dir", home, "--ro-bind", str(SRC), "/hsrc", "--setenv", "HOME", home,
              "--setenv", "PYTHONPATH", "/hsrc", "--setenv", "PATH", "/usr/bin:/bin"]
    r = subprocess.run([*outer, "/usr/bin/python3", "-c", PROBE, cmd], capture_output=True, text=True)
    return r.stdout + r.stderr


def nested_works() -> bool:
    return bool(shutil.which("bwrap")) and os.path.exists("/usr/bin/python3") and "NEST" in nested("/home/u", "echo NEST")


# ---------------------------------------------------------------- the home directory stays hidden
@pytest.mark.parametrize("home", ["/home/u", "/var/home/u", "/opt/u", "/root", "/srv/u"])
def test_home_is_hidden_wherever_it_lives(home):
    if not nested_works():
        pytest.skip("nested bubblewrap is not possible here")
    out = nested(home, "cat $HOME/.ssh/id; touch $HOME/w && echo WRITABLE; ls /var/home /opt; echo hi > f && cat f")
    assert "TOPSECRET" not in out and "WRITABLE" in out and "hi" in out, out


def test_symlinked_home_is_hidden_too():
    if not nested_works():
        pytest.skip("nested bubblewrap is not possible here")
    out = nested("/var/home/u", "cat /var/home/u/.ssh/id /home/u/.ssh/id; echo DONE",
                 "--symlink", "var/home", "/home", "--dir", "/var/home/u")
    assert "TOPSECRET" not in out and "DONE" in out, out


@requires_sandbox
@linux_only
def test_var_is_not_readable(ws):
    out = asyncio.run(Tools(Sandbox(ws), 4000, 20).t_bash("ls /var /var/log /var/tmp; ls -A /var/lib; touch /var/tmp/x && echo OK"))
    assert "pacman.log" not in out and "systemd" not in out and "OK" in out


def test_opt_shows_only_root_installed_software(tmp_path, monkeypatch):
    for n in ("cuda", "mine", "open"):
        (tmp_path / n).mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "mine")
    real = Path.lstat

    def lstat(self):
        st = list(real(self))
        st[4] = 1000 if self.name == "mine" else 0
        st[0] = st[0] & ~0o777 | (0o777 if self.name == "open" else 0o755)       # whatever the umask is
        return os.stat_result(st)
    monkeypatch.setattr(Path, "lstat", lstat)
    assert [d.name for d in sandbox.opt_dirs(str(tmp_path))] == ["cuda"]


def test_directories_containing_home_are_refused(ws, monkeypatch, tmp_path):
    home = tmp_path / "homes" / "u"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for d in (home, home.parent, Path("/"), Path.home().parent):
        with pytest.raises(SandboxError):
            Sandbox(d)
        with pytest.raises(SandboxError):
            Sandbox(ws).add_ro(d)
    (home / "proj").mkdir()
    assert Sandbox(home / "proj").root == home / "proj"


# ---------------------------------------------------------------- shell, DNS, broken bwrap
def test_shell_falls_back(ws, monkeypatch):
    sb = Sandbox(ws)
    real = os.access
    monkeypatch.setattr(sandbox.os, "access", lambda p, m: False if str(p).endswith("/bash") else real(p, m))
    assert sb.shell() == "/bin/sh"
    monkeypatch.setattr(sandbox.os, "access", lambda p, m: str(p).startswith("/run/current-system/"))
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: "/run/current-system/sw/bin/" + n)
    assert sb.shell() == "/run/current-system/sw/bin/bash"
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: "/home/u/bin/" + n)     # invisible in the sandbox
    assert sb.shell() == "/bin/sh"


@linux_only
def test_net_mode_binds_the_real_resolv_conf(ws, monkeypatch):
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a: Path("/run/NetworkManager/resolv.conf")
                        if str(self) == "/etc/resolv.conf" else real(self, *a))
    assert "/run/NetworkManager/resolv.conf" in Sandbox(ws, "net").argv("true")
    assert "/run/NetworkManager/resolv.conf" not in Sandbox(ws, "strict").argv("true")


@linux_only                                               # bwrap is the Linux backend
def test_blocked_namespaces_disable_the_shell_and_the_checks(ws, tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "bwrap"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    t = Tools(Sandbox(ws), 4000, 20)
    assert "shell disabled" in t.sb.describe() and "blocked" in t.sb.describe()
    with pytest.raises(SandboxError, match="AppArmor"):
        asyncio.run(t.t_bash("echo hi"))
    f = ws / "a.py"
    f.write_text("x = (\n")
    out = asyncio.run(t.diagnose(f))
    assert "bwrap" not in out and "python syntax" in out           # the in-process check still works
    from hermeticus.hooks import Hooks
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    (config.CONFIG_PATH.parent / "hooks.toml").write_text('[[after_turn]]\nrun = "true"\nfeedback = true\n')
    assert Hooks(t, ws).active("after_turn") == []
    fake.write_text("#!/bin/sh\nexit 0\n")                         # fixed meanwhile: no restart needed
    assert "exit 0" in asyncio.run(t.t_bash("echo hi"))


@pytest.mark.parametrize("ids,hint", [("ID=ubuntu\nID_LIKE=debian\n", "apt"), ("ID=cachyos\nID_LIKE=arch\n", "pacman"),
                                      ("ID=fedora\n", "dnf"), ('ID="opensuse-leap"\nID_LIKE="suse opensuse"\n', "zypper"),
                                      ("ID=nixos\n", "pkgs.bubblewrap"), ("ID=alpine\n", "apk"), ("ID=x\n", "package")])
def test_install_hint(tmp_path, monkeypatch, ids, hint):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    f = tmp_path / "os-release"
    f.write_text(ids)
    assert hint in sandbox.install_hint(str(f))


# ---------------------------------------------------------------- no /proc (macOS)
@pytest.mark.skipif(not shutil.which("ps"), reason="ps not installed")
def test_processes_without_proc(monkeypatch):
    monkeypatch.setattr(srv, "has_proc", lambda: False)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        ticks = srv.start_ticks(p.pid)
        assert ticks > 0 and srv.alive(p.pid) and "time.sleep" in " ".join(srv.cmdline(p.pid))
        srv.STATE_DIR.mkdir(parents=True)
        srv.pid_file("x").write_text(json.dumps({"pid": p.pid, "ticks": ticks}))
        assert srv.running("x")["pid"] == p.pid
        assert srv.stop(p.pid, 5)                        # a zombie (our child) counts as stopped
        p.wait(5)
        assert not srv.alive(p.pid) and srv.running("x") is None
    finally:
        p.kill()
        p.wait()


def test_pid_for_port_on_freebsd(monkeypatch):
    out = f"nobody mock 999999 3 tcp4 127.0.0.1:8080 *:*\nu python {os.getpid()} 4 tcp4 127.0.0.1:8080 *:*\n"
    monkeypatch.setattr(srv, "has_proc", lambda: False)
    monkeypatch.setattr(srv, "_tool_output", lambda *a: out if a[0] == "sockstat" else "")
    assert srv.pid_for_port(8080) == os.getpid()              # the first is not a process of ours


def test_command_line_on_freebsd(monkeypatch):
    monkeypatch.setattr(srv.sys, "platform", "freebsd15")
    monkeypatch.setattr(srv, "_tool_output", lambda *a: " 4242 python3.12 /usr/local/bin/python3 mock.py 8080"
                        if a[0] == "procstat" else "")
    assert srv.cmdline(4242) == ["/usr/local/bin/python3", "mock.py", "8080"] and srv.cmdline(1) == []


def test_listening_port_without_proc(monkeypatch, server):
    monkeypatch.setattr(srv, "has_proc", lambda: False)
    assert srv.port_listening(int(server.rsplit(":", 1)[1])) and not srv.port_listening(1)


# ---------------------------------------------------------------- AMD GPUs
def amd(tmp_path: Path, vram: int, rail: str | None) -> Path:
    dev = tmp_path / "drm" / "card0" / "device"
    hw = dev / "hwmon" / "hwmon4"
    hw.mkdir(parents=True)
    for k, v in {"vendor": "0x1002", "mem_info_vram_used": 1 << 30, "mem_info_vram_total": vram,
                 "mem_info_gtt_used": 1 << 30, "mem_info_gtt_total": 16 << 30}.items():
        (dev / k).write_text(str(v))
    (hw / "power1_average").write_text("25000000")
    (hw / "power1_label").write_text("PPT")              # discrete cards say PPT as well
    if rail:
        (hw / "in1_label").write_text(rail)
    return tmp_path / "drm"


@pytest.mark.parametrize("vram,rail,shared", [(512 << 20, "vddnb", True), (96 << 30, "vddnb", True),
                                              (16 << 30, None, False), (2 << 30, None, False)])
def test_amd_integrated_or_discrete(tmp_path, monkeypatch, vram, rail, shared):
    monkeypatch.setattr(srv.shutil, "which", lambda n: None)
    drm = str(amd(tmp_path, vram, rail))
    assert srv.amd_gpus(drm)[0].shared is shared
    assert srv.gpu_power(drm) == [("AMD APU" if shared else "AMD GPU", 25.0)]


# ---------------------------------------------------------------- defaults from the system
def test_projects_dir_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert config.default_projects_dir() == "~/Projects"
    (tmp_path / "src").mkdir()
    assert config.default_projects_dir() == "~/src"
    (tmp_path / "Projekty").mkdir()
    f = config.CONFIG_PATH.parent.parent / "user-dirs.dirs"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text('XDG_PROJECTS_DIR="$HOME/Projekty"\n')
    assert config.default_projects_dir() == "~/Projekty"


def test_currency_follows_the_locale(monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    assert config.default_currency() == ""
    monkeypatch.setenv("LC_ALL", "xx_NOPE.UTF-8")
    assert config.default_currency() == ""


@pytest.mark.parametrize("env,expected", [({"TERM": "xterm-kitty"}, True), ({"TERM": "linux"}, False),
                                          ({"TERM": "xterm", "SSH_CONNECTION": "x"}, False),
                                          ({"TERM_PROGRAM": "WezTerm"}, True)])
def test_nerd_font_default(monkeypatch, env, expected):
    for k in ("TERM", "TERM_PROGRAM", "SSH_CONNECTION"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    config.default_nerd_font.cache_clear()
    assert config.default_nerd_font() is expected
    config.default_nerd_font.cache_clear()


# ---------------------------------------------------------------- other models, servers with a key
@pytest.mark.parametrize("template,effort,kw", [
    ("{{ reasoning_effort }}", "low", {"reasoning_effort": "low"}),
    ("{{ reasoning_effort }}{{ enable_thinking }}", "none", {"reasoning_effort": "none"}),
    ("{% if enable_thinking %}", "none", {"enable_thinking": False}),
    ("{% if enable_thinking %}", "high", {"enable_thinking": True}),
    ("", "low", {"reasoning_effort": "low"}), ("{% if enable_thinking %}", "", {})])
def test_effort_speaks_the_templates_language(template, effort, kw):
    import httpx
    c = LlamaClient("http://x")
    c.http = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"chat_template": template, "build_info": "b1"})))
    asyncio.run(c.info())
    assert c.template_kwargs(effort) == kw


def test_api_key_goes_only_to_its_own_server():
    cfg = Config(url="https://llm.example:8443/", api_key="sk-x")
    assert cfg.auth(cfg.url) == {}                       # not bound yet
    cfg.bind_key()
    assert cfg.auth("https://llm.example:8443/v1")["Authorization"] == "Bearer sk-x"
    for other in ("http://llm.example:8443", "https://llm.example", "http://127.0.0.1:8080", "https://evil:8443"):
        assert cfg.auth(other) == {}
    cfg.url = "http://127.0.0.1:8080"                    # switched with /server use
    cfg.bind_key()
    assert cfg.auth(cfg.url) == {}


def test_agent_sends_the_key_and_drops_it_on_another_server(ws, monkeypatch):
    from hermeticus.agent import Agent
    monkeypatch.setenv("HERMETICUS_API_KEY", "sk-env")
    cfg = Config.load()
    cfg.url, cfg.workdir = "http://10.0.0.5:8080", str(ws)
    a = Agent(cfg, None)
    assert a.client.http.headers["authorization"] == "Bearer sk-env"
    asyncio.run(a.use_server("http://127.0.0.1:8081"))
    assert "authorization" not in a.client.http.headers
    asyncio.run(a.use_server("http://10.0.0.5:8080"))
    assert a.client.http.headers["authorization"] == "Bearer sk-env"
    assert "HERMETICUS_API_KEY" not in a.sandbox.env()


def test_scan_sends_the_key_only_to_the_configured_server(monkeypatch):
    seen = {}

    async def probe(url, client, headers=None):
        seen[url] = headers
    monkeypatch.setattr(srv, "probe", probe)
    monkeypatch.setattr(srv, "LLAMA_PORTS", (8080, 8081))
    asyncio.run(srv.scan("http://127.0.0.1:8081/", headers={"Authorization": "Bearer k"}))
    assert [u for u, h in seen.items() if h] == ["http://127.0.0.1:8081"] and len(seen) == 3


# ---------------------------------------------------------------- case-insensitive filesystems (macOS)
def test_git_is_protected_under_other_spellings(ws):
    sb = Sandbox(ws)
    for p in (".git/config", ".GIT/config", ".Git/hooks/pre-commit"):
        with pytest.raises(SandboxError):
            sb.writable(p)
    (ws / "alias").symlink_to(ws / ".git")               # resolves to .git
    with pytest.raises(SandboxError):
        sb.writable("alias/config")
    assert sb.writable(".gitignore") and sb.writable("src/git")


def test_home_is_refused_under_another_spelling(tmp_path, monkeypatch):
    home = tmp_path / "Home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    real = os.path.samefile
    monkeypatch.setattr(sandbox.os.path, "samefile", lambda a, b: real(str(a).replace("/HOME", "/Home"),
                                                                       str(b).replace("/HOME", "/Home")))
    assert sandbox.too_broad(tmp_path / "HOME") and not sandbox.too_broad(tmp_path / "Home" / "x")
