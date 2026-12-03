# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Sandbox: the agent is ALWAYS confined to its workspace directory.

File tools: every path is resolved (symlinks included) and must stay inside the workspace.
Shell: bubblewrap with a minimal view of the system:
  * allow-list view of the filesystem: only system dirs (/usr, /etc, /sys, software root installed in
    /opt, package databases from /var) are mounted, read-only, so compilers and interpreters work.
    Everything else (/home, /mnt, /media, other drives, other projects, dotfiles, keys) simply does
    not exist;
  * /tmp, /run and the rest of /var are empty private tmpfs;
  * HOME is an empty, writable, throw-away tmpfs wherever it lives (/home/x, /var/home/x on ostree
    systems, /opt/x, ...): it is masked after the system dirs (tool caches work, nothing persists);
  * selected toolchain dirs (~/.cargo, ~/.rustup, ...) are mounted read-only so builds still work;
  * the workspace is the only persistent writable path; its .git is read-only by default
    (a writable .git/config or hook would run code OUTSIDE the sandbox on your next git command);
  * environment is cleared (no API keys or tokens leak) and only a small whitelist is passed;
  * all namespaces are unshared; network only in 'net' mode.
macOS has no bubblewrap: there the shell runs under sandbox-exec with a Seatbelt profile written
for the workspace (see seatbelt_profile): the system is readable, but home directories, other
users, other drives and the shared temp dirs are not; the workspace (its .git read-only) and a
private scratch HOME/TMPDIR are the only writable places; no network outside 'net' mode.
There is deliberately no "off" mode. Where neither works (FreeBSD, a Linux without user namespaces),
the shell is disabled; commands never run unsandboxed.
"""
from __future__ import annotations

import functools
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path

MODES = ("strict", "net")
# NixOS: the store and profiles only. /nix/var also holds the daemon socket, which builds outside the sandbox.
SYSTEM_RO = ("/usr", "/etc", "/sys", "/nix/store", "/nix/var/nix/profiles")
SYSTEM_LINKS = ("/bin", "/sbin", "/lib", "/lib64", "/lib32")
PRIVATE_TMP = ("/tmp", "/var", "/run")
# Never all of /var: it holds home directories (ostree), mail, databases and other people's files.
VAR_RO = ("/var/lib/pacman/local", "/var/lib/dpkg", "/var/lib/rpm", "/var/lib/alternatives", "/var/db/pkg",
          "/var/db/repos", "/var/cache/fontconfig", "/var/lib/texmf", "/var/lib/ghc")
RUN_LINKS = ("/run/current-system",)         # NixOS: PATH points here
DEFAULT_RO_PATHS = ("~/.cargo/bin", "~/.cargo/registry", "~/.rustup", "~/.local/bin", "~/.local/share/uv",
                    "~/.local/lib", "~/.nvm", "~/.bun", "~/.deno", "~/go/bin", "~/.pyenv", "~/.npm-global",
                    "~/.ghcup", "~/.sdkman")
ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME", "SHELL", "TZ", "CARGO_HOME",
            "RUSTUP_HOME", "GOPATH", "JAVA_HOME", "VIRTUAL_ENV")
PROTECTED = (".git",)        # never writable by file tools (see module docstring)
SEATBELT = "/usr/bin/sandbox-exec"
# macOS services a shell and its tools need: user and group lookups, logging, notifications, temp dirs
MACH_SERVICES = ("com.apple.system.opendirectoryd.libinfo", "com.apple.system.opendirectoryd.membership",
                 "com.apple.system.notification_center", "com.apple.system.logger", "com.apple.logd",
                 "com.apple.diagnosticd", "com.apple.bsd.dirhelper", "com.apple.cfprefsd.daemon",
                 "com.apple.cfprefsd.agent", "com.apple.system.DirectoryService.libinfo_v1")
NET_SERVICES = ("com.apple.trustd.agent", "com.apple.trustd", "com.apple.SecurityServer",
                "com.apple.SystemConfiguration.configd", "com.apple.dnssd.service", "com.apple.mDNSResponder")
# never readable from the shell on macOS (the workspace, /add-dir and the toolchain dirs are let back in)
MAC_HIDDEN = ("/Users", "/Volumes", "/private/var/folders", "/private/tmp", "/private/var/tmp", "/cores")


class SandboxError(Exception):
    pass


def homes() -> set[Path]:
    """Every spelling of the user's home directory ($HOME, the passwd entry, symlinks resolved)."""
    out = {Path.home()}
    try:
        out.add(Path(pwd.getpwuid(os.getuid()).pw_dir))
    except KeyError:                             # a uid without a passwd entry (containers)
        pass
    out |= {h.resolve() for h in out}
    return {h for h in out if h.is_absolute() and h != Path("/")}


def same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def too_broad(d: Path) -> bool:
    """/, $HOME or any directory that contains $HOME, also under another spelling (case-insensitive
    filesystems, as on macOS)."""
    return d == Path("/") or any(h.is_relative_to(d) or any(same_file(a, d) for a in (h, *h.parents))
                                 for h in homes())


def git_dirs(root: Path, seconds: float = 2.0) -> set[Path]:
    """Every .git below root, the top one excepted (any spelling: .GIT is .git on macOS). A nested
    repository's .git/config or hooks run code with the user's rights when the user runs git there."""
    import time
    deadline = time.monotonic() + seconds
    found: set[Path] = set()
    stack = [str(root)]
    while stack and time.monotonic() < deadline:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if e.name.casefold() in PROTECTED:
                if d != str(root):
                    found.add(Path(e.path))
                continue                             # never look inside a .git
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
            except OSError:
                continue
    return found


def opt_dirs(base: str = "/opt") -> list[Path]:
    """Software in /opt (CUDA, ROCm, vendor SDKs): entries installed by root that nobody else may write.
    A home directory or project that lives in /opt belongs to its user and is left out."""
    try:
        entries = sorted(Path(base).iterdir())
    except OSError:
        return []
    out = []
    for e in entries:
        try:
            st = e.lstat()
        except OSError:
            continue
        if e.is_dir() and not e.is_symlink() and st.st_uid == 0 and not st.st_mode & 0o022 \
                and os.access(e, os.R_OK | os.X_OK):
            out.append(e)
    return out


def install_hint(os_release: str = "/etc/os-release") -> str:
    """How to install bubblewrap on this system."""
    if sys.platform == "darwin":
        return f"macOS normally has {SEATBELT}; without it the agent works without a shell (file tools still do)"
    if sys.platform != "linux":
        return "it exists only for Linux, so on this system the agent works without a shell (file tools still do)"
    ids = ""
    try:
        for line in Path(os_release).read_text().splitlines():
            key, _, value = line.partition("=")
            if key in ("ID", "ID_LIKE"):
                ids += " " + value.strip().strip("\"'")
    except OSError:
        pass
    known = set(ids.split())
    for names, cmd in ((("nixos",), "add pkgs.bubblewrap to your packages"),
                       (("arch",), "sudo pacman -S bubblewrap"),
                       (("debian", "ubuntu"), "sudo apt install bubblewrap"),
                       (("fedora", "rhel", "centos"), "sudo dnf install bubblewrap"),
                       (("suse", "opensuse"), "sudo zypper install bubblewrap"),
                       (("alpine",), "doas apk add bubblewrap"),
                       (("void",), "sudo xbps-install bubblewrap"),
                       (("gentoo",), "sudo emerge sys-apps/bubblewrap")):
        if known & set(names):
            return f"install it: {cmd}"
    return "install the package `bubblewrap`"


def explain(stderr: str) -> str:
    """bwrap's own error in words a user can act on."""
    err = (stderr.strip().splitlines() or ["bwrap failed"])[-1].removeprefix("bwrap: ")
    low = err.lower()
    if "uid map" in low or "namespace" in low or "loopback" in low or "operation not permitted" in low:
        return (f"this system does not let bwrap create a sandbox ({err}); on Ubuntu 24.04+ load the AppArmor "
                f"profile for bwrap (package apparmor-profiles), in a container allow user namespaces")
    return f"bwrap does not work here ({err})"


def _q(p) -> str:
    """A string in Seatbelt's profile language."""
    return '"' + str(p).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _regex_literal(s: str) -> str | None:
    """A path as a POSIX regex matching only itself (special characters in brackets); None when the
    path holds characters that cannot be written that way (they are left to the subpath rules)."""
    out = []
    for c in s:
        if c in '"\\^]\n':
            return None
        out.append(f"[{c}]" if c in ".[()*+?{}|$" else c)
    return "".join(out)


def seatbelt_profile(root: Path, mode: str, git_write: bool, scratch: Path, extra=(), ro=(),
                     gits=(), hidden=MAC_HIDDEN, home_dirs=(), new_git: bool = False) -> str:
    """The sandbox-exec profile for one workspace. Later rules win over earlier ones, so it reads as:
    deny everything; allow reading the system; take away homes, drives and shared temp dirs; give
    back the workspace, /add-dir and toolchains read-only, then the workspace and scratch writable;
    finally take .git away from writing again. new_git: a new nested .git may be created (the user's
    own commands; the project's and existing nested ones stay read-only)."""
    rules = ["(version 1)", "(deny default)",
             "(allow process-exec)", "(allow process-fork)",
             "(allow signal (target same-sandbox))", "(allow process-info* (target same-sandbox))",
             "(allow sysctl-read)", "(allow user-preference-read)", "(allow ipc-posix-sem)",
             "(allow ipc-posix-shm-read* ipc-posix-shm-write-data)", "(allow pseudo-tty)",
             "(allow mach-lookup " + " ".join(f"(global-name {_q(s)})" for s in MACH_SERVICES) + ")",
             "(allow file-read*)"]
    deny = [*hidden, *home_dirs]
    rules.append("(deny file-read* " + " ".join(f"(subpath {_q(d)})" for d in deny) + ")")
    rules.append("(allow file-read-metadata)")              # stat() on the way to the workspace
    readable = [*ro, *extra]
    if readable:
        rules.append("(allow file-read* " + " ".join(f"(subpath {_q(d)})" for d in readable) + ")")
    rules.append(f"(allow file-read* file-write* (subpath {_q(root)}) (subpath {_q(scratch)}))")
    devs = " ".join(f"(literal {_q(d)})" for d in ("/dev/null", "/dev/zero", "/dev/tty", "/dev/dtracehelper"))
    rules.append(f"(allow file-read* file-write-data file-ioctl {devs})")
    if not git_write:
        pats = [f"(subpath {_q(g)})" for g in sorted({root / ".git", *gits})]
        if (lit := _regex_literal(str(root))) is not None:  # any spelling: .GIT is .git here
            below = "" if new_git else "(.*/)?"                # the project's own, or any .git below
            pats.append(f'(regex #"^{lit}/{below}[.][Gg][Ii][Tt](/|$)")')
        rules.append("(deny file-write* " + " ".join(pats) + ")")
    if mode == "net":
        rules += ["(allow network*)", "(allow system-socket)",
                  "(allow mach-lookup " + " ".join(f"(global-name {_q(s)})" for s in NET_SERVICES) + ")"]
    return "\n".join(rules) + "\n"


@functools.cache
def mac_developer_env() -> dict[str, str]:
    """macOS: /usr/bin/cc, git and friends are xcrun shims, and xcrun keeps a cache in the per-user
    temp dir, which the shell must not write (the user's own xcrun trusts it). So the shell gets the
    developer tools' real directories first in PATH and the SDK in SDKROOT, found here, outside."""
    def ask(*argv: str) -> str:
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""
    dev = ask("/usr/bin/xcode-select", "-p")
    if not dev or not Path(dev).is_dir():
        return {}
    bins = [d for d in (Path(dev, "Toolchains/XcodeDefault.xctoolchain/usr/bin"), Path(dev, "usr/bin"))
            if d.is_dir()]
    env = {"DEVELOPER_DIR": dev, "PATH": ":".join(map(str, bins))} if bins else {"DEVELOPER_DIR": dev}
    if sdk := ask("/usr/bin/xcrun", "--show-sdk-path"):
        env["SDKROOT"] = sdk
    return env


class Sandbox:
    def __init__(self, root: Path, mode: str = "strict", git_write: bool = False,
                 ro_paths: tuple[str, ...] | list[str] = DEFAULT_RO_PATHS):
        self.root = root.resolve()
        if too_broad(self.root):
            raise SandboxError(f"refusing to use {self.root} as the workspace: pick a project directory")
        if not self.root.is_dir():
            raise SandboxError(f"workspace does not exist: {self.root}")
        self.mode = mode if mode in MODES else "strict"
        self.git_write = git_write
        self.ro_paths = ro_paths
        self.extra: list[Path] = []          # /add-dir: extra directories the agent may READ (never write)
        # the program that confines the shell: bwrap on Linux, sandbox-exec on macOS, none elsewhere
        if sys.platform == "darwin":
            self.kind = "sandbox-exec"
            self.runner = SEATBELT if os.access(SEATBELT, os.X_OK) else None
        else:
            self.kind = "bwrap"
            self.runner = shutil.which("bwrap") if sys.platform.startswith("linux") else None
        self._probe: str | None = None       # result of the trial run: None = not tried, "" = works
        self.nested: set[Path] | None = None  # .git of nested repositories that were there before (read-only)
        self._scratch: Path | None = None    # macOS: the shell's own HOME and TMPDIR

    @property
    def scratch(self) -> Path:
        """macOS: a private HOME and TMPDIR for the shell, removed with the sandbox (Linux uses tmpfs)."""
        if self._scratch is None:
            d = Path(tempfile.mkdtemp(prefix="hermeticus-sandbox-")).resolve()
            (d / "home").mkdir()
            (d / "tmp").mkdir()
            weakref.finalize(self, shutil.rmtree, str(d), True)
            self._scratch = d
        return self._scratch

    def problem(self, retry: bool = False) -> str:
        """Why shell commands cannot run here, or ''. The sandbox is tried once for real: an installed
        bwrap still fails where the system blocks user namespaces."""
        if not self.runner:
            if self.kind == "sandbox-exec":
                return f"sandbox-exec is missing; {install_hint()}"
            return f"bubblewrap (bwrap) is not installed; {install_hint()}"
        if self._probe is None or (retry and self._probe):
            try:
                r = subprocess.run(self.argv("exit 0"), capture_output=True, text=True, errors="replace",
                                   timeout=10, env=self.env(), cwd=self.root, stdin=subprocess.DEVNULL)
                if r.returncode == 0:
                    self._probe = ""
                elif self.kind == "sandbox-exec":
                    err = (r.stderr.strip().splitlines() or ["failed"])[-1]
                    self._probe = f"sandbox-exec does not work here ({err})"
                else:
                    self._probe = explain(r.stderr)
            except (OSError, subprocess.SubprocessError) as e:
                self._probe = f"{self.kind} does not work here ({e})"
        return self._probe

    def describe(self) -> str:
        base = self.mode if not self.problem() else \
            f"{self.mode} ({f'no {self.kind}' if not self.runner else f'{self.kind} blocked by the system'}: shell disabled)"
        return base + (f" + {len(self.extra)} read-only dir{'s' * (len(self.extra) != 1)}" if self.extra else "")

    def add_ro(self, p: str | Path) -> Path:
        """Let the agent read another directory (file tools and shell, read-only). Same rules as the
        workspace itself: never / or $HOME, and it must exist."""
        d = Path(p).expanduser()
        d = (d if d.is_absolute() else self.root / d).resolve()
        if too_broad(d):
            raise SandboxError(f"refusing to expose {d}: add a specific project directory")
        if not d.is_dir():
            raise SandboxError(f"not a directory: {d}")
        if d.is_relative_to(self.root):
            raise SandboxError(f"{d} is already inside the workspace")
        if d not in self.extra:
            self.extra.append(d)
        return d

    def remove_ro(self, p: str | Path) -> bool:
        d = Path(p).expanduser().resolve()
        if d in self.extra:
            self.extra.remove(d)
            return True
        return False

    # ---- file tools ----
    def path(self, p: str, read: bool = False) -> Path:
        """Resolve a tool-supplied path. Anything outside the workspace is refused, always; with
        read=True the /add-dir directories are allowed too (they are never writable)."""
        raw = Path(str(p).strip() or ".").expanduser()
        full = (raw if raw.is_absolute() else self.root / raw).resolve()
        if full.is_relative_to(self.root) or (read and any(full.is_relative_to(e) for e in self.extra)):
            return full
        raise SandboxError(f"access denied: {p} is outside the workspace ({self.root})")

    def writable(self, p: str) -> Path:
        full = self.path(p)
        parts = full.relative_to(self.root).parts
        if not self.git_write and parts and (any(x.casefold() in PROTECTED for x in parts)   # .GIT is .git on macOS
                                             or any(same_file(self.root / parts[0], self.root / g) for g in PROTECTED)):
            raise SandboxError(f"access denied: {p} is protected (no .git is writable, nested ones included)")
        return full

    def new_git_dirs(self) -> list[Path]:
        """Nested .git that appeared since the last look (the first look only records what is there)."""
        now = git_dirs(self.root)
        if self.nested is None:
            self.nested = now
            return []
        new = sorted(now - self.nested)
        self.nested = now
        return new

    def inside(self, p: Path, read: bool = False) -> bool:
        try:
            full = p.resolve()
        except OSError:
            return False
        return full.is_relative_to(self.root) or (read and any(full.is_relative_to(e) for e in self.extra))

    # ---- shell ----
    def command(self, cmd: str, new_git: bool = False) -> list[str]:
        """new_git: the user's own command, which may create a nested repository (macOS blocks that
        up front; on Linux the agent's new .git dirs are removed afterwards instead)."""
        if why := self.problem(retry=True):
            raise SandboxError(f"the shell is disabled: {why}")
        return self.argv(cmd, new_git)

    def shell(self) -> str:
        """bash when the sandbox can see one, else /bin/sh (Alpine; NixOS has bash only in its profile)."""
        visible = SYSTEM_RO + SYSTEM_LINKS + RUN_LINKS
        for c in ("/bin/bash", "/usr/bin/bash", shutil.which("bash") or ""):
            if c and os.access(c, os.X_OK) and any(Path(c).is_relative_to(v) for v in visible):
                return c
        return "/bin/sh"

    def argv(self, cmd: str, new_git: bool = False) -> list[str]:
        """The command line for a shell command (see the module docstring for what it exposes)."""
        if self.kind == "sandbox-exec":
            return self._seatbelt_argv(cmd, new_git)
        home = Path.home()
        args = [str(self.runner)]
        for d in SYSTEM_RO:
            if Path(d).is_dir():
                args += ["--ro-bind", d, d]
        for d in SYSTEM_LINKS:                       # on Arch these are symlinks into /usr
            if Path(d).is_symlink():
                args += ["--symlink", os.readlink(d), d]
            elif Path(d).is_dir():
                args += ["--ro-bind", d, d]
        args += ["--dev", "/dev", "--proc", "/proc"]
        for d in PRIVATE_TMP:
            args += ["--tmpfs", d]
        args += ["--dir", "/var/tmp", "--symlink", "/run", "/var/run"]
        for d in RUN_LINKS:
            if Path(d).is_symlink():
                args += ["--symlink", os.readlink(d), d]
        for d in [Path(v) for v in VAR_RO if Path(v).is_dir()] + opt_dirs():
            args += ["--ro-bind", str(d), str(d)]
        # The home directory is never visible, even when it lives inside a mounted system dir.
        for h in sorted(homes()):
            if any(h.is_relative_to(d) for d in SYSTEM_RO + ("/opt",)) and h.is_dir():
                args += ["--tmpfs", str(h)]
        args += ["--dir", str(home)]                 # empty, writable, discarded after the command
        for ro in self.ro_paths:
            src = Path(ro).expanduser()
            if src.exists() and not src.resolve().is_relative_to(self.root):
                args += ["--ro-bind", str(src), str(src)]
        if self.mode == "net":
            args += ["--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve"]
            dns = Path("/etc/resolv.conf").resolve()     # NetworkManager, resolvconf, WSL keep it elsewhere
            if not any(dns.is_relative_to(d) for d in ("/etc", "/run/systemd/resolve")):
                args += ["--ro-bind-try", str(dns), str(dns)]
        for d in self.extra:                         # /add-dir: visible, read-only
            args += ["--ro-bind", str(d), str(d)]
        args += ["--bind", str(self.root), str(self.root)]
        if not self.git_write:
            if self.nested is None:
                self.nested = git_dirs(self.root)
            for g in sorted({self.root / ".git"} | self.nested):
                if g.exists() and not g.is_symlink():
                    args += ["--ro-bind", str(g), str(g)]
        args += ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        if self.mode == "net":
            args += ["--share-net"]
        for k, v in self.env().items():
            args += ["--setenv", k, v]
        args += ["--chdir", str(self.root)]
        return args + [self.shell(), "-c", cmd]

    def _seatbelt_argv(self, cmd: str, new_git: bool = False) -> list[str]:
        if not self.git_write and self.nested is None:
            self.nested = git_dirs(self.root)
        ro = []
        for r in self.ro_paths:
            src = Path(r).expanduser()
            if src.exists() and not src.resolve().is_relative_to(self.root):
                ro.append(src.resolve())
        profile = seatbelt_profile(self.root, self.mode, self.git_write, self.scratch, self.extra, ro,
                                   self.nested or (), MAC_HIDDEN, sorted(homes()), new_git)
        shell = "/bin/bash" if os.access("/bin/bash", os.X_OK) else "/bin/sh"
        return [str(self.runner), "-p", profile, shell, "-c", cmd]

    def _mac_aliases(self, dev_path: str) -> list[str]:
        """Xcode has no gcc or g++ of its own (only /usr/bin's xcrun shims): link them to clang in a
        bin dir of the scratch, so they do not go through xcrun either."""
        bin_dir = self.scratch / "bin"
        if not bin_dir.is_dir():
            bin_dir.mkdir()
            dirs = [Path(d) for d in dev_path.split(":")]
            for alias, real in (("gcc", "clang"), ("g++", "clang++")):
                if not any((d / alias).exists() for d in dirs):
                    if src := next((d / real for d in dirs if (d / real).exists()), None):
                        (bin_dir / alias).symlink_to(src)
        return [str(bin_dir)]

    def env(self) -> dict[str, str]:
        """Whitelisted environment. Also used for the bwrap process itself: bwrap's own init becomes
        PID 1 in the sandbox, and /proc/1/environ would otherwise expose the parent's full env."""
        env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
        home, tmp = str(Path.home()), "/tmp"
        if self.kind == "sandbox-exec":                  # the real home and /tmp are not readable there
            home, tmp = str(self.scratch / "home"), str(self.scratch / "tmp")
            dev = mac_developer_env()
            env.update({k: v for k, v in dev.items() if k != "PATH"})
            if dev.get("PATH"):
                env["PATH"] = ":".join([dev["PATH"], *self._mac_aliases(dev["PATH"]),
                                        env.get("PATH", "/usr/bin:/bin")])
        env.update(HOME=home, TERM="dumb", NO_COLOR="1", PAGER="cat", GIT_PAGER="cat",
                   TMPDIR=tmp, PWD=str(self.root))
        return env
