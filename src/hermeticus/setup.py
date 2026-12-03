# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""First-run setup (/setup): find llama-server and GGUF models on this computer and build a server
profile from them. Only file names and GGUF headers are read, only under the user's home directory and
the usual install places; nothing is downloaded, and nothing starts without a final confirmation.
The screens are in tui.py; everything here is plain functions (blocking: call in a thread)."""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import gguf, sandbox
from . import server as srv

MIN_MODEL = 50 << 20                    # smaller GGUF files are vocabularies, adapters or test files
MIN_CTX, MAX_AUTO_CTX = 8192, 32768     # an agent needs 8k; more than 32k only when asked for
CONTEXTS = (8192, 16384, 32768, 65536, 131072)
OVERHEAD = 1 << 30                      # compute buffers and the server itself (rough)
SKIP = {"node_modules", "__pycache__", "site-packages", "venv", "target", "lost+found", "proc", "sys"}
NOT_CHAT = {"clip", "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "modern-bert",
            "t5encoder", "wavtokenizer-dec", "whisper"}             # projectors, embedders, audio
BIN_PATHS = ("/usr/local/bin/llama-server", "/opt/llama.cpp/bin/llama-server", "/opt/homebrew/bin/llama-server")
MODEL_DIRS = ("models", ".cache/llama.cpp", ".cache/huggingface/hub", ".lmstudio/models", ".cache/lm-studio/models",
              ".local/share/nomic.ai/GPT4All", ".local/share/models", ".local/share/Jan/data", "jan/models")


@dataclass
class Model:
    path: Path
    size: int
    name: str = ""
    arch: str = ""
    shape: gguf.ModelShape | None = None

    @property
    def train_ctx(self) -> int:
        return self.shape.train_ctx if self.shape else 0

    def need(self, ctx: int) -> int:
        """Estimated memory for this model with a context, in bytes."""
        return self.size + (self.shape.kv_bytes(ctx) if self.shape else 0) + OVERHEAD


@dataclass
class Found:
    binaries: list[Path] = field(default_factory=list)
    models: list[Model] = field(default_factory=list)
    complete: bool = True               # False: the time limit cut the search short


# ---------------------------------------------------------------- searching
def walk(root: Path, depth: int, deadline: float, hidden: bool = False):
    """Files below root, without following symlinked directories or (unless asked) hidden ones."""
    stack = [(str(root), depth)]
    while stack:
        if time.monotonic() > deadline:
            raise TimeoutError
        d, left = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    if left > 0 and e.name not in SKIP and (hidden or not e.name.startswith(".")):
                        stack.append((e.path, left - 1))
                elif e.is_file():
                    yield e
            except OSError:
                continue


def runnable(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)


def find(home: Path | None = None, seconds: float = 10.0) -> Found:
    """llama-server binaries (the one on PATH first) and chat models, newest first."""
    home = home or Path.home()
    deadline = time.monotonic() + seconds
    out = Found()
    bins: dict[Path, Path] = {}
    files: dict[Path, int] = {}

    def add_bin(p: Path) -> None:
        if runnable(p):
            bins.setdefault(p.resolve(), p)

    def add_model(p: Path) -> None:
        if not is_model_name(p.name):
            return
        try:
            real = p.resolve()               # Hugging Face's cache links its snapshots to blobs
            if (size := real.stat().st_size) >= MIN_MODEL:
                files.setdefault(real, size)
                names.setdefault(real, p)
        except OSError:
            pass

    names: dict[Path, Path] = {}
    if on_path := shutil.which("llama-server"):
        add_bin(Path(on_path))
    for p in (*BIN_PATHS, str(home / ".local/bin/llama-server")):
        add_bin(Path(p))
    roots = [(home / d, 6, True) for d in MODEL_DIRS] + [(home, 6, False)]
    try:
        for root, depth, hidden in roots:
            if not root.is_dir():
                continue
            for e in walk(root, depth, deadline, hidden):
                if e.name.endswith(".gguf"):
                    add_model(Path(e.path))
                elif e.name == "llama-server":
                    add_bin(Path(e.path))
    except TimeoutError:
        out.complete = False
    out.binaries = list(bins.values())
    for real, size in files.items():
        if m := load_model(names[real], size):
            out.models.append(m)
    out.models.sort(key=lambda m: m.path.stat().st_mtime if m.path.exists() else 0, reverse=True)
    return out


def is_model_name(name: str) -> bool:
    low = name.lower()
    if not low.endswith(".gguf") or "mmproj" in low or low.startswith("ggml-vocab"):
        return False
    part = re.search(r"-(\d{5})-of-\d{5}\.gguf$", low)         # split models are loaded by their first part
    return not part or part.group(1) == "00001"


def load_model(p: Path, size: int | None = None) -> Model | None:
    """A chat model from its GGUF header; None for projectors, embedders and broken files."""
    try:
        size = p.stat().st_size if size is None else size
        md = gguf.metadata(str(p))
    except (OSError, ValueError, KeyError, MemoryError, OverflowError):
        return None
    arch = str(md.get("general.architecture", ""))
    if arch in NOT_CHAT or not arch:
        return None
    if m := re.search(r"-00001-of-(\d{5})\.gguf$", p.name):
        for i in range(2, int(m.group(1)) + 1):
            try:
                size += (p.parent / p.name.replace("-00001-of-", f"-{i:05d}-of-")).stat().st_size
            except OSError:
                return None                  # an incomplete download
    try:
        shape = gguf.shape_from(md)
        shape.kv_bytes(MIN_CTX)
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError):
        shape = None
    return Model(p, size, str(md.get("general.name") or p.stem), arch, shape)


# ---------------------------------------------------------------- the profile
def available_memory() -> int:
    """Free RAM plus free memory of discrete GPUs, in bytes (0 = unknown). A rough budget."""
    try:
        m = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    except OSError:
        m = None
    if not m:
        return 0
    return (int(m.group(1)) << 10) + sum(g.total - g.used for g in srv.gpus() if g.total and not g.shared)


HOST_CACHE = 2 << 30                    # llama-server's prompt cache in RAM when --cache-ram is not set (rough)


def profile_need(p: "srv.Profile") -> int:
    """Rough memory a profile's server will take: the model file(s), its KV cache at the profile's
    context, the host prompt cache and some overhead. 0 when it cannot be told (Ollama, -hf, no GGUF)."""
    if p.backend != "llama.cpp" or not p.model:
        return 0
    m = load_model(Path(p.model).expanduser())
    if not m:
        return 0
    f = srv.parse_flags(p.args)
    ctx = p.ctx or min(m.train_ctx or MAX_AUTO_CTX, MAX_AUTO_CTX)
    kv = m.shape.kv_bytes(ctx, str(f.get("--cache-type-k", "f16")), str(f.get("--cache-type-v", "f16")),
                          "--swa-full" in f) if m.shape else 0
    cram = f.get("--cache-ram", f.get("-cram"))
    host = int(cram) << 20 if isinstance(cram, str) and cram.isdigit() else HOST_CACHE
    return m.size + kv + host + OVERHEAD


def profile_fits(p: "srv.Profile") -> tuple[bool | None, int, int]:
    """(fits, needed, free) for starting a profile now; fits is None when either is unknown."""
    need, have = profile_need(p), available_memory()
    return (None if not need or not have else need <= have), need, have


@dataclass
class Choice:
    """Something the startup menu can start: a server profile or an Ollama model."""
    value: str                     # "profile:NAME" | "ollama:MODEL"
    name: str
    detail: str = ""               # model file or Ollama tags
    fits: bool | None = None       # in the free memory now (None: cannot tell)
    need: int = 0
    have: int = 0
    speed: float = 0.0             # median generation tok/s measured with this profile (bench.summary)
    last: bool = False             # what was used last time
    default: bool = False          # servers.toml's default


def rank(choices: list[Choice]) -> list[Choice]:
    """Best first: last used (if it can fit), then what fits, profiles before Ollama models, the fastest
    measured, servers.toml's default, the order they were written in."""
    fit = {True: 0, None: 1, False: 2}

    def key(ic):
        i, c = ic
        return (not (c.last and c.fits is not False), fit[c.fits], not c.value.startswith("profile:"),
                -c.speed, not c.default, i)
    return [c for _, c in sorted(enumerate(choices), key=key)]


def speeds(rows: list[dict]) -> dict[str, float]:
    """Fastest median generation speed per profile from bench.summary() rows."""
    out: dict[str, float] = {}
    for r in rows:
        if r.get("profile") and r.get("tg"):
            out[r["profile"]] = max(out.get(r["profile"], 0.0), r["tg"])
    return out


def contexts(m: Model) -> list[int]:
    """Context sizes to offer: up to what the model was trained for."""
    top = m.train_ctx or MAX_AUTO_CTX
    out = [c for c in CONTEXTS if c <= top]
    return out or [top]


def suggested_ctx(m: Model, available: int) -> int:
    """The largest offered size up to 32k that fits the free memory (the smallest if none does)."""
    choices = [c for c in contexts(m) if c <= MAX_AUTO_CTX] or contexts(m)[:1]
    fitting = [c for c in choices if not available or m.need(c) <= available]
    return max(fitting) if fitting else choices[0]


def server_help(binary: Path) -> tuple[str, str]:
    """(`--help` text, problem). Runs the binary the user picked, to see that it works and what it knows."""
    try:
        r = subprocess.run([str(binary), "--help"], capture_output=True, text=True, errors="replace", timeout=20,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        return "", f"cannot run {binary}: {e}"
    text = r.stdout + r.stderr
    if "--ctx-size" not in text:
        last = (text.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
        return "", f"{binary} does not work: {last[:200]}"
    return text, ""


def free_port(preferred: int = 8080) -> int:
    for port in [preferred, *srv.LLAMA_PORTS, *range(8091, 8200)]:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def profile_name(m: Model, taken) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", re.sub(r"-00001-of-\d{5}$", "", m.path.stem)).strip("-").lower()[:32] or "model"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def make_profile(binary: Path, m: Model, ctx: int, port: int, help_text: str) -> dict:
    """A servers.toml profile. One slot (a single agent needs no more), a template for tools, and a small
    host prompt cache where the server has one: its default of 8 GB competes with the model for RAM."""
    args = ["-np", "1"]
    if "--jinja" in help_text:
        args.append("--jinja")
    if "--cache-ram" in help_text:
        args += ["--cache-ram", "1024"]
    return {"backend": "llama.cpp", "bin": str(binary), "model": str(m.path), "ctx": ctx, "host": "127.0.0.1",
            "port": port, "args": args}


def install_hint(os_release: str = "/etc/os-release") -> str:
    """How to get a model server on this system."""
    cmd = {"sudo pacman": "in the AUR (CachyOS has it in its repositories)", "sudo dnf": "sudo dnf install llama-cpp",
           "add pkgs": "add pkgs.llama-cpp to your packages"}
    distro = sandbox.install_hint(os_release)
    first = next((v for k, v in cmd.items() if k in distro), "brew install llama.cpp works on Linux and macOS")
    return (f"llama.cpp: {first}, or download a build from https://github.com/ggml-org/llama.cpp/releases. "
            f"Or install Ollama (https://ollama.com), then `ollama pull MODEL`.")
