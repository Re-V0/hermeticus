# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Model server discovery (roadmap phase 1): which llama-server / Ollama is running, with which
flags, and how much GPU memory is in use. Runs in the Hermeticus process, never in the agent's
sandbox, and only reads: nothing here starts or stops a server.

Profiles in ~/.config/hermeticus/servers.toml (phase 2 will start servers from them) can already be
created from a running server ("adopt"), so a hand-made launch command becomes a profile."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import intel
from .config import CONFIG_PATH

SERVERS_PATH = CONFIG_PATH.parent / "servers.toml"
LLAMA_PORTS = tuple(range(8080, 8091))
OLLAMA_PORT = 11434

# llama-server flags worth showing (long name -> short label); values are kept as given.
FLAG_ALIASES = {
    "-m": "--model", "-c": "--ctx-size", "-ngl": "--n-gpu-layers", "--gpu-layers": "--n-gpu-layers",
    "-sm": "--split-mode", "-ts": "--tensor-split", "-dev": "--device", "-ctk": "--cache-type-k",
    "-ctv": "--cache-type-v", "-fa": "--flash-attn", "-b": "--batch-size", "-ub": "--ubatch-size",
    "-np": "--parallel", "-fit": "--fit", "-fitt": "--fit-target", "-fitc": "--fit-ctx",
    "-ncmoe": "--n-cpu-moe", "-a": "--alias", "-hf": "--hf-repo", "-hfr": "--hf-repo", "-t": "--threads",
}
BOOL_FLAGS = {"--swa-full", "--jinja", "--no-mmap", "--mlock", "--cont-batching", "--no-webui",
              "--kv-unified", "--no-kv-offload", "--verbose", "-v"}


@dataclass
class Detected:
    url: str
    kind: str                      # llama.cpp | ollama
    model: str = ""
    n_ctx: int = 0
    build: str = ""
    pid: int = 0                   # 0 = not ours to see (e.g. a system service)
    argv: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)   # ollama: installed / loaded models
    unit: str = ""                 # systemd --user unit whose main process this is (e.g. noumen.service)

    @property
    def port(self) -> int:
        m = re.search(r":(\d+)$", self.url)
        return int(m.group(1)) if m else 0

    @property
    def flags(self) -> dict[str, str | bool]:
        return parse_flags(self.argv[1:]) if self.argv else {}

    @property
    def binary(self) -> str:
        return self.argv[0] if self.argv else ""


# ---------------------------------------------------------------- command line
def parse_flags(args: list[str]) -> dict[str, str | bool]:
    """llama-server argv (without the binary) -> {--long-flag: value | True}, in order."""
    out: dict[str, str | bool] = {}
    i = 0
    while i < len(args):
        a = args[i]
        if not a.startswith("-"):
            i += 1
            continue
        if "=" in a and a.startswith("--"):
            k, v = a.split("=", 1)
            out[FLAG_ALIASES.get(k, k)] = v
            i += 1
            continue
        k = FLAG_ALIASES.get(a, a)
        nxt = args[i + 1] if i + 1 < len(args) else None
        if k in BOOL_FLAGS or nxt is None or (nxt.startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", nxt)):
            out[k] = True
            i += 1
        else:
            out[k] = nxt
            i += 2
    return out


def tips(d: Detected, swa: bool | None = None) -> list[str]:
    """Flags that matter for a single-user agent with prompt caching. `swa`: whether the model uses a
    sliding window (from its GGUF header; None = unknown, then the tip is phrased conditionally)."""
    if d.kind != "llama.cpp" or not d.argv:
        return []
    f = d.flags
    out = []
    if "--cache-reuse" not in f:
        out.append("no --cache-reuse: a changed middle of the prompt re-processes everything after it "
                   "(try --cache-reuse 256)")
    if "--swa-full" not in f and swa is not False:
        out.append("no --swa-full: on SWA models (Inkling, Gemma 3) the prompt cache is often rebuilt "
                   "from scratch; --swa-full costs VRAM but keeps it")
    if "--slot-save-path" not in f:
        out.append("no --slot-save-path: the prompt cache is lost whenever the server restarts or another job "
                   "takes the slot (Hermeticus adds it to the servers it starts)")
    if str(f.get("--parallel", "1")) not in ("1",):
        out.append(f"--parallel {f['--parallel']}: the context is split between slots; one agent needs 1")
    return out


# ---------------------------------------------------------------- processes (/proc, else ps and lsof)
def has_proc() -> bool:
    return os.path.exists("/proc/self/stat")


def _tool_output(*argv: str) -> str:
    """Output of ps/lsof on systems without /proc (macOS); '' on any failure."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=5,
                              env={**os.environ, "LC_ALL": "C"}).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def port_listening(port: int) -> bool:
    """Is anything listening on this local port (even another user's server)?"""
    if has_proc():
        return bool(listening_inodes(port))
    try:
        socket.create_connection(("127.0.0.1", port), 0.5).close()
        return True
    except OSError:
        return False


def listening_inodes(port: int, tables: tuple[str, ...] = ("/proc/net/tcp", "/proc/net/tcp6")) -> set[str]:
    """Socket inodes listening on a TCP port (state 0A = LISTEN)."""
    hexport = f":{port:04X}"
    found = set()
    for t in tables:
        try:
            lines = Path(t).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) > 9 and parts[1].endswith(hexport) and parts[3] == "0A":
                found.add(parts[9])
    return found


def pid_for_port(port: int, proc: str = "/proc") -> int:
    """PID of the process listening on the port, if it is ours to inspect (0 otherwise)."""
    if not has_proc():
        first = _tool_output("lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t").split()
        if first and first[0].isdigit():
            return int(first[0])
        for line in _tool_output("sockstat", "-46lq", "-P", "tcp", "-p", str(port)).splitlines():    # FreeBSD
            parts = line.split()                 # USER COMMAND PID FD PROTO LOCAL FOREIGN
            if len(parts) > 2 and parts[2].isdigit():
                try:
                    os.kill(int(parts[2]), 0)    # only a process that is ours
                    return int(parts[2])
                except OSError:
                    continue
        return 0
    inodes = listening_inodes(port)
    if not inodes:
        return 0
    targets = {f"socket:[{i}]" for i in inodes}
    try:
        entries = list(os.scandir(proc))
    except OSError:                          # no /proc (not Linux)
        return 0
    for d in entries:
        if not d.name.isdigit():
            continue
        try:
            for fd in os.scandir(f"{d.path}/fd"):
                try:
                    if os.readlink(fd.path) in targets:
                        return int(d.name)
                except OSError:
                    continue
        except OSError:                      # other users' processes
            continue
    return 0


def unit_of(pid: int) -> str:
    """The systemd --user service running this pid as its main process ('' otherwise). Checking MainPID
    matters: a server started from a terminal lives in the terminal's unit, which must not be stopped."""
    try:
        cg = Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return ""
    m = re.search(r"/user@\d+\.service/(?:[^/\n]+/)*?([^/\n]+\.service)\s*$", cg, re.M)
    if not m or not shutil.which("systemctl"):
        return ""
    unit = m.group(1)
    try:
        main = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", unit],
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return unit if main == str(pid) else ""


def cmdline(pid: int) -> list[str]:
    if sys.platform.startswith("freebsd"):   # its ps appends "(name)" to the arguments; procstat does not
        line = _tool_output("procstat", "-h", "-c", str(pid))           # PID COMM ARGS...
        parts = line.split(None, 2)
        return parts[2].split() if len(parts) == 3 and parts[0] == str(pid) else []
    if not has_proc():                       # ps joins the arguments: paths with spaces come out split
        line = _tool_output("ps", "-ww", "-o", "command=", "-p", str(pid))
        try:
            return shlex.split(line)
        except ValueError:
            return line.split()
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


# ---------------------------------------------------------------- probing
async def probe(url: str, client: httpx.AsyncClient, headers: dict | None = None) -> Detected | None:
    url = url.rstrip("/")
    try:
        r = await client.get(f"{url}/props", headers=headers)
        if r.status_code == 200 and "build_info" in r.text:
            p = r.json()
            d = Detected(url, "llama.cpp", build=p.get("build_info", ""),
                         model=(p.get("model_alias") or (p.get("model_path") or "").rsplit("/", 1)[-1]),
                         n_ctx=(p.get("default_generation_settings") or {}).get("n_ctx", 0))
            try:
                m = (await client.get(f"{url}/v1/models", headers=headers)).json()
                meta = ((m.get("data") or [{}])[0].get("meta") or {})
                d.n_ctx = meta.get("n_ctx") or d.n_ctx
                d.model = d.model or (m.get("data") or [{}])[0].get("id", "")
            except (httpx.HTTPError, ValueError):
                pass
            return d
    except (httpx.HTTPError, ValueError):
        pass
    try:
        r = await client.get(f"{url}/api/version", headers=headers)
        if r.status_code == 200 and "version" in r.json():
            d = Detected(url, "ollama", build=r.json()["version"])
            try:
                tags = (await client.get(f"{url}/api/tags", headers=headers)).json().get("models") or []
                ps = (await client.get(f"{url}/api/ps", headers=headers)).json().get("models") or []
                d.models = [m.get("name", "?") for m in tags]
                if ps:
                    d.model = ps[0].get("name", "")
                    d.n_ctx = ps[0].get("context_length", 0)
            except (httpx.HTTPError, ValueError):
                pass
            return d
    except (httpx.HTTPError, ValueError):
        pass
    return None


def candidate_urls(configured: str = "") -> list[str]:
    urls = [configured.rstrip("/")] if configured else []
    urls += [f"http://127.0.0.1:{p}" for p in LLAMA_PORTS] + [f"http://127.0.0.1:{OLLAMA_PORT}"]
    seen, out = set(), []
    for u in urls:
        key = u.replace("localhost", "127.0.0.1")
        if key not in seen:
            seen.add(key)
            out.append(u)
    return out


async def scan(configured: str = "", timeout: float = 0.4, headers: dict | None = None) -> list[Detected]:
    """Every model server answering on the usual local ports (and the configured URL). `headers` (the
    API key) go to the configured URL only."""
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=timeout)) as client:
        found = await asyncio.gather(*(probe(u, client, headers if configured and u == configured.rstrip("/") else None)
                                       for u in candidate_urls(configured)))
    out = []
    for d in found:
        if d is None:
            continue
        if re.match(r"https?://(127\.0\.0\.1|localhost)(:|$)", d.url) and d.port:
            d.pid = await asyncio.to_thread(pid_for_port, d.port)
            d.argv = cmdline(d.pid) if d.pid else []
            d.unit = await asyncio.to_thread(unit_of, d.pid) if d.pid else ""
        out.append(d)
    return out


# ---------------------------------------------------------------- GPUs
@dataclass
class Gpu:
    name: str
    used: int                       # bytes
    total: int
    shared: bool = False            # integrated GPU: memory is system RAM (GTT)

    @property
    def frac(self) -> float:
        return self.used / self.total if self.total else 0.0


def parse_nvidia(text: str) -> list[Gpu]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            name = parts[0].removeprefix("NVIDIA ").removeprefix("GeForce ").replace(" Laptop GPU", "")
            out.append(Gpu(name, int(parts[1]) << 20, int(parts[2]) << 20))
    return out


def amd_is_apu(dev: Path, vram_total: int = 0) -> bool:
    """Integrated AMD GPU? Its hwmon reports the SoC rail (vddnb), discrete cards do not. The size of the
    memory carve-out does not tell: it ranges from 512 MB to 96 GB. Without hwmon a small one is the guess."""
    hwmons = list(dev.glob("hwmon/hwmon*"))
    if not hwmons:
        return 0 < vram_total <= 2 << 30
    for hw in hwmons:
        try:
            if (hw / "in1_label").read_text().strip() == "vddnb":
                return True
        except OSError:
            continue
    return False


def amd_gpus(drm: str = "/sys/class/drm") -> list[Gpu]:
    out = []
    for card in sorted(Path(drm).glob("card[0-9]*")):
        dev = card / "device"
        if "-" in card.name or not (dev / "mem_info_vram_total").exists():
            continue
        try:
            if (dev / "vendor").read_text().strip() != "0x1002":
                continue
            vram_used = int((dev / "mem_info_vram_used").read_text())
            vram_total = int((dev / "mem_info_vram_total").read_text())
            gtt_used = int((dev / "mem_info_gtt_used").read_text())
            gtt_total = int((dev / "mem_info_gtt_total").read_text())
        except (OSError, ValueError):
            continue
        if amd_is_apu(dev, vram_total):       # an APU: models live in GTT too
            name = (dev / "product_name").read_text().strip() if (dev / "product_name").exists() else "AMD iGPU"
            out.append(Gpu(name or "AMD iGPU", vram_used + gtt_used, vram_total + gtt_total, shared=True))
        else:
            out.append(Gpu("AMD GPU", vram_used, vram_total))
    return out


def nvidia_asleep(drm: str = "/sys/class/drm") -> bool:
    """True when every NVIDIA GPU is runtime-suspended: polling nvidia-smi would wake a laptop dGPU."""
    states = []
    for card in Path(drm).glob("card[0-9]*"):
        dev = card / "device"
        try:
            if "-" not in card.name and (dev / "vendor").read_text().strip() == "0x10de":
                states.append((dev / "power" / "runtime_status").read_text().strip())
        except OSError:
            continue
    return bool(states) and all(s == "suspended" for s in states)


_nv_cache: tuple[float, list[Gpu]] = (0.0, [])
_intel_cache: tuple[float, list[Gpu]] = (0.0, [])


def intel_gpus(busy: bool = True, idle_every: float = 30.0) -> list[Gpu]:
    """Intel GPUs. Their memory use means walking /proc, so while idle it is read only now and then."""
    global _intel_cache
    if busy or not _intel_cache[0] or time.monotonic() - _intel_cache[0] >= idle_every:
        _intel_cache = (time.monotonic(), [Gpu(*g) for g in intel.memory()])
    return _intel_cache[1]


def gpus(busy: bool = True, idle_every: float = 30.0) -> list[Gpu]:
    """GPU memory use (NVIDIA via nvidia-smi, AMD via sysfs, Intel via fdinfo). Blocking: call in a thread.
    While idle, nvidia-smi runs at most every `idle_every` s: polling it every few seconds keeps a laptop
    dGPU from runtime-suspending (battery), and a suspended one is never woken."""
    global _nv_cache
    out = []
    if nvidia_asleep():
        out.append(Gpu("NVIDIA (asleep)", 0, 0))
    elif not busy and time.monotonic() - _nv_cache[0] < idle_every:
        out += _nv_cache[1]
    elif shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
            nv = parse_nvidia(r.stdout)
            _nv_cache = (time.monotonic(), nv)
            out += nv
        except (OSError, subprocess.SubprocessError):
            pass
    return out + amd_gpus() + intel_gpus(busy, idle_every)


def gpu_power(drm: str = "/sys/class/drm") -> list[tuple[str, float]]:
    """Current power draw in watts: NVIDIA board power (skipped while the dGPU sleeps, so measuring never
    wakes it), AMD hwmon (on an APU that is the whole package, CPU included) and the energy counter of
    discrete Intel cards. Blocking: use a thread."""
    out: list[tuple[str, float]] = []
    if not nvidia_asleep(drm) and shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,power.draw", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=2)
            for line in r.stdout.strip().splitlines():
                name, _, w = line.rpartition(",")
                try:
                    out.append((name.strip().removeprefix("NVIDIA ").removeprefix("GeForce ")
                                .replace(" Laptop GPU", ""), float(w)))
                except ValueError:
                    continue
        except (OSError, subprocess.SubprocessError):
            pass
    for card in sorted(Path(drm).glob("card[0-9]*")):
        dev = card / "device"
        if "-" in card.name:
            continue
        try:
            if (dev / "vendor").read_text().strip() != "0x1002":
                continue
        except OSError:
            continue
        for hw in sorted(dev.glob("hwmon/hwmon*")):
            for f in ("power1_average", "power1_input"):
                try:
                    watts = int((hw / f).read_text()) / 1e6
                except (OSError, ValueError):
                    continue
                out.append(("AMD APU" if amd_is_apu(dev) else "AMD GPU", watts))
                break
            else:
                continue
            break
    return out + intel.power(drm)


# ---------------------------------------------------------------- profiles (servers.toml)
def load_profiles(path: Path | None = None) -> dict:
    path = path or SERVERS_PATH
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def dump_profiles(data: dict) -> str:
    lines = ["# Hermeticus model server profiles (written by /server save; safe to edit by hand)."]
    for k, v in data.items():
        if not isinstance(v, dict):
            lines.append(f"{k} = {_toml_value(v)}")
    for name, prof in (data.get("profiles") or {}).items():
        lines += ["", f"[profiles.{_key(name)}]"]
        lines += [f"{k} = {_toml_value(v)}" for k, v in prof.items()]
    return "\n".join(lines) + "\n"


def _key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else _toml_value(name)


def profile_from(d: Detected) -> dict:
    """A servers.toml profile reproducing a running server."""
    if d.kind == "ollama":
        prof: dict = {"backend": "ollama", "url": d.url}
        if d.model:
            prof["model"] = d.model
        if d.n_ctx:
            prof["ctx"] = d.n_ctx
        return prof
    prof = {"backend": "llama.cpp", "url": d.url}
    if not d.argv:
        return prof
    args = d.argv[1:]
    prof["bin"] = d.binary
    rest: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        k = FLAG_ALIASES.get(a.split("=", 1)[0], a.split("=", 1)[0])
        val = a.split("=", 1)[1] if "=" in a and a.startswith("--") else (args[i + 1] if i + 1 < len(args) else "")
        step = 1 if "=" in a and a.startswith("--") else 2
        if k == "--model":
            prof["model"] = val
        elif k == "--ctx-size" and val.isdigit():
            prof["ctx"] = int(val)
        elif k == "--port" and val.isdigit():
            prof["port"] = int(val)
        elif k == "--host":
            prof["host"] = val
        else:
            rest.append(a)
            i += 1
            continue
        i += step
    prof["args"] = rest
    if "port" not in prof and d.port:
        prof["port"] = d.port
    return prof


def _section_bounds(lines: list[str], name: str) -> tuple[int, int] | None:
    """(header index, end index) of [profiles.<name>] in servers.toml text, or None."""
    heads = {f"[profiles.{_key(name)}]", f'[profiles."{name}"]', f"[profiles.{name}]"}
    start = next((i for i, l in enumerate(lines) if l.strip() in heads), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")
                and not lines[i].lstrip().startswith("[[")), len(lines))
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1                                  # keep the blank line before the next table
    return start, end


def _set_keys(lines: list[str], start: int, end: int, fields: dict) -> list[str]:
    """Replace `key = …` lines between start and end (or append them), touching nothing else."""
    out = list(lines)
    for key, value in fields.items():
        line = f"{key} = {_toml_value(value)}"
        for i in range(start, end):
            raw = out[i]
            if "=" in raw and not raw.lstrip().startswith("#") and raw.split("=", 1)[0].strip() == key:
                out[i] = line
                break
        else:
            out.insert(end, line)
            end += 1
    return out


def _write_toml(path: Path, lines: list[str]) -> None:
    text = "\n".join(lines).rstrip("\n") + "\n"
    tomllib.loads(text)                           # never write a file we could not read back
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def save_profile(name: str, prof: dict, path: Path | None = None) -> Path:
    """Add or update a profile. Comments, other tables and keys you added by hand are kept."""
    path = path or SERVERS_PATH
    if not path.exists() or not load_profiles(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_profiles({"default": name, "profiles": {name: prof}}))
        return path
    lines = path.read_text().splitlines()
    if not any(l.split("=", 1)[0].strip() == "default" for l in lines if "=" in l and not l.lstrip().startswith("[")):
        idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith("[")), len(lines))
        lines.insert(idx, f"default = {_toml_value(name)}")
    bounds = _section_bounds(lines, name)
    if bounds:
        lines = _set_keys(lines, bounds[0] + 1, bounds[1], prof)
    else:
        lines += ["", f"[profiles.{_key(name)}]"] + [f"{k} = {_toml_value(v)}" for k, v in prof.items()]
    _write_toml(path, lines)
    return path


def default_name(d: Detected) -> str:
    base = d.flags.get("--alias") or Path(str(d.flags.get("--model") or d.model or d.kind)).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(base)).strip("-").lower()[:32] or "server"


def command_line(d: Detected) -> str:
    return shlex.join(d.argv) if d.argv else ""


# ================================================================ phase 2: profiles and lifecycle
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "hermeticus"
_children: dict[int, subprocess.Popen] = {}       # servers started by this process (reaped via poll)


class ServerStartError(RuntimeError):
    pass


@dataclass
class Profile:
    name: str
    backend: str = "llama.cpp"
    bin: str = "llama-server"
    model: str = ""
    ctx: int = 0
    host: str = "127.0.0.1"
    port: int = 8080
    args: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "Profile":
        port = d.get("port")
        if not port and (m := re.search(r":(\d+)/?$", str(d.get("url", "")))):
            port = int(m.group(1))
        backend = str(d.get("backend", "llama.cpp"))
        return cls(name, backend, str(d.get("bin", "ollama" if backend == "ollama" else "llama-server")),
                   str(d.get("model", "")), int(d.get("ctx", 0) or 0), str(d.get("host", "127.0.0.1")),
                   int(port or (OLLAMA_PORT if backend == "ollama" else 8080)), [str(a) for a in d.get("args", [])])

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{host}:{self.port}"

    def argv(self) -> list[str]:
        if self.backend == "ollama":
            return [os.path.expanduser(self.bin), "serve"]
        argv = [os.path.expanduser(self.bin)]
        if self.model:
            argv += ["-m", os.path.expanduser(self.model)]
        if self.ctx:
            argv += ["-c", str(self.ctx)]
        return argv + ["--host", self.host, "--port", str(self.port)] + self.args

    def problem(self) -> str:
        """Why this profile cannot start, or ''."""
        if self.backend == "ollama":
            return "" if self.model else f"profile '{self.name}' has no model (e.g. model = \"qwen2.5:14b\")"
        if self.backend != "llama.cpp":
            return f"profile '{self.name}': unknown backend {self.backend} (llama.cpp or ollama)"
        b = os.path.expanduser(self.bin)
        if not (shutil.which(b) or (os.path.isfile(b) and os.access(b, os.X_OK))):
            return f"llama-server binary not found: {self.bin}"
        hf = any(a in ("-hf", "-hfr", "--hf-repo") for a in self.args)
        if not self.model and not hf:
            return f"profile '{self.name}' has no model (set model = \"…gguf\" or -hf in args)"
        if self.model and not os.path.isfile(os.path.expanduser(self.model)):
            return f"model file not found: {self.model}"
        return ""


def profiles(path: Path | None = None) -> dict[str, Profile]:
    data = load_profiles(path)
    return {n: Profile.from_dict(n, d) for n, d in (data.get("profiles") or {}).items() if isinstance(d, dict)}


def default_profile(path: Path | None = None) -> str:
    data = load_profiles(path)
    names = list((data.get("profiles") or {}).keys())
    d = data.get("default")
    return d if d in names else (names[0] if names else "")


def update_profile(name: str, path: Path | None = None, **fields) -> None:
    """Change some keys of one profile in place (comments and everything else stay as written)."""
    path = path or SERVERS_PATH
    lines = path.read_text().splitlines()
    bounds = _section_bounds(lines, name)
    if bounds is None:
        raise KeyError(name)
    _write_toml(path, _set_keys(lines, bounds[0] + 1, bounds[1], fields))


def kv_from_log(name: str) -> int:
    """KV cache bytes llama-server reported at its last start by this profile (0 if unknown)."""
    lines = tail(log_file(name), 400)
    starts = [i for i, l in enumerate(lines) if l.startswith("--- hermeticus: starting")]
    total = 0.0
    for l in lines[starts[-1] if starts else 0:]:
        m = re.search(r"KV buffer size\s*=\s*([\d.]+)\s*MiB", l)
        if m:
            total += float(m.group(1))
    return int(total * 2**20)


def with_ctx(p: "Profile", ctx: int, swa_full: bool | None = None) -> "Profile":
    """A copy of the profile with another context size. With --fit on, --fit-ctx is set to the same
    value so llama-server offloads layers instead of silently shrinking the context."""
    args, out, i = list(p.args), [], 0
    while i < len(args):
        a = args[i]
        if a in ("-fitc", "--fit-ctx"):
            i += 2
            continue
        if a.startswith("--fit-ctx="):
            i += 1
            continue
        if a == "--swa-full" and swa_full is False:
            i += 1
            continue
        out.append(a)
        i += 1
    if str(parse_flags(out).get("--fit", "")) == "on":
        out += ["--fit-ctx", str(ctx)]
    if swa_full and "--swa-full" not in out:
        out.append("--swa-full")
    return Profile(p.name, p.backend, p.bin, p.model, ctx, p.host, p.port, out)


def pid_file(name: str) -> Path:
    return STATE_DIR / f"server-{name}.json"


def log_file(name: str) -> Path:
    return STATE_DIR / f"server-{name}.log"


def alive(pid: int) -> bool:
    if pid in _children:
        return _children[pid].poll() is None
    if not has_proc():
        state = _tool_output("ps", "-o", "stat=", "-p", str(pid))
        return bool(state) and not state.startswith("Z")
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in ("Z", "X")


def start_ticks(pid: int) -> int:
    """Process start time (clock ticks since boot): with the pid it identifies a process, even across
    an exec (wrapper scripts) and unlike the pid alone it is not reused. Without /proc: the start time
    ps reports, in epoch seconds."""
    if not has_proc():
        started = " ".join(_tool_output("ps", "-o", "lstart=", "-p", str(pid)).split())
        try:
            return int(time.mktime(time.strptime(started, "%a %b %d %H:%M:%S %Y")))
        except (ValueError, OverflowError):
            return 0
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return 0


def running(name: str) -> dict | None:
    """The record of a server this profile started, if that process still runs (else forget it)."""
    f = pid_file(name)
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    pid = int(rec.get("pid", 0))
    if pid and alive(pid) and start_ticks(pid) == rec.get("ticks"):      # guard against pid reuse
        return rec
    f.unlink(missing_ok=True)
    return None


def tail(path: Path, n: int = 20) -> list[str]:
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 64 * 1024))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    return [l for l in lines if l.strip()][-n:]


def kv_dir() -> Path:
    return STATE_DIR / "kv"


def kv_forget(session: str) -> int:
    """Delete the prompt cache saved for a session. Returns the bytes freed."""
    index = _kv_index()
    names = {f"hermeticus-{Path(session).stem}.bin", str(index.pop(session, {}).get("file", ""))}
    freed = 0
    for name in names:
        f = kv_dir() / name
        if name and Path(name).name == name and f.suffix == ".bin" and f.is_file():
            freed += f.stat().st_size
            f.unlink(missing_ok=True)
    _kv_write(index)
    return freed


def prune_kv(keep: int = 2) -> None:
    """Saved prompt caches are large (several GB with context checkpoints): keep only the newest few."""
    files = sorted(kv_dir().glob("*.bin"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files[keep:]:
        f.unlink(missing_ok=True)
    index = _kv_index()
    deleted = {f.name for f in files[keep:]}
    stale = [s for s, e in index.items() if e.get("file") in deleted]
    if stale:
        for s in stale:
            index.pop(s, None)
        _kv_write(index)


def _kv_index() -> dict:
    try:
        return json.loads((kv_dir() / "index.json").read_text())
    except (OSError, ValueError):
        return {}


def _kv_write(index: dict) -> None:
    try:
        kv_dir().mkdir(parents=True, exist_ok=True)
        (kv_dir() / "index.json").write_text(json.dumps(index))
    except OSError:
        pass


def kv_remember(session: str, filename: str, url: str, model: str) -> None:
    """Note which saved prompt cache belongs to which session (and for which server and model)."""
    index = _kv_index()
    index[session] = {"file": filename, "url": url.rstrip("/"), "model": model, "t": time.time()}
    _kv_write(index)


def kv_lookup(session: str, url: str, model: str) -> str:
    """The prompt-cache file saved for this session, if it was made by this server and model."""
    e = _kv_index().get(session)
    if not e or e.get("url") != url.rstrip("/") or e.get("model") != model:
        return ""
    return e.get("file", "")


def _answers(url: str, path: str) -> bool:
    try:
        return httpx.get(f"{url}{path}", timeout=1.5).status_code == 200
    except httpx.HTTPError:
        return False


def start(p: Profile, kv_slots: bool = True) -> int:
    """Launch the profile detached from us (own session, output to its log). Returns the pid, or 0
    when nothing had to be launched (an Ollama that already runs, e.g. its system service).
    kv_slots adds --slot-save-path (unless the profile sets it), so /cd can park the prompt cache."""
    if err := p.problem():
        raise ServerStartError(err)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    env = None
    if p.backend == "ollama":
        if _answers(p.url, "/api/version"):
            return 0
        if not shutil.which(os.path.expanduser(p.bin)):
            raise ServerStartError(f"Ollama does not answer at {p.url} and `{p.bin}` is not installed")
        env = {**os.environ, "OLLAMA_HOST": f"{p.host}:{p.port}"}
        kv_slots = False
    argv = p.argv()
    if kv_slots and "--slot-save-path" not in argv:
        kv_dir().mkdir(parents=True, exist_ok=True)
        argv += ["--slot-save-path", str(kv_dir())]
    log = log_file(p.name).open("ab")
    log.write(f"\n--- hermeticus: starting {shlex.join(argv)}\n".encode())
    log.flush()
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True, cwd=str(Path.home()), env=env)
    except OSError as e:
        raise ServerStartError(f"cannot run {argv[0]}: {e}") from None
    finally:
        log.close()
    _children[proc.pid] = proc
    pid_file(p.name).write_text(json.dumps({"pid": proc.pid, "argv": argv, "url": p.url,
                                            "started": time.time(), "ticks": start_ticks(proc.pid)}))
    return proc.pid


async def wait_ready(p: Profile, pid: int, timeout: float = 600, on_progress=None) -> None:
    """Wait until /health says the model is loaded. Raises with the log tail if the process dies."""
    t0 = time.monotonic()
    if p.backend == "ollama":
        await _ollama_ready(p, pid, timeout, on_progress)
        return
    async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=1.0)) as client:
        while True:
            if not alive(pid):
                lines = tail(log_file(p.name), 20)
                pid_file(p.name).unlink(missing_ok=True)
                raise ServerStartError("llama-server exited while starting:\n" + "\n".join(lines))
            try:
                r = await client.get(f"{p.url}/health")
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.monotonic() - t0 > timeout:
                raise ServerStartError(f"llama-server did not become ready in {timeout:.0f}s "
                                       f"(still running as pid {pid}; see {log_file(p.name)})")
            if on_progress:
                last = tail(log_file(p.name), 1)
                on_progress(last[0] if last else "", time.monotonic() - t0)
            await asyncio.sleep(0.5)


async def _ollama_ready(p: Profile, pid: int, timeout: float, on_progress=None) -> None:
    """Wait for Ollama to answer, then load the profile's model with its context (a prompt-less
    /api/generate loads it and keeps it resident)."""
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=2.0)) as client:
        while True:
            if pid and not alive(pid):
                raise ServerStartError("ollama serve exited:\n" + "\n".join(tail(log_file(p.name), 20)))
            try:
                if (await client.get(f"{p.url}/api/version")).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() - t0 > timeout:
                raise ServerStartError(f"Ollama did not answer at {p.url} in {timeout:.0f}s")
            await asyncio.sleep(0.5)
        if on_progress:
            on_progress(f"loading {p.model}", time.monotonic() - t0)
        body = {"model": p.model, "keep_alive": "30m", "options": {"num_ctx": p.ctx or 16384}}
        try:
            r = await client.post(f"{p.url}/api/generate", json=body)
        except httpx.HTTPError as e:
            raise ServerStartError(f"Ollama could not load {p.model}: {e}") from None
        if r.status_code != 200:
            try:
                err = str(r.json().get("error", r.text))
            except ValueError:
                err = r.text
            hint = f" (download it first: ollama pull {p.model})" if "not found" in err.lower() else ""
            raise ServerStartError(f"Ollama could not load {p.model}: {err[:300]}{hint}")


def ollama_unload(p: Profile) -> bool:
    """Free the VRAM of an Ollama model without stopping Ollama itself (works for its system service)."""
    try:
        r = httpx.post(f"{p.url}/api/generate", json={"model": p.model, "keep_alive": 0}, timeout=30)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def stop(pid: int, timeout: float = 15) -> bool:
    """SIGTERM (whole process group when we started it), then SIGKILL. Blocking: call in a thread."""
    if not alive(pid):
        return True
    unit = "" if pid in _children else unit_of(pid)
    if unit:                       # a systemd service: stop the unit, or Restart= would bring it back
        try:
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=timeout + 10)
        except (OSError, subprocess.SubprocessError):
            pass
        return not alive(pid)
    try:
        if pid in _children or os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return not alive(pid)
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if not alive(pid):
            break
        time.sleep(0.2)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(0.3)
    if pid in _children:
        _children.pop(pid).poll()
    for f in STATE_DIR.glob("server-*.json"):
        try:
            if json.loads(f.read_text()).get("pid") == pid:
                f.unlink()
        except (OSError, ValueError):
            pass
    return not alive(pid)


def owner_profile(pid: int) -> str:
    """Name of the profile that started this pid ('' if it was started elsewhere)."""
    for f in STATE_DIR.glob("server-*.json"):
        try:
            if json.loads(f.read_text()).get("pid") == pid:
                return f.stem.removeprefix("server-")
        except (OSError, ValueError):
            continue
    return ""


# ---------------------------------------------------------------- systemd user service per profile
SYSTEM_UNIT = Path("/usr/lib/systemd/user/hermeticus-server@.service")      # from the Arch package


def unit_name(profile: str) -> str:
    return f"hermeticus-server@{profile}.service"


def ensure_unit() -> str:
    """The template unit must exist; pip/uv installs get one in ~/.config/systemd/user. Returns '' or
    a note about what was created."""
    if SYSTEM_UNIT.exists():
        return ""
    user_unit = SERVERS_PATH.parent.parent / "systemd" / "user" / "hermeticus-server@.service"
    text = (f"[Unit]\nDescription=Hermeticus model server (profile %i)\nAfter=network.target\n\n"
            f"[Service]\nType=simple\nExecStart={shlex.quote(sys.executable)} -m hermeticus serve %i\n"
            f"Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n")
    if user_unit.exists() and user_unit.read_text() == text:
        return ""
    user_unit.parent.mkdir(parents=True, exist_ok=True)
    user_unit.write_text(text)
    _systemctl("daemon-reload")
    return f"wrote {user_unit}"


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)


def unit_enabled(profile: str) -> bool:
    if not shutil.which("systemctl"):
        return False
    try:
        return _systemctl("is-enabled", unit_name(profile)).stdout.strip() == "enabled"
    except (OSError, subprocess.SubprocessError):
        return False


def enable(profile: str) -> tuple[bool, str]:
    """Run a profile as a systemd user service (started now and at login). Refuses while another
    server holds the port: that one (e.g. your own unit) is yours to disable first."""
    if not shutil.which("systemctl"):
        return False, "systemctl not found: services need systemd (use `hermeticus server start` instead)"
    p = profiles().get(profile)
    if not p:
        return False, f"no profile '{profile}' in {SERVERS_PATH}"
    if err := p.problem():
        return False, err
    if p.backend == "ollama" and _answers(p.url, "/api/version") and not unit_enabled(profile):
        return False, (f"Ollama already runs at {p.url} (probably its own system service): nothing to enable. "
                       f"/server start {profile} loads the model there")
    holder = pid_for_port(p.port)
    if not holder and port_listening(p.port):
        return False, (f"port {p.port} is in use by a process of another user (a system service?): "
                       f"pick another port for profile '{profile}' or stop that service")
    if holder:
        unit = unit_of(holder)
        if unit != unit_name(profile):
            how = (f"; disable it with: systemctl --user disable --now {unit}" if unit else
                   f" (stop it first: hermeticus server stop, or kill {holder})")
            return False, f"port {p.port} is used by pid {holder}{' (' + unit + ')' if unit else ''}{how}"
    note = ensure_unit()
    r = _systemctl("enable", "--now", unit_name(profile))
    if r.returncode:
        return False, (r.stderr or r.stdout).strip() or "systemctl enable failed"
    return True, f"{unit_name(profile)} enabled and started" + (f" ({note})" if note else "")


async def start_unit(unit: str, url: str, timeout: float = 600, on_progress=None) -> None:
    """Start a systemd --user unit again (e.g. after a benchmark stopped it) and wait for /health."""
    r = await asyncio.to_thread(_systemctl, "start", unit)
    if r.returncode:
        raise ServerStartError((r.stderr or r.stdout).strip() or f"systemctl --user start {unit} failed")
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=1.0)) as client:
        while time.monotonic() - t0 < timeout:
            try:
                if (await client.get(f"{url}/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if on_progress:
                on_progress(f"{unit} is loading the model", time.monotonic() - t0)
            await asyncio.sleep(0.5)
    raise ServerStartError(f"{unit} did not become ready in {timeout:.0f}s (systemctl --user status {unit})")


def disable(profile: str) -> tuple[bool, str]:
    if not shutil.which("systemctl"):
        return False, "systemctl not found"
    r = _systemctl("disable", "--now", unit_name(profile))
    if r.returncode:
        return False, (r.stderr or r.stdout).strip() or "systemctl disable failed"
    return True, f"{unit_name(profile)} stopped and disabled"


# ---------------------------------------------------------------- CLI: hermeticus serve / server …
CLI_HELP = """\
usage: hermeticus serve [PROFILE]                 run a profile in the foreground (Ctrl+C stops it)
       hermeticus server status                   profiles and servers running here
       hermeticus server start|stop|restart [PROFILE]
       hermeticus server logs [PROFILE]
       hermeticus server enable|disable [PROFILE]  run it as a systemd user service (at login)
profiles live in {path}; create one from a running server with /server save in the TUI."""


def cli(argv: list[str]) -> int:
    cmd = argv[0]
    rest = [a for a in argv[1:] if not a.startswith("-")]
    if any(a in ("-h", "--help") for a in argv[1:]):
        print(CLI_HELP.format(path=SERVERS_PATH))
        return 0
    profs = profiles()
    if cmd == "server" and (not rest or rest[0] == "status"):
        for d in asyncio.run(scan()):
            who = owner_profile(d.pid) if d.pid else ""
            print(f"running  {d.kind:<9} {d.url:<24} {d.model or '?'}"
                  + (f"  pid {d.pid}" if d.pid else "") + (f"  (profile {who})" if who else ""))
        for name, p in profs.items():
            rec = running(name)
            print(f"profile  {name:<12} {p.url:<24} {'up, pid ' + str(rec['pid']) if rec else 'stopped'}"
                  + ("  (default)" if name == default_profile() else "")
                  + ("  (systemd service)" if unit_enabled(name) else ""))
        if not profs:
            print(f"no profiles yet in {SERVERS_PATH}")
        return 0
    sub = cmd if cmd == "serve" else rest.pop(0)
    name = rest[0] if rest else default_profile()
    if sub not in ("serve", "start", "stop", "restart", "logs", "enable", "disable"):
        print(CLI_HELP.format(path=SERVERS_PATH), file=sys.stderr)
        return 2
    if name not in profs:
        print(f"hermeticus: no profile '{name}' in {SERVERS_PATH}" if name else
              f"hermeticus: no profiles in {SERVERS_PATH}", file=sys.stderr)
        return 2
    p = profs[name]
    if sub in ("enable", "disable"):
        ok, msg = (enable if sub == "enable" else disable)(name)
        print(msg, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    if sub == "logs":
        print("\n".join(tail(log_file(name), 60)))
        return 0
    if sub in ("stop", "restart"):
        rec = running(name)
        if rec:
            print(f"stopping {name} (pid {rec['pid']})…", end="", flush=True)
            ok = stop(rec["pid"])
            print(" stopped" if ok else f" still running: pid {rec['pid']} did not stop")
            if not ok:
                return 1
        elif sub == "stop":
            print(f"{name} is not running (servers started outside Hermeticus: stop them yourself)")
            return 1
    if sub == "serve":
        if err := p.problem():
            print(f"hermeticus: {err}", file=sys.stderr)
            return 2
        argv = p.argv()
        from .config import Config
        if Config.load().kv_slots and "--slot-save-path" not in argv:
            kv_dir().mkdir(parents=True, exist_ok=True)
            argv += ["--slot-save-path", str(kv_dir())]
        os.execvp(argv[0], argv)
    if sub in ("start", "restart"):
        if rec := running(name):
            print(f"{name} already runs (pid {rec['pid']})")
            return 0
        try:
            pid = start(p)
            print(f"starting {name} (pid {pid}), log: {log_file(name)}")
            asyncio.run(wait_ready(p, pid, on_progress=lambda line, s: print(
                f"\r  {s:4.0f}s  {line[:100]:<100}", end="", flush=True)))
            print(f"\n{name} is ready at {p.url}")
        except ServerStartError as e:
            print(f"\nhermeticus: {e}", file=sys.stderr)
            return 1
    return 0
