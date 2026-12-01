# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Benchmarks (roadmap phase 4), cheapest first:

1. passive: every request's llama-server timings and every turn's wall time go to bench.jsonl, keyed by
   server profile and a hash of its flags; /bench shows medians per configuration;
2. agent: a fixed three-turn task on a throw-away project, measured end to end (prompt cache included);
3. sweep: llama-bench over a grid of server flags, so the fastest can be written into the profile.

Pure measurement: nothing here is ever sent to the model as part of the user's conversation."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

from . import config
from .server import FLAG_ALIASES, Profile, parse_flags

# flags that change speed (or what is measured), shown in summaries and hashed into the config key
SPEED_FLAGS = ("--ctx-size", "--batch-size", "--ubatch-size", "--cache-type-k", "--cache-type-v",
               "--flash-attn", "--swa-full", "--cache-reuse", "--fit", "--fit-target", "--device",
               "--split-mode", "--tensor-split", "--n-gpu-layers", "--n-cpu-moe", "--parallel", "--threads")
SHORT = {"--ctx-size": "c", "--batch-size": "b", "--ubatch-size": "ub", "--cache-type-k": "ctk",
         "--cache-type-v": "ctv", "--flash-attn": "fa", "--swa-full": "swa-full", "--cache-reuse": "reuse",
         "--fit": "fit", "--fit-target": "fitt", "--device": "dev", "--split-mode": "sm",
         "--tensor-split": "ts", "--n-gpu-layers": "ngl", "--n-cpu-moe": "ncmoe", "--parallel": "np",
         "--threads": "t"}


def log_path() -> Path:
    return config.DATA_DIR / "bench.jsonl"


MAX_LOG = 8 << 20                               # bench.jsonl is trimmed to its newest half above this


def record(kind: str, **data: Any) -> None:
    path = log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write(json.dumps({"kind": kind, "t": round(time.time(), 1), **data}) + "\n")
        if path.stat().st_size > MAX_LOG:
            data_ = path.read_bytes()
            cut = data_.find(b"\n", len(data_) // 2) + 1
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data_[cut:])
            tmp.replace(path)
    except OSError:
        pass                                    # measurements must never break a session


def read(days: float = 30) -> list[dict]:
    cutoff = time.time() - days * 86400
    out = []
    try:
        lines = log_path().read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("t", 0) >= cutoff:
            out.append(r)
    return out


def flags_key(argv: list[str]) -> tuple[str, str]:
    """(8-char hash, short label) of the speed-relevant flags of a llama-server command line."""
    f = parse_flags(argv[1:]) if argv else {}
    picked = {k: f[k] for k in SPEED_FLAGS if k in f}
    label = " ".join(SHORT[k] if v is True else f"{SHORT[k]}={v}" for k, v in picked.items())
    model = Path(str(f.get("--model", ""))).name
    digest = hashlib.sha1(json.dumps([model, picked], sort_keys=True).encode()).hexdigest()[:8]
    return digest, label


def summary(days: float = 30) -> list[dict]:
    """Per configuration: request count, median prefill / generation tok/s, cache reuse, turn time."""
    groups: dict[tuple[str, str], dict] = {}
    for r in read(days):
        if r.get("kind") not in ("req", "turn"):
            continue
        g = groups.setdefault((r.get("profile", ""), r.get("flags", "")), {
            "profile": r.get("profile", ""), "flags": r.get("flags", ""), "label": r.get("label", ""),
            "model": r.get("model", ""), "pp": [], "tg": [], "cache": 0, "prompt": 0, "turns": [], "n": 0,
            "last": 0.0})
        g["last"] = max(g["last"], r.get("t", 0))
        if r["kind"] == "turn":
            g["turns"].append(r.get("secs", 0.0))
            continue
        g["n"] += 1
        pn, pms, gn, gms = r.get("prompt_n", 0), r.get("prompt_ms", 0), r.get("predicted_n", 0), r.get("predicted_ms", 0)
        if pn >= 64 and pms > 0:                # tiny prefills are dominated by overhead
            g["pp"].append(pn / pms * 1000)
        if gn >= 16 and gms > 0:
            g["tg"].append(gn / gms * 1000)
        g["cache"] += r.get("cache_n", 0)
        g["prompt"] += pn
    rows = []
    for g in groups.values():
        rows.append({**{k: g[k] for k in ("profile", "flags", "label", "model", "n", "last")},
                     "pp": statistics.median(g["pp"]) if g["pp"] else 0.0,
                     "tg": statistics.median(g["tg"]) if g["tg"] else 0.0,
                     "cache": g["cache"] / (g["cache"] + g["prompt"]) if g["cache"] + g["prompt"] else 0.0,
                     "turn": statistics.median(g["turns"]) if g["turns"] else 0.0,
                     "turns": len(g["turns"])})
    return sorted(rows, key=lambda r: -r["last"])


# ---------------------------------------------------------------- agent scenario
SAMPLE = {
    "README.md": "# tally\n\nCounts words in log files. Run `python3 main.py FILE`, test with `python3 test_tally.py`.\n",
    "main.py": '''import sys

from tally import count_words, top


def main(argv):
    if len(argv) < 2:
        print("usage: main.py FILE")
        return 2
    with open(argv[1]) as fh:
        counts = count_words(fh)
    for word, n in top(counts, 5):
        print(f"{n:5} {word}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
''',
    "tally.py": '''import re
from collections import Counter

WORD = re.compile(r"[a-z']+")


def parse_line(line):
    return WORD.findall(line.lower())


def count_words(lines):
    counts = Counter()
    for line in lines:
        counts.update(parse_line(line))
    return counts


def top(counts, n):
    return counts.most_common(n)
''',
    "test_tally.py": '''from tally import count_words, parse_line, top

assert parse_line("Hello, hello world") == ["hello", "hello", "world"]
assert top(count_words(["a b a", "b a"]), 1) == [("a", 3)]
print("ok")
''',
}
PROMPTS = (
    "Look at this project: list the files and read main.py. What does it do? One sentence.",
    "Find where parse_line is defined and add a one-line docstring to it. Change nothing else.",
    "Run `python3 test_tally.py` and tell me if it passes.",
)


def make_sample(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in SAMPLE.items():
        (root / name).write_text(text)
    return root


def sample_ok(root: Path) -> bool:
    """Did the agent do task 2 (docstring added, file still valid Python)?"""
    src = (root / "tally.py").read_text()
    try:
        compile(src, "tally.py", "exec")
    except SyntaxError:
        return False
    after = src.split("def parse_line", 1)[-1].split("\n", 2)
    return len(after) > 1 and ('"""' in after[1] or "'''" in after[1])


# ---------------------------------------------------------------- llama-bench sweep
BENCH_FLAGS = {          # llama-server long flag -> llama-bench flag (only those llama-bench accepts)
    "--model": "-m", "--batch-size": "-b", "--ubatch-size": "-ub", "--cache-type-k": "-ctk",
    "--cache-type-v": "-ctv", "--flash-attn": "-fa", "--n-gpu-layers": "-ngl", "--n-cpu-moe": "-ncmoe",
    "--split-mode": "-sm", "--tensor-split": "-ts", "--device": "-dev", "--threads": "-t",
}
# result field -> llama-server flag, for writing the winner back into a profile
RESULT_FLAGS = {"n_ubatch": "--ubatch-size", "n_batch": "--batch-size", "type_k": "--cache-type-k",
                "type_v": "--cache-type-v", "flash_attn": "--flash-attn", "n_cpu_moe": "--n-cpu-moe",
                "tensor_split": "--tensor-split", "n_gpu_layers": "--n-gpu-layers", "split_mode": "--split-mode"}
DEFAULT_GRID = ["-ub", "128,256,512", "-fa", "on,off"]


def bench_binary(p: Profile) -> str:
    b = os.path.expanduser(p.bin)
    b = shutil.which(b) or b if "/" not in b else b        # "llama-server" from PATH: look next to that one
    sib = Path(b).with_name("llama-bench")
    if sib.is_absolute() and sib.is_file() and os.access(sib, os.X_OK):
        return str(sib)
    return shutil.which("llama-bench") or ""


def sweep_argv(p: Profile, grid: list[str] | None = None, depth: int = 4096, reps: int = 2) -> list[str]:
    """llama-bench command reproducing the profile, with `grid` values (llama-bench syntax) on top."""
    binary = bench_binary(p)
    f = parse_flags(p.argv()[1:])
    grid = list(grid if grid else DEFAULT_GRID)
    swept = {FLAG_ALIASES.get(a, a) for a in grid[::2]} | {a for a in grid[::2]}
    argv = [binary, "-o", "jsonl", "-r", str(reps), "-p", "512", "-n", "64", "-d", str(depth)]
    ub = [int(x) for x in grid[grid.index("-ub") + 1].split(",")] if "-ub" in grid else []
    fix_b = bool(ub) and "-b" not in grid
    for long, short in BENCH_FLAGS.items():
        if long not in f or short in swept or long in swept or f[long] is True:
            continue
        if long == "--batch-size" and fix_b:
            continue
        val = str(f[long])
        if long == "--device":
            val = val.replace(",", "/")
        if long == "--tensor-split":
            val = val.replace(",", "/")
        argv += [short, val]
    if str(f.get("--fit", "")) == "on":          # same automatic layer placement as the server
        target = str(f.get("--fit-target", "1024")).split(",")[0]
        argv += ["-fitt", target, "-fitc", str(p.ctx or depth + 1024)]
    if fix_b:                                    # logical batch must not be smaller than the ubatch
        b = str(f.get("--batch-size", "2048"))
        argv += ["-b", str(max(int(b) if b.isdigit() else 2048, max(ub)))]
    return argv + grid


def parse_result(line: str) -> dict | None:
    try:
        r = json.loads(line)
    except ValueError:
        return None
    return r if isinstance(r, dict) and "avg_ts" in r else None


def varied(results: list[dict]) -> list[str]:
    """Result fields that differ between configurations (what the sweep actually compared)."""
    return [k for k in RESULT_FLAGS if len({str(r.get(k)) for r in results}) > 1]


def config_of(r: dict, keys: list[str]) -> tuple:
    return tuple(str(r.get(k)) for k in keys)


def table(results: list[dict]) -> list[dict]:
    """One row per configuration: prefill (pp) and generation (tg) tok/s side by side."""
    keys = varied(results)
    rows: dict[tuple, dict] = {}
    for r in results:
        row = rows.setdefault(config_of(r, keys), {"cfg": dict(zip(keys, config_of(r, keys))), "pp": 0.0,
                                                   "tg": 0.0, "src": r})
        if r.get("n_prompt", 0) > 0 and not r.get("n_gen"):
            row["pp"] = float(r["avg_ts"])
        elif r.get("n_gen", 0) > 0:
            row["tg"] = float(r["avg_ts"])
    return list(rows.values())


def best(rows: list[dict]) -> dict[str, dict]:
    """Winners: fastest prefill, fastest generation, and the best balance (geometric mean of both,
    each relative to its maximum)."""
    if not rows:
        return {}
    mpp = max(r["pp"] for r in rows) or 1.0
    mtg = max(r["tg"] for r in rows) or 1.0
    return {"prefill": max(rows, key=lambda r: r["pp"]),
            "generation": max(rows, key=lambda r: r["tg"]),
            "balanced": max(rows, key=lambda r: (r["pp"] / mpp) * (r["tg"] / mtg))}


def _value(field: str, v: str) -> str:
    if field == "flash_attn":
        return {"1": "on", "0": "off", "-1": "auto", "True": "on", "False": "off"}.get(v, v)
    if field == "tensor_split":
        return ",".join(x for x in v.split("/"))
    return v


def apply(p: Profile, cfg: dict[str, str]) -> list[str]:
    """Profile args with the winning configuration's values written in (other flags untouched)."""
    args = list(p.args)
    for field, v in cfg.items():
        long = RESULT_FLAGS[field]
        aliases = {long} | {a for a, l in FLAG_ALIASES.items() if l == long}
        out, i = [], 0
        while i < len(args):
            a = args[i]
            if a.split("=", 1)[0] in aliases:
                i += 1 if "=" in a else 2
                continue
            out.append(a)
            i += 1
        args = out + [long, _value(field, v)]
    f = parse_flags(args)
    ub, b = str(f.get("--ubatch-size", "")), str(f.get("--batch-size", ""))
    if ub.isdigit() and b.isdigit() and int(b) < int(ub):
        args = apply(Profile(p.name, args=args), {"n_batch": ub})
    return args


def label(cfg: dict[str, str]) -> str:
    names = {"n_ubatch": "ub", "n_batch": "b", "type_k": "ctk", "type_v": "ctv", "flash_attn": "fa",
             "n_cpu_moe": "ncmoe", "tensor_split": "ts", "n_gpu_layers": "ngl", "split_mode": "sm"}
    return " ".join(f"{names[k]}={_value(k, v)}" for k, v in cfg.items()) or "(single configuration)"


def command(argv: list[str]) -> str:
    return shlex.join(argv)
