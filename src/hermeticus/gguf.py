# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Read just the metadata of a GGUF model file (no tensors) and estimate the KV cache size for a
context length, so /ctx can say what a change costs before restarting the server."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# bytes per element of the KV cache types llama.cpp accepts for -ctk / -ctv
CACHE_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
               "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


def _read(f: BinaryIO, fmt: str):
    size = struct.calcsize("<" + fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack("<" + fmt, data)[0]


def _string(f: BinaryIO) -> str:
    return f.read(_read(f, "Q")).decode("utf-8", "replace")


def _value(f: BinaryIO, t: int, keep: bool) -> Any:
    if t in _SCALAR:
        return _read(f, _SCALAR[t])
    if t == 8:
        return _string(f)
    if t == 9:
        it, n = _read(f, "I"), _read(f, "Q")
        if not keep:                                 # skip big arrays (the tokenizer) without decoding
            if it in _SCALAR:
                f.seek(struct.calcsize(_SCALAR[it]) * n, 1)
            elif it == 8:
                for _ in range(n):
                    f.seek(_read(f, "Q"), 1)
            else:
                for _ in range(n):
                    _value(f, it, False)
            return None
        return [_value(f, it, True) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {t}")


@lru_cache(maxsize=8)
def metadata(path: str) -> dict[str, Any]:
    """All non-tokenizer key/values of a GGUF file (v2/v3)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        version = _read(f, "I")
        if version < 2:
            raise ValueError(f"GGUF v{version} is too old")
        _read(f, "Q")                                # tensor count
        out: dict[str, Any] = {}
        for _ in range(_read(f, "Q")):
            key = _string(f)
            t = _read(f, "I")
            val = _value(f, t, keep=not key.startswith("tokenizer."))
            if val is not None:
                out[key] = val
    return out


@dataclass
class ModelShape:
    arch: str
    name: str
    layers: int                    # attention layers holding KV (loops included)
    swa_layers: int                # of which sliding-window layers
    window: int                    # sliding window size (0 = no SWA)
    kv_heads: int
    key_len: int
    value_len: int
    train_ctx: int
    loop_note: str = ""

    def kv_bytes(self, ctx: int, cache_k: str = "f16", cache_v: str = "f16", swa_full: bool = False,
                 ubatch: int = 512) -> int:
        """KV cache size for one sequence. SWA layers keep only window+ubatch cells unless --swa-full."""
        per_cell = self.kv_heads * (self.key_len * CACHE_BYTES.get(cache_k, 2.0)
                                    + self.value_len * CACHE_BYTES.get(cache_v, 2.0))
        swa_cells = ctx if (swa_full or not self.window) else min(ctx, self.window + ubatch)
        full = self.layers - self.swa_layers
        return int(per_cell * (full * ctx + self.swa_layers * swa_cells))


def _per_layer(v: Any, n: int) -> list:
    return list(v) if isinstance(v, list) else [v] * n


def shape(path: str | Path) -> ModelShape:
    return shape_from(metadata(str(Path(path).expanduser())))


def shape_from(md: dict[str, Any]) -> ModelShape:
    """Model shape from GGUF metadata (a file's header, or Ollama's /api/show model_info)."""
    arch = md.get("general.architecture", "?")
    g = lambda k, d=0: md.get(f"{arch}.{k}", d)  # noqa: E731
    n = int(g("block_count"))
    heads = _per_layer(g("attention.head_count", 0), n)
    kv = _per_layer(g("attention.head_count_kv", heads), n)
    emb = int(g("embedding_length"))
    key_len = int(g("attention.key_length", 0) or (emb // max(1, heads[0] or 1)))
    value_len = int(g("attention.value_length", 0) or key_len)
    window = int(g("attention.sliding_window", 0) or 0)
    pattern = g("attention.sliding_window_pattern", None)
    if isinstance(pattern, list):
        swa = [bool(x) for x in pattern][:n]
    elif isinstance(pattern, int) and pattern > 1:     # every pattern-th layer is global (Gemma 3)
        swa = [(i + 1) % pattern != 0 for i in range(n)]
    else:
        swa = [bool(window)] * n
    attn = [i for i in range(n) if (kv[i] or 0) > 0]   # recurrent / conv layers have no KV
    layers = len(attn)
    swa_layers = sum(1 for i in attn if swa[i])
    note = ""
    count, start, end = int(g("loop.count", 0) or 0), int(g("loop.start", 0) or 0), int(g("loop.end", 0) or 0)
    if count > 1 and end > start:
        # looped layers run `count` times; assume every pass keeps its own KV (upper bound)
        looped = [i for i in attn if start <= i < end]
        layers += len(looped) * (count - 1)
        swa_layers += sum(1 for i in looped if swa[i]) * (count - 1)
        note = f"layers {start}-{end - 1} loop {count}x (counted once per pass)"
    kv_heads = max(kv[i] for i in attn) if attn else 0
    return ModelShape(arch, md.get("general.name", arch), layers, swa_layers, window, kv_heads, key_len,
                      value_len, int(g("context_length", 0) or 0), note)


def human(n: float) -> str:
    return f"{n / 2**30:.1f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"
