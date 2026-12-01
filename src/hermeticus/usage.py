# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""/usage and the /context grid (roadmap phase 5). Local-model analogues of Claude Code's usage view:
instead of plan limits, how much the model read and wrote today and this week, how long it worked,
how much energy it used, and where the context window goes. Built from bench.jsonl (bench.py)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from . import bench
from .llm import IMAGE_TOKENS, images_of, text_of

SPARK = "▁▂▃▄▅▆▇█"


@dataclass
class Period:
    label: str
    since: float                     # epoch seconds
    resets: str = ""
    prompt_n: int = 0                # tokens the model actually read (prefill)
    cache_n: int = 0                 # tokens reused from the KV cache
    gen_n: int = 0
    model_s: float = 0.0             # prefill + generation time (server timings)
    turns: int = 0
    turn_s: float = 0.0
    tool_s: float = 0.0
    wait_s: float = 0.0
    energy_wh: float = 0.0

    @property
    def tokens(self) -> int:
        return self.prompt_n + self.gen_n


def periods(now: dt.datetime | None = None) -> tuple[Period, Period]:
    now = now or dt.datetime.now()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week = day - dt.timedelta(days=day.weekday())
    return (Period("Today", day.timestamp(), "resets at midnight"),
            Period("This week", week.timestamp(), "resets Mon 00:00"))


def aggregate(records: list[dict], now: dt.datetime | None = None) -> tuple[Period, Period]:
    today, week = periods(now)
    for r in records:
        for p in (today, week):
            if r.get("t", 0) < p.since:
                continue
            if r.get("kind") == "req":
                p.prompt_n += r.get("prompt_n", 0)
                p.cache_n += r.get("cache_n", 0)
                p.gen_n += r.get("predicted_n", 0)
                p.model_s += (r.get("prompt_ms", 0) + r.get("predicted_ms", 0)) / 1000
            elif r.get("kind") == "turn":
                p.turns += 1
                p.turn_s += r.get("secs", 0.0)
                p.tool_s += r.get("tool_s", 0.0)
                p.wait_s += r.get("wait_s", 0.0)
                p.energy_wh += r.get("energy_wh", 0.0)
    return today, week


def sparkline(values: list[float], width: int = 24) -> str:
    vals = [v for v in values if v > 0][-width:]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(7, int((v - lo) / span * 7.999))] for v in vals)


def recent_speeds(records: list[dict], n: int = 24) -> list[float]:
    """Generation tok/s of the last n requests that generated enough to measure."""
    out = []
    for r in records:
        if r.get("kind") == "req" and r.get("predicted_n", 0) >= 16 and r.get("predicted_ms", 0) > 0:
            out.append(r["predicted_n"] / r["predicted_ms"] * 1000)
    return out[-n:]


def bar(frac: float, width: int = 24) -> tuple[int, int]:
    filled = max(0, min(width, round(frac * width)))
    return filled, width - filled


# ---------------------------------------------------------------- /context grid
CATEGORIES = (  # key, label, color
    ("system", "System prompt", "$primary"),
    ("notes", "AGENTS.md", "$secondary"),
    ("tools", "Tool definitions", "$accent"),
    ("user", "Your messages", "$success"),
    ("assistant", "Answers", "$warning"),
    ("reasoning", "Reasoning", "$foreground-muted"),
    ("results", "Tool results", "$error"),
)


@dataclass
class Grid:
    cells: list[tuple[str, str]] = field(default_factory=list)   # (symbol, color) x 100
    parts: dict[str, int] = field(default_factory=dict)          # tokens per category
    buffer: int = 0
    free: int = 0


def split_history(messages: list[dict], history_tokens: int) -> dict[str, int]:
    """Share the measured history tokens out by characters per category (an estimate: tokenizing every
    message separately would cost a server round trip each)."""
    chars = {"user": 0, "assistant": 0, "reasoning": 0, "results": 0}
    for m in messages[1:]:
        role = m.get("role")
        if role == "user":
            chars["user"] += len(text_of(m.get("content"))) + len(images_of(m.get("content"))) * IMAGE_TOKENS * 4
        elif role == "assistant":
            chars["assistant"] += len(m.get("content") or "") + sum(
                len(c["function"].get("arguments") or "") + len(c["function"].get("name") or "")
                for c in m.get("tool_calls") or [])
            chars["reasoning"] += len(m.get("reasoning_content") or "")
        elif role == "tool":
            chars["results"] += len(m.get("content") or "")
    total = sum(chars.values())
    if not total:
        return {k: 0 for k in chars}
    out = {k: int(history_tokens * v / total) for k, v in chars.items()}
    out["results"] += history_tokens - sum(out.values())          # rounding remainder
    return out


def grid(breakdown: dict[str, int], system_text: str, messages: list[dict], auto_compact: float,
         fancy: bool = True) -> Grid:
    """100 cells like Claude Code's /context: each is 1% of the window, filled by category."""
    n_ctx = max(1, breakdown.get("n_ctx", 0))
    sys_tok = breakdown.get("system", 0)
    notes_at = system_text.find("\n\nProject notes (")
    notes = int(sys_tok * (len(system_text) - notes_at) / max(1, len(system_text))) if notes_at >= 0 else 0
    parts = {"system": sys_tok - notes, "notes": notes, "tools": breakdown.get("tools", 0),
             **split_history(messages, breakdown.get("history", 0))}
    used = sum(parts.values())
    buffer = round(n_ctx * (1 - auto_compact)) if auto_compact else 0
    free = max(0, n_ctx - used - buffer)
    full, part, empty, buf = ("⛁", "⛀", "⛶", "⛝") if fancy else ("#", "+", ".", "x")
    cells: list[tuple[str, str]] = []
    per = n_ctx / 100
    for key, _, color in CATEGORIES:
        v = parts.get(key, 0)
        if not v:
            continue
        whole, rest = divmod(v, per)
        cells += [(full, color)] * int(whole)
        if rest >= per * 0.1 or (not whole and v):
            cells.append((part, color))
    cells = cells[:100]
    n_buf = min(100 - len(cells), round(buffer / per)) if buffer else 0
    cells += [(empty, "$panel")] * (100 - len(cells) - n_buf) + [(buf, "$warning")] * n_buf
    return Grid(cells, parts, buffer, free)
