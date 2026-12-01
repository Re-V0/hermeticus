# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""/usage aggregation, the /context grid, power readings and their TUI views."""
import asyncio
import datetime as dt

from hermeticus import bench, usage
from hermeticus import server as srv
from hermeticus.config import Config


def test_today_and_week_boundaries():
    now = dt.datetime(2026, 11, 26, 15, 0)                     # a Thursday
    ts = lambda *a: dt.datetime(*a).timestamp()                # noqa: E731
    recs = [
        {"kind": "req", "t": ts(2026, 11, 26, 9), "prompt_n": 1000, "cache_n": 9000, "predicted_n": 200,
         "prompt_ms": 10000, "predicted_ms": 15000},
        {"kind": "turn", "t": ts(2026, 11, 26, 9), "secs": 40, "tool_s": 5, "wait_s": 8, "energy_wh": 0.5},
        {"kind": "req", "t": ts(2026, 11, 24, 23), "prompt_n": 500, "predicted_n": 50, "prompt_ms": 0,
         "predicted_ms": 5000},                                 # Tuesday: this week, not today
        {"kind": "req", "t": ts(2026, 11, 22, 23), "prompt_n": 7, "predicted_n": 7},   # last Sunday
        {"kind": "agent", "t": ts(2026, 11, 26, 10), "prompt_n": 99999},              # benchmarks don't count
    ]
    today, week = usage.aggregate(recs, now)
    assert (today.prompt_n, today.gen_n, today.cache_n, today.turns) == (1000, 200, 9000, 1)
    assert today.model_s == 25 and today.tool_s == 5 and today.wait_s == 8 and today.energy_wh == 0.5
    assert (week.prompt_n, week.gen_n) == (1500, 250) and week.tokens == 1750
    assert week.resets == "resets Mon 00:00"


def test_sparkline_and_speeds():
    assert usage.sparkline([1, 2, 3, 4, 5, 6, 7, 8]) == "▁▂▃▄▅▆▇█"
    assert usage.sparkline([5, 5, 5]) == "▁▁▁" and usage.sparkline([]) == ""
    recs = [{"kind": "req", "predicted_n": 100, "predicted_ms": 8000},
            {"kind": "req", "predicted_n": 3, "predicted_ms": 100},          # too short to measure
            {"kind": "req", "predicted_n": 130, "predicted_ms": 10000}]
    assert usage.recent_speeds(recs) == [12.5, 13.0]


def test_context_grid_has_100_cells_in_category_order():
    msgs = [{"role": "system", "content": "x" * 600 + "\n\nProject notes (AGENTS.md):\n" + "y" * 372},
            {"role": "user", "content": "u" * 100},
            {"role": "assistant", "content": "a" * 100, "reasoning_content": "r" * 200,
             "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "content": "t" * 600}]
    g = usage.grid({"system": 1000, "tools": 500, "history": 1000, "total": 2500, "n_ctx": 10000},
                   msgs[0]["content"], msgs, 0.8)
    assert len(g.cells) == 100
    assert sum(g.parts[k] for k in ("user", "assistant", "reasoning", "results")) == 1000
    assert g.parts["notes"] + g.parts["system"] == 1000 and 350 < g.parts["notes"] < 420
    assert g.buffer == 2000 and g.free == 10000 - 2500 - 2000
    syms = [s for s, _ in g.cells]
    assert syms[:6] == ["⛁"] * 6 and syms[-20:] == ["⛝"] * 20 and "⛶" in syms
    colors = [c for s, c in g.cells if s in "⛁⛀"]
    order = [c for _, _, c in usage.CATEGORIES]
    assert colors == sorted(colors, key=order.index)              # categories stay grouped, in order
    plain = usage.grid({"system": 10, "tools": 0, "history": 0, "total": 10, "n_ctx": 1000}, "x", msgs[:1], 0, False)
    assert {s for s, _ in plain.cells} <= {"#", "+", ".", "x"} and plain.buffer == 0


def test_gpu_power_reads_amd_hwmon_and_leaves_sleeping_nvidia_alone(tmp_path, monkeypatch):
    drm = tmp_path / "drm"
    amd = drm / "card0" / "device"
    (amd / "hwmon" / "hwmon4").mkdir(parents=True)
    (amd / "vendor").write_text("0x1002")
    (amd / "hwmon" / "hwmon4" / "power1_average").write_text("30259000")
    (amd / "hwmon" / "hwmon4" / "power1_label").write_text("PPT\n")
    (amd / "hwmon" / "hwmon4" / "in1_label").write_text("vddnb\n")          # only APUs have this rail
    nv = drm / "card1" / "device"
    (nv / "power").mkdir(parents=True)
    (nv / "vendor").write_text("0x10de")
    (nv / "power" / "runtime_status").write_text("suspended")
    called = []
    monkeypatch.setattr(srv.subprocess, "run", lambda *a, **k: called.append(a))
    assert srv.gpu_power(str(drm)) == [("AMD APU", 30.259)]
    assert not called                                               # nvidia-smi never ran


def test_usage_and_context_views(ws, server, monkeypatch):
    from hermeticus.tui import HermeticusApp
    monkeypatch.setattr(srv, "gpus", lambda *a: [srv.Gpu("RTX 4050", 5 << 30, 6 << 30)])
    monkeypatch.setattr(srv, "gpu_power", lambda: [("RTX 4050", 30.0), ("AMD APU", 20.0)])

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws), energy_currency="zł", nerd_font=True, energy_price=1.2, usage_daily_tokens=100000))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            p = app.query_one("#prompt")

            async def send(text, wait=0.5):
                p.load_text(text)
                p.move_cursor(p.document.end)
                await pilot.press("enter")
                await pilot.pause(wait)
            await send("look around", 0.3)
            app.energy_j = 7200.0                                     # 2 Wh measured during the turn
            for _ in range(30):
                if not app.busy:
                    break
                await pilot.pause(0.1)
            turn = [r for r in bench.read() if r["kind"] == "turn"][-1]
            assert turn["requests"] == 2 and turn["prompt_n"] > 0 and "tool_s" in turn and "wait_s" in turn
            assert app.query(".turnstat") and "read" in str(app.query(".turnstat").last().render())
            await send("/usage")
            text = str(app.query(".note").last().render())
            for part in ("Context (this session)", "Today", "This week", "resets Mon 00:00",
                         "VRAM RTX 4050", "Energy while working", "2.0 Wh this session", "zł", "of 100.0k"):
                assert part in text, part
            await send("/context", 1.0)
            grid = str(app.query(".note").last().render())
            assert grid.count("⛁") + grid.count("⛀") >= 2 and "⛝" in grid and "Free space" in grid
            assert "Tool definitions" in grid and "Auto-compact buffer" in grid
            app.refresh_bars()
            ll = str(app.query_one("#ll-r").render())
            assert "▰" in ll or "▱" in ll
            assert "vram" in ll
    asyncio.run(main())
