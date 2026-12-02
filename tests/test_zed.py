"""Opening Zed from Hermeticus. A fake zeditor records what it was asked: no window ever opens."""
import json
import os
import sys
from pathlib import Path

import pytest

from hermeticus import zed


@pytest.fixture
def fake_zed(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "zed-args"
    z = bin_dir / "zeditor"
    z.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {log}\n")
    z.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    return log


def wait_for(p: Path) -> str:
    import time
    for _ in range(50):
        if p.exists() and p.read_text():
            return p.read_text()
        time.sleep(0.05)
    return ""


ZED_DEFAULT = """// Zed settings
//
// For information on how to configure Zed, see https://zed.dev/docs/configuring-zed
{
  "vim_mode": true, // keep vim
  "theme": {
    "mode": "system",
    "dark": "One Dark",
  },
}
"""


@pytest.mark.parametrize("before", ["", ZED_DEFAULT, '{\n  "ui_font_size": 16\n}\n',
                                    '{"agent_servers": {"Other": {"type": "custom", "command": "x"}}, "a": 1}',
                                    '{\n  "agent_servers": {},\n}\n'])
def test_register_keeps_the_rest_and_reads_back(fake_zed, before):
    path = zed.settings_path()
    path.parent.mkdir(parents=True)
    if before:
        path.write_text(before)
    assert "added Hermeticus" in zed.register()
    after = zed.loads_jsonc(path.read_text())
    entry = after["agent_servers"]["Hermeticus"]
    assert entry["type"] == "custom" and entry["args"][-1] == "acp" and Path(entry["command"]).exists()
    if before:
        old = zed.loads_jsonc(before)
        assert {k: v for k, v in after.items() if k != "agent_servers"} == {k: v for k, v in old.items() if k != "agent_servers"}
        assert all(after["agent_servers"][k] == v for k, v in (old.get("agent_servers") or {}).items())
        assert path.with_name("settings.json.bak-hermeticus").read_text() == before
    if "keep vim" in before:
        assert "// keep vim" in path.read_text()                   # comments stay
    assert zed.register() == ""                                     # once is enough
    assert path.read_text().count('"Hermeticus"') == 1


def test_a_broken_settings_file_is_left_alone(fake_zed):
    path = zed.settings_path()
    path.parent.mkdir(parents=True)
    path.write_text('{ "a": [1, 2 ')
    with pytest.raises(ValueError):
        zed.register()
    assert path.read_text() == '{ "a": [1, 2 '


def test_open_project_registers_and_opens(fake_zed, ws):
    lines = zed.open_project(ws, "src/app.py:2")
    assert any("added Hermeticus" in l for l in lines) and lines[-1].startswith("opened")
    assert wait_for(fake_zed).split("\n")[:2] == [str(ws), "src/app.py:2"]
    assert len(zed.open_project(ws)) == 1                           # registered already: only "opened"


def test_no_zed_installed(tmp_path, monkeypatch, ws):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert "not installed" in zed.open_project(ws)[-1]


def test_cli_and_tui_command(fake_zed, ws, server):
    import asyncio
    import subprocess
    src = Path(zed.__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "hermeticus", "zed", str(ws)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(src)}, timeout=30)
    assert r.returncode == 0 and "opened" in r.stdout
    assert wait_for(fake_zed).split("\n")[0] == str(ws)
    fake_zed.unlink()

    from hermeticus.config import Config
    from hermeticus.tui import HermeticusApp

    async def main():
        app = HermeticusApp(Config(url=server, workdir=str(ws)))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            p = app.query_one("#prompt")
            p.load_text("/zed a.txt:3")
            p.move_cursor(p.document.end)
            await pilot.press("enter")
            await pilot.pause(0.5)
            assert "opened" in " ".join(str(w.render()) for w in app.query(".info"))
    asyncio.run(main())
    assert wait_for(fake_zed).split("\n")[:2] == [str(ws), "a.txt:3"]
