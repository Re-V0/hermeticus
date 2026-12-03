# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import mock_server  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Never touch the user's real config, sessions or AGENTS.md."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    import hermeticus.agent as agent_mod
    import hermeticus.config as config_mod
    import hermeticus.themes as themes_mod
    import hermeticus.tui as tui_mod
    cfg_path = tmp_path / "xdg-config" / "hermeticus" / "config.toml"
    data_dir = tmp_path / "xdg-data" / "hermeticus"
    for mod in (config_mod, themes_mod, tui_mod):
        if hasattr(mod, "CONFIG_PATH"):
            monkeypatch.setattr(mod, "CONFIG_PATH", cfg_path)
    for mod in (config_mod, agent_mod):
        monkeypatch.setattr(mod, "DATA_DIR", data_dir)
    import hermeticus.server as server_mod
    monkeypatch.setattr(server_mod, "SERVERS_PATH", cfg_path.parent / "servers.toml")
    monkeypatch.setattr(server_mod, "STATE_DIR", tmp_path / "xdg-state" / "hermeticus")
    # never probe the user's real llama-server / Ollama from tests (tests opt in with their own ports)
    monkeypatch.setattr(server_mod, "LLAMA_PORTS", ())
    monkeypatch.setattr(server_mod, "OLLAMA_PORT", 1)


@pytest.fixture
def ws(tmp_path):
    """A workspace with a sibling 'outside' dir holding a secret, plus symlinks pointing out."""
    w = tmp_path / "ws"
    out = tmp_path / "outside"
    (w / "src").mkdir(parents=True)
    out.mkdir()
    (out / "secret.txt").write_text("SECRET-OUTSIDE\n")
    (w / "src" / "app.py").write_text("def main():\n    print('hi')\n")
    (w / "a.txt").write_text("alpha\nbeta\ngamma\n")
    (w / "linkdir").symlink_to(out)
    (w / "linkfile").symlink_to(out / "secret.txt")
    (w / ".git").mkdir()
    (w / ".git" / "config").write_text("[core]\n")
    return w


@pytest.fixture
def server():
    srv = mock_server.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _sandbox_problem() -> str:
    """Why tests that run sandboxed commands cannot run here (no bwrap on Linux, no sandbox-exec on
    macOS, FreeBSD). HERMETICUS_TEST_BWRAP=1 (CI) runs them anyway, so that a broken sandbox fails
    instead of being skipped (HERMETICUS_TEST_SANDBOX=1 on macOS)."""
    if os.environ.get("HERMETICUS_TEST_BWRAP") or os.environ.get("HERMETICUS_TEST_SANDBOX"):
        return ""
    import tempfile
    from hermeticus.sandbox import Sandbox
    with tempfile.TemporaryDirectory() as d:
        return Sandbox(Path(d)).problem()


_PROBLEM = _sandbox_problem()
requires_sandbox = pytest.mark.skipif(bool(_PROBLEM), reason=_PROBLEM or "sandbox")
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="checks the Linux (bwrap) layout")
