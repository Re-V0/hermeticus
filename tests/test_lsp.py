"""Diagnostics from language servers, run in the sandbox."""
import asyncio
import shutil
from pathlib import Path

import pytest

from conftest import requires_sandbox
from hermeticus import lsp
from hermeticus.sandbox import Sandbox
from hermeticus.tools import Tools

FAKE = Path(__file__).parent / "fake_lsp.py"


@pytest.fixture
def fake(ws, monkeypatch):
    shutil.copy(FAKE, ws / "fake_lsp.py")                # the sandbox sees only the workspace
    monkeypatch.setattr(lsp, "SERVERS", {(".txt",): [["python3", str(ws / "fake_lsp.py")]]})
    monkeypatch.setattr(lsp, "FIRST_WAIT", 10.0)
    return ws


@requires_sandbox
def test_errors_come_from_the_language_server(fake):
    async def main():
        t = Tools(Sandbox(fake), 4000, 20)
        f = fake / "x.txt"
        f.write_text("fine\nBAD line\n")
        out = await t.diagnose(f)
        assert out.startswith("[check: python3]") and "x.txt:2:1: error: BAD is not allowed" in out
        assert "hint" not in out
        f.write_text("fine\n")
        assert await t.diagnose(f) == "[check: python3] no problems"         # didChange, new version
        assert len(t.lsp_pool.servers) == 1                                    # the same process
        await t.lsp_pool.close()
        assert not t.lsp_pool.servers
    asyncio.run(main())


@requires_sandbox
def test_a_silent_server_falls_back_to_the_plain_check(ws, monkeypatch):
    (ws / "mute.py").write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setattr(lsp, "SERVERS", {(".py",): [["python3", str(ws / "mute.py")]]})
    monkeypatch.setattr(lsp, "FIRST_WAIT", 1.0)

    async def main():
        t = Tools(Sandbox(ws), 4000, 20)
        f = ws / "a.py"
        f.write_text("x = (\n")
        out = await t.diagnose(f)
        assert "mute" not in out and ("ruff" in out or "python syntax" in out)
        assert "python3" in t.lsp_pool.failed                                 # not waited for again
        await t.lsp_pool.close()
    asyncio.run(main())


def test_no_server_means_the_plain_check(ws, monkeypatch):
    monkeypatch.setattr(lsp, "SERVERS", {})

    async def main():
        t = Tools(Sandbox(ws), 4000, 20)
        (ws / "a.json").write_text("{")
        assert "json" in await t.diagnose(ws / "a.json")
    asyncio.run(main())


@requires_sandbox
@pytest.mark.skipif(not shutil.which("clangd"), reason="clangd not installed")
def test_clangd(ws):
    async def main():
        t = Tools(Sandbox(ws), 4000, 20)
        f = ws / "a.c"
        f.write_text("int main(void) {\n  return y;\n}\n")
        out = await t.diagnose(f)
        assert "[check: clangd]" in out and "a.c:2:" in out and "error" in out
        await t.lsp_pool.close()
    asyncio.run(main())
