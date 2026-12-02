# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Diagnostics from language servers (LSP), like an editor's red squiggles: after write/edit the file
is shown to the language server for its type, and its errors and warnings go back to the model in the
same tool result.

The servers run in the agent's sandbox (no network, only the workspace), one per language, for as
long as the session stays in its directory. When none is installed, or one does not answer in time,
tools.py falls back to its plain syntax checks."""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
from pathlib import Path
from typing import Any

# suffixes -> candidate commands, the first one installed wins
SERVERS: dict[tuple[str, ...], list[list[str]]] = {
    (".py", ".pyi"): [["basedpyright-langserver", "--stdio"], ["pyright-langserver", "--stdio"], ["pylsp"],
                      ["ruff", "server"]],
    (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"): [["clangd", "--background-index=false", "--log=error"]],
    (".rs",): [["rust-analyzer"]],
    (".go",): [["gopls"]],
    (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"): [["typescript-language-server", "--stdio"]],
    (".zig",): [["zls"]],
    (".lua",): [["lua-language-server"]],
}
LANGUAGE_IDS = {".py": "python", ".pyi": "python", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
                ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".rs": "rust", ".go": "go", ".ts": "typescript",
                ".tsx": "typescriptreact", ".js": "javascript", ".jsx": "javascriptreact", ".mjs": "javascript",
                ".cjs": "javascript", ".zig": "zig", ".lua": "lua"}
SEVERITY = {1: "error", 2: "warning"}             # information and hints would only cost tokens
FIRST_WAIT, WAIT, SETTLE = 15.0, 6.0, 0.4         # seconds: the first file starts the server


def server_for(path: Path) -> list[str] | None:
    suffix = path.suffix.lower()
    for suffixes, options in SERVERS.items():
        if suffix in suffixes:
            for cmd in options:
                if shutil.which(cmd[0]):
                    return cmd
    return None


class Server:
    """One language server process speaking JSON-RPC with Content-Length headers on stdin/stdout."""

    def __init__(self, cmd: list[str], root: Path, argv_for):
        self.cmd, self.root, self.argv_for = cmd, root, argv_for
        self.proc: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task | None = None
        self.next_id = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.diagnostics: dict[str, list[dict]] = {}
        self.events: dict[str, asyncio.Event] = {}
        self.versions: dict[str, int] = {}
        self.ready = False
        self.dead = False

    async def start(self, env: dict[str, str]) -> None:
        argv = self.argv_for("exec " + shlex.join(self.cmd))
        self.proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.DEVNULL, env=env,
                                                         cwd=self.root, start_new_session=True)
        self.reader = asyncio.create_task(self._read())
        uri = self.root.as_uri()
        await self.request("initialize", {
            "processId": os.getpid(), "rootUri": uri, "rootPath": str(self.root),
            "workspaceFolders": [{"uri": uri, "name": self.root.name}],
            "capabilities": {"textDocument": {"publishDiagnostics": {"versionSupport": True},
                                              "synchronization": {"didSave": True}},
                             "workspace": {"workspaceFolders": True, "configuration": True}},
            "initializationOptions": {}}, timeout=FIRST_WAIT)
        self.notify("initialized", {})
        self.ready = True

    def _send(self, msg: dict) -> None:
        assert self.proc and self.proc.stdin
        data = json.dumps(msg).encode()
        self.proc.stdin.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)

    def notify(self, method: str, params: Any) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def request(self, method: str, params: Any, timeout: float = WAIT) -> Any:
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.next_id] = fut
        self._send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        assert self.proc and self.proc.stdin
        await self.proc.stdin.drain()
        return await asyncio.wait_for(fut, timeout)

    async def _read(self) -> None:
        assert self.proc and self.proc.stdout
        out = self.proc.stdout
        try:
            while True:
                length = 0
                while (line := await out.readline()) not in (b"\r\n", b"\n"):
                    if not line:
                        raise EOFError
                    name, _, value = line.decode("ascii", "replace").partition(":")
                    if name.strip().lower() == "content-length":
                        length = int(value.strip())
                msg = json.loads(await out.readexactly(length))
                await self._handle(msg)
        except (EOFError, asyncio.IncompleteReadError, ValueError, ConnectionError):
            pass
        finally:
            self.dead = True
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("language server exited"))
            for ev in self.events.values():
                ev.set()

    async def _handle(self, msg: dict) -> None:
        if "id" in msg and "method" not in msg:                    # an answer to us
            fut = self.pending.pop(msg["id"], None)
            if fut and not fut.done():
                if "error" in msg:
                    fut.set_exception(RuntimeError(str(msg["error"])))
                else:
                    fut.set_result(msg.get("result"))
            return
        method = msg.get("method")
        if method == "textDocument/publishDiagnostics":
            p = msg.get("params") or {}
            uri = p.get("uri", "")
            version = p.get("version")
            if version is None or version >= self.versions.get(uri, 0):
                self.diagnostics[uri] = p.get("diagnostics") or []
                if uri in self.events:
                    self.events[uri].set()
        elif "id" in msg:                                          # a request from the server
            result: Any = None
            if method == "workspace/configuration":
                result = [None] * len((msg.get("params") or {}).get("items") or [])
            elif method == "workspace/workspaceFolders":
                result = [{"uri": self.root.as_uri(), "name": self.root.name}]
            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
            if self.proc and self.proc.stdin:
                await self.proc.stdin.drain()

    async def check(self, path: Path, text: str) -> list[dict] | None:
        """Diagnostics for a file's new content; None when the server did not answer in time."""
        uri = path.as_uri()
        version = self.versions.get(uri, 0) + 1
        self.versions[uri] = version
        ev = self.events[uri] = asyncio.Event()
        if version == 1:
            self.notify("textDocument/didOpen", {"textDocument": {
                "uri": uri, "languageId": LANGUAGE_IDS.get(path.suffix.lower(), "plaintext"),
                "version": version, "text": text}})
        else:
            self.notify("textDocument/didChange", {"textDocument": {"uri": uri, "version": version},
                                                   "contentChanges": [{"text": text}]})
            self.notify("textDocument/didSave", {"textDocument": {"uri": uri}, "text": text})
        assert self.proc and self.proc.stdin
        await self.proc.stdin.drain()
        try:
            await asyncio.wait_for(ev.wait(), WAIT if version > 1 else FIRST_WAIT)
        except asyncio.TimeoutError:
            return None
        if self.dead:
            return None
        # servers often send a quick first result and a fuller one right after: take the last
        while True:
            ev.clear()
            try:
                await asyncio.wait_for(ev.wait(), SETTLE)
            except asyncio.TimeoutError:
                break
        return self.diagnostics.get(uri)

    async def close(self) -> None:
        if not self.proc:
            return
        try:
            if self.ready and not self.dead:
                await self.request("shutdown", None, timeout=2)
                self.notify("exit", None)
                await self.proc.stdin.drain() if self.proc.stdin else None
        except Exception:  # noqa: BLE001 - a server that will not stop is killed below
            pass
        if self.proc.returncode is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
            await self.proc.wait()
        if self.reader:
            self.reader.cancel()


class Pool:
    """Running language servers of one workspace, started on first use."""

    def __init__(self) -> None:
        self.servers: dict[str, Server] = {}
        self.failed: set[str] = set()                 # never retried in this workspace
        self.root: Path | None = None

    async def diagnose(self, sandbox, path: Path) -> tuple[str, list[str]] | None:
        """(server name, problem lines) or None when no language server can tell."""
        cmd = server_for(path)
        if not cmd or sandbox.problem():
            return None
        if self.root != sandbox.root:
            await self.close()
            self.root = sandbox.root
        key = cmd[0]
        if key in self.failed:
            return None
        server = self.servers.get(key)
        try:
            if server is None or server.dead:
                server = self.servers[key] = Server(cmd, sandbox.root, sandbox.argv)
                await server.start(sandbox.env())
            diags = await server.check(path, path.read_text("utf-8", "replace"))
        except (OSError, RuntimeError, ConnectionError, asyncio.TimeoutError):
            self.failed.add(key)
            if server:
                await server.close()
            self.servers.pop(key, None)
            return None
        if diags is None:                             # too slow to wait for at every edit
            self.failed.add(key)
            await server.close()
            self.servers.pop(key, None)
            return None
        lines = []
        for d in sorted(diags, key=lambda d: (d.get("severity") or 1, d["range"]["start"]["line"])):
            sev = SEVERITY.get(d.get("severity") or 1)
            if not sev:
                continue
            start = d["range"]["start"]
            msg = " ".join(str(d.get("message", "")).split())
            lines.append(f"{path.name}:{start['line'] + 1}:{start['character'] + 1}: {sev}: {msg}")
        return Path(key).name.removesuffix("-langserver"), lines

    async def close(self) -> None:
        for s in list(self.servers.values()):
            await s.close()
        self.servers.clear()
        self.failed.clear()
