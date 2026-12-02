"""A tiny language server for tests: every line containing BAD is an error."""
import json
import sys


def send(msg):
    data = json.dumps(msg).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)
    sys.stdout.buffer.flush()


def publish(uri, version, text):
    diags = [{"range": {"start": {"line": i, "character": 0}, "end": {"line": i, "character": 3}},
              "severity": 1, "message": "BAD is not allowed"} for i, l in enumerate(text.splitlines()) if "BAD" in l]
    diags.append({"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
                  "severity": 4, "message": "a hint nobody needs"})
    send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
          "params": {"uri": uri, "version": version, "diagnostics": diags}})


while True:
    length = 0
    while (line := sys.stdin.buffer.readline()) not in (b"\r\n", b"\n"):
        if not line:
            sys.exit(0)
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
    msg = json.loads(sys.stdin.buffer.read(length))
    m = msg.get("method")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1}}})
        send({"jsonrpc": "2.0", "id": 99, "method": "workspace/configuration", "params": {"items": [{}]}})
    elif m == "textDocument/didOpen":
        d = msg["params"]["textDocument"]
        publish(d["uri"], d["version"], d["text"])
    elif m == "textDocument/didChange":
        p = msg["params"]
        publish(p["textDocument"]["uri"], p["textDocument"]["version"], p["contentChanges"][-1]["text"])
    elif m == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif m == "exit":
        sys.exit(0)
