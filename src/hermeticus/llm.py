# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Minimal llama-server client (OpenAI-compatible API + llama.cpp extensions)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx


class ServerError(RuntimeError):
    """llama-server reported an error. `partial` is the assistant message streamed before an
    in-stream error (None when the request itself was rejected)."""

    def __init__(self, text: str, status: int = 0, partial: dict | None = None):
        super().__init__(text)
        self.status, self.partial = status, partial


def _error_text(err: Any) -> tuple[int, str]:
    """(code, message) from llama-server's {"error": {"code", "message"}} (or anything else)."""
    if isinstance(err, dict):
        e = err.get("error", err)
        if isinstance(e, dict):
            return int(e.get("code") or 0), str(e.get("message") or e)
        return 0, str(e)
    return 0, str(err)


def assemble(content: list[str], reasoning: list[str], calls: dict[int, dict]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        for i, c in enumerate(msg["tool_calls"]):
            c["id"] = c["id"] or f"call_{i}"
    return msg


@dataclass
class Timings:
    cache_n: int = 0        # prompt tokens reused from the KV cache (free)
    prompt_n: int = 0       # prompt tokens actually processed (prefill)
    prompt_ms: float = 0.0
    predicted_n: int = 0    # generated tokens
    predicted_ms: float = 0.0

    @property
    def ctx(self) -> int:
        return self.cache_n + self.prompt_n + self.predicted_n

    @property
    def prefill_tps(self) -> float:
        return self.prompt_n / self.prompt_ms * 1000 if self.prompt_ms else 0.0

    @property
    def gen_tps(self) -> float:
        return self.predicted_n / self.predicted_ms * 1000 if self.predicted_ms else 0.0


@dataclass
class Event:
    kind: str               # reasoning | content | tool | done
    text: str = ""
    message: dict | None = None
    timings: Timings | None = None
    finish: str = ""


@dataclass
class ServerInfo:
    model: str = "?"
    model_file: str = ""
    ftype: str = ""
    build: str = ""
    n_ctx: int = 0
    n_params: int = 0
    slots: int = 0
    caps: dict = field(default_factory=dict)
    backend: str = "llama.cpp"      # llama.cpp | ollama | openai (another OpenAI-compatible server)
    vision: bool | None = None      # can it take images? (None = unknown, e.g. another OpenAI server)
    meta: dict = field(default_factory=dict)   # GGUF-style model metadata when the server shares it


class LlamaClient:
    def __init__(self, url: str, headers: dict | None = None):
        self.url = url.rstrip("/")
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0), headers=headers)
        self.thinking_switch = False     # the chat template has enable_thinking, not reasoning_effort (Qwen3, ...)

    def template_kwargs(self, effort: str) -> dict:
        """chat_template_kwargs for an effort level, in the words the model's template understands."""
        if not effort:
            return {}
        if self.thinking_switch:
            return {"enable_thinking": effort not in ("none", "minimal")}
        return {"reasoning_effort": effort}

    async def close(self) -> None:
        await self.http.aclose()

    async def info(self) -> ServerInfo:
        si = ServerInfo()
        try:
            r = (await self.http.get(f"{self.url}/v1/models")).json()
            m = (r.get("data") or [{}])[0]
            si.model = m.get("id", "?")
            meta = m.get("meta") or {}
            si.n_ctx = meta.get("n_ctx", 0)
            si.n_params = meta.get("n_params", 0)
            si.ftype = meta.get("ftype", "")
        except (httpx.HTTPError, ValueError):
            pass
        try:
            p = (await self.http.get(f"{self.url}/props")).json()
            si.build = p.get("build_info", "")
            si.model_file = (p.get("model_path") or "").rsplit("/", 1)[-1]
            si.ftype = si.ftype or p.get("model_ftype", "")
            si.slots = p.get("total_slots", 0)
            si.caps = p.get("chat_template_caps") or {}
            template = str(p.get("chat_template") or "")
            self.thinking_switch = "enable_thinking" in template and "reasoning_effort" not in template
            si.vision = bool((p.get("modalities") or {}).get("vision"))      # llama-server with --mmproj
            si.n_ctx = si.n_ctx or (p.get("default_generation_settings") or {}).get("n_ctx", 0)
        except (httpx.HTTPError, ValueError):
            pass
        return si

    async def slot(self, action: str, filename: str) -> dict | None:
        """Save or restore slot 0's KV cache to/from a file on the server (llama-server needs
        --slot-save-path). Returns the server's reply, or None when the server cannot do it."""
        try:
            r = await self.http.post(f"{self.url}/slots/0", params={"action": action},
                                     json={"filename": filename}, timeout=120)
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        try:
            return r.json()
        except ValueError:
            return None

    async def count(self, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> int:
        """Count tokens of the rendered prompt without touching the slot (does not evict the cache)."""
        body: dict[str, Any] = {"messages": without_images(messages), **kwargs}
        if tools:
            body["tools"] = tools
        r = await self.http.post(f"{self.url}/apply-template", json=body)
        r.raise_for_status()
        prompt = r.json()["prompt"]
        t = await self.http.post(f"{self.url}/tokenize", json={"content": prompt, "add_special": False})
        t.raise_for_status()
        return len(t.json()["tokens"])

    async def chat(self, messages: list[dict], tools: list[dict], *, model: str, effort: str,
                   temperature: float | None, max_tokens: int) -> AsyncIterator[Event]:
        body: dict[str, Any] = {
            "model": model, "messages": messages, "tools": tools, "stream": True,
            "cache_prompt": True,            # reuse KV of the common prefix
            "id_slot": 0,                    # always the same slot -> same cache
            "max_tokens": max_tokens,
            "stream_options": {"include_usage": True},
        }
        if kw := self.template_kwargs(effort):
            body["chat_template_kwargs"] = kw
        if temperature is not None:
            body["temperature"] = temperature

        content, reasoning = [], []
        calls: dict[int, dict] = {}
        timings = Timings()
        fallback: Timings | None = None              # from OpenAI "usage" when the server has no timings
        finish = ""
        async with self.http.stream("POST", f"{self.url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                raw = (await r.aread()).decode("utf-8", "replace")
                try:
                    _, text = _error_text(json.loads(raw))
                except ValueError:
                    text = raw
                raise ServerError(f"HTTP {r.status_code}: {text[:500]}", r.status_code)
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    code, text = _error_text(chunk)
                    raise ServerError(f"HTTP {code or 500}: {text[:500]}", code or 500,
                                      assemble(content, reasoning, calls))
                if (u := chunk.get("usage")) and isinstance(u, dict):
                    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                    fallback = Timings(cached, max(0, (u.get("prompt_tokens") or 0) - cached), 0.0,
                                       u.get("completion_tokens") or 0, 0.0)
                if t := chunk.get("timings"):
                    timings = Timings(t.get("cache_n", 0), t.get("prompt_n", 0), t.get("prompt_ms", 0.0),
                                      t.get("predicted_n", 0), t.get("predicted_ms", 0.0))
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    if s := d.get("reasoning_content"):
                        reasoning.append(s)
                        yield Event("reasoning", s)
                    if s := d.get("content"):
                        content.append(s)
                        yield Event("content", s)
                    for tc in d.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0),
                                                {"id": "", "type": "function",
                                                 "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        f = tc.get("function") or {}
                        if f.get("name"):
                            slot["function"]["name"] += f["name"]
                            yield Event("tool", slot["function"]["name"])
                        if f.get("arguments"):
                            slot["function"]["arguments"] += f["arguments"]

        if fallback is not None and timings == Timings():
            timings = fallback                       # vLLM, LM Studio, Ollama /v1: token counts, no times
        yield Event("done", message=assemble(content, reasoning, calls), timings=timings, finish=finish)


# ================================================================ messages with images
IMAGE_TOKENS = 768                  # rough prompt cost of one image (encoders differ; for estimates only)


def text_of(content: Any) -> str:
    """The text of a message's content, which is a string or (with images) a list of parts."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def images_of(content: Any) -> list[str]:
    """data: URIs of the images in a message's content."""
    if not isinstance(content, list):
        return []
    return [p["image_url"]["url"] for p in content if isinstance(p, dict) and p.get("type") == "image_url"
            and isinstance(p.get("image_url"), dict) and p["image_url"].get("url")]


def without_images(messages: list[dict]) -> list[dict]:
    """The history with images replaced by a short marker (for token counting requests)."""
    out = []
    for m in messages:
        if isinstance(m.get("content"), list):
            n = len(images_of(m["content"]))
            m = {**m, "content": text_of(m["content"]) + "".join(" [image]" for _ in range(n))}
        out.append(m)
    return out


# ================================================================ Ollama (native API)
def ollama_base(url: str) -> str:
    url = url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


async def is_ollama(url: str, headers: dict | None = None) -> bool:
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=1.0), headers=headers) as c:
            r = await c.get(f"{ollama_base(url)}/api/version")
            return r.status_code == 200 and "version" in r.json()
    except (httpx.HTTPError, ValueError):
        return False


def estimate_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    """Ollama has no tokenizer endpoint: ~3.6 characters per token is close for code and English."""
    n = sum(len(text_of(m.get("content"))) + len(str(m.get("reasoning_content") or ""))
            + len(json.dumps(m.get("tool_calls") or [])) + 8 + len(images_of(m.get("content"))) * IMAGE_TOKENS * 4
            for m in messages)
    return int((n + (len(json.dumps(tools)) if tools else 0)) / 3.6)


def to_ollama(messages: list[dict]) -> list[dict]:
    """OpenAI-style history -> Ollama /api/chat messages (tool arguments as objects, tool_name)."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            om: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                om["thinking"] = m["reasoning_content"]
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                try:
                    args = json.loads(f.get("arguments") or "{}")
                except ValueError:
                    args = {}
                calls.append({"function": {"name": f.get("name", ""), "arguments": args if isinstance(args, dict) else {}}})
            if calls:
                om["tool_calls"] = calls
            out.append(om)
        elif role == "tool":
            out.append({"role": "tool", "content": text_of(m.get("content")), "tool_name": m.get("name", "")})
        else:
            om = {"role": role, "content": text_of(m.get("content"))}
            if imgs := images_of(m.get("content")):     # Ollama wants bare base64, no data: prefix
                om["images"] = [u.split(",", 1)[1] if u.startswith("data:") else u for u in imgs]
            out.append(om)
    return out


class OllamaClient:
    """Same interface as LlamaClient, over Ollama's native API, which (unlike its /v1) takes the
    context size per request (options.num_ctx) and reports token counts and times."""

    approx_counts = True

    def __init__(self, url: str, model: str = "", num_ctx: int = 16384, last: str = "",
                 headers: dict | None = None):
        self.url = ollama_base(url)
        self.model, self.num_ctx = model, num_ctx
        self.last = last                    # the model chosen last time (config ollama_last_model)
        self.source = "config" if model else ""   # how the model was picked: config|loaded|last|first|chosen
        self.train = 0                      # the model's trained context (from /api/show)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0), headers=headers)
        self.think_ok = True

    async def info(self) -> ServerInfo:
        si = ServerInfo(backend="ollama")
        try:
            si.build = "ollama " + (await self.http.get(f"{self.url}/api/version")).json().get("version", "?")
            if not self.model:
                ms = await self.models()
                loaded = [m["name"] for m in ms if m["loaded"]]
                names = [m["name"] for m in ms]
                if loaded:
                    self.model, self.source = loaded[0], "loaded"
                elif self.last in names:
                    self.model, self.source = self.last, "last"
                elif names:
                    self.model, self.source = names[0], "first"
            si.model = self.model or "?"
            if self.model:
                show = (await self.http.post(f"{self.url}/api/show", json={"model": self.model})).json()
                si.meta = show.get("model_info") or {}
                d = show.get("details") or {}
                si.ftype, si.model_file = d.get("quantization_level", ""), self.model
                caps = show.get("capabilities") or []
                si.caps = {"tools": "tools" in caps, "thinking": "thinking" in caps}
                si.vision = "vision" in caps
                self.think_ok = "thinking" in caps
                arch = si.meta.get("general.architecture", "")
                train = int(si.meta.get(f"{arch}.context_length", 0) or 0)
                self.train = train
                si.n_ctx = self.ctx
                si.n_params = int(si.meta.get("general.parameter_count", 0) or 0)
            si.slots = 1
        except (httpx.HTTPError, ValueError):
            pass
        return si

    async def models(self) -> list[dict]:
        """Installed models with size and quantization, and whether each is loaded right now.
        Only lists: nothing is loaded by asking."""
        tags = (await self.http.get(f"{self.url}/api/tags")).json().get("models") or []
        ps = {m.get("name") for m in (await self.http.get(f"{self.url}/api/ps")).json().get("models") or []}
        out = []
        for m in tags:
            d = m.get("details") or {}
            out.append({"name": m.get("name", "?"), "size": int(m.get("size") or 0),
                        "quant": d.get("quantization_level", ""), "params": d.get("parameter_size", ""),
                        "loaded": m.get("name") in ps})
        return out

    async def use_model(self, name: str) -> ServerInfo:
        self.model, self.source = name, "chosen"
        return await self.info()

    async def unload(self, name: str) -> None:
        """Free a model's VRAM (keep_alive 0); used when switching away from it."""
        try:
            await self.http.post(f"{self.url}/api/generate", json={"model": name, "keep_alive": 0}, timeout=30)
        except httpx.HTTPError:
            pass

    @property
    def ctx(self) -> int:
        """The context actually requested: num_ctx, but never past what the model was trained for
        (so what Hermeticus shows and plans with is exactly what Ollama allocates)."""
        return min(self.num_ctx, self.train) if self.train else self.num_ctx

    async def count(self, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> int:
        return estimate_tokens(messages, tools)

    def template_kwargs(self, effort: str) -> dict:
        return {}                            # Ollama renders the template itself (see `think` in chat)

    async def slot(self, action: str, filename: str) -> dict | None:
        return None

    async def chat(self, messages: list[dict], tools: list[dict], *, model: str, effort: str,
                   temperature: float | None, max_tokens: int) -> AsyncIterator[Event]:
        body: dict[str, Any] = {"model": model or self.model, "messages": to_ollama(messages), "tools": tools,
                                "stream": True, "keep_alive": "30m",
                                "options": {"num_ctx": self.ctx, "num_predict": max_tokens}}
        if temperature is not None:
            body["options"]["temperature"] = temperature
        if self.think_ok and effort:
            body["think"] = effort not in ("none", "minimal")
        est = estimate_tokens(messages, tools)
        content, reasoning = [], []
        calls: dict[int, dict] = {}
        timings, finish = Timings(), ""
        async with self.http.stream("POST", f"{self.url}/api/chat", json=body) as r:
            if r.status_code != 200:
                raw = (await r.aread()).decode("utf-8", "replace")
                try:
                    text = str(json.loads(raw).get("error", raw))
                except ValueError:
                    text = raw
                if "think" in text.lower() and "think" in body:
                    self.think_ok = False            # model without thinking support: retry once without
                    async for ev in self.chat(messages, tools, model=model, effort="", temperature=temperature,
                                              max_tokens=max_tokens):
                        yield ev
                    return
                raise ServerError(f"HTTP {r.status_code}: {text[:500]}", r.status_code)
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if "error" in obj:
                    raise ServerError(f"HTTP 500: {str(obj['error'])[:500]}", 500,
                                      assemble(content, reasoning, calls))
                msg = obj.get("message") or {}
                if s := msg.get("thinking"):
                    reasoning.append(s)
                    yield Event("reasoning", s)
                if s := msg.get("content"):
                    content.append(s)
                    yield Event("content", s)
                for tc in msg.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    args = f.get("arguments")
                    i = len(calls)
                    calls[i] = {"id": f"call_{i}", "type": "function",
                                "function": {"name": f.get("name", ""),
                                             "arguments": args if isinstance(args, str) else json.dumps(args or {})}}
                    yield Event("tool", f.get("name", ""))
                if obj.get("done"):
                    pn = int(obj.get("prompt_eval_count") or 0)
                    timings = Timings(max(0, est - pn), pn, (obj.get("prompt_eval_duration") or 0) / 1e6,
                                      int(obj.get("eval_count") or 0), (obj.get("eval_duration") or 0) / 1e6)
                    finish = "tool_calls" if calls else ("length" if obj.get("done_reason") == "length" else "stop")
        yield Event("done", message=assemble(content, reasoning, calls), timings=timings, finish=finish)

    async def close(self) -> None:
        await self.http.aclose()
