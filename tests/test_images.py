# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Images in messages: detection of vision, attachments, the no-vision guard, Ollama, counting."""
import asyncio
import base64

import mock_ollama
import mock_server
import pytest

from hermeticus.config import Config
from hermeticus.llm import LlamaClient, to_ollama, without_images

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


async def until(pilot, cond, t=8.0):
    for _ in range(int(t / 0.1)):
        if cond():
            return True
        await pilot.pause(0.1)
    return False


async def send(app, pilot, text, wait=0.3):
    p = app.query_one("#prompt")
    p.load_text(text)
    p.move_cursor(p.document.end)
    await pilot.pause(0.1)
    await pilot.press("enter")
    await pilot.pause(wait)


def infos(app) -> str:
    return " ".join(str(w.render()) for w in app.query(".info"))


def last_user(req):
    return next(m for m in reversed(req["messages"]) if m["role"] == "user")["content"]


def run_app(ws, url, test, **cfg):
    from hermeticus.tui import HermeticusApp

    async def main():
        app = HermeticusApp(Config(url=url, workdir=str(ws), **cfg))
        async with app.run_test(size=(150, 44)) as pilot:
            await pilot.pause(0.5)
            await test(app, pilot)
    asyncio.run(main())


def test_images_go_to_a_vision_server(ws, server, tmp_path):
    mock_server.STATE["vision"] = True
    (ws / "shot.png").write_bytes(PNG)
    outside = tmp_path / "Pictures" / "my photo.jpg"
    outside.parent.mkdir()
    outside.write_bytes(JPG)

    async def t(app, pilot):
        assert app.agent.server.vision is True
        await send(app, pilot, f"compare @shot.png with '{outside}'")
        assert await until(pilot, lambda: not app.busy and len(mock_server.STATE["requests"]) >= 1)
        content = last_user(mock_server.STATE["requests"][-1])
        urls = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
        assert urls[0] == "data:image/png;base64," + base64.b64encode(PNG).decode()
        assert urls[1].startswith("data:image/jpeg;base64,")
        assert content[0]["type"] == "text" and "compare" in content[0]["text"]
        assert app.agent.messages[-1]["content"].strip() == "I see 2 image(s)."
        assert app.agent.title.startswith("compare @shot.png")
        saved = app.agent.save().read_text()
        assert "image_url" in saved                                   # sessions keep their images
        await send(app, pilot, "/resume")                             # replay shows a marker, no base64
    run_app(ws, server, t)


def test_no_vision_keeps_the_message_and_says_why(ws, server):
    (ws / "shot.png").write_bytes(PNG)

    async def t(app, pilot):
        assert app.agent.server.vision is False
        await send(app, pilot, "what is in @shot.png please")
        assert await until(pilot, lambda: "not sent" in infos(app))
        assert "--mmproj" in infos(app)
        assert app.query_one("#prompt").text == "what is in @shot.png please"
        assert mock_server.STATE["requests"] == []
    run_app(ws, server, t)


def test_image_command_from_clipboard_and_path(ws, server, monkeypatch):
    import hermeticus.tui as tui
    mock_server.STATE["vision"] = True
    monkeypatch.setattr(tui, "clipboard_image", lambda: PNG)
    (ws / "b.webp").write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 32)
    (ws / "fake.png").write_text("not an image")

    async def t(app, pilot):
        await send(app, pilot, "/image")
        await send(app, pilot, "/image b.webp")
        assert len(app.pending_images) == 2
        assert "2 images attached" in str(app.query_one("#hint-l").render())
        await send(app, pilot, "/image fake.png")
        assert "image not attached" in infos(app) and len(app.pending_images) == 2
        await send(app, pilot, "what are these")
        assert await until(pilot, lambda: not app.busy and mock_server.STATE["requests"])
        content = last_user(mock_server.STATE["requests"][-1])
        assert [p["image_url"]["url"][:15] for p in content if p["type"] == "image_url"] == \
            ["data:image/png;", "data:image/webp"]
        assert app.pending_images == []
    run_app(ws, server, t)


def test_counting_and_pruning_never_carry_base64(ws, server):
    big = "data:image/png;base64," + "A" * 50000
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": big}}]}]
    assert without_images(msgs)[1]["content"] == "hi [image]"
    client = LlamaClient(server)
    seen = []
    real_post = client.http.post

    async def spy(url, json=None, **kw):
        seen.append(json)
        return await real_post(url, json=json, **kw)
    client.http.post = spy
    asyncio.run(client.count(msgs))
    assert "AAAA" not in str(seen[0])
    from hermeticus.agent import Agent

    class UI:
        def __getattr__(self, name):
            return lambda *a: None
    a = Agent(Config(url=server, workdir=str(ws)), UI())
    a.messages += msgs[1:] + [{"role": "assistant", "content": "ok"}] * 8
    assert a.prune() and a.messages[1]["content"] == "hi\n[1 image removed to save context]"


def test_ollama_gets_bare_base64_images(ws):
    s = mock_ollama.start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    mock_ollama.STATE["vision"] = True
    try:
        assert to_ollama([{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]) == \
            [{"role": "user", "content": "look", "images": ["QUJD"]}]
        (ws / "shot.png").write_bytes(PNG)

        async def t(app, pilot):
            assert await until(pilot, lambda: app.agent.server.vision is True)
            await send(app, pilot, "look at @shot.png now")
            assert await until(pilot, lambda: not app.busy and mock_ollama.STATE["requests"])
            user = next(m for m in mock_ollama.STATE["requests"][0]["messages"] if m["role"] == "user")
            assert user["images"] == [base64.b64encode(PNG).decode()] and user["content"].startswith("look")
        run_app(ws, url, t)
    finally:
        s.shutdown()
