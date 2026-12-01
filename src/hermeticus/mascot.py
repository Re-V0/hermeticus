# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The angel: a small pixel-art sprite in the sidebar that reacts to what the agent is doing.
Pure UI: nothing here ever reaches the model's prompt.

The sprite is built from layers (body, wing, halo, eye, props) on a pixel grid and drawn with
half blocks (▀ ▄): one terminal cell holds two vertical pixels. Frames are cached."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from rich.style import Style
from rich.text import Text

W, H = 33, 26                       # pixels; the sprite takes W columns x H/2 rows

PALETTE = {
    "h": "#5e2219", "H": "#8a3a2e",                     # halo
    "W": "#eeeae6", "w": "#b9b5b1", "g": "#7d7a78",     # hair
    "S": "#f2d6cf", "s": "#d6a69e", "E": "#a8322a",     # skin, eye
    "D": "#f4f2f0", "d": "#c8c4c1", "k": "#78746f",     # dress
    "R": "#6e2a22", "r": "#46181a", "q": "#923e30",     # wing
    "C": "#dedcda", "c": "#a09d9b",                     # cloth
    "O": "#3a3434",                                     # outline
    "P": "#efe6d2", "o": "#8a6a4a", "M": "#a3a9b0",     # props: paper, wood, metal
    "Y": "#e8c35a", "T": "#7fb3d5",                     # sparkle, tear
}

BODY = """\
...................
...................
...................
..........OOOO.....
.........OWWWWO....
........OWWWWWWO...
.......OWWWWWWWWO..
.......OWWwSSSWWO..
......OWWwSSSSSwWO.
......OWWSEsSSSwWO.
......OWwSSSSSsWWO.
......OWwwSSSsWWWO.
.....OWWwgOSSOwWWWO
.....OWWwgODDDDdwWO
.....OWWggDDDDDDdWO
.....OWwgDDdDDDDDdO
.....OWwgDdSSSDDDdO
....OWwggDdSSsDDDdO
....OWwgODDdDDDDDdkO
....OwggOkDDDDDDDdkO
...CCOOOSSsOODDDDdkO..
..CCcCCCSSSsOOOOOOOC..
.CcCCCcCCCCCCCCcCCCCcC
CcccCCCccCCcccCCcccCCc
.c..cc.cc..c..cc..c.c.
"""
WING = """\
...............rr.
.............rrqRr
...........rrqqRRr
.........rrqqRRRRr
.......rrqqRRRRRRr
.....rrqqRRRrRRRRr
...rrqqRRRrRRRrRRr
.rrqqRRRrRRRrRRRrr
rqqRRRrRRRrRRRrRr.
rRRRRrRRRrRRRrRRr.
.rRRrRRRrRRRrRRr..
..rRrRRrRRRrRRRr..
...rrRrRRrRRRrRr..
....rRrRrRRrRRr...
.....rrRrRrRRr....
......rRrRrRr.....
.......r.rRr......
..........r.......
"""
HALO = """\
.hHHHHHh.
H.......H
.hHHHHHh.
"""
PROPS = {
    "scroll": "oPPPo\n.PkP.\n.PPP.\n.PkP.\noPPPo",
    "quill": "....W\n...WW\n..WW.\n.Ww..\nk....",
    "hammer": "MMMM\n.oM.\n.o..\n.o..",
    "lens": ".MM.\nM..M\nM..M\n.MM.\n...o\n....o",
    "bang": "Y\nY\nY\n.\nY",
    "dot": "W",
    "spark": ".Y.\nYYY\n.Y.",
    "tear": "T\nT",
}
EYE = (10, 9)

# A small version for terminals without the sidebar (shown next to the spinner): 18x14 px = 18x7 cells.
MINI_W, MINI_H = 18, 14
MINI_BODY = """\
..................
..................
..................
....OOOOO.........
...OWWWWWO........
...OWSSSWO........
..OWSESSWO........
..OWwSSsWWO.......
..OWwODDdWO.......
..OWgDSSDdO.......
..OwgDSsDdO.......
.CCOOOSODDkO......
CcCCCCCCCCCcC.....
.c.cc..cc.c.......
"""
MINI_WING = """\
.......rr
.....rrqR
...rrqRRr
.rrqRRrRr
rqRRrRRr.
.rRrRrRr.
..rRrRr..
...rRr...
....r....
"""
MINI_HALO = ".hHHHh.\nH.....H\n.hHHHh."
MINI_EYE = (5, 6)
EYES = {"open": "E", "closed": "s", "sad": "O"}


@dataclass(frozen=True)
class Frame:
    wing: int = 0                     # vertical offset of the wing (negative = raised)
    halo: int = 0
    eye: str = "open"
    props: tuple[tuple[str, int, int], ...] = field(default_factory=tuple)


def _f(wing: int = 0, halo: int = 0, eye: str = "open", *props: tuple[str, int, int]) -> Frame:
    return Frame(wing, halo, eye, tuple(props))


# pose -> (ticks per frame at ~8 ticks/s, frames). "dance" follows the token stream while busy.
POSES: dict[str, tuple[int, list[Frame]]] = {
    "idle": (8, [_f(), _f(), _f(), _f(0, 1), _f(0, 1), _f(0, 1, "closed")]),
    "read": (6, [_f(0, 0, "open", ("scroll", 0, 14)), _f(0, 1, "open", ("scroll", 0, 14)),
                 _f(0, 1, "closed", ("scroll", 0, 14))]),
    "think": (5, [_f(0, 0, "open", ("dot", 5, 6)),
                  _f(0, 0, "open", ("dot", 5, 6), ("dot", 3, 4)),
                  _f(0, 1, "open", ("dot", 5, 6), ("dot", 3, 4), ("dot", 1, 2)),
                  _f(0, 1, "closed")]),
    "dance": (2, [_f(), _f(-2, 1), _f(-3, 1), _f(-2, 0)]),
    "hammer": (3, [_f(0, 0, "open", ("hammer", 0, 11)), _f(-1, 1, "closed", ("hammer", 0, 14))]),
    "search": (5, [_f(0, 0, "open", ("lens", 0, 12)), _f(0, 1, "open", ("lens", 1, 13))]),
    "quill": (4, [_f(0, 0, "open", ("quill", 0, 13)), _f(0, 1, "open", ("quill", 1, 14))]),
    "wave": (5, [_f(0, 0, "open", ("bang", 3, 3)), _f(-2, 1, "open", ("bang", 3, 3))]),
    "cheer": (3, [_f(-2, 1, "closed", ("spark", 1, 3), ("spark", 19, 0)),
                  _f(-3, 0, "closed", ("spark", 2, 8), ("spark", 0, 1))]),
    "sad": (6, [_f(1, 0, "sad", ("tear", 10, 10)), _f(1, 0, "sad", ("tear", 10, 11))]),
}


def pose_for(phase: str) -> str:
    """Map the agent's phase (see HermeticusApp.phase) to a pose."""
    if " · " in phase:                          # "bench 2/3 · writing", "loading model · <log line>"
        head, tail = phase.split(" · ", 1)
        phase = tail if head.startswith("bench") else head
    if phase == "writing":
        return "dance"
    if phase == "thinking":
        return "think"
    if phase == "waiting for you":
        return "wave"
    if phase.startswith("running "):
        tool = phase.removeprefix("running ")
        return {"bash": "hammer", "edit": "quill", "write": "quill", "todo": "quill",
                "ask": "wave"}.get(tool, "search")
    if phase in POSES:
        return phase
    return "read" if phase else "idle"


def speed(pose: str) -> int:
    return POSES.get(pose, POSES["idle"])[0]


def _layer(art: str) -> list[str]:
    return art.strip("\n").split("\n")


def grid(pose: str, n: int, mini: bool = False) -> list[str]:
    """The frame as rows of palette keys ('.' = transparent)."""
    frames = POSES.get(pose, POSES["idle"])[1]
    fr = frames[n % len(frames)]
    w, h = (MINI_W, MINI_H) if mini else (W, H)
    out = [["."] * w for _ in range(h)]

    def put(rows: list[str], ox: int, oy: int, under: bool = False) -> None:
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch != "." and 0 <= oy + y < h and 0 <= ox + x < w:
                    if not (under and out[oy + y][ox + x] != "."):
                        out[oy + y][ox + x] = ch

    if mini:                       # same poses, smaller: wing and halo move, the eye blinks, no props
        put(_layer(MINI_BODY), 0, 0)
        put(_layer(MINI_WING), 9, 3 + max(-2, fr.wing), under=True)
        put(_layer(MINI_HALO), 3, min(1, fr.halo))
        out[MINI_EYE[1]][MINI_EYE[0]] = EYES.get(fr.eye, "E")
        if any(name == "tear" for name, _, _ in fr.props):
            out[MINI_EYE[1] + 1][MINI_EYE[0]] = "T"
        return ["".join(r) for r in out]
    put(_layer(BODY), 0, 0)
    put(_layer(WING), 15, 3 + fr.wing, under=True)          # behind the body
    put(_layer(HALO), 8, fr.halo)
    out[EYE[1]][EYE[0]] = EYES.get(fr.eye, "E")
    for name, x, y in fr.props:
        put(_layer(PROPS[name]), x, y)
    return ["".join(r) for r in out]


@lru_cache(maxsize=256)
def frame(pose: str, n: int, mini: bool = False) -> Text:
    """Half-block rendering: the top pixel is the foreground of ▀, the bottom one its background."""
    frames = POSES.get(pose, POSES["idle"])[1]
    g = grid(pose, n % len(frames), mini)
    h = MINI_H if mini else H
    text = Text(no_wrap=True, overflow="crop")
    for y in range(0, h, 2):
        for top, bot in zip(g[y], g[y + 1]):
            t, b = PALETTE.get(top), PALETTE.get(bot)
            if t and b:
                text.append("▀", Style(color=t, bgcolor=b))
            elif t:
                text.append("▀", Style(color=t))
            elif b:
                text.append("▄", Style(color=b))
            else:
                text.append(" ")
        if y + 2 < h:
            text.append("\n")
    return text
