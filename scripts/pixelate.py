"""Turn an ImageMagick `txt:` pixel dump of the logo into pixel art.

    python3 pixelate.py pixels.txt markup          -> Textual half-block markup (stdout)
    python3 pixelate.py pixels.txt svg [--square]  -> pixel-art SVG (stdout)

Both outputs come from the same grid, so the terminal logo and the SVG icon are identical.
"""
from __future__ import annotations

import re
import sys

FEATHER, GOLD, LEATHER = "#e8e4da", "#d4a54a", "#8a6220"


def load(path: str) -> list[list[str | None]]:
    px: dict[tuple[int, int], tuple[int, ...]] = {}
    w = h = 0
    for line in open(path):
        m = re.match(r"(\d+),(\d+): \((\d+),(\d+),(\d+),(\d+)\)", line)
        if m:
            x, y, *rgba = map(int, m.groups())
            px[x, y] = tuple(rgba)
            w, h = max(w, x + 1), max(h, y + 1)
    return [[classify(px.get((x, y), (0, 0, 0, 0))) for x in range(w)] for y in range(h)]


def classify(p: tuple[int, ...]) -> str | None:
    r, g, b, a = p
    if a < 110:
        return None
    if b > 200 and r < 100:          # blue marker drawn on feather outlines -> gap between feathers
        return None
    if b > 120:
        return FEATHER
    if r + g < 300:
        return LEATHER
    return GOLD


def trim(grid: list[list[str | None]]) -> list[list[str | None]]:
    rows = [r for r in grid if any(r)]
    cols = [i for i in range(len(rows[0])) if any(r[i] for r in rows)]
    return [r[cols[0]:cols[-1] + 1] for r in rows]


def markup(grid: list[list[str | None]]) -> str:
    if len(grid) % 2:
        grid = grid + [[None] * len(grid[0])]
    out = []
    for y in range(0, len(grid), 2):
        row = []
        for t, b in zip(grid[y], grid[y + 1]):
            if t is None and b is None:
                row.append(" ")
            elif t == b:
                row.append(f"[{t}]█[/]")
            elif b is None:
                row.append(f"[{t}]▀[/]")
            elif t is None:
                row.append(f"[{b}]▄[/]")
            else:
                row.append(f"[{t} on {b}]▀[/]")
        out.append("".join(row).rstrip())
    return "\n".join(out)


def svg(grid: list[list[str | None]], square: bool = False, scale: int = 10) -> str:
    h, w = len(grid), len(grid[0])
    side = max(w, h) + 2 if square else 0
    ox, oy = ((side - w) // 2, (side - h) // 2) if square else (0, 0)
    vw, vh = (side, side) if square else (w, h)
    rects = []
    for y, row in enumerate(grid):
        x = 0
        while x < w:                  # merge horizontal runs of one color into a single rect
            c = row[x]
            run = 1
            while x + run < w and row[x + run] == c:
                run += 1
            if c:
                rects.append(f'<rect x="{x + ox}" y="{y + oy}" width="{run}" height="1" fill="{c}"/>')
            x += run
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw} {vh}" width="{vw * scale}" '
            f'height="{vh * scale}" shape-rendering="crispEdges">\n'
            f'  <title>Hermeticus: talaria, the winged sandals of Hermes</title>\n  '
            + "\n  ".join(rects) + "\n</svg>\n")


if __name__ == "__main__":
    grid = trim(load(sys.argv[1]))
    print(markup(grid) if sys.argv[2] == "markup" else svg(grid, "--square" in sys.argv), end="")
