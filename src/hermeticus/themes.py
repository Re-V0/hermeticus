# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Color themes. Built-in Textual themes plus palettes modelled on popular Neovim colorschemes,
a house theme, and user themes from ~/.config/hermeticus/themes/*.toml.

User theme file example (all keys optional except primary):
    name = "my-theme"
    primary = "#7aa2f7"
    secondary = "#bb9af7"
    accent = "#ff9e64"
    background = "#1a1b26"
    surface = "#24283b"
    panel = "#3b4261"
    foreground = "#c0caf5"
    success = "#9ece6a"
    warning = "#e0af68"
    error = "#f7768e"
    dark = true
"""
from __future__ import annotations

import configparser
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from textual.theme import Theme

from .config import CONFIG_PATH


def _t(name: str, bg: str, surface: str, panel: str, fg: str, primary: str, secondary: str, accent: str,
       success: str, warning: str, error: str, dark: bool = True) -> Theme:
    return Theme(name=name, primary=primary, secondary=secondary, accent=accent, foreground=fg,
                 background=bg, surface=surface, panel=panel, success=success, warning=warning,
                 error=error, dark=dark,
                 variables={"block-cursor-background": primary, "block-cursor-foreground": bg,
                            "input-selection-background": f"{primary} 35%",
                            "footer-key-foreground": primary, "border": panel})


THEMES: list[Theme] = [
    # House theme: alchemical gold and quicksilver on deep indigo.
    _t("hermeticus", "#16141f", "#1f1c2c", "#36304a", "#d8d2c2", "#d4a54a", "#9fb4c7", "#d9705a",
       "#93b57f", "#e2c275", "#e0675f"),
    _t("tokyonight-storm", "#24283b", "#292e42", "#3b4261", "#c0caf5", "#7aa2f7", "#bb9af7", "#ff9e64",
       "#9ece6a", "#e0af68", "#f7768e"),
    _t("tokyonight-moon", "#222436", "#2f334d", "#3b4261", "#c8d3f5", "#82aaff", "#c099ff", "#ff966c",
       "#c3e88d", "#ffc777", "#ff757f"),
    _t("kanagawa-wave", "#1f1f28", "#2a2a37", "#363646", "#dcd7ba", "#7e9cd8", "#957fb8", "#ffa066",
       "#98bb6c", "#e6c384", "#ff5d62"),
    _t("kanagawa-dragon", "#181616", "#201d1d", "#393836", "#c5c9c5", "#8ba4b0", "#a292a3", "#b6927b",
       "#87a987", "#c4b28a", "#c4746e"),
    _t("everforest", "#2d353b", "#343f44", "#3d484d", "#d3c6aa", "#a7c080", "#7fbbb3", "#e69875",
       "#a7c080", "#dbbc7f", "#e67e80"),
    _t("gruvbox-material", "#282828", "#32302f", "#45403d", "#d4be98", "#7daea3", "#d3869b", "#e78a4e",
       "#a9b665", "#d8a657", "#ea6962"),
    _t("onedark", "#282c34", "#2c313a", "#3e4452", "#abb2bf", "#61afef", "#c678dd", "#d19a66",
       "#98c379", "#e5c07b", "#e06c75"),
    _t("nightfox", "#192330", "#212e3f", "#29394f", "#cdcecf", "#719cd6", "#9d79d6", "#f4a261",
       "#81b29a", "#dbc074", "#c94f6d"),
    _t("moonfly", "#080808", "#121212", "#262626", "#bdbdbd", "#80a0ff", "#ae81ff", "#e3c78a",
       "#8cc85f", "#e3c78a", "#ff5454"),
    _t("everforest-light", "#fdf6e3", "#f4f0d9", "#e6e2cc", "#5c6a72", "#8da101", "#3a94c5", "#f57d26",
       "#8da101", "#dfa000", "#f85552", dark=False),
]


# ---------------------------------------------------------------- native (desktop palette)
ADWAITA_ACCENTS = {"blue": "#3584e4", "teal": "#2190a4", "green": "#3a944a", "yellow": "#c88800",
                   "orange": "#ed5b00", "red": "#e62d42", "pink": "#d56199", "purple": "#9141ac",
                   "slate": "#6f8396"}


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, round(c))) for c in rgb))


def _rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _lum(h: str) -> float:
    def ch(c: float) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _rgb(h)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _mix(a: str, b: str, t: float) -> str:
    ra, rb = _rgb(a), _rgb(b)
    return _hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


def _readable(color: str, bg: str, ratio: float = 3.5) -> str:
    """Lighten (dark bg) or darken (light bg) a color until it is readable as text on bg."""
    target = "#ffffff" if _lum(bg) < 0.5 else "#000000"
    c = color
    for i in range(1, 21):
        if _contrast(c, bg) >= ratio:
            break
        c = _mix(color, target, i * 0.05)
    return c


def _kde(section: dict[str, configparser.SectionProxy], group: str, key: str) -> str | None:
    sec = section.get(f"Colors:{group}")
    val = sec.get(key) if sec else None
    if not val:
        return None
    parts = [int(p) for p in val.split(",")[:3]]
    return _hex(tuple(parts)) if len(parts) == 3 else None


def _portal(key: str) -> str | None:
    if not shutil.which("gdbus"):
        return None
    try:
        out = subprocess.run(["gdbus", "call", "--session", "--dest", "org.freedesktop.portal.Desktop",
                              "--object-path", "/org/freedesktop/portal/desktop", "--method",
                              "org.freedesktop.portal.Settings.ReadOne", "org.freedesktop.appearance", key],
                             capture_output=True, text=True, timeout=1).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.strip() or None


def _portal_accent() -> str | None:
    out = _portal("accent-color")
    m = re.search(r"\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\)", out or "")
    if not m:
        return None
    vals = [float(x) for x in m.groups()]
    if not all(0 <= v <= 1 for v in vals):
        return None                          # "no accent set" is reported as out-of-range values
    return _hex(tuple(v * 255 for v in vals))


def _gsetting(key: str) -> str:
    if not shutil.which("gsettings"):
        return ""
    try:
        return subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", key], capture_output=True,
                              text=True, timeout=1).stdout.strip().strip("'")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def native_theme() -> Theme:
    """A theme built from the desktop's own palette: KDE (kdeglobals), GNOME (accent + color scheme),
    otherwise the freedesktop portal accent on an Adwaita-like base."""
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    cfg_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    kdeglobals = cfg_home / "kdeglobals"
    pal: dict[str, str | None] = {}
    if ("kde" in desktop or "plasma" in desktop or not desktop) and kdeglobals.is_file():
        cp = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            cp.read(kdeglobals)
            sec = {name: cp[name] for name in cp.sections()}
            pal = {
                "background": _kde(sec, "View", "BackgroundNormal"),
                "surface": _kde(sec, "Window", "BackgroundNormal"),
                "foreground": _kde(sec, "View", "ForegroundNormal"),
                "primary": _kde(sec, "Selection", "BackgroundNormal") or _kde(sec, "View", "DecorationFocus"),
                "secondary": _kde(sec, "View", "ForegroundLink") or _kde(sec, "View", "DecorationHover"),
                "accent": _kde(sec, "View", "DecorationHover"),
                "success": _kde(sec, "View", "ForegroundPositive"),
                "warning": _kde(sec, "View", "ForegroundNeutral"),
                "error": _kde(sec, "View", "ForegroundNegative"),
            }
        except (configparser.Error, ValueError, OSError):
            pal = {}
    from_kde = bool(pal.get("background"))
    if not from_kde:
        scheme = _gsetting("color-scheme")
        portal_scheme = _portal("color-scheme") or ""
        dark = "dark" in scheme or "uint32 1" in portal_scheme or not (scheme or portal_scheme)
        accent = ADWAITA_ACCENTS.get(_gsetting("accent-color"), "#3584e4")
        pal = {"background": "#1e1e1e" if dark else "#ffffff", "surface": "#242424" if dark else "#fafafa",
               "foreground": "#ffffff" if dark else "#1e1e1e", "primary": accent, "secondary": accent,
               "accent": "#e5a50a" if dark else "#c88800",
               "success": "#57e389" if dark else "#26a269", "warning": "#f8e45c" if dark else "#9c6e03",
               "error": "#ff7b63" if dark else "#c01c28"}
    if acc := _portal_accent():
        pal["primary"] = acc
        if not from_kde:
            pal["secondary"] = acc               # GNOME/other: everything follows the system accent
    bg = pal["background"] or "#1e1e1e"
    fg = pal["foreground"] or ("#ffffff" if _lum(bg) < 0.5 else "#1e1e1e")
    surface = pal["surface"] or _mix(bg, fg, 0.05)
    if _contrast(surface, bg) < 1.08:          # many schemes use near-identical backgrounds
        surface = _mix(bg, fg, 0.06)
    primary = pal["primary"] or "#3584e4"
    secondary = pal["secondary"] or primary
    if secondary == primary:
        secondary = _mix(primary, fg, 0.35)
    return Theme(
        name="native", dark=_lum(bg) < 0.5, background=bg, surface=surface, panel=_mix(bg, fg, 0.18),
        foreground=fg, primary=_readable(primary, bg), secondary=_readable(secondary, bg),
        accent=_readable(pal["accent"] or secondary, bg), success=_readable(pal["success"] or "#57e389", bg),
        warning=_readable(pal["warning"] or "#e5a50a", bg), error=_readable(pal["error"] or "#ff7b63", bg),
        variables={"border": _mix(bg, fg, 0.18)})


def user_themes() -> list[Theme]:
    out = []
    folder = CONFIG_PATH.parent / "themes"
    for f in sorted(folder.glob("*.toml")) if folder.is_dir() else []:
        try:
            d = tomllib.loads(f.read_text())
            d.setdefault("name", f.stem)
            keys = {"name", "primary", "secondary", "accent", "foreground", "background", "surface", "panel",
                    "success", "warning", "error", "dark"}
            out.append(Theme(**{k: v for k, v in d.items() if k in keys}))
        except (OSError, ValueError, TypeError):
            continue
    return out


def save_theme_choice(name: str) -> None:
    """Persist `theme = "..."` in config.toml, preserving everything else in the file."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = CONFIG_PATH.read_text().splitlines() if CONFIG_PATH.exists() else []
    line = f'theme = "{name}"'
    for i, l in enumerate(lines):
        if l.strip().startswith("theme") and "=" in l and not l.strip().startswith("theme_"):
            lines[i] = line
            break
    else:
        # top-level keys must come before any [table]
        idx = next((i for i, l in enumerate(lines) if l.strip().startswith("[")), len(lines))
        lines.insert(idx, line)
    CONFIG_PATH.write_text("\n".join(lines) + "\n")


def register(app) -> None:
    for t in [native_theme()] + THEMES + user_themes():
        app.register_theme(t)
