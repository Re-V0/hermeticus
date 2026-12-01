# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Escaping text for Textual markup.

textual.markup.escape only handles brackets that look like complete tags, so an unclosed one (text cut
in the middle of `arr[x=`) or an upper-case one (`[A=/]`) still opens a tag, swallows the closing [/]
that follows and raises MarkupError, which used to end the turn."""
from __future__ import annotations


def escape(text: str) -> str:
    """Text that shows exactly as it is inside markup, whatever the model, a tool or a log wrote."""
    out = text.replace("[", "\\[")
    # a trailing backslash would escape the tag that follows: separate them with a zero-width space
    return out + "\u200b" if out.endswith("\\") else out
