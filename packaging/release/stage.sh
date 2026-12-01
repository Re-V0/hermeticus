#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Lays the payload out as an installed program.
#
# Usage: stage.sh <payload dir> <stage dir> <prefix> <python> [systemd]
set -eu
payload=$(cd "$1" && pwd); stage="$2"; prefix="$3"; python="$4"
cd "$(dirname "$0")/../.."
root="$stage$prefix"
mkdir -p "$root/bin" "$root/lib/hermeticus" "$root/share/applications" "$root/share/doc/hermeticus" \
         "$root/share/icons/hicolor/scalable/apps" "$root/share/pixmaps"
cp -R "$payload/." "$root/lib/hermeticus/"
# -I: libraries and variables of the user's own Python cannot get in the way
cat > "$root/bin/hermeticus" <<X
#!$python -I
import sys
sys.path.insert(0, "$prefix/lib/hermeticus")
from hermeticus import main
main()
X
cp assets/icon.svg "$root/share/icons/hicolor/scalable/apps/hermeticus.svg"
cp assets/logo.svg "$root/share/pixmaps/hermeticus.svg"
cp packaging/hermeticus.desktop "$root/share/applications/hermeticus.desktop"
cp README.md LICENSE "$root/share/doc/hermeticus/"
if [ "${5:-}" = systemd ]; then
    mkdir -p "$root/lib/systemd/user"
    cp "packaging/hermeticus-server@.service" "$root/lib/systemd/user/"
fi
find "$root" -type d -exec chmod 755 {} +
find "$root" -type f -exec chmod 644 {} +
chmod 755 "$root/bin/hermeticus"
