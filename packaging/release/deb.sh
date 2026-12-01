#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# One .deb for Debian and Ubuntu. Needs dpkg-deb.
#
# Usage: deb.sh <version> <payload dir> <output dir>
set -eu
version="$1"; payload="$2"; out="$3"
here=$(cd "$(dirname "$0")" && pwd)
stage=$(mktemp -d)
sh "$here/stage.sh" "$payload" "$stage" /usr /usr/bin/python3 systemd
mv "$stage/usr/share/doc/hermeticus/LICENSE" "$stage/usr/share/doc/hermeticus/copyright"
mkdir "$stage/DEBIAN"
chmod 755 "$stage" "$stage/DEBIAN"
cat > "$stage/DEBIAN/control" <<X
Package: hermeticus
Version: $version
Section: devel
Priority: optional
Architecture: all
Maintainer: re-v0 <bird_of_hermes77@disroot.org>
Installed-Size: $(du -sk "$stage/usr" | cut -f1)
Depends: python3 (>= 3.11), bubblewrap
Recommends: ripgrep
Suggests: wl-clipboard, xclip
Homepage: https://github.com/Re-V0/hermeticus
Description: Lightweight terminal coding agent for local models
 Works with llama.cpp and Ollama. The agent is confined to its project
 directory; its shell runs in bubblewrap.
X
# The libraries are compiled for whatever Python the system has; without that every start is slow.
cat > "$stage/DEBIAN/postinst" <<'X'
#!/bin/sh
set -e
[ "$1" != configure ] || python3 -m compileall -q /usr/lib/hermeticus >/dev/null || true
X
cat > "$stage/DEBIAN/prerm" <<'X'
#!/bin/sh
set -e
find /usr/lib/hermeticus -type d -name __pycache__ -prune -exec rm -rf {} +
X
chmod 755 "$stage/DEBIAN/postinst" "$stage/DEBIAN/prerm"
mkdir -p "$out"
dpkg-deb --root-owner-group --build "$stage" "$out/hermeticus_${version}_all.deb"
