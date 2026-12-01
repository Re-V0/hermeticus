#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# A .tar.gz for macOS: unpack it anywhere, run bin/hermeticus.
#
# Usage: macos.sh <version> <payload dir> <output dir>
set -eu
version="$1"; payload=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
cd "$(dirname "$0")/../.."
top=$(mktemp -d); name="hermeticus-$version-macos"
mkdir -p "$top/$name/bin" "$top/$name/lib"
cp -R "$payload" "$top/$name/lib/hermeticus"
cp README.md LICENSE "$top/$name/"
cat > "$top/$name/bin/hermeticus" <<'X'
#!/bin/sh
# Finds a Python 3.11 or newer: the one of macOS itself is too old.
self="$0"
while [ -L "$self" ]; do
    link=$(readlink "$self")
    case "$link" in /*) self="$link" ;; *) self="$(dirname "$self")/$link" ;; esac
done
lib="$(cd "$(dirname "$self")/../lib/hermeticus" && pwd)"
for python in python3 python3.14 python3.13 python3.12 python3.11 \
              /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
        exec "$python" -I -c 'import sys
sys.path.insert(0, sys.argv.pop(1))
sys.argv[0] = "hermeticus"
from hermeticus import main
main()' "$lib" "$@"
    fi
done
echo "hermeticus needs Python 3.11 or newer (for example: brew install python)" >&2
exit 1
X
chmod 755 "$top/$name/bin/hermeticus"
tar -C "$top" -czf "$out/$name.tar.gz" "$name"
