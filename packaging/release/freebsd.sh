#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# A FreeBSD package (.pkg). Runs on FreeBSD: a package belongs to one major version.
#
# Usage: freebsd.sh <version> <payload dir> <output dir>
set -eu
version="$1"; payload="$2"; out="$3"
here=$(cd "$(dirname "$0")" && pwd)
stage=$(mktemp -d)
sh "$here/stage.sh" "$payload" "$stage" /usr/local /usr/local/bin/python3
manifest=$(mktemp); plist=$(mktemp)
python_version=$(pkg query '%v' python3)
cat > "$manifest" <<X
name: hermeticus
version: "$version"
origin: devel/hermeticus
comment: "Lightweight terminal coding agent for local models"
desc: "Works with llama.cpp and Ollama. Without bubblewrap, which is for Linux, the agent has no shell; its file tools stay in the project directory."
maintainer: "bird_of_hermes77@disroot.org"
www: "https://github.com/Re-V0/hermeticus"
prefix: "/usr/local"
licenselogic: single
licenses: [MPL20]
categories: [devel]
deps: {
  python3: { origin: "lang/python3", version: "$python_version" }
}
X
(cd "$stage" && find . -type f -o -type l) | sed 's|^\./|/|' | sort > "$plist"
mkdir -p "$out"
pkg create -M "$manifest" -p "$plist" -r "$stage" -o "$out"
