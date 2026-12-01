#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# The program with its Python libraries in one directory (all of them are pure Python, so it
# fits every system and Python 3.11+). Distributions ship older libraries than Hermeticus needs.
# Versions and checksums are those of uv.lock. Needs uv and pip.
#
# Usage: payload.sh <output dir>
set -eu
out="$1"
cd "$(dirname "$0")/../.."
req=$(mktemp)
uv export --frozen --no-dev --no-emit-project --quiet -o "$req"
python3 -m pip install --quiet --no-compile --require-hashes --only-binary :all: --target "$out" -r "$req"
python3 -m pip install --quiet --no-compile --no-deps --target "$out" .
rm -rf "${out:?}/bin"
if find "$out" -name '*.so' -o -name '*.pyd' | grep -q .; then
    echo "a compiled library got in: the payload would not be portable" >&2
    exit 1
fi
