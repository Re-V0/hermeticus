#!/bin/sh
# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# One .rpm for Fedora. Needs rpmbuild.
#
# Usage: rpm.sh <version> <payload dir> <output dir>
set -eu
version="$1"; payload="$2"; mkdir -p "$3"; out=$(cd "$3" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
top=$(mktemp -d)
sh "$here/stage.sh" "$payload" "$top/stage" /usr /usr/bin/python3 systemd
mkdir -p "$top/stage/usr/share/licenses/hermeticus"
mv "$top/stage/usr/share/doc/hermeticus/LICENSE" "$top/stage/usr/share/licenses/hermeticus/LICENSE"
cat > "$top/hermeticus.spec" <<X
Name: hermeticus
Version: $version
Release: 1
Summary: Lightweight terminal coding agent for local models
License: MPL-2.0
URL: https://github.com/Re-V0/hermeticus
BuildArch: noarch
AutoReqProv: no
Requires: python3 >= 3.11, bubblewrap
Recommends: ripgrep
%global __os_install_post %{nil}
%description
Works with llama.cpp and Ollama. The agent is confined to its project
directory; its shell runs in bubblewrap.
%install
mkdir -p %{buildroot}
cp -a $top/stage/. %{buildroot}/
%post
python3 -m compileall -q /usr/lib/hermeticus >/dev/null || :
%preun
find /usr/lib/hermeticus -type d -name __pycache__ -prune -exec rm -rf {} + || :
%files
/usr/bin/hermeticus
/usr/lib/hermeticus
/usr/lib/systemd/user/hermeticus-server@.service
/usr/share/applications/hermeticus.desktop
/usr/share/icons/hicolor/scalable/apps/hermeticus.svg
/usr/share/pixmaps/hermeticus.svg
/usr/share/doc/hermeticus
/usr/share/licenses/hermeticus
X
rpmbuild -bb --define "_topdir $top/rpm" --define "_rpmdir $top/out" "$top/hermeticus.spec"
mv "$top"/out/noarch/hermeticus-*.noarch.rpm "$out/"
