#!/usr/bin/env bash
# Build the Arch package from the current working tree:
#   ./packaging/arch/build.sh            -> packaging/arch/hermeticus-<ver>-<rel>-any.pkg.tar.zst
# Then install it yourself:  sudo pacman -U packaging/arch/hermeticus-*.pkg.tar.zst
# Extra makepkg flags are passed through, e.g. --nocheck when python-pytest is not installed.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
ver=$(python3 -c "import tomllib; print(tomllib.load(open('$root/pyproject.toml','rb'))['project']['version'])")
sed -i "s/^pkgver=.*/pkgver=$ver/" "$here/PKGBUILD"

rm -rf "$root/dist"
(cd "$root" && uv build --sdist --out-dir "$root/dist" >/dev/null)
cp "$root/dist/hermeticus-$ver.tar.gz" "$here/"

cd "$here"
# -d: dependencies are checked by pacman at install time (pacman -U pulls python-textual/httpx from extra)
makepkg -f -d --cleanbuild "$@"
command -v namcap >/dev/null && namcap PKGBUILD hermeticus-"$ver"-*-any.pkg.tar.zst || true
ls -1 "$here"/hermeticus-"$ver"-*-any.pkg.tar.zst
