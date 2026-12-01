#!/usr/bin/env bash
# Regenerate all logo assets from assets/logo-source.svg (needs rsvg-convert and ImageMagick):
#   assets/logo.svg            pixel-art logo (README)
#   assets/icon.svg            square pixel-art icon (desktop entry, hicolor)
#   src/hermeticus/logo.py     the same pixels as half-block Textual markup (welcome screen)
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# feather outlines become a marker color, then gaps, so the feathers stay separate at low resolution
sed 's/stroke="#8ea3b8" stroke-width="3"/stroke="#0000ff" stroke-width="6"/' assets/logo-source.svg > "$tmp/t.svg"
rsvg-convert -w 380 "$tmp/t.svg" | magick - -sample 38x24! -depth 8 txt:- > "$tmp/px.txt"
python3 scripts/pixelate.py "$tmp/px.txt" svg > assets/logo.svg
python3 scripts/pixelate.py "$tmp/px.txt" svg --square > assets/icon.svg
art=$(python3 scripts/pixelate.py "$tmp/px.txt" markup)
cat > src/hermeticus/logo.py <<EOF
"""Hermeticus logo: talaria, the winged sandals of Hermes, as half-block Textual markup.

Generated from assets/logo-source.svg by scripts/make_logo.sh; edit the source SVG, not this file.
"""

LOGO = """\\
$art
"""
EOF
echo "logo assets regenerated"
