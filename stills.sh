#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
blender="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
mkdir -p gallery
"$blender" -b --factory-startup -t 6 --python-exit-code 1 -P render.py -- --width 1440 --samples 18 --out frames/stills --start 160 --run runs/cup2
for view in main wrist head; do cp "frames/stills/$view/0160.png" "gallery/$view.png"; done
.venv/bin/python compose.py --first 160 --frames frames/stills --width 1920 --still --target gallery/cameras.png
