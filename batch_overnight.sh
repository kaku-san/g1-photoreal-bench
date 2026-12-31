#!/bin/bash
# Local, restartable Blender Metal batch. The full pass reuses audited poses.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p .cache gallery
lock=.cache/worldbench-full.lock
mkdir "$lock" || { echo "Check for another render before removing $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
.venv/bin/python -m scripts.pack_samples --restore
test -f results/worldbench_leaderboard.csv
test -f assets/pbr/manifest.json
.venv/bin/python export.py coffee
for world in server_rack cafe warehouse; do
  scripts/preview.sh "$world" full
  scripts/assemble.sh full "$world"
done
scripts/assemble.sh full reel
