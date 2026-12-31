#!/bin/bash
# Local, restartable Cycles batch. One machine, one render process.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:$PATH"
blender="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
py=.venv/bin/python
mkdir -p gallery frames
if ! mkdir .cache/full.lock; then echo 'An overnight batch is already active. Check .cache/full.lock.'; exit 1; fi
trap 'rmdir .cache/full.lock' EXIT
for job in cup2 bottle2; do
  dir=frames/production/$job
  "$py" export.py "$("$py" -c "import json;print(json.load(open('runs/$job/results.json'))['kind'])")"
  "$blender" -b --factory-startup -t 6 --python-exit-code 1 -P render.py -- --width 1920 --samples 48 --cams main --out "$dir" --start 0 --end 334 --stride 2 --run "runs/$job"
  "$blender" -b --factory-startup -t 6 --python-exit-code 1 -P render.py -- --width 960 --samples 32 --cams head,wrist --out "$dir" --start 0 --end 334 --stride 2 --run "runs/$job"
  "$py" compose.py --run "runs/$job" --frames "$dir" --width 1920 --stride 2 --last 334 --target "gallery/${job}-1080p.mp4"
  ffmpeg -v error -y -framerate 30 -pattern_type glob -i "$dir/main/*.png" -c:v libx264 -threads 4 -crf 16 -pix_fmt yuv420p -movflags +faststart "gallery/${job}-external-1080p.mp4"
  ffprobe -v error -show_entries stream=width,height,nb_frames "gallery/${job}-1080p.mp4"
done
