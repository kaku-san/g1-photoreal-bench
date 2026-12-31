#!/bin/bash
# Compose either the quick three-second previews or full-length 30fps renders.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$1" in
 proof) width=1280; stride=5; suffix=;;
 full) width=1920; stride=2; suffix=-1080p;;
 *) exit 2;;
esac
case "$2" in
  server_rack) src=runs/worldbench/server_rack/bimanual/000; name=server-rack; start=60;;
  warehouse) src=runs/worldbench/warehouse/validation/heuristic; name=warehouse; start=205;;
  cafe) src=runs/worldbench/cafe/smoke/vision/000; name=cafe-v2; start=85;;
  legacy) src=examples/cup; name=legacy-glass; start=85;;
  reel) src=; name=worldbench-flagship;;
  *) exit 2;;
esac
target="gallery/$name$suffix.mp4"
if [[ "$2" == reel ]]; then
  args=(--reel --frames "frames/$1" --leaderboard "${LEADERBOARD:-results/worldbench_leaderboard.csv}")
  count=$((30*60/stride))
else
  args=(--run "$src" --frames "frames/$1/$2")
  if [[ "$1" == proof ]]; then
    args+=(--first "$start" --last "$((start+179))")
    count=36
  else
    count=$(.venv/bin/python -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["time"][::2]))' "$src/trajectories.npz")
  fi
fi
.venv/bin/python -m studio.compose "${args[@]}" --target "$target" --width "$width" --stride "$stride"
got=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "$target")
echo "$target $got"
[[ "$got" == "$width,$((width*9/16)),$((60/stride))/1,$count" ]]
