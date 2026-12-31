#!/bin/bash
# Local release gate. Requires ./setup.sh and ffprobe. Never launches a GPU job.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
"$py" -m scripts.verify_release
"$py" -m scripts.replay_pixels
CAFE_EVIDENCE=showcase/cafe WAREHOUSE_TRIAL=showcase/warehouse \
 "$py" -m unittest worlds.cafe.test_audit worlds.warehouse.tests.test_contract
"$py" -m worlds.server_rack.check showcase/server_rack
for film in cafe-v2 warehouse server-rack legacy-glass worldbench-flagship; do
  frames=36
  if [[ $film == worldbench-flagship ]]; then frames=360; fi
  actual=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "gallery/$film.mp4")
  echo "$film $actual"
  [[ "$actual" == "1280,720,12/1,$frames" ]]
done
