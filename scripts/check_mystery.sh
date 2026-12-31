#!/bin/sh
# Offline check against published records. No simulation or cloud job submission.
set -eu
cd "$(dirname "$0")/.."
py=.venv/bin/python
"$py" -m unittest worlds.mystery.test_mystery
"$py" -m scripts.mystery_results
"$py" -m scripts.packing_results
"$py" -m scripts.interaction_results
"$py" -m scripts.mystery_warning
test "$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 gallery/mystery.mp4)" = "1440,900,15/1,161"
ffmpeg -v error -xerror -nostdin -i gallery/mystery.mp4 -f null -
