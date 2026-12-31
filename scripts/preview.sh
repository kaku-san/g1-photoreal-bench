#!/bin/bash
set -euo pipefail
export CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1 CYCLES_METAL_SPECIALIZATION_LEVEL=0
cd "$(dirname "$0")/.."
blender="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
case "$1" in
  server_rack) src=runs/worldbench/server_rack/bimanual/000; start=60;hero=115;;
  warehouse) src=runs/worldbench/warehouse/validation/heuristic; start=205;hero=227;;
  cafe) src=runs/worldbench/cafe/smoke/vision/000; start=85;hero=164;;
  legacy) src=examples/cup; start=85;hero=160;;
  *) exit 2;;
esac
case "${2:-proof}" in
  test) params=(--width 688 --samples 3 --start "$hero" --cams main);;
  still) params=(--width 1280 --samples 32 --start "$hero" --cams "${3:-main}");;
  proof) params=(--width 640 --inset 320 --samples 3 --start "$start" --end "$((start+179))" --stride 5 --cams "${3:-main,head,wrist,left}");;
  full) params=(--width 1920 --inset 960 --samples 32 --start 0 --end 999 --stride 2);;
esac
"$blender" -b --factory-startup -t 4 --python-exit-code 1 -P studio/render.py -- --run "$src" --out "frames/${2:-proof}/$1" "${params[@]}"
