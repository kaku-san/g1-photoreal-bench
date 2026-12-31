#!/bin/bash
# Local, resumable 16-sample Cycles Metal replay of the bounded-rail trials.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-film}" in
  --stills) mode=stills ;;
  --smoke) mode=smoke ;;
  film) mode=film ;;
  *) echo 'Use --stills, --smoke, or no arguments for the film.' >&2; exit 2 ;;
esac
if [[ -z "${CROSS_AWAKE:-}" && -x /usr/bin/caffeinate ]]; then
  exec env CROSS_AWAKE=1 /usr/bin/caffeinate -i /bin/bash ./batch_cross_load.sh "$@"
fi
blender="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
test -x "$blender" && test -f assets/pbr/bay_hdri.hdr && test -x .venv/bin/python || {
  echo 'Missing local tools or PBR files. See results/cross_load/README.md.' >&2; exit 1;
}
dir=frames/cross-bounded
mkdir -p "$dir" gallery
if ! mkdir "$dir/lock" 2>/dev/null; then
  echo "Active batch or stale lock. Check $dir/lock/pid before resuming." >&2; exit 1
fi
echo $$ > "$dir/lock/pid"
trap 'unlink "$dir/lock/pid"; rmdir "$dir/lock"' EXIT
scripts/cross_export.sh
for shot in lineup compare; do
  if [[ "$shot" == lineup ]]; then first=77; else first=88; fi
  case "$mode" in
    film) first=0; end=192 ;;
    smoke) end=$((first+2)) ;;
    stills) end=$((first+1)) ;;
  esac
  "$blender" -b --factory-startup -t 6 --python-exit-code 1 -P studio/cross_render.py -- "$shot" --width 1920 --samples 16 --start "$first" --end "$end" --out "$dir"
done
if [[ "$mode" == stills ]]; then
  .venv/bin/python -m studio.cross_hud
  exit 0
fi
if [[ "$mode" == film ]]; then
  .venv/bin/python -m studio.cross_hud --film
  source_dir="$dir/composed"
  target=gallery/cross-load.mp4
  count=384
else
  .venv/bin/python -m studio.cross_hud --smoke
  source_dir="$dir/smoke"
  target="$dir/test.mp4"
  count=4
fi
partial="${target%.mp4}.partial.mp4"
ffmpeg -v error -y -framerate 30 -start_number 0 -i "$source_dir/%04d.png" -frames:v "$count" -c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p -movflags +faststart "$partial"
actual=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "$partial")
[[ "$actual" == "1920,1080,30/1,$count" ]] || { echo "Unexpected film properties $actual" >&2; exit 1; }
ffmpeg -v error -xerror -i "$partial" -f null -
mv "$partial" "$target"
echo "Validated $target ($actual)"
