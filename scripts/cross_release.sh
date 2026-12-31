#!/bin/bash
# Export both chapters directly from the same composited PNGs as the combined reel.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=frames/cross-bounded/composed
validate() {
  local clip="$1" frames="$2" details
  details="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "$clip")"
  test "$details" = "1920,1080,30/1,$frames"
  ffmpeg -nostdin -v error -xerror -i "$clip" -f null -
  echo "Decoded $clip $details"
}
case "${1:-all}" in
  lineup) shots=(lineup); .venv/bin/python -m studio.cross_hud --film --shot lineup ;;
  all) shots=(lineup compare); validate gallery/cross-load.mp4 384 ;;
  *) exit 2 ;;
esac
for shot in "${shots[@]}"; do
  if [[ "$shot" == lineup ]]; then first=0; else first=192; fi
  clip="gallery/cross-load-$shot.mp4"
  if [[ ! -f "$clip" || gallery/cross-load.mp4 -nt "$clip" ]]; then
    ffmpeg -nostdin -y -v error -framerate 30 -start_number "$first" -i "$dir/%04d.png" -frames:v 192 -c:v libx264 -threads 4 -crf 16 -preset medium -pix_fmt yuv420p -movflags +faststart "$clip.partial.mp4"
    validate "$clip.partial.mp4" 192
    mv "$clip.partial.mp4" "$clip"
  else
    validate "$clip" 192
  fi
done
[[ "${1:-all}" == all ]] || exit 0
shasum -a 256 gallery/cross-load{,-lineup,-compare}.mp4 > results/cross_load/films.sha256
