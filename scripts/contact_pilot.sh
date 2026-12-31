#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export WORLD_BENCH_MAIL=.cache/contact WORLD_BENCH_CONTACT=1
mkdir -p "$WORLD_BENCH_MAIL"
trap 'touch "$WORLD_BENCH_MAIL/stop"' EXIT
for w in cafe warehouse server_rack; do
  .venv/bin/python -m scripts.live "$w" --count "${1:-3}" --group contact --mail "$WORLD_BENCH_MAIL"
done
