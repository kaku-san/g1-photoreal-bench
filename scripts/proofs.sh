#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for w in server_rack cafe warehouse legacy; do
 ./scripts/preview.sh "$w" proof
done
for w in server_rack cafe warehouse; do
 ./scripts/preview.sh "$w" still
done
./scripts/preview.sh legacy still main,head,wrist
