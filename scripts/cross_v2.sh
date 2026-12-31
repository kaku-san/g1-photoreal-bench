#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.cache/cross-env/bin/python
"$py" -m worlds.cross_load.report check
pids=()
for robot in booster_k1 unitree_g1 unitree_h1_2 booster_t1; do
  CBWBT_ROBOT=$robot "$py" -m worlds.cross_load.sweep_v2 "$@" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
