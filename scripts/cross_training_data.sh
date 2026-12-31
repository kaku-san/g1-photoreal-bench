#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pids=()
for robot in booster_k1 unitree_g1 unitree_h1_2; do
  CBWBT_ROBOT=$robot .cache/cross-env/bin/python -m worlds.cross_load.train_stream &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
