#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pids=()
for robot in booster_k1 unitree_g1 unitree_h1_2 booster_t1; do
  CBWBT_ROBOT=$robot nice -n 12 .cache/cross-env/bin/python -m scripts.round_carry &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
