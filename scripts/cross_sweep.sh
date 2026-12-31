#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.cache/cross-env/bin/python
case "$1" in
 baseline) params=(results/cross_load/baseline 0 10) ;;
 paired) "$py" -m worlds.cross_load.report check
    params=(results/cross_load/paired 300 10 --arms stock,residual --modes rigid_load,sliding_load) ;;
 *) exit 2 ;;
esac
pids=()
for r in booster_k1 unitree_g1 unitree_h1_2; do
  CBWBT_ROBOT=$r "$py" -m worlds.cross_load.run "${params[@]}" &
  pids+=("$!")
done
if [[ $1 == paired ]]; then
  CBWBT_ROBOT=booster_t1 "$py" -m worlds.cross_load.run results/cross_load/paired 300 10 --arms stock,residual &
  pids+=("$!")
fi
for p in "${pids[@]}"; do wait "$p"; done
"$py" -m worlds.cross_load.report "$1"
