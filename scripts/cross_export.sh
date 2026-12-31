#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f .cache/cross-gmr/assets/unitree_g1/g1_mocap_29dof.xml ]]; then
  git -C .cache/cross-gmr sparse-checkout add assets/unitree_g1
fi
(cd .cache/cbwbt_blog/code_cross && ../../cross-env/bin/python tools/make_robot.py g1_replay ../../cross-gmr/assets/unitree_g1/g1_mocap_29dof.xml --motors motors/unitree_g1.json)
for r in booster_k1 unitree_g1 booster_t1 unitree_h1_2; do
  CBWBT_ROBOT=$r .cache/cross-env/bin/python -m worlds.cross_load.export
done
