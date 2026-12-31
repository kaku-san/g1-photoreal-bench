#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache
fetch(){
  local dir="$1" repo="$2" commit="$3"
  shift 3
  if [[ ! -d "$dir/.git" ]]; then
    git init "$dir"
    git -C "$dir" remote add origin "$repo"
    git -C "$dir" sparse-checkout set "$@"
    git -C "$dir" fetch --depth=1 --filter=blob:none origin "$commit"
    git -C "$dir" checkout --detach "$commit"
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$commit"
}
fetch .cache/cbwbt_blog https://github.com/fxxie2/cbwbt_blog 064905b23bf6bed5b646fec45d0df22d769df7ab code_cross
fetch .cache/cross-gmr https://github.com/YanjieZe/GMR.git 25f56db79ac411258b377b6d4ccba0c8ff3372ac assets/booster_k1 assets/booster_t1 assets/unitree_h1_2
if [[ ! -x .cache/cross-env/bin/python ]]; then uv venv --python 3.12 .cache/cross-env; fi
uv pip install --python .cache/cross-env/bin/python mujoco==3.11.0 numpy==2.6.0 scipy==1.18.1 pillow==13.0.0
(cd .cache/cbwbt_blog/code_cross && ../../cross-env/bin/python tools/make_all.py ../../cross-gmr/assets)
for name in booster_k1 unitree_g1 unitree_h1_2 booster_t1; do
  CBWBT_ROBOT="$name" .cache/cross-env/bin/python scripts/cross_compile.py
done
