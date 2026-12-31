#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.cache/cross-env/bin:$PATH" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out="$PWD/.cache/cross-check"
mkdir -p "$out"
for r in booster_k1 unitree_g1 unitree_h1_2 booster_t1; do
  export CBWBT_ROBOT="$r"
  python scripts/cross_compile.py
  (
    cd .cache/cbwbt_blog/code_cross
    python tools/make_example.py "$r"
    echo "$r.npz" > "$out/$r.txt"
    python -m cbwbt.evaluate controller --clips "$out/$r.txt" --root examples --seeds 1 --workers 1 --conditions official --preview 50 --out "$out/$r.json"
  )
done
