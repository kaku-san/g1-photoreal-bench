"""Paired runs, same seed, 9 seconds of observation for all conditions."""

from record import run
from pathlib import Path
from heuristic import controller

if __name__ == "__main__":
    for seed in (2, 4, 6):
        for name in ("original", "gentle"):
            out = Path("runs") / ("rt-" + name + str(seed))
            if not (out / "results.json").exists():
                run(out, seed=seed, wait=9, cfg=controller(name), realtime=True, hz=300)
