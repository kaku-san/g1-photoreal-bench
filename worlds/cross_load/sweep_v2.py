"""Matched starts only. Old and fresh panels stay separate."""

import argparse, json
from types import SimpleNamespace
import mujoco as mj
from .scene import ROBOT, OUT, setup
from .seal_v2 import verify, ROBOTS
from .run_v2 import run
from .stop import EndStop
from . import run as original
from .audit import sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="store_true")
    args = ap.parse_args()
    assert ROBOT in ROBOTS
    verify()
    base = setup()
    if args.net:
        from .neural import run_net
    for start in (300, 600):
        modes = ["rigid_load", "sliding_load"] + (["empty"] if start == 600 else [])
        arms = (
            ["learned"]
            if args.net
            else ["v2"] + (["stock", "residual"] if start == 600 else [])
        )
        for seed in range(start, start + 10):
            for mode in modes:
                for arm in arms:
                    folder = OUT / ("net" if args.net else "v2") / str(start)
                    side = folder / f"{ROBOT}-{seed}-{mode}-{arm}.json"
                    if side.exists():
                        row = json.loads(side.read_text())
                        if row["sha256"] == sha(side.with_suffix(".npz")):
                            continue
                    if arm == "v2":
                        row = run(base, seed, mode, folder)
                    elif arm == "learned":
                        row = run_net(base, seed, mode, folder)
                    else:
                        stop = EndStop()
                        sliding = mode == "sliding_load"
                        original.mj = SimpleNamespace(
                            mj_step=stop.mj_step if sliding else mj.mj_step
                        )
                        row = original.run(base, seed, mode, folder, arm == "residual")
                        row.update(impacts=stop.impacts, travel_mm=stop.peak * 1000)
                    assert row["travel_mm"] <= 70.000001
                    assert row["trajectory"] == side.with_suffix(".npz").name
                    side.write_text(json.dumps(row))
                    print(ROBOT, seed, mode, arm, int(row["pass_strict"]), flush=True)


if __name__ == "__main__":
    main()
