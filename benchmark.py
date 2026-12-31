"""Produce the timing comparison and check each paired start."""

import csv, json
from pathlib import Path
import numpy as np


def benchmark():
    data = []
    for seed in (2, 4, 6):
        ref = None
        for setup in ("original", "gentle", "fixed", "live"):
            block = "clock" if seed == 2 or setup in ("live", "fixed") else "rt"
            path = Path("runs") / f"{block}-{setup}{seed}"
            r = json.loads((path / "results.json").read_text())
            assert r["moving"] and r["seed"] == seed and r["hz"] == 300
            assert abs(r["clock_time"] - 14.6) < 1e-6
            with np.load(path / "trajectories.npz") as t:
                # Compare the full nine-second lead-in and the whole grasp.
                prefix = t["qpos"][:660]
                if ref is None:
                    ref = prefix
                else:
                    np.testing.assert_array_equal(prefix, ref)
            action = r["decisions"]
            if setup == "live":
                assert len(action) == 1 and action[0]["wall_s"] < 9
            data.append(
                dict(
                    seed=seed,
                    setup=setup,
                    run=path,
                    seat_mm=round(r["controller"]["seat"] * 1000),
                    carry_s=r["controller"]["pace"],
                    action_s=round(action[0]["wall_s"], 4) if action else "",
                    wall_s=round(r["wall_time"], 4),
                    max_lag_ms=r["max_lateness_ms"],
                    clean=r["clean_transfer"],
                    verified=r["verified"],
                    lost=r["beads_spilled"],
                    peak_tilt=r["peak_tilt_deg"],
                )
            )
    with open("results/timed.csv", "w") as out:
        w = csv.DictWriter(out, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    benchmark()
