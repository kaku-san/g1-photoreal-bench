"""Test the frozen walking policy on ten more simultaneous five-robot starts."""

import csv
from pathlib import Path

import numpy as np

from .walk import run
from .walk_audit import audit


def repeats():
    rows = []
    for seed in range(910, 920):
        path = Path("runs/kirana/walk-tests") / str(seed)
        run(path, seed=seed)
        result = audit(path)
        with np.load(path / "trajectories.npz") as record:
            init = record["qpos"][0].reshape(5, -1)
            for i, r in enumerate(result):
                rows.append(
                    {
                        "seed": seed,
                        "start_x": init[i, 0],
                        "start_y": init[i, 1],
                        "yaw_degrees": np.degrees(
                            2 * np.arctan2(init[i, 6], init[i, 3])
                        ),
                        **r,
                    }
                )
    with Path("results/kirana/walk/starts.csv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(sum(r["passed"] for r in rows), "of", len(rows), "passed")


if __name__ == "__main__":
    repeats()
