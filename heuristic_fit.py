"""Infer a small downward offset from training runs immediately before grip loss."""

import json
from pathlib import Path
import numpy as np
from scene import model, Z

ROOT = Path(__file__).resolve().parent


def last_held_height(path, item):
    with np.load(path / "trajectories.npz", allow_pickle=False) as traj:
        held = traj["digits"] > 0
        placing = traj["phase"] == "Place"
        edges = np.flatnonzero(placing[:-1] & held[:-1] & ~held[1:])
        if len(edges) == 0:
            return None
        return round(float((traj["xpos"][edges[0], item, 2] - Z) * 1000), 3)


def fit():
    m = model("coffee")
    gaps = {}
    for i in range(1, 9):
        path = ROOT / "runs" / "heuristic" / "original" / f"{i:02d}"
        result = json.loads((path / "results.json").read_text())
        assert result["seed"] == i and result["controller"]["seat"] == 0
        gaps[i] = last_held_height(path, m.body("item").id)
    # Cover the largest gap observed at 60 Hz, plus 2 mm of tracking margin.
    # Cap at 12 mm to bound controller overshoot. No object positions are edited.
    mm = int(
        np.clip(np.ceil(max(v for v in gaps.values() if v is not None)) + 2, 0, 12)
    )
    report = {"last_held_base_height_mm": gaps, "extra_offset_mm": mm}
    (ROOT / "heuristic-results" / "fit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    fit()
