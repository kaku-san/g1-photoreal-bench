"""Paired analysis for the packing intervention only."""

import csv
import json
import sys

import numpy as np

from core.record import dump, sha
from scripts.mystery_packing import DAMPING, SEEDS
from scripts.mystery_results import OUT, paired
from worlds.mystery.scene import sample


def analyze():
    with (OUT / "packing.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(SEEDS)
    pairs = list(zip(rows[::2], rows[1::2]))
    for seed, (a, b) in zip(SEEDS, pairs):
        spec = sample(seed)
        for key in ("state0", "driver", "mass_kg", "kind", "seed"):
            assert a[key] == b[key]
        assert int(a["seed"]) == seed and a["kind"] == spec["kind"]
        assert a["driver"] == sha("scripts/mystery_packing.py")
        assert a["condition"] == "original" and b["condition"] == "damped"
        assert abs(float(a["damper_Ns_per_m"]) - spec["damping"]) < 1e-12
        assert float(b["damper_Ns_per_m"]) == DAMPING
        assert a["sha256"] != b["sha256"]

    def clean(r):
        return int(r["clean"] == "True")

    diff = np.array([clean(b) - clean(a) for a, b in pairs])
    draws = (
        np.random.default_rng(7902).integers(30, size=(10000, 30, 3)) * 3 + np.arange(3)
    ).reshape(10000, 90)
    result = paired(diff, draws)
    for cond in ("original", "damped"):
        group = [r for r in rows if r["condition"] == cond]
        travel = [float(r["load_travel_mm"]) for r in group]
        result[cond] = {
            "clean": sum(map(clean, group)),
            "median_range_mm": float(np.median(travel)),
            "max_range_mm": max(travel),
            "gaps": sum(int(r["unsupported_steps"]) > 0 for r in group),
            "by_kind": {
                k: sum(clean(r) for r in group if r["kind"] == k)
                for k in ("sliding", "soft_fill", "combination")
            },
        }
    return result


if __name__ == "__main__":
    result = analyze()
    if "--write" in sys.argv:
        dump(OUT / "packing.json", result)
    else:
        assert result == json.loads((OUT / "packing.json").read_text())
    print(result)
