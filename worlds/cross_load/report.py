"""Verify complete local trial manifests before producing public tables."""

import csv
import json
import sys
from pathlib import Path

from .audit import sha

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OUT = BASE / "results/cross_load"
DEV = ["booster_k1", "unitree_g1", "unitree_h1_2"]
HELD = "booster_t1"
MODES = ["empty", "rigid_load", "sliding_load"]


def collect(stage):
    folder = OUT / stage
    rows = []
    for f in sorted(folder.glob("*.json")):
        row = json.loads(f.read_text())
        path = folder / row["trajectory"]
        assert path == f.with_suffix(".npz") and sha(path) == row["sha256"]
        row["trajectory"] = str(path.relative_to(OUT))
        rows.append(row)
    expected = {
        (r, s, c, a)
        for r in DEV + ([HELD] if stage == "paired" else [])
        for s in (range(10) if stage == "baseline" else range(300, 310))
        for c in (MODES if stage == "baseline" or r == HELD else MODES[1:])
        for a in (["stock"] if stage == "baseline" else ["stock", "residual"])
    }
    actual = {(d["robot"], d["seed"], d["condition"], d["controller"]) for d in rows}
    assert actual == expected and len(rows) == len(expected), len(rows)
    with (OUT / (stage + ".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "check":
        from .freeze import check

        check()
    if stage in ["baseline", "paired"]:
        print(len(collect(stage)), stage)
