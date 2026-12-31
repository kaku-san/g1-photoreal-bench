"""Re-score archived contact traces, export per-carton results and force evidence."""

import csv
import json
from pathlib import Path

import numpy as np

from worlds.warehouse.audit import audit_trial

RUNS = [
    "std",
    "load",
    "soft",
    "settle",
    "keep",
    "load-800",
    "keep-800",
    "load-805",
    "keep-805",
]


def audit(base, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    inputs = {}
    for tag in RUNS:
        folder = base / tag
        meta = json.loads((folder / "meta.json").read_text())
        info = json.loads((folder / "results.json").read_text())
        assert info["steps"] == 4800 and info["actuators"] == 215
        assert inputs.setdefault(info["seed"], meta["stations"]) == meta["stations"]
        with np.load(folder / "trajectories.npz") as states:
            assert states["all_xyz"].shape == (480, 256, 3)
            assert states["qpos"].shape == (480, 340)
            assert states["ctrl"].shape == (480, 215)
            if tag == "keep":
                np.savez_compressed(
                    out / "trajectories.npz", qpos=states["qpos"], ctrl=states["ctrl"]
                )
                (out / "meta.json").write_text(
                    json.dumps(
                        {"stations": meta["stations"], "tickets": meta["tickets"]},
                        indent=2,
                    )
                    + "\n"
                )
            assert np.isfinite(states["ctrl"]).all()
        for row in info["results"]:
            i = row["station"]
            station = folder / f"station{i}"
            details = json.loads((station / "meta.json").read_text())
            assert details["spec"] == meta["stations"][i - 1]
            with np.load(station / "audit.npz") as a:
                arrays = {k: a[k] for k in a.files}
            assert all(np.isfinite(v).all() for v in arrays.values())
            assert arrays["watch_xpos"].shape == (4800, 6, 3)
            assert not np.any(arrays["qfrc_applied"])
            verdict = audit_trial(arrays, details)
            for k, v in verdict.items():
                assert np.isclose(v, row[k]), (tag, i, k)
            records.append(
                dict(
                    split="development" if info["seed"] == 500 else "fresh",
                    carton=info["seed"] + i - 1,
                    controller=info["mode"],
                    **{k: v for k, v in row.items() if k != "items"},
                )
            )
            if i == 4 and tag in ["load", "keep"]:
                c = arrays["contacts"]
                names = details["geom_names"]

                def force(key, names=names, c=c):
                    a, b = names.index("cardboard"), names.index(key)
                    sel = c[
                        ((c[:, 1] == a) & (c[:, 2] == b))
                        | ((c[:, 1] == b) & (c[:, 2] == a))
                    ]
                    return np.bincount(
                        sel[:, 0].astype(int), weights=sel[:, 9], minlength=4800
                    )

                np.savetxt(
                    out / (tag + "-04.csv"),
                    np.column_stack(
                        [
                            np.arange(4800),
                            force("deck"),
                            force("left_pad"),
                            force("right_pad"),
                            force("bay"),
                        ]
                    ),
                    delimiter=",",
                    fmt=["%d"] + ["%.5f"] * 4,
                    comments="",
                    header="tick,cart_N,left_pad_N,right_pad_N,shelf_N",
                )
        print(tag, sum(r["verified"] for r in info["results"]), "/ 5")
    with (out / "transfers.csv").open("w") as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    audit(Path("runs/kirana"), Path("results/kirana/g1"))
