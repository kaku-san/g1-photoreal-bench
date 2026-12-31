"""Independent packing intervention. Same G1, controller, mass, pose, friction and spring."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from core.audit import score
from core.record import dump, sha
from worlds.mystery.run import ROOT, run
from worlds.mystery.scene import make, sample

# A separate, balanced panel of 30 starts per slider family.
SEEDS = [2000 + 10 * i + j for i in range(30) for j in (3, 6, 9)]
DAMPING = 10000.0


def pair(seed):
    spec = sample(seed)
    folder = ROOT / "packing" / str(seed)
    rows = []
    for treatment in ("original", "damped"):
        m = make(spec)
        rail = int(m.joint("rail").dofadr[0])
        if treatment == "damped":
            m.dof_damping[rail] = DAMPING
        out = folder / treatment
        out.mkdir(exist_ok=True, parents=True)
        config = {
            "condition": treatment,
            "damper_Ns_per_m": float(m.dof_damping[rail]),
            "driver": sha(__file__),
        }
        if not (out / "results.json").exists():
            dump(out / "intervention.json", config)
            run(out, seed, "adaptive", m)
        assert json.loads((out / "intervention.json").read_text()) == config
        r = score(out)
        meta = json.loads((out / "meta.json").read_text())
        rows.append(
            dict(
                seed=seed,
                kind=spec["kind"],
                mass_kg=spec["mass"],
                state0=meta["state0"],
                **config,
                **{
                    k: r[k]
                    for k in (
                        "clean",
                        "verified",
                        "standing",
                        "unsupported_steps",
                        "max_box_tilt_deg",
                        "load_travel_mm",
                        "peak_50ms_N",
                        "rail_ok",
                        "released_on_shelf",
                        "sha256",
                    )
                },
            )
        )
    assert rows[0]["state0"] == rows[1]["state0"]
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "3"))) as pool:
        rows = []
        for pair_rows in pool.map(pair, SEEDS):
            rows.extend(pair_rows)
            print(
                rows[-1]["seed"],
                [(r["clean"], round(r["load_travel_mm"], 3)) for r in pair_rows],
                flush=True,
            )
    assert len(rows) == 180
    with Path("results/mystery/packing.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
