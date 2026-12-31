"""Prospective 2x2 follow-up on fresh heavy, slippery cartons with moving loads."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from core.audit import score
from core.record import dump, sha
from scripts.mystery_packing import DAMPING
from worlds.mystery.run import ROOT, run
from worlds.mystery.scene import make, sample

SEEDS = range(3009, 3300, 10)
ARMS = ("original", "damped", "pads", "both")


def trial(job):
    seed, arm = job
    spec = sample(seed)
    assert spec["kind"] == "combination"
    m = make(spec)
    rail = int(m.joint("rail").dofadr[0])
    pad = arm in ("pads", "both")
    if arm in ("damped", "both"):
        m.dof_damping[rail] = DAMPING
    if pad:
        for side in ("left", "right"):
            geom = m.geom(side + "_pad")
            for field in ("solref", "solimp", "condim"):
                assert (
                    getattr(geom, field) == getattr(m.geom("cardboard"), field)
                ).all()
            assert geom.friction[0] == 1.24
            geom.priority[0] = 3
    out = ROOT / "interaction" / str(seed) / arm
    out.mkdir(exist_ok=True, parents=True)
    cfg = {
        "arm": arm,
        "damper_Ns_per_m": float(m.dof_damping[rail]),
        "pad_priority": int(m.geom("left_pad").priority[0]),
        "pad_box_friction": float(
            m.geom("left_pad" if pad else "cardboard").friction[0]
        ),
        "driver": sha(__file__),
    }
    if not (out / "results.json").exists():
        dump(out / "intervention.json", cfg)
        run(out, seed, "adaptive", m)
    assert json.loads((out / "intervention.json").read_text()) == cfg
    r = score(out)
    meta = json.loads((out / "meta.json").read_text())
    return dict(
        seed=seed,
        mass_kg=spec["mass"],
        state0=meta["state0"],
        **cfg,
        **{
            k: r[k]
            for k in (
                "clean",
                "verified",
                "standing",
                "unsupported_steps",
                "load_travel_mm",
                "peak_50ms_N",
                "rail_ok",
                "released_on_shelf",
                "sha256",
            )
        },
    )


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(trial, [(s, a) for s in SEEDS for a in ARMS]):
            rows.append(r)
            if len(rows) % 4 == 0:
                assert len({t["state0"] for t in rows[-4:]}) == 1
                print(r["seed"], [v["clean"] for v in rows[-4:]], flush=True)
    with Path("results/mystery/interaction.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
