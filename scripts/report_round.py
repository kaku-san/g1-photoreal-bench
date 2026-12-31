"""Private recordings to public counts. Run from repository root. Original releases remain immutable."""

import argparse
import csv
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

from core.audit import score
from core.stress import sample_seed
from scripts.cafe_compare import count, normalize, truth
from scripts.hf_private import CACHE, digest

OUT = Path("results/refinement")


def load(f):
    return json.loads(Path(f).read_text())


def write(tag, rows, meta):
    path = OUT / (tag + ".csv")
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta["csv_sha256"] = digest(path)
    (OUT / (tag + "-summary.json")).write_text(json.dumps(meta, indent=2) + "\n")


def cartons():
    source = CACHE / "carry/shock-r2"
    modes = ["rigid_load", "sliding_load"]
    robots = ["booster_k1", "unitree_g1", "unitree_h1_2", "booster_t1"]
    arms = ["v2", "learned", "shock-r2"]
    keys = set(
        itertools.product(robots, [*range(600, 610), *range(900, 910)], modes, arms)
    )
    prior = Path("results/cross_load/v2/fresh.csv")
    assert digest(prior) == load(prior.with_name("summary.json"))["fresh"]["sha256"]
    allrows = [
        r
        for r in csv.DictReader(prior.open())
        if r["condition"] in modes and r["controller"] in arms
    ]
    for f in sorted(source.glob("*.json")):
        r = load(f)
        assert digest(f.with_suffix(".npz")) == r["sha256"]
        if r["controller"] == "shock-r2":
            assert r["weights_sha256"] == load(OUT / "shock-r2.json")["sha256"]
        allrows.append(r)
    paired = {}
    cols = "robot seed condition controller kg payload_kg mu standing motion pass_strict drop gap_ms max_gap_ms first_gap_ms peak_tilt_deg travel_mm sha256 source_sha256 weights_sha256".split()
    rows = []
    for r in allrows:
        trial = (r["robot"], int(r["seed"]), r["condition"])
        keys.remove((*trial, r["controller"]))
        parameters = tuple(float(r[k]) for k in ("kg", "payload_kg", "mu"))
        assert (
            paired.setdefault(trial, parameters) == parameters
            and float(r["travel_mm"]) <= 70.000001
        )
        if truth(r["pass_strict"]):
            assert float(r["gap_ms"]) == 0 and not truth(r["drop"])
        rows.append({k: r.get(k, "") for k in cols})
    assert not keys
    rows.sort(
        key=lambda r: (int(r["seed"]), r["robot"], r["condition"], r["controller"])
    )
    report = {}
    for first in [600, 900]:
        report[str(first)] = {}
        for a in arms:
            sub = [
                r
                for r in rows
                if first <= int(r["seed"]) < first + 10 and r["controller"] == a
            ]

            def passed(field=None, value=None):
                return sum(
                    truth(r["pass_strict"])
                    for r in sub
                    if field is None or r[field] == value
                )

            d = dict(
                n=len(sub),
                strict=passed(),
                rigid=passed("condition", "rigid_load"),
                sliding=passed("condition", "sliding_load"),
                t1=passed("robot", "booster_t1"),
                no_drop=sum(not truth(r["drop"]) for r in sub),
            )
            assert len(sub) == 80
            report[str(first)][a] = d
            print(first, a, d)
    write("carry-r2", rows, report)


def cafe(name):
    run = CACHE / name
    logged = load(run / "scores.json")
    fit = load(run / "fit.json")
    assert fit["weights"] == digest(run / "act.safetensors") and fit[
        "geometry"
    ] == digest(run / "geometry.npz")
    assert fit["archive"] == load(run / "job.json")["sha256"]
    assert set(fit["seeds"]) <= set(range(80))
    selection = load(run / "selection.json")
    rows = []
    for archive in sorted(run.glob("*.zip")):
        if archive.name == "input.zip":
            continue
        with zipfile.ZipFile(archive) as z:
            for fn in z.namelist():
                p = Path(fn)
                assert (
                    len(p.parts) == 4
                    and p.parts[0] == "roll"
                    and p.parts[1] in ("full", "half", "map")
                    and 80 <= int(p.parts[2]) < 200
                )
                assert p.name in (
                    "audit.csv",
                    "results.json",
                    "meta.json",
                    "state.npy",
                    "camera_xy.npy",
                    "trajectories.npz",
                )
                dest = run / p
                if not dest.exists():
                    z.extract(fn, run)
    seen = set()
    for log in logged:
        arm = log["mode"]
        seed = log["seed"]
        assert (arm, seed) not in seen and (
            80 <= seed < 100 or arm in (selection["arm"], "map")
        )
        seen.add((arm, seed))
        folder = run / f"roll/{arm}/{seed:03}"
        verdict = score(folder)
        saved = normalize(log)
        for k, v in normalize(verdict).items():
            if isinstance(v, (float, np.floating)):
                np.testing.assert_allclose(saved[k], v, atol=1e-7, rtol=1e-7)
            else:
                assert v == saved[k], k
        for k, v in sample_seed(seed).items():
            np.testing.assert_allclose(
                load(folder / "meta.json")["stress"][k], v, rtol=0, atol=1e-14
            )
        motion = np.load(folder / "camera_xy.npy")
        assert motion.shape == (112, 2) and np.isfinite(motion).all()
        rows.append(normalize(verdict))
    a = selection["arm"]
    common = sorted({s for k, s in seen if k == a and s >= 100 and ("map", s) in seen})
    assert common == list(range(100, 100 + len(common))) and common
    for arm, tally in selection["validation"].items():
        sub = [r for r in rows if r["mode"] == arm and r["seed"] < 100]
        assert tally == [
            sum(r[k] for r in sub)
            for k in ("verified", "final_stable", "opposing_lift")
        ]
    report = {
        "fit": fit,
        "selection": selection,
        "matched": {},
        "unpaired": sum(
            1 for r in rows if r["seed"] >= 100 and r["seed"] not in common
        ),
    }
    for n in sorted({min(30, len(common)), len(common)}):
        report["matched"][str(n)] = {}
        for arm in ["map", a]:
            d = count([r for r in rows if r["mode"] == arm and r["seed"] in common[:n]])
            report["matched"][str(n)][arm] = d
            print(n, arm, d, flush=True)
    write(name, rows, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    name = parser.parse_args().name
    if name == "carry-r2":
        cartons()
    else:
        cafe(name)
