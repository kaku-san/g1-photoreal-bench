"""Verify complete six-way blocks and re-create the public statistics."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from core.record import dump, sha
from worlds.mystery.scene import KINDS, MODES, sample

OUT = Path("results/mystery")
REV = "9c1903be11dfece533d21dd29a501a9bc7efe2ba"
SOURCE = "d2093093feeb73ec57fc448cb42b89f639ad80503837ba9f4b14fb43fcc60fc9"
SEEDS = range(10000, 11000)
CONTRASTS = [
    ("adaptive", "nominal"),
    ("adaptive", "strong"),
    ("dwell", "adaptive"),
    ("probe", "dwell"),
    ("recover", "probe"),
]


def validate(rows, seeds=SEEDS):
    index = {}
    for r in rows:
        key = (r["seed"], r["mode"])
        assert key not in index and r["mode"] in MODES
        index[key] = r
        spec = sample(r["seed"])
        assert r["kind"] == spec["kind"] and abs(spec["mass"] - r["mass_kg"]) < 1e-8
        assert (
            r["steps"] == 5022
            and r["world"] == "mystery"
            and r["force_limit_N"] == spec["force_limit"]
        )
        assert r["over_force"] == (r["peak_50ms_N"] > spec["force_limit"])
        assert r["clean"] == (r["verified"] and not r["over_force"] and r["rail_ok"])
        if r["verified"]:
            assert (
                r["standing"]
                and r["unassisted"]
                and r["start_on_trolley"]
                and r["released_on_shelf"]
            )
            assert r["unsupported_steps"] == 0 and r["opposing_lift_steps"] >= 300
        for field in ["sha256", "meta_sha256", "pre_estimate_sha256", "state0"]:
            assert re.fullmatch("[0-9a-f]{64}", r[field])
        assert (r["mass_estimate_kg"] is not None) == (r["mode"] in MODES[3:])
        if r["mass_estimate_kg"] is not None:
            assert (
                abs(abs(r["mass_estimate_kg"] - r["mass_kg"]) - r["mass_error_kg"])
                < 1e-10
            )
        if r["mode"] in ("probe", "recover"):
            val = 5 * (r["mass_estimate_kg"] - 2.2) + 4 * abs(r["estimated_imbalance"])
            assert abs(max(-3, min(6, val)) - r["probe_request_N"]) < 1e-10
        if r["first_response_s"] is not None:
            assert r["mode"] == "recover"
        assert all(np.isfinite(v) for v in r.values() if isinstance(v, float))
    assert set(index) == {(s, m) for s in seeds for m in MODES}, (
        "Missing or unexpected trials"
    )
    for s in seeds:
        assert len({index[s, m]["state0"] for m in MODES}) == 1
        for field in (
            "pre_estimate_sha256",
            "mass_estimate_kg",
            "mass_error_kg",
            "probe_height_mm",
        ):
            assert len({index[s, m][field] for m in MODES[3:]}) == 1
    assert len({r["sha256"] for r in rows}) == len(rows)
    return index


def ingest(folder):
    rows = []
    archives = {}
    for first in (10000, 10500):
        stem = f"mystery-{REV[:8]}-{first}"
        readings = json.loads((folder / (stem + ".wrist.json")).read_text())
        blocks = json.loads((folder / (stem + ".json")).read_text())
        assert set(map(int, blocks)) == set(range(first, first + 500))
        assert set(blocks) == set(readings)
        for seed, b in sorted(blocks.items()):
            assert b["commit"] == REV and b["source"] == SOURCE
            assert all(r["seed"] == int(seed) for r in b["runs"])
            a = archives.setdefault(
                stem + "/" + b["file"], {"sha256": b["sha256"], "seeds": []}
            )
            assert b["sha256"] == a["sha256"]
            a["seeds"].append(int(seed))
            # Recover the filter state used by command(), one tick earlier
            # than the original post-update logging window. The digest links
            # the challenge to the independently checked raw trace.
            obs = readings[seed]
            assert obs["sha256"] == next(
                r["sha256"] for r in b["runs"] if r["mode"] == "probe"
            )
            for r in b["runs"]:
                r["post_filter_mass_kg"] = r["mass_estimate_kg"]
                r["estimated_imbalance"] = r["probe_request_N"] = None
                if r["mode"] in MODES[3:]:
                    r["mass_estimate_kg"] = obs["estimate"]
                    r["mass_error_kg"] = abs(obs["estimate"] - r["mass_kg"])
                    r["estimated_imbalance"] = obs["imbalance"]
                    if r["mode"] != "dwell":
                        r["probe_request_N"] = obs["request"]
                rows.append(r)
    index = validate(rows)
    with (OUT / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["seed", "mode", "kind", "mass_kg", "clean", "verified"]
            + sorted(
                set(rows[0]) - {"seed", "mode", "kind", "mass_kg", "clean", "verified"}
            ),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(index[s, m] for s in SEEDS for m in MODES)
    dump(
        OUT / "evidence.json",
        {
            "commit": REV,
            "source_sha256": SOURCE,
            "csv_sha256": sha(OUT / "trials.csv"),
            "archives": archives,
        },
    )


def read():
    def convert(k, v):
        if k in {"world", "mode", "kind", "state0"} or "sha256" in k:
            return v
        if v == "":
            return None
        if v in ("True", "False"):
            return v == "True"
        return float(v) if "." in v or "e" in v.lower() else int(v)

    with (OUT / "trials.csv").open() as f:
        rows = [{k: convert(k, v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert (
        sha(OUT / "trials.csv")
        == json.loads((OUT / "evidence.json").read_text())["csv_sha256"]
    )
    return validate(rows)


def paired(d, draws):
    up = int((d > 0).sum())
    down = int((d < 0).sum())
    ci = np.percentile(d[draws].mean(axis=1) * 100, [2.5, 97.5])
    return {
        "gains": up,
        "losses": down,
        "difference_pp": round(d.mean() * 100, 3),
        "ci95_pp": ci.round(3).tolist(),
        "p": float(binomtest(up, up + down).pvalue) if up + down else 1.0,
    }


def holm(tests):
    prev = 0.0
    for i, x in enumerate(sorted(tests, key=lambda v: v["p"])):
        prev = max(prev, min(1.0, x["p"] * (len(tests) - i)))
        x["holm_p"] = prev


def summarize(index):
    modes = {}
    flags = {}
    for m in MODES:
        group = [index[s, m] for s in SEEDS]

        def col(k, group=group):
            return np.asarray([r[k] for r in group])

        flags[m] = col("clean").astype(np.int8)
        modes[m] = {
            k: int(col(k).sum())
            for k in (
                "clean",
                "verified",
                "released_on_shelf",
                "standing",
                "over_force",
                "rail_ok",
                "tilt_event",
                "tilt_recovered",
            )
        }
        modes[m].update(
            too_hard_only=int(
                (col("verified") & col("over_force") & col("rail_ok")).sum()
            ),
            any_gap=int((col("unsupported_steps") > 0).sum()),
            median_abs_work_J=float(np.median(col("effort_J"))),
            threshold_sensitivity=[
                int(
                    (
                        col("verified")
                        & col("rail_ok")
                        & (col("peak_50ms_N") <= x * col("force_limit_N"))
                    ).sum()
                )
                for x in (0.9, 1, 1.1)
            ],
            families={k: int(flags[m][col("kind") == k].sum()) for k in KINDS},
        )
    rng = np.random.default_rng(7901)
    draws = (
        rng.integers(100, size=(10000, 100, 10), dtype=np.int16) * 10
        + np.arange(10, dtype=np.int16)
    ).reshape(10000, 1000)
    tests = [
        dict(treatment=a, reference=b, **paired(flags[a] - flags[b], draws))
        for a, b in CONTRASTS
    ]
    holm(tests)
    rows = [index[s, "probe"] for s in SEEDS]
    err = np.array([r["mass_error_kg"] for r in rows])
    enough = np.array([r["probe_height_mm"] >= 20 for r in rows])
    estimates = {}
    for k, mask in [
        ("all", np.ones(len(err), bool)),
        ("under_20mm", ~enough),
        ("at_least_20mm", enough),
    ]:
        estimates[k] = {
            "n": int(mask.sum()),
            "mae": float(err[mask].mean()) if mask.any() else None,
            "within_100g": int((err[mask] <= 0.1).sum()),
        }
    triggered = [
        s for s in SEEDS if index[s, "recover"]["first_response_s"] is not None
    ]
    return {
        "n": len(SEEDS),
        "controllers": modes,
        "tests": tests,
        "mass_estimates": estimates,
        "triggers": len(triggered),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingest", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.ingest:
        ingest(args.ingest)
    stats = summarize(read())
    if args.write:
        dump(OUT / "stats.json", stats)
    else:
        assert stats == json.loads((OUT / "stats.json").read_text())
    print("Verified", stats["n"], "paired cases")
    for k, v in stats["controllers"].items():
        print(k, v["clean"], v["verified"])
    print(stats["tests"])
