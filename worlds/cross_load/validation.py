"""Bounded travel sensitivity run. Keep both contact models and all matched starts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .audit import sha
from .summarize import ARMS, OUT, chart, compare, counts, sensitivity, verify


def assemble(stage):
    rows = []
    for f in sorted((OUT / "stops" / stage).glob("*.json")):
        a = json.loads(f.read_text())
        a["trajectory"] = str(f.with_suffix(".npz").relative_to(OUT))
        rows.append(a)
    assert len(rows) == (80 if stage == "paired" else 30)
    with (OUT / "stops" / f"{stage}.csv").open("w") as handle:
        dest = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        dest.writeheader()
        dest.writerows(rows)


def main(build):
    summary = json.loads((OUT / "summary.json").read_text())
    frozen = summary["frozen"]
    published = {}
    for stage in ["baseline", "paired"]:
        if build:
            assemble(stage)
        rows = verify("stops/" + stage, frozen)
        with (OUT / f"{stage}.csv").open() as f:
            before = {
                Path(r["trajectory"]).name: r
                for r in csv.DictReader(f)
                if r["condition"] == "sliding_load"
            }
        assert set(before) == {Path(r["trajectory"]).name for r in rows}
        for r in rows:
            assert float(r["travel_mm"]) <= 70.000001
            b = before[Path(r["trajectory"]).name]
            assert all(
                r[key] == b[key]
                for key in [
                    "kg",
                    "mu",
                    "payload_kg",
                    "source_sha256",
                    "seed",
                    "controller",
                    "robot",
                ]
            )
            with (
                np.load(OUT / b["trajectory"]) as a,
                np.load(OUT / r["trajectory"]) as z,
            ):
                np.testing.assert_array_equal(a["qpos"][0], z["qpos"][0])
        published[stage] = rows
    patched = [d for d in rows if d["controller"] == "residual"]
    with (OUT / "paired.csv").open() as f:
        rigid = [r for r in csv.DictReader(f) if r["condition"] == "rigid_load"]
    combined = rows + rigid
    by_robot = {}
    for name, values in summary["by_robot"].items():
        cases = [r for r in rows if r["robot"] == name]
        group = compare(cases)
        for arm in ARMS:
            group[arm]["pass_by_seed"] = [
                r["pass_strict"] == "True"
                for r in sorted(cases, key=lambda r: int(r["seed"]))
                if r["controller"] == arm
            ]
        by_robot[name] = dict(values, sliding_load=group)
    errors = [r["mass_error"] for r in patched if "mass_error" in r]
    report = {
        "note": "Sensitivity analysis after detecting rail overtravel. Only sliding runs repeated. Rigid results are shared with the original study.",
        "stop_code_sha256": sha(Path(__file__).with_name("stop.py")),
        "extra_trajectories": 110,
        "baseline_sliding": counts(published["baseline"]),
        "paired_sliding": compare(rows),
        "fresh_loaded": compare(combined),
        "gap_sensitivity": sensitivity(rows),
        "by_robot": by_robot,
        "by_payload_percent": {
            str(p): compare(
                [
                    r
                    for r in combined
                    if round(float(r["payload_kg"]) / float(r["kg"]) * 100) == p
                ]
            )
            for p in [5, 8, 12]
        },
        "max_travel_mm": max(
            float(r["travel_mm"]) for group in published.values() for r in group
        ),
        "observer_sliding": {
            "post_500ms_before_first_gap_n": len(errors),
            "median_per_trial_mass_mae_kg": round(float(np.median(errors)), 4),
        },
    }
    summary["bounded_rail"] = report
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    chart(report, "cross-load-bounded.svg", "70 mm end stops   /   200 Hz")
    print(report["fresh_loaded"])
    print(report["paired_sliding"])
    for name, t in by_robot.items():
        print(name, t["sliding_load"]["residual"])
    print(
        "mass",
        [(k, v["residual"]["strict"]) for k, v in report["by_payload_percent"].items()],
    )
    print(
        "Verified",
        len(rows) + len(published["baseline"]),
        "bounded rail runs",
        report["max_travel_mm"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    main(ap.parse_args().build)
