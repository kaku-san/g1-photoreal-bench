"""Rebuild the tables, check every trace hash, and compare matched starts without pooling."""

import csv
import json
from collections import defaultdict

import numpy as np

from .audit import sha
from .summarize import OUT, counts, verify

ARMS = ("stock", "residual", "v2", "learned")
ROBOTS = ("booster_k1", "unitree_g1", "unitree_h1_2", "booster_t1")


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def collect(folder, panel):
    for p in sorted((OUT / folder / str(panel)).glob("*.json")):
        r = json.loads(p.read_text())
        assert r["trajectory"] == p.with_suffix(".npz").name
        r["trajectory"] = str(p.with_suffix(".npz").relative_to(OUT))
        yield r


def assemble():
    primary = [r for r in read("paired") if r["condition"] == "rigid_load"] + read(
        "stops/paired"
    )
    primary += list(collect("v2", 300)) + list(collect("net", 300))
    assert len(primary) == 320
    fresh = list(collect("v2", 600)) + list(collect("net", 600))
    assert len(fresh) == 480
    for name, rows in [("neural_paired", primary), ("v2/fresh", fresh)]:
        rows.sort(
            key=lambda r: (
                ROBOTS.index(r["robot"]),
                int(r["seed"]),
                r["condition"],
                ARMS.index(r["controller"]),
            )
        )
        write(name, rows)


def outcome(group):
    c = counts(group)
    c["no_drop"] = len(group) - c["drops"]
    c["gap_le5ms_other_rules"] = sum(
        r["motion"] == "True"
        and r["drop"] == "False"
        and r["other_contact"] == "False"
        and float(r["peak_tilt_deg"]) <= 25
        and int(r["max_gap_ms"]) <= 5
        for r in group
    )
    return c


def compare(name, first, identity):
    data = verify(name, identity)
    keys = defaultdict(dict)
    signals = defaultdict(lambda: dict(first_at_impact=0, first_gap=0))
    for r in data:
        robot, seed, mode, arm = (
            r["robot"],
            int(r["seed"]),
            r["condition"],
            r["controller"],
        )
        assert robot in ROBOTS and seed in range(first, first + 10)
        assert mode in (
            ["rigid_load", "sliding_load"] + (["empty"] if first == 600 else [])
        )
        assert arm not in keys[robot, seed, mode]
        keys[robot, seed, mode][arm] = r
        if mode == "sliding_load":
            assert float(r["travel_mm"]) <= 70.000001
        if arm in ("v2", "learned"):
            with np.load(OUT / r["trajectory"]) as tr:
                telemetry = tr["telemetry"]
                assert (
                    telemetry.shape == (int(r["ticks"]), 5)
                    and np.isfinite(telemetry).all()
                )
                assert telemetry[:, 4].sum() == int(r["impacts"])
                if arm == "learned":
                    assert r["weights_sha256"] == identity[arm]["weights_sha256"]
                    assert (
                        tr["predictions"].shape == (len(telemetry), 6)
                        and np.isfinite(tr["predictions"]).all()
                    )
                if mode == "sliding_load" and int(r["first_gap_ms"]) >= 0:
                    gap = int(r["first_gap_ms"]) // 5
                    signals[arm]["first_gap"] += 1
                    if gap > 0 and telemetry[gap - 1, 4]:
                        signals[arm]["first_at_impact"] += 1
    assert len(keys) == (80 if first == 300 else 120)
    for k, pair in keys.items():
        assert set(pair) == set(ARMS)
        states = []
        vel = []
        for r in pair.values():
            with np.load(OUT / r["trajectory"]) as f:
                states.append(f["qpos"][0])
                vel.append(f["qvel"][0])
        assert (
            len(
                {
                    (float(r["kg"]), float(r["mu"]), float(r["payload_kg"]))
                    for r in pair.values()
                }
            )
            == 1
        )
        for s in (states, vel):
            for x in s[1:]:
                np.testing.assert_array_equal(x, s[0])
    result = {
        "seeds": [first, first + 9],
        "rows": len(data),
        "sha256": sha(OUT / f"{name}.csv"),
        "impact_timing": signals,
    }
    for arm in ARMS:
        loaded = [
            r for r in data if r["controller"] == arm and r["condition"] != "empty"
        ]
        by = {"loaded": outcome(loaded)}
        for key in ROBOTS + ("rigid_load", "sliding_load", 5, 8, 12):
            group = [r for r in loaded if key in (r["robot"], r["condition"], r["pct"])]
            by[str(key)] = outcome(group)
        by["K1_heavy"] = outcome(
            [r for r in loaded if r["robot"] == "booster_k1" and r["pct"] >= 8]
        )
        by["empty"] = (
            sum(
                r["pass_strict"] == "True"
                for r in data
                if r["controller"] == arm and r["condition"] == "empty"
            )
            if first == 600
            else None
        )
        for ref in ("residual", "v2"):
            pairs = [
                (
                    r["pass_strict"] == "True",
                    keys[r["robot"], int(r["seed"]), r["condition"]][ref]["pass_strict"]
                    == "True",
                )
                for r in loaded
            ]
            by["vs_" + ref] = {
                "gains": pairs.count((True, False)),
                "losses": pairs.count((False, True)),
            }
        result[arm] = by
        print(
            first,
            arm,
            by["loaded"]["strict"],
            by["rigid_load"]["strict"],
            by["sliding_load"]["strict"],
            by["loaded"]["no_drop"],
            by["booster_t1"]["strict"],
            by["K1_heavy"]["standing"],
            by["empty"],
            by["vs_v2"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        assemble()
    load = lambda f: json.loads((OUT / f).read_text())
    ids = load("freeze.json")
    ids["v2"] = load("v2/freeze.json")["v2"]
    ids["learned"] = load("net/freeze.json")["identity"]
    report = dict(
        original=compare("neural_paired", 300, ids), fresh=compare("v2/fresh", 600, ids)
    )
    assert report["original"]["residual"]["loaded"]["strict"] == 19
    dst = OUT / "v2/summary.json"
    if "--build" in sys.argv:
        dst.write_text(json.dumps(report, indent=2) + "\n")
    else:
        assert report == load("v2/summary.json")
