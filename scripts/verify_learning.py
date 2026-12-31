"""Check published comparison tables from the public checkout using Python 3.11+.

This verifies CSV integrity, matched cases, splits and counts. Re-scoring the
underlying neural telemetry requires the private archives and MuJoCo.
"""

import csv
import hashlib
import itertools
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
CROSS = RESULTS / "cross_load"
DEV = ("booster_k1", "unitree_g1", "unitree_h1_2")
LOADS = ("rigid_load", "sliding_load")
CONTROLLERS = ("stock", "residual", "v2", "learned")


def read(f):
    return json.loads(f.read_text())


def check_file(f, expected):
    with f.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, f


def read_csv(f, expected):
    check_file(f, expected)
    with f.open(newline="") as stream:
        return list(csv.DictReader(stream))


def flag(x):
    assert x in ("True", "False")
    return x == "True"


def cross():
    freeze = read(CROSS / "v2/freeze.json")
    net = read(CROSS / "net/freeze.json")
    train = net["training"]
    job = read(RESULTS / "training_provenance.json")["shock"]
    assert (
        train["sha256"] == job["weights_sha256"]
        and train["dataset_sha256"] == job["archive_sha256"]
    )
    assert tuple(freeze["development"]) == DEV and freeze["untuned"] == "booster_t1"
    assert train["train_seeds"] == [0, 17] and train["validation_seeds"] == [18, 19]
    assert set(train["inputs"]) == {
        f"samples/{r}/{s}-{c}.npz"
        for r, s, c in itertools.product(DEV, range(20), LOADS)
    }
    assert net["identity"]["weights_sha256"] == train["sha256"]
    assert train["weight_bytes"] < 500000
    for f, digest in freeze["sha256"].items():
        check_file(RESULTS.parent / f, digest)
    summary = read(CROSS / "v2/summary.json")
    for name, first, path, conditions in [
        ("original", 300, "neural_paired.csv", LOADS),
        ("fresh", 600, "v2/fresh.csv", (*LOADS, "empty")),
    ]:
        panel = summary[name]
        rows = read_csv(CROSS / path, panel["sha256"])
        expected = set(
            itertools.product(
                (*DEV, "booster_t1"), range(first, first + 10), conditions, CONTROLLERS
            )
        )
        cases = {}
        for row in rows:
            case = (row["robot"], int(row["seed"]), row["condition"])
            arm = row["controller"]
            expected.remove((*case, arm))
            design = tuple(float(row[k]) for k in ("kg", "payload_kg", "mu"))
            assert cases.setdefault(case, design) == design, case
            if flag(row["pass_strict"]):
                assert float(row["gap_ms"]) == 0 and not flag(row["drop"])
            if arm in ("learned", "v2"):
                identity = net["identity"] if arm == "learned" else freeze["v2"]
                assert all(row[k] == str(v) for k, v in identity.items())
        assert not expected
        for arm in CONTROLLERS:
            own = [r for r in rows if r["controller"] == arm]
            loaded = [r for r in own if r["condition"] in LOADS]
            groups = {k: [r for r in own if r["condition"] == k] for k in conditions}
            groups.update(
                loaded=loaded,
                booster_t1=[r for r in loaded if r["robot"] == "booster_t1"],
            )
            for group, items in groups.items():
                scores = panel[arm][group]
                if group == "empty":
                    assert sum(flag(r["pass_strict"]) for r in items) == scores == 40
                    continue
                assert sum(flag(r["pass_strict"]) for r in items) == scores["strict"]
                assert sum(flag(r["drop"]) for r in items) == scores["drops"]
            print(name, arm, panel[arm]["loaded"]["strict"], "/", len(loaded), "strict")


def cafe():
    o = read(RESULTS / "cafe_neural_summary.json")
    check_file(RESULTS / "worldbench_trials.csv", o["baseline_sha256"])
    rows = read_csv(RESULTS / "cafe_neural_eval.csv", o["scores_sha256"])
    diag = read_csv(RESULTS / "cafe_act_contacts.csv", o["contacts_sha256"])
    for r, d in zip([row for row in rows if row["mode"] == "ACT"], diag, strict=True):
        assert d["seed"] == r["seed"] and d["trajectory_sha256"] == r["sha256"]
        assert (
            0
            <= int(d["opposed_above_25mm_ticks"])
            <= int(d["opposed_ticks"])
            <= int(d["hand_ticks"])
            <= 3360
        )
        assert (int(d["opposed_above_25mm_ticks"]) >= 300) == flag(r["opposing_lift"])
    t = o["training"]
    job = read(RESULTS / "training_provenance.json")["cafe"]
    assert (
        t["sha256"] == job["weights_sha256"]
        and t["archive_sha256"] == job["archive_sha256"]
    )
    assert t["episodes"] == 80 and t["train"] == [0, 79] and t["eval"] == [100, 199]
    modes = ("ACT", "vision", "heuristic", "oracle")
    n = max(map(int, o["matched"]))
    assert n in (30, 100)
    keys = set(itertools.product(range(100, 100 + n), modes))
    for r in rows:
        keys.remove((int(r["seed"]), r["mode"]))
        clean = (
            flag(r["final_stable"])
            and flag(r["tray_placed"])
            and int(r["spills"]) == int(r["collision_steps"]) == 0
        )
        assert clean == flag(r["clean_landing"])
        assert flag(r["strict"]) == flag(r["verified"])
        if flag(r["strict"]):
            assert clean and int(r["unsupported_steps"]) == 0
    assert not keys
    for size in {30, n}:
        for mode in modes:
            group = [
                r for r in rows if int(r["seed"]) < 100 + size and r["mode"] == mode
            ]
            summary = o["matched"][str(size)][mode]
            for col in (
                "opposing_lift",
                "tray_placed",
                "final_stable",
                "clean_landing",
                "strict",
            ):
                assert sum(flag(r[col]) for r in group) == summary[col]
            print(
                "café",
                mode,
                size,
                "starts",
                summary["clean_landing"],
                "clean",
                summary["strict"],
                "strict",
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Run without -O.")
    cross()
    cafe()
