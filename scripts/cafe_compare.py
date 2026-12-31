"""Independent 600 Hz re-audit of private ACT recordings, matched to public baselines."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core.audit import score
from core.record import sha
from core.stress import sample_seed
from scripts.hf_private import CACHE

ROOT = CACHE / "cafe"
DEST = Path("results")
BASE = DEST / "worldbench_trials.csv"
ARMS = ["ACT", "vision", "heuristic", "oracle"]


def load(name):
    return json.loads((ROOT / name).read_text())


def truth(v):
    if isinstance(v, str):
        assert v in ("True", "False")
        return v == "True"
    return bool(v)


def normalize(r):
    row = {
        k: r[k]
        for k in [
            "seed",
            "mode",
            "sha256",
            "steps",
            "unsupported_steps",
            "spills",
            "collision_steps",
            "overlap_steps",
            "peak_lift_mm",
            "peak_tilt_deg",
            "tray_error_mm",
            "seat_error_mm",
        ]
    }
    for k in (
        "seed",
        "steps",
        "unsupported_steps",
        "spills",
        "collision_steps",
        "overlap_steps",
    ):
        row[k] = int(row[k])
    for k in (
        "opposing_lift",
        "retouch",
        "tray_placed",
        "bimanual",
        "final_stable",
        "verified",
    ):
        row[k] = truth(r[k])
    row["clean_landing"] = (
        row["final_stable"]
        and row["tray_placed"]
        and row["spills"] == row["collision_steps"] == 0
    )
    row["strict"] = row["verified"]
    assert not row["strict"] or row["clean_landing"] and not row["unsupported_steps"]
    assert row["steps"] == 3360 and len(row["sha256"]) == 64
    row["metadata_sha256"] = (
        r["hashes"]["meta.json"] if "hashes" in r else r["metadata_sha256"]
    )
    return row


def contact_counts(z, meta, row):
    """Localize failures without changing audit_trial's verdict or thresholds."""
    c = z["contacts"]
    names = meta["body_names"]
    a, b = np.asarray(meta["geom_bodyid"])[c[:, 1:3].astype(int)].T
    item = names.index("item")
    n = row["steps"]
    assert meta["hz"] == 600

    def touches(prefix):
        group = np.array([x.startswith(prefix) for x in names])
        hit = ((a == item) & group[b]) | ((b == item) & group[a])
        return (
            np.bincount(c[hit, 0].astype(int), weights=c[hit, 9], minlength=n) > 0.001
        )

    hand = touches(("right_hand_", "right_wrist_yaw_link"))
    grip = touches("right_hand_thumb") & touches(
        ("right_hand_middle", "right_hand_index")
    )
    high = z["watch_xpos"][:, meta["watch"].index("item"), 2] > 0.825
    lifted = int((grip & high).sum())
    assert bool(lifted >= 300) == row["opposing_lift"]
    return {
        "seed": row["seed"],
        "trajectory_sha256": row["sha256"],
        "hand_ticks": int(hand.sum()),
        "opposed_ticks": int(grip.sum()),
        "above_25mm_ticks": int(high.sum()),
        "opposed_above_25mm_ticks": lifted,
    }


def validated(saved):
    seed = saved["seed"]
    assert 100 <= seed < 200
    folder = ROOT / f"held/{seed:03}"
    r = score(folder)
    assert r["mode"] == "ACT" and r["seed"] == seed
    meta = json.loads((folder / "meta.json").read_text())
    stress = meta["stress"]
    for key, expected in sample_seed(seed).items():
        np.testing.assert_allclose(stress[key], expected, atol=1e-14, rtol=0)
    for key in r:
        if isinstance(r[key], (float, np.floating)):
            np.testing.assert_allclose(r[key], saved[key], atol=1e-7)
        else:
            assert r[key] == saved[key], key
    with np.load(folder / "trajectories.npz") as z:
        assert z["ctrl"].shape == (336, 31)
        np.testing.assert_allclose(
            z["watch_xpos"][0, 0], sample_seed(seed)["start"], atol=1e-8
        )
        assert np.isfinite(np.load(folder / "state.npy")).all()
        contacts = contact_counts(z, meta, r)
    return normalize(r), contacts


def count(rows):
    return {
        "n": len(rows),
        **{
            k: sum(int(r[k]) for r in rows)
            for k in (
                "opposing_lift",
                "tray_placed",
                "final_stable",
                "clean_landing",
                "strict",
            )
        },
        "any_spill": sum(int(r["spills"] > 0) for r in rows),
        "any_unsupported": sum(int(r["unsupported_steps"] > 0) for r in rows),
        "median_peak_lift_mm": round(
            float(np.median([float(r["peak_lift_mm"]) for r in rows])), 2
        ),
    }


def rebuild(n):
    training = load("train.json")
    assert sha(ROOT / "act.safetensors") == training["sha256"]
    assert sha(ROOT / "norms.npz") == training["normalization"]
    assert sha(CACHE / "cafe.zip") == training["archive_sha256"]
    teachers = load("teacher-hashes.json")
    assert [r["seed"] for r in teachers] == list(range(80))
    assert all(
        sha(Path(".cache/cafe-teacher") / f"{r['seed']:03}.npz") == r["sha256"]
        for r in teachers
    )
    logged = load("scores.json")
    assert [r["seed"] for r in logged[:n]] == list(range(100, 100 + n))
    act, contacts = map(list, zip(*(validated(r) for r in logged[:n]), strict=True))
    with BASE.open() as f:
        original = [
            normalize(r)
            for r in csv.DictReader(f)
            if r["world"] == "cafe" and r["mode"] in ARMS[1:]
        ]
    for arm, target in zip(ARMS[1:], (75, 84, 73), strict=True):
        rows = [r for r in original if r["mode"] == arm]
        assert (
            len(rows) == 100
            and {r["seed"] for r in rows} == set(range(100, 200))
            and count(rows)["strict"] == target
        )
    panel = act + [r for r in original if r["seed"] < 100 + n]
    panel.sort(key=lambda r: (r["seed"], ARMS.index(r["mode"])))
    print("audited", n, flush=True)
    result = {}
    for nn in sorted({min(30, n), n}):
        summary = {
            arm: count([r for r in panel if r["seed"] < 100 + nn and r["mode"] == arm])
            for arm in ARMS
        }
        result[str(nn)] = summary
        for arm, r in summary.items():
            print(
                nn,
                arm,
                "clean",
                r["clean_landing"],
                "strict",
                r["strict"],
                "opposed",
                r["opposing_lift"],
                "median lift mm",
                r["median_peak_lift_mm"],
                flush=True,
            )
    if n < 30:
        return
    out = DEST / "cafe_neural_eval.csv"
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=panel[0], lineterminator="\n")
        w.writeheader()
        w.writerows(panel)
    diag = DEST / "cafe_act_contacts.csv"
    with diag.open("w") as f:
        w = csv.DictWriter(f, fieldnames=contacts[0], lineterminator="\n")
        w.writeheader()
        w.writerows(contacts)
    obj = {
        "contacts_sha256": sha(diag),
        "matched": result,
        "training": training,
        "attempts": sum(t["attempts"] for t in teachers),
        "clean_rule": "final_stable and tray_placed and spills == collision_steps == 0",
        "strict_rule": "original worlds.cafe.audit.audit_trial verified flag with zero unsupported ticks",
        "scores_sha256": sha(out),
        "baseline_sha256": sha(BASE),
        "data_files": load("dataset-hashes.json"),
        "training_index_sha256": sha(ROOT / "teacher-hashes.json"),
        "archives": {
            p.name: sha(p)
            for p in sorted(ROOT.glob("eval*.zip"))
            if int(p.stem.split("-")[2]) < 100 + n
        },
    }
    (DEST / "cafe_neural_summary.json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, default=100, nargs="?")
    args = parser.parse_args()
    assert 0 < args.n <= 100
    rebuild(args.n)
