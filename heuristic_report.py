"""Verify paired starting states and inspect force peaks at the release."""

import csv
from statistics import median
import hashlib
import json
import numpy as np
from scene import model
from heuristic import controller
from heuristic_fit import ROOT, last_held_height

RESULTS = ROOT / "heuristic-results"
candidates = ["original", "seated", "gentle"]


def read(m, name, seed):
    path = ROOT / "runs" / "heuristic" / name / f"{seed:02d}"
    meta = json.loads((path / "metadata.json").read_text())
    result = json.loads((path / "results.json").read_text())
    assert result["seed"] == seed and result["moving"] == (seed % 2 == 0)
    assert result["controller"] == controller(name) == meta["config"]
    assert result["beads"] == 28 and result.get("hz", 600) == 600
    disk_hash = meta["simulator_sha256"]
    file = path / "trajectories.npz"
    item = m.body("item").id
    with np.load(file, allow_pickle=False) as t:
        assert np.allclose(t["time"], np.arange(337) / 60)
        assert t["spill"][-1] == result["beads_spilled"]
        start = hashlib.sha256(
            t["qpos"][0].tobytes() + t["qvel"][0].tobytes()
        ).hexdigest()
        # Verify the entire rollout up to 400 ms after placement starts,
        # immediately before the first controller difference.
        end = np.flatnonzero(t["phase"] == "Place")[0] + 24
        prefix = hashlib.sha256()
        for field in [
            "qpos",
            "qvel",
            "ctrl",
            "xpos",
            "xquat",
            "digits",
            "phase",
            "goal",
            "spill",
            "tilt",
        ]:
            prefix.update(t[field][:end].tobytes())
        c = t["contacts"]
        prefix.update(c[c[:, 0] < end].tobytes())
        bodies = m.geom_bodyid[c[:, 1:3].astype(int)]
        land = c[(bodies == item).any(1) & (bodies == m.body("dest").id).any(1)]
        # Projected normal magnitudes for all simultaneous cup/target contacts.
        force = np.bincount(land[:, 0].astype(int), weights=land[:, 9], minlength=337)
        digits = t["digits"]
        at_target = np.flatnonzero(force > 0)
        # Check support during set-down separately from the recorder's own verdict.
        overlap = bool((digits[at_target] > 0).any())
    return dict(
        variant=name,
        seed=seed,
        split="development" if seed < 9 else "held-out",
        moving=result["moving"],
        seat_mm=round(1000 * result["controller"]["seat"], 3),
        clean=result["clean_transfer"],
        verified=result["verified"],
        early_loss=result["early_loss"],
        retouch=result["retouch"],
        fingers_at_landing=overlap,
        spills=result["beads_spilled"],
        tilt_deg=result["peak_tilt_deg"],
        lift_mm=result["peak_mm"],
        base_at_last_contact_mm=last_held_height(path, item),
        peak_sampled_normal_N=round(float(force.max()), 3),
        clock_s=result["clock_time"],
        wall_s=round(result["wall_time"], 3),
        disk_sha256=disk_hash,
        initial_sha256=start,
        prefix_sha256=prefix.hexdigest(),
        prefix_frames=end,
        trajectory=str(file.relative_to(ROOT)),
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )


def stats(rows):
    return dict(
        n=len(rows),
        clean=sum(r["clean"] for r in rows),
        verified=sum(r["verified"] for r in rows),
        early_loss=sum(r["early_loss"] for r in rows),
        fingers_at_landing=sum(r["fingers_at_landing"] for r in rows),
        spills=sum(r["spills"] for r in rows),
        median_peak_N=round(median(r["peak_sampled_normal_N"] for r in rows), 3),
        max_peak_N=max(r["peak_sampled_normal_N"] for r in rows),
    )


def evaluate():
    m = model("coffee")
    dev = {k: [read(m, k, j) for j in range(1, 9)] for k in candidates}
    development = {k: stats(v) for k, v in dev.items()}
    rank = lambda k: (-development[k]["verified"], development[k]["median_peak_N"])
    winner = min(candidates[1:], key=rank)
    rows = sum(dev.values(), [])
    report = {"development": development, "winner": winner}
    if (RESULTS / "selection.json").exists():
        assert json.loads((RESULTS / "selection.json").read_text()) == report
    else:
        (RESULTS / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    if (ROOT / "runs" / "heuristic" / winner / "12" / "metadata.json").exists():
        held = {k: [read(m, k, j) for j in range(9, 13)] for k in ["original", winner]}
        report["held-out"] = {k: stats(v) for k, v in held.items()}
        rows += sum(held.values(), [])
    for seed in {r["seed"] for r in rows}:
        assert len({r["initial_sha256"] for r in rows if r["seed"] == seed}) == 1
        assert len({r["prefix_sha256"] for r in rows if r["seed"] == seed}) == 1
    if len({r["disk_sha256"] for r in rows}) > 1:
        print("Multiple on-disk hashes. See the provenance note in the results README.")
    with (RESULTS / "trials.csv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
