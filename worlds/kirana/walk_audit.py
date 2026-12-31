"""Measure alternating steps and verify a rollout by reintegrating just the controls."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .walk import DEST, HZ, PREFIX, SPACING, STEPS, N, make_model


def swings(forces, feet):
    """An unloaded foot must rise, travel forward, and land with weight on it."""
    events = []
    for side in range(2):
        airborne = forces[:, side] < 2
        edges = np.flatnonzero(np.diff(np.r_[False, airborne, False])).reshape(-1, 2)
        for a, b in edges:
            if a == 0 or b >= len(forces) or b - a < 20:
                continue
            lo, hi = a // 4, min((b + 3) // 4, len(feet) - 1)
            foot = feet[lo : hi + 1, side, :]
            rise = foot[:, 2].max() - min(foot[0, 2], foot[-1, 2])
            travel = foot[-1, 0] - foot[0, 0]
            if rise >= 0.025 and travel >= 0.06 and forces[b : b + 10, side].max() > 20:
                events.append((int(b), side, int(a), float(rise), float(travel)))
    return sorted(events)


def metrics(t, contacts):
    rows = []
    for i in range(N):
        hip = t["pelvis"][:, i]
        forces = t["loads"][:, i]
        steps = swings(forces, t["feet"][:, i])
        alternating = all(a[1] != b[1] for a, b in itertools.pairwise(steps))
        target = np.array([DEST, SPACING * i])
        error = np.linalg.norm(hip[:, :2] - target, axis=1)
        drift = np.linalg.norm(np.ptp(hip[-50:, :2], axis=0))
        advance = hip[-1, 0] - hip[0, 0]
        stable = drift < 0.03 and forces[-HZ:].min() > 20 and error[-50:].max() < 0.10
        passed = (
            not contacts
            and alternating
            and len(steps) >= 10
            and hip[:, 2].min() > 0.65
            and advance > DEST - hip[0, 0] - 0.1
            and stable
        )
        rows.append(
            {
                "robot": i + 1,
                "steps": len(steps),
                "left": sum(e[1] == 0 for e in steps),
                "right": sum(e[1] == 1 for e in steps),
                "alternating": alternating,
                "forward_m": round(float(advance), 4),
                "stop_error_cm": round(float(error[-1] * 100), 2),
                "min_hip_m": round(float(hip[:, 2].min()), 4),
                "last_second_drift_bound_mm": round(float(drift * 1000), 2),
                "both_feet_loaded_last_second": bool(forces[-HZ:].min() > 20),
                "scene_collision_free": not contacts,
                "passed": bool(passed),
            }
        )
    return rows


def reintegrate(model, start, controls):
    d = mj.MjData(model)
    d.qpos[:] = start
    mj.mj_forward(model, d)
    poses = []
    loads = []
    feet = []
    hips = []
    collisions = []
    gid = model.geom("floor").id
    foot_ids = np.array(
        [
            [model.body(p + s + "_ankle_roll_link").id for s in ("left", "right")]
            for p in PREFIX
        ]
    )
    hip_ids = np.array([model.body(p + "pelvis").id for p in PREFIX])
    lookup = {int(v): ij for ij, v in np.ndenumerate(foot_ids)}
    owners = {k: i for i, b in enumerate(hip_ids) for k in range(b, b + 44)}
    assert not model.body_gravcomp.any() and model.neq == 0
    f = np.empty(6)
    for k in range(STEPS):
        if not k % 4:
            d.ctrl[:] = controls[k // 4]
            poses.append(d.qpos.copy())
        mj.mj_step(model, d)
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        if not k % 4:
            feet.append(d.xpos[foot_ids])
            hips.append(d.xpos[hip_ids])
        load = np.zeros((N, 2))
        for j, (a, b) in enumerate(d.contact.geom):
            one, two = model.geom_bodyid[[a, b]]
            if gid in (a, b):
                other = two if a == gid else one
                if other in lookup:
                    mj.mj_contactForce(model, d, j, f)
                    load[lookup[other]] += f[0]
                elif other in owners:
                    collisions.append(k)
            elif owners.get(one) != owners.get(two):
                collisions.append(k)
        loads.append(load)
    assert abs(d.time - STEPS / HZ) < 1e-7
    return {
        "qpos": np.asarray(poses),
        "loads": np.asarray(loads),
        "feet": np.asarray(feet),
        "pelvis": np.asarray(hips),
    }, collisions


def audit(path, dst=None):
    meta = json.loads((path / "meta.json").read_text())
    model = make_model(meta["stations"])
    with np.load(path / "trajectories.npz") as data:
        if "start" in data:
            start = data["start"]
        else:
            start = data["qpos"][0]
        ctrl = data["ctrl"]
        assert ctrl.shape == (350, 215)
        t, contacts = reintegrate(model, start, ctrl)
        for name, array in t.items():
            if name in data:
                ref = data[name]
                if name == "qpos" and len(ref) == STEPS:
                    ref = ref[::4]
                np.testing.assert_allclose(array, ref, rtol=1e-7, atol=1e-7)
    rows = metrics(t, contacts)
    if dst:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "meta.json").write_text(
            json.dumps(
                {"stations": meta["stations"], "walking": True, "hz": HZ}, indent=2
            )
            + "\n"
        )
        np.savez_compressed(dst / "trajectories.npz", start=start, ctrl=ctrl, **t)
        with (dst / "walk.csv").open("w") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    if not all(r["passed"] for r in audit(args.path, args.publish)):
        raise SystemExit("Walking checks failed")
