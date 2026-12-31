"""Run with python -m worlds.mystery.run --first 20 --count 1 --workers 2."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from core.audit import score
from core.record import Recorder, dump, sha

from .control import Policy
from .scene import MODES, make, sample

ROOT = Path("runs/mystery")
WATCH = [
    "box",
    "trolley",
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "shelf",
]


def run(folder, seed, mode, plant=None):
    spec = sample(seed)
    m = plant if plant is not None else make(spec)
    d = mj.MjData(m)
    c = Policy(mode)
    d.qpos[:50] = c.initial.qpos[:50]
    d.ctrl[:] = c.initial.ctrl
    mj.mj_forward(m, d)
    start = hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
    recorder = Recorder(
        m,
        folder,
        "mystery",
        seed,
        mode,
        meta=dict(
            spec=spec,
            torque_limits=m.actuator_forcerange.copy(),
            state0=start,
            known_dimensions=False,
            foot_friction=1.0,
            driver_sha256=sha(__file__),
        ),
        watch=WATCH + (["ballast"] if spec["fraction"] else []),
    )
    dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    rail = m.joint("rail").qposadr[0] if spec["fraction"] else None
    for step in range(5022):
        d.ctrl[:] = c.command(
            d.qpos[:50].copy(),
            d.qvel[:49].copy(),
            (d.sensor("left_force").data.copy(), d.sensor("right_force").data.copy()),
            step,
        )
        recorder.rows["telemetry"].append((*c.load, *c.press, c.extra, c.boost))
        recorder.rows["rail_m"].append(d.qpos[rail] if rail is not None else 0.0)
        velocity = d.qvel[dofs]
        mj.mj_step(m, d)
        recorder.rows["work_J"].append(np.abs(velocity * d.actuator_force).sum() / 600)
        recorder.capture(d, c.phase)
    # Do not change the legacy recorder. Preserve numeric precision at all decision thresholds.
    return recorder.finish()


def block(args):
    seed, tag, modes = args
    root = ROOT / tag
    plant = make(sample(seed))
    rows = []
    for mode in modes:
        folder = root / str(seed) / mode
        if not (folder / "results.json").is_file():
            run(folder, seed, mode, plant)
        r = score(folder)
        saved = json.loads((folder / "results.json").read_text())
        assert saved["verified"] == r["verified"] and saved["clean"] == r["clean"]
        assert (r["seed"], r["mode"]) == (seed, mode)
        state0 = json.loads((folder / "meta.json").read_text())["state0"]
        rows.append(
            {k: v for k, v in r.items() if k != "hashes"}
            | {"state0": state0, "meta_sha256": r["hashes"]["meta.json"]}
        )
    assert len({r["state0"] for r in rows}) == 1
    assert (
        len(
            {
                r["pre_estimate_sha256"]
                for r in rows
                if r["mode"] in ("dwell", "probe", "recover")
            }
        )
        <= 1
    )
    dump(root / str(seed) / "block.json", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=20)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--tag", default="dev")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(
            block,
            [
                (i, args.tag, args.modes)
                for i in range(args.first, args.first + args.count)
            ],
        ):
            print(
                group[0]["seed"],
                [
                    (
                        r["mode"],
                        r["verified"],
                        round(r["peak_50ms_N"], 1),
                        round(r["load_travel_mm"]),
                    )
                    for r in group
                ],
                flush=True,
            )
