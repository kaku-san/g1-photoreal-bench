"""Run from project root with python -m scripts.discovery dev or paired."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

from core.record import Recorder, sha, dump
from policies.discovery import CompliantRelease
from worlds.cafe.physics import HZ, model, sample_seed, velocity, run

ROOT = Path('runs/worldbench/cafe/discovery')
REPORT = Path('results/discovery')


def candidate(out, seed):
    # Reproduce worlds.cafe.physics.run's heuristic path and log the controller input.
    s = sample_seed(seed)
    m = model(seed)
    d = mj.MjData(m)
    policy = CompliantRelease()
    d.ctrl[:] = policy.act({}, 0.0)
    d.qpos[: m.nu] = policy.ik.k.qpos
    mj.mj_forward(m, d)
    watch = ["item", "tray"] + [f"clutter{i}" for i in range(s["clutter_count"])]
    rec = Recorder(m, out, "cafe", seed, 'compliant_release',
                   meta={"stress": s, "driver_sha256": sha(__file__)}, watch=watch)
    slide = m.joint("slide").dofadr[0]
    item = m.body("item").id
    beans = np.array([m.body(f"drop{k}_{j}").id for k in range(4) for j in range(7)])
    pulse = round(s["impulse_time"] * HZ)
    for step in range(round(5.6 * HZ)):
        t = step / HZ
        if step % 10 == 0:
            rim = d.xpos[item] + d.xmat[item].reshape(3, 3)[:, 2] * (s["height"] - 0.002)
            obs = {"rim": rim, "qpos": d.qpos[: m.nu].copy(),
                   "right_force": d.sensor("right_force").data.copy()}
            d.ctrl[:] = policy.act(obs, t)
            rec.rows["release_trace"].append([t, obs["right_force"][2], policy.seat])
        d.qfrc_applied[slide] = np.clip(375 * (velocity(s, t) - d.qvel[slide]), -72, 72)
        d.xfrc_applied[item, 0] = (
            s["impulse_ns"] * HZ / 12 if pulse <= step < pulse + 12 else 0.0
        )
        mj.mj_step(m, d)
        rec.capture(d, policy.phase)
        rec.rows["bean_xpos"].append(d.xpos[beans].astype(np.float32))
    return rec.finish()


if __name__ == '__main__':
    label = sys.argv[1]
    paired = label == 'paired'
    trials = range(200, 210) if paired else [3, 5, 7, 0, 1, 2]
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in trials:
        base = ROOT / label
        if paired:
            rows.append(run(base / 'heuristic' / str(seed), seed, 'heuristic'))
        rows.append(candidate(base / 'compliant_release' / f'{seed:03}', seed))
        dump(REPORT / f'{label}.json', rows)
        print(seed, [(r['verified'], r['unsupported_steps']) for r in rows[-(2 if paired else 1):]], flush=True)
