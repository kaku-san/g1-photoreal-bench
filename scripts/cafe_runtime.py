"""Camera replay for training, and closed-loop evaluation. No teacher calls after reset."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np

from core.record import Recorder
from core.stress import sample_seed, velocity
from policies.heuristic_v2 import CafePolicy
from scripts.cafe_teacher import observe
from worlds.cafe.physics import HZ, model

KEYS = ("head", "right_wrist")
SIDE = 128


def rgb(renderer, d):
    views = []
    for cam in ("head_cam", "right_wrist"):
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        views.append(renderer.render().copy())
    return np.stack(views)


def render_demo(seed):
    assert 0 <= seed < 80 and os.environ["MUJOCO_GL"] == "egl"
    with np.load(f"demos/{seed:03}.npz") as f:
        assert int(f["seed"]) == seed and bool(f["verified"])
        poses = f["pose"]
    m = model(seed)
    d = mj.MjData(m)
    images = []
    with mj.Renderer(m, height=SIDE, width=SIDE) as renderer:
        for q in poses:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            images.append(rgb(renderer, d))
    data = np.stack(images)
    assert data.shape == (112, 2, SIDE, SIDE, 3) and data.std() > 2
    np.save(f"views/{seed:03}.npy", data)
    return seed


def evaluate(seed, act):
    assert 100 <= seed < 200 and os.environ["MUJOCO_GL"] == "egl"
    s = sample_seed(seed)
    m = model(seed)
    d = mj.MjData(m)
    reset = CafePolicy()
    d.ctrl[:] = reset.act({}, 0.0)
    d.qpos[: m.nu] = reset.ik.k.qpos
    del reset
    mj.mj_forward(m, d)
    watch = ["item", "tray"] + [f"clutter{i}" for i in range(s["clutter_count"])]
    out = Path(f"held/{seed:03}")
    rec = Recorder(
        m, out, "cafe", seed, "ACT", meta={"stress": s, "Hz_policy": 20}, watch=watch
    )
    slide = m.joint("slide").dofadr[0]
    item = m.body("item").id
    beans = np.array([m.body(f"drop{k}_{j}").id for k in range(4) for j in range(7)])
    pulse = round(s["impulse_time"] * HZ)
    # Observation updates at 20 Hz. Three successive 60 Hz targets per update.
    camera = mj.MjData(m)
    inputs = []
    with mj.Renderer(m, height=SIDE, width=SIDE) as renderer:
        for k in range(3360):
            if k % 30 == 0:
                camera.qpos[:] = d.qpos
                mj.mj_forward(m, camera)
                inputs.append(observe(m, d))
                u = act(rgb(renderer, camera), inputs[-1], k // 30)
                assert np.isfinite(u).all() and u.shape == (3, 31)
            if k % 10 == 0:
                d.ctrl[:] = u[k % 30 // 10]
            d.qfrc_applied[slide] = np.clip(
                375 * (velocity(s, k / HZ) - d.qvel[slide]), -72, 72
            )
            d.xfrc_applied[item, 0] = (
                s["impulse_ns"] * HZ / 12 if pulse <= k < pulse + 12 else 0.0
            )
            mj.mj_step(m, d)
            rec.capture(d, "ACT")
            rec.rows["bean_xpos"].append(d.xpos[beans].astype(np.float32))
    np.save(out / "state.npy", inputs)
    return rec.finish()
