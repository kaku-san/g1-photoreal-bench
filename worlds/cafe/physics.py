"""Bimanual café with a powered counter and independently simulated beans."""

from xml.etree.ElementTree import SubElement as add
from xml.etree.ElementTree import tostring

import mujoco as mj
import numpy as np

from core.robot import tree
from core.stress import sample_seed, velocity
from fixtures import body, vec
from policies.heuristic_v2 import DEST, HANDLE, SLIDE, TRAY_H, CafePolicy

HZ = 600
N = 16


def solid(parent, name, kind, p, size, mass, color, mu=1.0, **kwargs):
    return add(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=vec(p),
        size=vec(size),
        mass=str(mass),
        rgba=color,
        solref=".006 1",
        friction=f"{mu} .004 .0002",
        **kwargs,
    )


def glass(world, s):
    start = np.array(s["start"])
    obj = body(world, "item", start)
    r, h, mu = s["radius"], s["height"], s["friction"]
    shell = s["mass"] * 0.6
    color = ".72 .92 1 .42"
    solid(
        obj,
        "cupbase",
        "cylinder",
        (0, 0, 0.003),
        (r, 0.003),
        shell * 0.375,
        color,
        mu,
        priority="1",
        condim="4",
    )
    for i in range(N):
        angle = i * 2 * np.pi / N
        x, y = (r - 0.002) * np.array([np.cos(angle), np.sin(angle)])
        q = vec((np.cos(angle / 2), 0, 0, np.sin(angle / 2)))
        width = r * np.tan(np.pi / N)
        solid(
            obj,
            f"wall{i}",
            "box",
            (x, y, (h + 0.006) / 2),
            (0.002, width, (h - 0.006) / 2),
            shell * 0.625 / N,
            color,
            mu,
            quat=q,
            priority="1",
            condim="4",
        )
        solid(
            obj,
            f"rim{i}",
            "box",
            (x, y, h - 0.002),
            (0.0023, width, 0.002),
            0,
            "1 .02 .88 1",
            quat=q,
            contype="0",
            conaffinity="0",
        )
    for k in range(4):
        for j in range(7):
            angle = j * np.pi / 3 + k * 0.24
            radius = 0.0188 if j < 6 else 0
            name = f"drop{k}_{j}"
            pos = start + [
                radius * np.cos(angle),
                radius * np.sin(angle),
                0.0155 + 0.0185 * k,
            ]
            solid(
                body(world, name, pos),
                name,
                "sphere",
                (0, 0, 0),
                (0.009,),
                s["mass"] * 0.4 / 28,
                ".32 .125 .045 1",
            )


def build_mjcf(seed=0):
    s = sample_seed(seed)
    root = tree(free_base=False, gravcomp=False)
    root.find("option").attrib.update(solver="Newton", iterations="8")
    world = root.find("worldbody")
    source = add(world, "body", name="source", pos=".372 -.248 .8")
    add(source, "joint", name="slide", type="slide", axis="1 0 0")
    solid(
        source, "source", "box", (0, 0, -0.018), (0.333, 0.11, 0.018), 8, ".44 .23 .1 1"
    )
    dest = add(world, "body", name="dest", pos=vec(DEST))
    solid(
        dest,
        "dest",
        "box",
        (0, 0.105, -0.018),
        (0.181, 0.20, 0.018),
        8,
        ".22 .25 .24 1",
        0.28,
    )
    tray = body(world, "tray", DEST + [0.0, SLIDE, 0.0001])
    solid(
        tray,
        "tray",
        "box",
        (0, 0.035, TRAY_H / 2),
        (0.086, 0.118, TRAY_H / 2),
        0.26,
        ".07 .35 .47 1",
        0.28,
    )
    solid(
        tray,
        "handle",
        "cylinder",
        (0, HANDLE, TRAY_H + 0.042),
        (0.034, 0.042),
        0.055,
        ".09 .42 .49 1",
    )
    for i in range(s["clutter_count"]):
        dx = s["clutter_dx"]
        x, y = s["start"][:2]
        positions = [
            (x + dx, y),
            (x + dx, y + (0.063 if y < -0.248 else -0.063)),
            (x + dx + 0.062, y),
        ]
        p = positions[i]
        can = body(world, f"clutter{i}", [p[0], p[1], 0.8001])
        solid(
            can,
            f"can{i}",
            "cylinder",
            (0, 0, 0.052),
            (0.026, 0.052),
            0.205,
            ".92 .71 .42 1",
        )
        solid(
            can,
            f"lid{i}",
            "cylinder",
            (0, 0, 0.108),
            (0.027, 0.005),
            0.021,
            ".24 .29 .28 1",
        )
    glass(world, s)
    add(world, "geom", name="floor", type="plane", size="2 2 .1", rgba=".3 .27 .24 1")
    add(world, "light", pos=".5 -1 2", dir="-.2 .4 -1")
    return tostring(root, encoding="unicode")


def model(seed=0):
    return mj.MjModel.from_xml_string(build_mjcf(seed))


def run(out, seed=0, mode="oracle", *, matched=False, **kwargs):
    from core.record import Recorder

    if mode not in ("oracle", "heuristic", "vision", "astra_vision"):
        raise ValueError(mode)
    s = sample_seed(seed)
    m = model(seed)
    d = mj.MjData(m)
    policy = CafePolicy(reactive=mode == "heuristic")
    if matched:
        assert mode == "vision"
        policy.pace = 1.0  # Match the original Astra fallback, even on a timeout.
    d.ctrl[:] = policy.act({}, 0.0)
    d.qpos[: m.nu] = policy.ik.k.qpos
    mj.mj_forward(m, d)
    watch = ["item", "tray"] + [f"clutter{i}" for i in range(s["clutter_count"])]
    rec = Recorder(m, out, "cafe", seed, mode, meta={"stress": s, **({"carry_s": 1.0} if matched else {})}, watch=watch)
    vision = None
    if mode in ("vision", "astra_vision"):
        from core.vision import Observer

        vision = Observer(m, out, live=mode == "astra_vision")
    slide = m.joint("slide").dofadr[0]
    item = m.body("item").id
    beans = np.array([m.body(f"drop{k}_{j}").id for k in range(4) for j in range(7)])
    pulse = round(s["impulse_time"] * HZ)
    try:
        for step in range(round(5.6 * HZ)):
            t = step / HZ
            if step % 10 == 0:
                if vision is None:
                    rim = d.xpos[item] + d.xmat[item].reshape(3, 3)[:, 2] * (
                        s["height"] - 0.002
                    )
                else:
                    rim = vision.estimate(d, step)
                    if mode == "astra_vision":
                        policy.pace = float(
                            np.clip(vision.action.get("pace", 1.0), 0.84, 1.19)
                        )
                        policy.seat = float(
                            np.clip(vision.action.get("seat", 0.011), 0.001, 0.016)
                        )
                obs = {
                    "rim": rim,
                    "qpos": d.qpos[: m.nu].copy(),
                    "right_force": d.sensor("right_force").data.copy(),
                }
                d.ctrl[:] = policy.act(obs, t)
            d.qfrc_applied[slide] = np.clip(
                375 * (velocity(s, t) - d.qvel[slide]), -72, 72
            )
            d.xfrc_applied[item, 0] = (
                s["impulse_ns"] * HZ / 12 if pulse <= step < pulse + 12 else 0.0
            )
            mj.mj_step(m, d)
            rec.capture(d, policy.phase)
            rec.rows["bean_xpos"].append(d.xpos[beans].astype(np.float32))
    finally:
        if vision is not None:
            vision.close()
    return rec.finish()
