"""Live, interactive shelf-to-customer MuJoCo simulation."""

import argparse
import copy
import secrets
import time
from pathlib import Path
from queue import SimpleQueue

import mujoco as mj
import numpy as np

from core.record import dump

from .checkout_view import INK, JADE, OAK, PALS, PINK, SKIN, YELLOW, scene_style
from .service import HZ, px
from .shelf import AISLE, DURATION, RACK, SPACING, Shift


def shop(scene, m, tickets):
    """Only static decoration and customers. All three packs are actual collision bodies."""
    identity = np.eye(3)
    front = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    face = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

    def add(pos, half, color, kind=mj.mjtGeom.mjGEOM_BOX, angle=identity, texture=None):
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            kind,
            np.asarray(half, float),
            np.asarray(pos, float),
            angle.ravel(),
            np.asarray([*color, 1], np.float32),
        )
        if texture is not None:
            g.matid = m.mat("shop" + str(texture)).id
        scene.ngeom += 1
        return g

    def oval(pos, half, c):
        return add(pos, half, c, mj.mjtGeom.mjGEOM_ELLIPSOID)

    def limb(a, b, c, r):
        g = add(a, (r, r, r), c, mj.mjtGeom.mjGEOM_CAPSULE)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, r, np.array(a), np.array(b))

    white = (1, 1, 1)
    for j in range(21):
        add((1, j * 0.62 - 1.24, 0.0002), (4, 0.002, 0.0002), OAK)
    for j in range(13):
        add((j * 0.62 - 2.48, 4.7, 0.0002), (0.002, 6.3, 0.0002), OAK)
    for i, o in enumerate(tickets):
        y = SPACING * i
        desk = o["dest"] + 0.385
        dy = y + AISLE
        add((desk + 0.02, dy, 0.38), (0.231, 0.36, 0.38), JADE)
        add((desk + 0.02, dy, 0.762), (0.252, 0.376, 0.01), OAK)
        add((desk - 0.22, dy, 0.65), (0.01, 0.355, 0.03), YELLOW)
        add((0.405, y - 0.466, RACK - 0.073), (0.207, 0.124, 0.041), JADE)
        # Packed inventory above a solid plinth. Only the loose shelf stock can be picked.
        for row in range(3):
            z = 0.257 + 0.188 * row
            add((0.405, y - 0.466, z), (0.205, 0.135, 0.011), OAK)
            for col in range(4):
                add(
                    (0.26 + 0.096 * col, y - 0.573, z + 0.096),
                    (0.044, 0.082, 0.016),
                    white,
                    angle=face,
                    texture=(col + row + i) % 8,
                )
        add((-0.01, y - 0.919, 1.01), (0.89, 0.081, 1.02), JADE)
        for j in range(5):
            z = 0.14 + 0.30 * j
            add((0, y - 0.77, z), (0.87, 0.071, 0.018), OAK)
            for l in range(8):
                add(
                    (-0.745 + l * 0.212, y - 0.77, z + 0.15),
                    (0.096, 0.126, 0.054),
                    white,
                    angle=face,
                    texture=(j + l + i) % 8,
                )
        add(
            (0, y - 0.78, 1.81),
            (0.874, 0.139, 0.028),
            white,
            angle=face,
            texture="sign",
        )
        add((0, y - 0.74, 2.002), (0.91, 0.126, 0.044), PINK)
        for j in range(11):
            oval(
                (-0.83 + 0.166 * j, y - 0.66, 1.995 - 0.064 * abs(np.sin(j * 0.94))),
                (0.046, 0.045, 0.052),
                YELLOW if j % 2 else PALS[0],
            )
        # Shop wall behind the starting line.
        add((-2.02, y, 1.05), (0.08, SPACING / 2, 1.07), JADE)
        add((-1.924, y, 1.82), (1.12, 0.171, 0.015), white, angle=front, texture="sign")
        for j in range(4):
            for l in range(8):
                add(
                    (-1.875, y - 0.99 + l * 0.282, 0.26 + j * 0.36),
                    (0.13, 0.169, 0.057),
                    white,
                    angle=front,
                    texture=(j + l + 2 * i) % 8,
                )
        x = desk + 0.52
        shirt = PALS[i]
        for sign in [-1, 1]:
            limb((x, dy + 0.10 * sign, 0.08), (x, dy + 0.10 * sign, 0.82), INK, 0.079)
            oval((x - 0.05, dy + 0.1 * sign, 0.062), (0.132, 0.078, 0.059), INK)
            limb(
                (x, dy + 0.16 * sign, 1.24),
                (x - 0.077, dy + 0.24 * sign, 0.987),
                shirt,
                0.069,
            )
            limb(
                (x - 0.077, dy + 0.24 * sign, 0.987),
                (x - 0.267, dy + 0.217 * sign, 0.864),
                SKIN,
                0.043,
            )
            oval((x - 0.278, dy + sign * 0.215, 0.86), (0.066, 0.048, 0.037), SKIN)
            oval((x - 0.116, dy + sign * 0.046, 1.46), (0.01, 0.01, 0.015), INK)
        oval((x, dy, 1.02), (0.16, 0.226, 0.365), shirt)
        oval((x, dy, 1.46), (0.129, 0.114, 0.169), SKIN)
        oval((x + 0.033, dy, 1.546), (0.127, 0.117, 0.11), INK)
        for j in range(5):
            add((0.89 + j * 0.32, dy, 0.001), (0.084, 0.012, 0.001), YELLOW)


def camera(cam, s, focus, mode):
    if not focus:
        cam.azimuth = 149
        cam.elevation = -57
        cam.distance = 13.45
        cam.lookat[:] = [0.92, 4.82, 0.55]
        return
    i = focus - 1
    y = i * SPACING
    x, now, _ = s.d.body(px(i) + "pelvis").xpos
    a = s.driver.approach[i]
    t = s.k / HZ
    pick = a is not None and 0.67 < t - a < 8.99
    if mode == "hands" or (mode == "follow" and pick):
        cam.lookat[:] = [0.406, y - 0.24, 0.95]
        cam.distance = 1.16
        cam.azimuth = 168
        cam.elevation = -38
    elif s.driver.stop[i] is not None:
        cam.lookat[:] = [x + 0.513, now, 1.036]
        cam.distance = 1.89
        cam.azimuth = 90
        cam.elevation = -24
    else:
        cam.lookat[:] = [x + 0.21, now, 0.785]
        cam.azimuth = 217 if not s.driver.route[i] else 109
        cam.elevation = -17
        cam.distance = 2.48 if not s.driver.route[i] else 2.21


def labels(s, focus, paused=False, done=False):
    names = [f"NUKKAD KIRANA    /    {s.seed}"]
    info = [f"{s.k / HZ:.1f} s" + ("   PAUSED" if paused else "")]
    for i, a in enumerate(s.mon):
        ticket = a.o
        names.append(f"G1-{i + 1}   {ticket['guest']}")
        step = "Waiting"
        if s.k / HZ >= ticket["arrival"]:
            step = "Walking to shelf"
        if a.walked:
            step = f"Packing  {len(a.last_inside)}/2"
        if s.driver.packed[i]:
            step = "Taking bag"
        if a.picked:
            step = "Carrying"
        if s.driver.abort[i]:
            step = "Review grip"
        if s.driver.stop[i]:
            step = "At counter"
        if a.seated >= HZ // 2 or done:
            step = "Delivered" if a.result(s.d)["delivered"] else "Review"
        info.append(step)
    msgs = [
        (None, None, "\n".join(names), "\n".join(info)),
        (
            None,
            mj.mjtGridPos.mjGRID_BOTTOMLEFT,
            "1-5  Follow     0  Overview     C  Shelf     F  Free camera\nSpace  Pause / resume     R  Repeat     N  New customers",
            None,
        ),
    ]
    if focus:
        a = s.mon[focus - 1]
        items = [f"ORDER {a.o['order']}   /   {a.o['guest']}"]
        states = [""]
        for j, r in a.events.items():
            items.append(r["product"])
            states.append(
                "In bag"
                if j in a.last_inside
                else "Missed"
                if done or (s.driver.abort[focus - 1] and r["lift"])
                else "Lifted"
                if r["lift"]
                else "Gripped"
                if r["pinch"]
                else "On list"
            )
        msgs.append(
            (None, mj.mjtGridPos.mjGRID_TOPRIGHT, "\n".join(items), "\n".join(states))
        )
    if done:
        msgs.append(
            (
                None,
                mj.mjtGridPos.mjGRID_BOTTOMRIGHT,
                "Shift complete     /     N for new orders",
                None,
            )
        )
    return msgs


def main(seed, once=False):
    import mujoco.viewer

    s = Shift(seed)
    queue = SimpleQueue()
    m = copy.copy(s.m)
    scene_style(m)
    d = mj.MjData(m)
    focus = 1
    mode = "follow"
    paused = False
    saved = False

    def draw(win, reset=False):
        with win.lock():
            if reset:
                m.body_pos[:] = s.m.body_pos
                win.user_scn.ngeom = 0
                shop(win.user_scn, m, s.tickets)
                win.opt.geomgroup[3:] = 0
            d.qpos[:] = s.d.qpos
            d.qvel[:] = s.d.qvel
            d.ctrl[:] = s.d.ctrl
            mj.mj_forward(m, d)
            if mode != "free":
                camera(win.cam, s, focus, mode)
        win.set_texts(labels(s, focus, paused, saved))
        win.sync()

    def setup(win):
        print("Serving", s.seed, flush=True)
        draw(win, True)
        return time.monotonic()

    with mujoco.viewer.launch_passive(
        m, d, key_callback=queue.put, show_left_ui=False, show_right_ui=False
    ) as win:
        clock = setup(win)
        while win.is_running():
            while not queue.empty():
                key = queue.get()
                if key in (78, 82):
                    if key == 78:
                        seed = secrets.randbelow(9000) + 1000
                    s = Shift(seed)
                    paused = saved = False
                    clock = setup(win)
                elif key == 32 and not saved:
                    paused = not paused
                elif 48 <= key <= 53:
                    focus = key - 48
                    mode = "follow"
                elif key == 67:
                    focus = focus or 1
                    mode = "hands"
                elif key == 70:
                    mode = "free"
            if saved or paused:
                clock = time.monotonic() - s.k / HZ
                draw(win)
                time.sleep(0.04)
                continue
            for _ in range(16):
                s.step()
            draw(win)
            if s.k >= DURATION * HZ:
                summary = s.report()
                out = Path(f"runs/kirana/live-shelf-{seed}")
                out.mkdir(parents=True, exist_ok=True)
                dump(out / "shift.json", summary)
                print(
                    "Delivered",
                    sum(r["delivered"] for r in summary["results"]),
                    "of 5. Saved",
                    out,
                    flush=True,
                )
                saved = True
                if once:
                    break
            time.sleep(max(0, clock + s.k / HZ - time.monotonic()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--once", action="store_true")
    main(**vars(ap.parse_args()))
