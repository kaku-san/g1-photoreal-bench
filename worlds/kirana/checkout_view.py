"""An isolated display for the live simulation. No viewer input can move goods."""

import time

import mujoco as mj
import numpy as np

from .service import SEP, px

JADE = (0.025, 0.36, 0.25)
PINK = (0.85, 0.09, 0.24)
YELLOW = (1, 0.68, 0.035)
OAK = (0.53, 0.32, 0.18)
MILK = (0.91, 0.86, 0.7)
INK = (0.052, 0.075, 0.106)
BLU = (0.075, 0.37, 0.70)
SKIN = (0.69, 0.39, 0.22)
PALS = [(0.98, 0.31, 0.05), BLU, MILK, PINK, JADE]


def scene_style(m):
    m.geom("floor").size[:2] = 0
    m.geom("floor").rgba[:] = [0.295, 0.245, 0.187, 1]
    m.light_directional[0] = 1
    m.light_pos[0] = [1.8, 3.1, 6]
    m.light_dir[0] = [-0.22, 0.08, -1]
    m.light_diffuse[0] = 0.33
    m.vis.headlight.ambient[:] = 0.49
    m.vis.quality.shadowsize = 1024
    m.vis.quality.offsamples = 1
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 900


def overview(camera):
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 10.15
    camera.azimuth = 90
    camera.elevation = -60
    camera.lookat[:] = [1.88, 3.03, 0.57]


def display_list(scene, tickets):
    """Draw the counter, guests and aisle marks. The actual baskets, gates, pads, tray and stock come from MuJoCo."""
    identity = np.eye(3).ravel()

    def draw(pos, size, color, kind=mj.mjtGeom.mjGEOM_BOX):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            kind,
            np.array(size, dtype=float),
            np.array(pos, dtype=float),
            identity,
            np.array([*color, 1], np.float32),
        )
        scene.ngeom += 1
        return geom

    def oval(pos, size, color):
        return draw(pos, size, color, mj.mjtGeom.mjGEOM_ELLIPSOID)

    def link(a, b, color, r):
        g = draw(a, (r, r, r), color, mj.mjtGeom.mjGEOM_CAPSULE)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, r, np.array(a), np.array(b))

    for i, o in enumerate(tickets):
        y = SEP * i
        x = o["dest"] + 0.385
        for s in (-1, 1):
            for j in range(8):
                draw(
                    (0.265 + j * 0.312, y + s * 0.57, 0.001),
                    (0.092, 0.009, 0.001),
                    YELLOW,
                )
        draw((0.395, y - 0.282, 0.03), (0.116, 0.47, 0.028), OAK)
        if o.get("bagging"):
            draw((0.70, y - 0.585, 0.775), (0.465, 0.11, 0.037), OAK)
            for leg in [0.29, 1.1]:
                draw((leg, y - 0.59, 0.37), (0.03, 0.07, 0.37), JADE)
        else:
            draw((0.189, y - 0.566, 0.58), (0.044, 0.148, 0.58), JADE)
            draw((0.197, y - 0.564, 1.16), (0.066, 0.16, 0.023), PINK)
        draw((x + 0.237, y, 0.351), (0.413, 0.313, 0.351), JADE)
        draw((x + 0.237, y, 0.733), (0.446, 0.336, 0.034), OAK)
        draw((x - 0.218, y, 0.55), (0.012, 0.223, 0.083), YELLOW)
        shirt = PALS[i]
        for s in (-1, 1):
            link(
                (x + 0.89, y + 0.095 * s, 0.094),
                (x + 0.89, y + 0.095 * s, 0.83),
                INK,
                0.076,
            )
            oval((x + 0.83, y + 0.095 * s, 0.057), (0.129, 0.074, 0.059), INK)
            link(
                (x + 0.89, y + s * 0.15, 1.24),
                (x + 0.82, y + s * 0.23, 0.98),
                shirt,
                0.066,
            )
            link(
                (x + 0.82, y + s * 0.23, 0.98),
                (x + 0.59, y + s * 0.25, 0.85),
                SKIN,
                0.037,
            )
        oval((x + 0.89, y, 1.02), (0.136, 0.22, 0.368), shirt)
        oval((x + 0.89, y, 1.478), (0.123, 0.11, 0.159), SKIN)
        oval((x + 0.917, y, 1.555), (0.128, 0.117, 0.109), INK)
        for s in (-1, 1):
            oval((x + 0.775, y + 0.044 * s, 1.49), (0.008, 0.008, 0.013), INK)
        for j in range(6):
            zz = 0.125 + j * 0.269
            draw((-0.731, y, zz), (0.16, 0.753, 0.016), JADE)
            for slot in range(8):
                draw(
                    (-0.754, y + (slot - 3.5) * 0.179, zz + 0.126),
                    (0.127, 0.082, 0.108),
                    PALS[(slot // 2 + i + j) % 5],
                )


class Live:
    def __init__(self, m, tickets):
        import copy

        import mujoco.viewer

        self.m = copy.copy(m)
        scene_style(self.m)
        self.d = mj.MjData(self.m)
        self.tickets = tickets
        self.focus = 0
        self.paused = False
        self.home = True

        def key(k):
            if k == 32:
                self.paused = not self.paused
            if 48 <= k <= 53:
                self.focus = k - 48
                self.home = True

        self.win = mujoco.viewer.launch_passive(
            self.m, self.d, key_callback=key, show_left_ui=False, show_right_ui=False
        )
        with self.win.lock():
            display_list(self.win.user_scn, tickets)
            overview(self.win.cam)
            self.win.opt.geomgroup[3] = 0
        self.start = time.monotonic()

    def update(self, d, mon, t):
        if not self.win.is_running():
            return
        while self.paused and self.win.is_running():
            time.sleep(0.03)
            self.start = time.monotonic() - t
            self.win.sync()
        delay = self.start + t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        with self.win.lock():
            self.d.qpos[:] = d.qpos
            self.d.qvel[:] = d.qvel
            self.d.ctrl[:] = d.ctrl
            mj.mj_forward(self.m, self.d)
            if self.home:
                overview(self.win.cam)
                if self.focus:
                    self.win.cam.azimuth = 111
                    self.win.cam.elevation = -19
                    self.win.cam.distance = 2.46
                self.home = False
            if self.focus:
                i = self.focus - 1
                self.win.cam.lookat[:] = [
                    d.body(px(i) + "pelvis").xpos[0] + 0.37,
                    i * SEP,
                    0.83,
                ]
        names = ["NUKKAD KIRANA"]
        rows = [f"{t:.1f} s"]
        for i, r in enumerate(mon):
            o = r.order
            names.append(f"G1-{i + 1}    {o['guest']}")
            got = len(r.inside(d))
            if t < o["arrival"]:
                state = "Waiting"
            elif (
                d.body(px(i) + "guest").xpos[0] > o["dest"] + 0.835
                and r.released >= 40
                and r.correct(d)
            ):
                state = "Received"
            elif r.released > 0:
                state = "On tray"
            elif r.on:
                state = f"Grip | {len(r.steps)} steps"
            else:
                state = f"Packing {got}/{len(o['items'])}"
            rows.append(state)
        self.win.set_texts(
            [
                (None, None, "\n".join(names), "\n".join(rows)),
                (
                    None,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "0  overview    1-5  follow    Space  pause",
                    None,
                ),
            ]
        )
        self.win.sync()

    def close(self):
        self.win.close()
