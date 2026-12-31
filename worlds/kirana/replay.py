"""Inspect the five measured G1 state tracks or export an uninterrupted audit film."""

import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .g1 import SPACING, build


def model(root):
    metadata = json.loads((root / "meta.json").read_text())
    tree = ET.fromstring(build(metadata["stations"]))
    world = tree.find("worldbody")

    # The following retail backdrop is visual only. It never enters the solver.
    def brick(x, y, z, w, h, d, color):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} {y} {z}",
            size=f"{w} {h} {d}",
            rgba=color + " 1",
            contype="0",
            conaffinity="0",
        )

    cream = ".95 .78 .49"
    teak = ".34 .15 .08"
    red = ".81 .09 .03"
    green = ".025 .31 .23"
    gold = ".92 .51 .08"
    brick(-1.05, 2.78, 1.1, 0.05, 4.3, 1.27, teak)
    for i in range(7):
        z = 0.08 + 0.285 * i
        brick(-0.86, 2.78, z, 0.2, 4.25, 0.019, green)
        for j in range(54):
            brick(
                -0.81,
                -1.2 + j * 0.15,
                z + 0.13,
                0.114,
                0.065,
                0.108,
                [red, gold, cream, green, ".12 .4 .65"][(i + j // 3) % 5],
            )
            brick(-0.691, -1.2 + j * 0.15, z + 0.13, 0.005, 0.04, 0.021, cream)
    for k in range(38):
        brick(
            -0.65, -1.31 + 0.22 * k, 2.042, 0.37, 0.11, 0.053, red if k % 2 else cream
        )
    brick(-0.8, 2.78, 2.25, 0.12, 4.25, 0.15, red)
    world.find("geom[@name='floor']").set("rgba", ".39 .32 .29 1")
    world.find("geom[@name='floor']").set("size", "0 0 .05")
    world.find("light").attrib.update(
        pos="1.6 2.72 4.3", dir="-.32 0 -1", directional="true", diffuse=".25 .23 .19"
    )
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    m.vis.global_.fovy = 26
    m.vis.global_.offwidth = 1440
    m.vis.global_.offheight = 600
    m.vis.quality.offsamples = 2
    m.vis.quality.shadowsize = 1024
    m.vis.headlight.ambient[:] = 0.4
    m.vis.headlight.diffuse[:] = 0.65
    return m


def camera(cam, station=0):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.19, SPACING * (station - 1 if station else 2), 0.98)
    cam.distance = 2.55 if station else 7.14
    cam.azimuth = 153 if station else 170
    cam.elevation = -14 if station else -3


def playback(m, d, states):
    import mujoco.viewer

    state = {"speed": 1.0, "target": 0}

    def key(k):
        if k == 32:
            state["speed"] = 1.0 - state["speed"]
        elif 48 <= k <= 53:
            state["target"] = k - 48

    with mujoco.viewer.launch_passive(
        m, d, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as view:
        t = 0
        prev = time.monotonic()
        while view.is_running():
            now = time.monotonic()
            t += (now - prev) * state["speed"]
            prev = now
            with view.lock():
                if state["target"] is not None:
                    camera(view.cam, state["target"])
                    state["target"] = None
                d.qpos[:] = states[int(t * 60) % len(states)]
                mj.mj_forward(m, d)
            view.sync()
            time.sleep(0.006)


def film(root, m, d, states, out, still):
    info = json.loads((root / "results.json").read_text())
    data = []
    for i in range(5):
        s = root / f"station{i + 1}"
        names = json.loads((s / "meta.json").read_text())["geom_names"]
        with np.load(s / "audit.npz") as a:
            pos = a["watch_xpos"][:, 0, 2]
            c = a["contacts"]

            def load(name, names=names, c=c, pos=pos):
                rows = c[
                    (
                        (c[:, 1] == names.index(name))
                        & (c[:, 2] == names.index("cardboard"))
                    )
                    | (
                        (c[:, 2] == names.index(name))
                        & (c[:, 1] == names.index("cardboard"))
                    )
                ]
                return np.bincount(
                    rows[:, 0].astype(int), weights=rows[:, 9], minlength=len(pos)
                )

            data.append(
                (
                    (pos - pos[0]) * 1000,
                    load("left_pad"),
                    load("right_pad"),
                    load("bay"),
                )
            )
    cam = mj.MjvCamera()
    camera(cam)

    def label(text, x, y, scale, col=(234, 245, 249), w=1):
        cv2.putText(
            frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, w, cv2.LINE_AA
        )

    mint = (129, 243, 203)
    muted = (159, 185, 202)
    with mj.Renderer(m, 600, 1440, max_geom=3600) as render:
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        if not still:
            pipe = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1440x810",
                    "-r",
                    "30",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "3",
                    "-crf",
                    "17",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                stdin=subprocess.PIPE,
            )
        for j in [205] if still else range(0, len(states), 2):
            d.qpos[:] = states[j]
            mj.mj_forward(m, d)
            render.update_scene(d, camera=cam, scene_option=opt)
            frame = np.zeros((810, 1440, 3), dtype=np.uint8)
            frame[:] = (9, 21, 34)
            frame[55:655] = render.render()
            label("NUKKAD KIRANA    /    FIVE UNITREE G1s", 24, 36, 0.72, mint, 2)
            label(
                "MUJOCO     /     600 Hz     /     " + info["mode"],
                740,
                35,
                0.57,
                muted,
            )
            label(f"{j / 60:04.2f} s", 1321, 36, 0.69)
            for i, (r, measure) in enumerate(zip(info["results"], data)):
                x = 19 + 288 * i
                k = j * 10
                z, l, h, shelf = [v[k] for v in measure]
                label(
                    f"G1-{i + 1}   #{r['order']}   {r['label']}", x, 690, 0.57, mint, 2
                )
                label(f"Lift   {max(z, 0):3.0f} mm", x, 721, 0.55)
                label(f"Pads  {l:4.1f} / {h:4.1f} N", x, 751, 0.54)
                label(f"Shelf load   {shelf:4.1f} N", x, 781, 0.51, muted)
            if still:
                cv2.imwrite(str(out), frame[:, :, ::-1])
            else:
                pipe.stdin.write(frame.tobytes())
        if not still:
            pipe.stdin.close()
            assert pipe.wait() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    m = model(args.root)
    d = mj.MjData(m)
    with np.load(args.root / "trajectories.npz") as archive:
        states = archive["qpos"]
    if args.out:
        film(args.root, m, d, states, args.out, args.still)
    else:
        playback(m, d, states)
