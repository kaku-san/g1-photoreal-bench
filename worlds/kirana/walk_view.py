"""Continuous camera, recorded ground reaction forces and step counts."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .walk import DEST, SPACING, N, make_model
from .walk_audit import swings


def scene(root):
    meta = json.loads((root / "meta.json").read_text())
    m = make_model(meta["stations"])
    m.geom("floor").size[:2] = 0
    m.geom("floor").rgba[:] = [0.25, 0.24, 0.19, 1]
    m.light_directional[0] = 1
    m.light_pos[0] = [2, 2.78, 6]
    m.light_dir[0] = [-0.25, 0.2, -1]
    m.light_diffuse[0] = [0.31, 0.27, 0.24]
    m.vis.headlight.ambient[:] = 0.49
    m.vis.headlight.diffuse[:] = 0.38
    m.vis.quality.shadowsize = 1024
    m.vis.quality.offsamples = 1
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 540
    return m


def paint(s):
    def tile(x, y, w, h, color):
        g = s.geoms[s.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_BOX,
            np.array([w / 2, h / 2, 0.0005]),
            np.array([x, y, 0.001]),
            np.eye(3).ravel(),
            np.array([*color, 1], np.float32),
        )
        s.ngeom += 1

    for i in range(N):
        y = SPACING * i
        tile(DEST, y, 0.59, 0.89, [0.03, 0.43, 0.32])
        for j in range(9):
            for sign in [-1, 1]:
                tile(0.08 + 0.36 * j, y + sign * 0.55, 0.19, 0.019, [1, 0.72, 0.14])


def aim(cam, m, follow):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    if follow:
        cam.distance = 2.38
        cam.azimuth = 105
        cam.elevation = -8
        cam.lookat[:] = [0.0, (follow - 1) * SPACING, 0.67]
    else:
        cam.distance = 6.15
        cam.azimuth = 0
        cam.elevation = -41
        cam.lookat[:] = [1.91, 2.78, 0.43]


def interactive(m, d, q):
    import mujoco.viewer

    options = {"go": True, "camera": 0, "follow": 0}

    def key(k):
        if k == 32:
            options["go"] = not options["go"]
        if 48 <= k <= 53:
            options["camera"] = k - 48

    with mujoco.viewer.launch_passive(
        m, d, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        t = 0
        last = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if options["go"]:
                t += now - last
            last = now
            with viewer.lock():
                d.qpos[:] = q[int(t * 50) % len(q)]
                mj.mj_forward(m, d)
                if options["camera"] is not None:
                    options["follow"] = options["camera"]
                    aim(viewer.cam, m, options["follow"])
                    options["camera"] = None
                if options["follow"]:
                    i = options["follow"] - 1
                    viewer.cam.lookat[0] = d.qpos[68 * i] + 0.1
                viewer.user_scn.ngeom = 0
                paint(viewer.user_scn)
            viewer.sync()
            time.sleep(0.007)


def render(m, d, q, loads, feet, out):
    cam = mj.MjvCamera()
    aim(cam, m, 0)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    counts = [
        np.array([e[0] for e in swings(loads[:, i], feet[:, i])]) for i in range(5)
    ]

    def label(text, x, y, size=0.51, color=(244, 245, 237), bold=1):
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            bold,
            cv2.LINE_AA,
        )

    still = out.suffix == ".png"
    with mj.Renderer(m, 540, 1280, max_geom=1800) as renderer:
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
                    "1280x720",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "3",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                stdin=subprocess.PIPE,
            )
        for j in [126] if still else range(0, len(q), 2):
            d.qpos[:] = q[j]
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            paint(renderer.scene)
            frame = np.zeros((720, 1280, 3), np.uint8)
            frame[:] = [9, 21, 34]
            frame[48:588] = renderer.render()
            label("NUKKAD KIRANA   /   WALK TO PICKUP", 23, 32, 0.7, (133, 243, 206), 2)
            label(
                "FOOT LOAD    /    LEFT + RIGHT    /    NEWTONS",
                601,
                31,
                0.51,
                (188, 209, 223),
            )
            label(f"{j / 50:.2f} s", 1165, 32, 0.68)
            # The camera looks towards +X, so robot 5 is on the left.
            for i in range(N):
                x = 18 + 256 * (4 - i)
                step = int(np.sum(counts[i] <= j * 4))
                label(
                    f"G1-{i + 1}      {step:2d} steps", x, 620, 0.62, (230, 244, 255), 2
                )
                for side, col in enumerate([(133, 243, 206), (255, 201, 105)]):
                    f = loads[j * 4, i, side]
                    y = 637 + 23 * side
                    label("LR"[side], x, y + 10, 0.48, col)
                    cv2.rectangle(
                        frame, (x + 23, y), (x + 164, y + 9), (42, 62, 80), -1
                    )
                    if f > 0:
                        cv2.rectangle(
                            frame,
                            (x + 23, y),
                            (x + 23 + int(min(1, f / 550) * 141), y + 9),
                            col,
                            -1,
                        )
                    label(f"{f:4.0f} N", x + 170, y + 10, 0.46, col)
                label(f"{q[j, 68 * i]:.2f} m forward", x, 701, 0.5)
            if still:
                cv2.imwrite(str(out), frame[:, :, ::-1])
            else:
                pipe.stdin.write(frame.tobytes())
        if not still:
            pipe.stdin.close()
            assert pipe.wait() == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/kirana/walk"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    m = scene(args.root)
    d = mj.MjData(m)
    with np.load(args.root / "trajectories.npz") as a:
        q = a["qpos"]
        if len(q) == 1400:
            q = q[::4]
        if args.out:
            render(m, d, q, a["loads"], a["feet"], args.out)
        else:
            interactive(m, d, q)
