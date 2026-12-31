"""Paired counter test for Ravi's five packs. Replay the actual physics on both sides."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .checkout_view import display_list, scene_style
from .service import HZ, RATE, model
from .service_video import BG, FAINT, GOLD, MINT, PAPER, encode, font
from .thaila import BagMonitor

ROOT = Path("results/kirana/thaila")
DURATION = 13


def comparison(still=False):
    data = [
        json.loads((ROOT / key / "meta.json").read_text())
        for key in ["control", "film"]
    ]
    assert [v["controller"] for v in data] == ["no-sweep", "thaila"]
    tickets = data[0]["tickets"]
    assert tickets[0]["order"] == 424 and all(
        {k: v for k, v in a.items() if k != "events"}
        == {k: v for k, v in b.items() if k != "events"}
        for a, b in zip(tickets, data[1]["tickets"], strict=True)
    )
    m = model(tickets, bagging=True)
    scene_style(m)
    states = []
    for key in ["control", "film"]:
        with np.load(ROOT / key / "controls.npz") as rec:
            d = mj.MjData(m)
            d.qpos[:] = rec["start"]
            mj.mj_forward(m, d)
            states.append((d, rec["ctrl"], rec["end"]))
    np.testing.assert_array_equal(states[0][0].qpos, states[1][0].qpos)
    monitor = BagMonitor(m, tickets[0])
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.395, -0.116, 0.958]
    cam.azimuth = 158
    cam.elevation = -54
    cam.distance = 0.699
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    view = mj.MjData(m)
    with mj.Renderer(m, height=468, width=624, max_geom=5000) as renderer:
        for k in range(HZ * data[0]["seconds"]):
            selected = (
                k == round(HZ * 4.62) if still else k < DURATION * HZ and k % 20 == 0
            )
            if selected:
                im = Image.new("RGB", (1248, 628), BG)
                pen = ImageDraw.Draw(im)
            for i, (d, ctrl, _) in enumerate(states):
                if k % (HZ // RATE) == 0:
                    d.ctrl[:] = ctrl[k // (HZ // RATE)]
                if selected:
                    view.qpos[:] = d.qpos
                    mj.mj_forward(m, view)
                    renderer.update_scene(view, camera=cam, scene_option=opt)
                    display_list(renderer.scene, tickets)
                    x = i * 624
                    im.paste(Image.fromarray(renderer.render()), (x, 64))
                    inside = monitor.inside(view)
                    label = ["Tray feed only", "Tray feed + G1 sweep"][i]
                    pen.text((x + 23, 17), label, [GOLD, MINT][i], font(26, True))
                    pen.text(
                        (x + 601, 18),
                        f"{len(inside)} / 5 in bag",
                        PAPER,
                        font(23, True),
                        anchor="ra",
                    )
                    entries = data[i]["results"][0]["bagging"]
                    count = sum(
                        r["contact_s"] is not None and r["contact_s"] < k / HZ
                        for r in entries
                    )
                    pen.text(
                        (x + 23, 546),
                        f"{count} of 5 packs touched by the hand at the bag",
                        PAPER,
                        font(20, True),
                    )
                mj.mj_step(m, d)
            if selected:
                pen.line((623, 0, 623, 570), fill=BG, width=3)
                pen.text(
                    (23, 587),
                    "RAVI    /    ORDER 424     •     SAME START AND TRAY TIMING",
                    FAINT,
                    font(17, True),
                )
                pen.text(
                    (1225, 585),
                    f"{k / HZ:05.2f} s     /     MUJOCO",
                    MINT,
                    font(19, True),
                    anchor="ra",
                )
                yield im
                if still:
                    return
        for d, _, end in states:
            np.testing.assert_allclose(d.qpos, end, atol=1e-7, rtol=1e-7)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    out = ap.parse_args().out
    encode(out, "1248x628", comparison(out.suffix == ".png"), 20 * DURATION)
