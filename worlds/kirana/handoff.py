"""A single paired diagnostic of the basket tip in lane three, seed 1101."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .checkout_view import display_list, scene_style
from .service import HZ, RATE, T, model
from .service_video import BG, GOLD, MINT, PAPER, encode, font


def comparison(first, second, still):
    tickets = json.loads((first / "meta.json").read_text())["tickets"]
    assert tickets[2]["order"] == 11014
    other = json.loads((second / "meta.json").read_text())["tickets"]
    assert all(
        {k: v for k, v in a.items() if k != "events"}
        == {k: v for k, v in b.items() if k != "events"}
        for a, b in zip(tickets, other, strict=True)
    )
    m = model(tickets)
    scene_style(m)
    streams = []
    for root in (first, second):
        rec = np.load(root / "controls.npz")
        d = mj.MjData(m)
        d.qpos[:] = rec["start"]
        mj.mj_forward(m, d)
        streams.append((d, rec["ctrl"], rec["end"]))
    view = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.lookat[:] = [3.20, 3.1, 0.97]
    cam.azimuth = 77
    cam.elevation = -26
    cam.distance = 1.08
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    with mj.Renderer(m, height=360, width=600, max_geom=5000) as renderer:
        for k in range(HZ * T):
            selected = k == 5480 if still else 4700 <= k < 5900 and k % 10 == 0
            if selected:
                im = Image.new("RGB", (1200, 474), BG)
                draw = ImageDraw.Draw(im)
            for i, (d, ctrl, end) in enumerate(streams):
                if k % (HZ // RATE) == 0:
                    d.ctrl[:] = ctrl[k // (HZ // RATE)]
                if selected:
                    view.qpos[:] = d.qpos
                    mj.mj_forward(m, view)
                    renderer.update_scene(view, camera=cam, scene_option=opt)
                    display_list(renderer.scene, tickets)
                    im.paste(Image.fromarray(renderer.render()), (i * 600, 56))
                    x = i * 600 + 20
                    title = ["Original release", "Wider arm clearance"][i]
                    tilt = np.degrees(
                        np.arccos(np.clip(view.body("s2_basket").xmat[8], -1, 1))
                    )
                    draw.text((x, 15), title, [GOLD, MINT][i], font(24, True))
                    draw.text(
                        (x + 560, 15), f"{tilt:.1f}° tilt", PAPER, font(22), anchor="ra"
                    )
                mj.mj_step(m, d)
            if selected:
                draw.text(
                    (20, 432),
                    "ASHA    /    ORDER 11014    /    SALT + PEANUTS",
                    PAPER,
                    font(19, True),
                )
                draw.text(
                    (1180, 432),
                    f"{k / HZ:.2f} s    /    HALF SPEED",
                    MINT,
                    font(19, True),
                    anchor="ra",
                )
                yield im
                if still:
                    return
        for d, ctrl, end in streams:
            np.testing.assert_allclose(d.qpos, end, rtol=1e-7, atol=1e-7)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ["first", "second", "out"]:
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    encode(
        a.out, "1200x474", comparison(a.first, a.second, a.out.suffix == ".png"), 120
    )
