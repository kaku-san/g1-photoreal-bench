"""Reintegrate a saved action trace for an uncut view, or caption a Blender render."""

import argparse
import json
import subprocess
import textwrap
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .checkout_view import display_list, overview, scene_style
from .service import HZ, RATE, T, model, px

BG = "#0c2224"
PAPER = "#fff4dc"
GOLD = "#ffbf58"
MINT = "#7bf1c0"
FAINT = "#c4d5ce"


def font(size, bold=False):
    for f in (
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
    ):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def encode(path, size, frames, expected=20 * T, fps="20"):
    if path.suffix == ".png":
        next(frames).save(path)
        return
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-s",
        size,
        "-r",
        fps,
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        count = 0
        for frame in frames:
            enc.stdin.write(frame.tobytes())
            count += 1
        enc.stdin.close()
        if enc.wait() or count != expected:
            raise RuntimeError(f"Incomplete film ({count} frames)")


def status(o, r, t, duration=T):
    e = o["events"]
    state = "Waiting"
    for when, label in [
        (o["arrival"], "Bagging" if o.get("bagging") else "Dispensing"),
        (e["packed"], "Packed"),
        (e["lifted"], "Carrying"),
        (e["arrived"], "At counter"),
        (r["release_at"], "Placed"),
        (e["collect"], "Collecting"),
    ]:
        if when is not None and t >= when:
            state = label
    if state == "Bagging":
        n = sum(u["entered_s"] is not None and u["entered_s"] < t for u in r["bagging"])
        state = f"Bagging   {n}/{len(o['items'])}"
    if t >= duration - 0.65:
        state = "Received" if r["passed"] else "Review"
    return state


def board(root, single=None):
    meta = json.loads((root / "meta.json").read_text())
    tickets = meta["tickets"]
    controls = np.load(root / "controls.npz")
    duration = meta.get("seconds", T)
    m = model(tickets, meta.get("bagging", False))
    d = mj.MjData(m)
    d.qpos[:] = controls["start"]
    mj.mj_forward(m, d)
    # Keep the physics model untouched. Only the render copy has display settings.
    import copy

    shown = copy.copy(m)
    scene_style(shown)
    view = mj.MjData(shown)
    cam = mj.MjvCamera()
    overview(cam)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    cam.distance = 9.72
    cam.lookat[1] = 2.55
    frames = controls["ctrl"]
    with mj.Renderer(shown, height=768, width=760, max_geom=5000) as renderer:
        for k in range(HZ * duration):
            if k % (HZ // RATE) == 0:
                d.ctrl[:] = frames[k // (HZ // RATE)]
            if k % 20 == 0 and (single is None or k == single * 20):
                view.qpos[:] = d.qpos
                mj.mj_forward(shown, view)
                renderer.update_scene(view, camera=cam, scene_option=opt)
                display_list(renderer.scene, tickets)
                im = Image.new("RGB", (1248, 844), BG)
                im.paste(Image.fromarray(renderer.render()), (0, 76))
                pen = ImageDraw.Draw(im)
                t = k / HZ
                pen.text((24, 21), "Nukkad Kirana", MINT, font(30, True))
                pen.text(
                    (269, 29),
                    "UNITREE G1    /    MUJOCO    /    UNCUT",
                    FAINT,
                    font(17, True),
                )
                pen.text(
                    (785, 27),
                    f"Order log     ·     Run {meta['seed']}",
                    PAPER,
                    font(21, True),
                )
                pen.text((1222, 28), f"{t:05.2f} s", GOLD, font(21, True), anchor="ra")
                for row, (o, r) in enumerate(
                    reversed(list(zip(tickets, meta["results"])))
                ):
                    y = 84 + row * 151
                    st = status(o, r, t, duration)
                    pen.line((783, y, 1222, y), fill="#3e5655")
                    pen.text(
                        (785, y + 14),
                        "G1–" + str(o["lane"]) + "    " + o["guest"],
                        PAPER,
                        font(23, True),
                    )
                    pen.text(
                        (1220, y + 15),
                        st,
                        MINT if st == "Received" else GOLD,
                        font(20, True),
                        anchor="ra",
                    )
                    if st == "Waiting":
                        continue
                    title = "   ·   ".join(v["name"] for v in o["items"])
                    lines = textwrap.wrap(title, width=42)
                    pen.multiline_text(
                        (785, y + 49), "\n".join(lines), FAINT, font(18), spacing=4
                    )
                    delta = d.body(px(o["lane"] - 1) + "pelvis").xpos[0]
                    pen.text(
                        (785, y + 113),
                        f"#{o['order']}   /   {len(o['items'])} items   /   Rs {o['total']}",
                        PAPER,
                        font(17, True),
                    )
                    pen.text(
                        (1220, y + 113),
                        f"{max(0, delta):.2f} m forward",
                        FAINT,
                        font(16),
                        anchor="ra",
                    )
                yield im
                if single is not None:
                    return
            mj.mj_step(m, d)
        np.testing.assert_allclose(d.qpos, controls["end"], atol=1e-7, rtol=1e-7)


def shop(root, folder):
    meta = json.loads((root / "meta.json").read_text())
    orders = meta["tickets"]
    hero = orders[0]
    items = "  ·  ".join(v["name"] for v in hero["items"])
    count = sum(len(o["items"]) for o in orders)
    assert meta["seed"] == 42 and all(r["passed"] for r in meta["results"])
    # The cut list follows the camera choices in stage_service.py for the filmed seed.
    captions = [
        (0, "NUKKAD KIRANA", "Five customers place different orders."),
        (0.95, f"ORDER  {hero['order']}    /    {hero['guest'].upper()}", items),
        (2.2, "PACKING", "The store checks the contents before sending the basket."),
        (3.51, "PICKUP", "Both palms must hold the basket before the G1 walks."),
        (5.62, "FIVE UNITREE G1s", "Each robot heads to its own pickup counter."),
        (7.35, "ON THE MOVE", "Every pack moves freely inside the basket."),
        (9.31, "ARRIVAL", "The robots slow down as they reach their counters."),
        (10.58, "HANDOFF", "The tray waits for the G1 to release the basket."),
        (
            13.42,
            f"ORDER  {hero['order']}    /    {hero['guest'].upper()}",
            f"{len(hero['items'])} items delivered    ·    Rs {hero['total']} simulated bill",
        ),
        (
            14.82,
            "SHIFT COMPLETE",
            f"{count} items    ·    5 correct orders    ·    5 upright baskets",
        ),
    ]
    for j in range(T * 20):
        path = folder / f"{j * 2:04d}.png"
        t = j / 20
        _, key, sub = [row for row in captions if row[0] <= t][-1]
        im = Image.new("RGB", (896, 592), BG)
        with Image.open(path) as image:
            im.paste(image, (0, 0))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 504, 896, 506), fill="#365352")
        d.rectangle((0, 504, round(896 * (j + 1) / (T * 20)), 506), fill=GOLD)
        d.text((24, 518), key, GOLD, font(16, True))
        d.text((24, 545), sub, PAPER, font(22, True))
        d.text((872, 518), "SIMULATION", MINT, font(14, True), anchor="ra")
        d.text((872, 545), f"{t:05.2f} s", FAINT, font(21), anchor="ra")
        yield im


def thaila_shop(root, folder):
    """The first 24.75 seconds of seed 42, sampled every third 40 Hz pose."""
    meta = json.loads((root / "meta.json").read_text())
    assert meta["seed"] == 42 and meta["controller"] == "thaila"
    assert all(r["passed"] for r in meta["results"])
    assert meta["tickets"][0]["guest"] == "Ravi"
    # Keep captions short enough to read at phone width.
    shots = [
        (0, "NUKKAD KIRANA", "Five customers. Five Unitree G1s."),
        (
            1.45,
            "ORDER 424",
            "The right hand pushes tea into an open thaila.",
        ),
        (3.44, "PACKING", "Salt goes in next. Each pack moves freely."),
        (5.49, "KABIR   /   ORDER 422", "Two packets inside. Both hands grip the bag."),
        (7.7, "FIVE COUNTERS", "Shorter orders leave the packing bench first."),
        (
            9.73,
            "ORDER 424",
            "The last packet goes in. All five IDs must match.",
        ),
        (12.53, "PICKUP", "The G1 squeezes the reinforced sides and lifts."),
        (15.27, "WALKING", "The loaded bag rests between the palms."),
        (18.20, "PICKUP COUNTERS", "Each G1 walks to its assigned customer."),
        (19.58, "HANDOFF   /   RAVI", "The tray waits until both hands are clear."),
        (
            21.70,
            "ORDER 424",
            "Ravi’s five packs reach his tray. Simulated bill Rs 170.",
        ),
        (23.25, "SEED 42   /   COMPLETE", "18 packets delivered across 5 orders."),
    ]
    for j in range(330):
        t = j * 3 / 40
        _, title, sub = [row for row in shots if row[0] <= t][-1]
        if 1.45 <= t < 5.49 or 9.73 <= t < 15.27:
            count = sum(e["entered_s"] <= t for e in meta["results"][0]["bagging"])
            title += f"     •     RAVI’S BAG    {count} / 5"
        im = Image.new("RGB", (704, 474), BG)
        with Image.open(folder / f"{3 * j:04d}.png") as src:
            assert src.size == (704, 396)
            im.paste(src, (0, 0))
        pen = ImageDraw.Draw(im)
        pen.rectangle((0, 396, round(704 * (j + 1) / 330), 398), fill=GOLD)
        pen.text((20, 409), title, GOLD, font(15, True))
        pen.text((20, 435), sub, PAPER, font(20, True))
        pen.text((684, 409), "SIMULATION", MINT, font(14, True), anchor="ra")
        pen.text((684, 434), f"{t:05.2f} s", FAINT, font(20), anchor="ra")
        yield im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shop", type=Path)
    ap.add_argument("--single", type=int)
    args = ap.parse_args()
    if args.shop:
        if json.loads((args.root / "meta.json").read_text()).get("bagging"):
            encode(args.out, "704x474", thaila_shop(args.root, args.shop), 330, "40/3")
        else:
            encode(args.out, "896x592", shop(args.root, args.shop))
    else:
        duration = json.loads((args.root / "meta.json").read_text()).get("seconds", T)
        encode(args.out, "1248x844", board(args.root, args.single), 20 * duration)
