"""Project simulation forces through the exact Cycles camera. Source poses are immutable."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from .cross_shots import CACHE, SHOTS, STILLS, trace
from .wireframe import Camera, mj, primitive

GOLD = "#ffbf55"
MINT = "#77f7cf"
WHITE = "#f6f8f9"
GREY = "#c6d4e0"
DARK = "#091822"
NAMES = ["Booster K1", "Unitree G1", "Booster T1", "Unitree H1-2"]


@lru_cache
def font(size, heavy=False):
    name = "Arial Bold" if heavy else "Arial"
    file = Path("/System/Library/Fonts/Supplemental") / (name + ".ttf")
    return ImageFont.truetype(str(file) if file.exists() else "DejaVuSans.ttf", size)


@lru_cache
def sources(spec):
    with np.load(trace(spec)) as tr:
        return {k: tr[k] for k in tr.files}


@lru_cache
def geom(robot):
    with np.load(CACHE / (robot + ".npz")) as data:
        parts = [
            (idx, data[k + "wire"], (58, 142, 172))
            for k, _, idx in json.loads(str(data["meta"]))
        ]
        parts.append(
            (
                int(data["box"]),
                primitive(mj.mjtGeom.mjGEOM_BOX, data["half"]),
                (255, 170, 73),
            )
        )
        return parts


def skeleton(shot, f):
    cam = Camera("cross_" + shot)
    pixels = np.full((1080, 1920, 3), (6, 16, 27), np.uint8)
    pixels[::48, :] = pixels[:, ::48] = (12, 32, 47)
    for spec in SHOTS[shot]:
        d = sources(spec)
        offset = np.array([0, spec[-1], 0])
        Rs = Rotation.from_quat(d["quat"][f], scalar_first=True).as_matrix()
        for idx, local, color in geom(spec[0]):
            xyz = local @ Rs[idx].T + d["pos"][f, idx] + offset
            pts = cam.project(xyz, 1920).round().astype(np.int32)
            cv2.polylines(pixels, pts, True, color, 1, cv2.LINE_AA)
            contour = cv2.convexHull(pts.reshape(-1, 2))
            cv2.polylines(
                pixels,
                [contour],
                True,
                (150, 235, 247) if color[0] == 58 else (255, 203, 124),
                2,
                cv2.LINE_AA,
            )
    return Image.fromarray(pixels)


def force(draw, cam, p, f, col, ground):
    # True world-space resultant. Log lengths preserve visibility over 2 orders of magnitude.
    mag = np.linalg.norm(f)
    if mag < 0.1:
        return
    v = (0.034 if ground else 0.025) * np.log1p(mag) * f / mag
    a, b = cam.project(np.array([p, p + v]), 1920)
    u = b - a
    if np.linalg.norm(u) < 4:
        return
    u /= np.linalg.norm(u)
    perp = u[::-1] * [1, -1]
    for c, w, l in [(DARK, 10, 21), (col, 5, 15)]:
        draw.line([tuple(a), tuple(b - 5 * u)], fill=c, width=w)
        draw.polygon(
            [
                tuple(b),
                tuple(b - l * u + 0.44 * l * perp),
                tuple(b - l * u - 0.44 * l * perp),
            ],
            fill=c,
        )
    draw.ellipse([*(a - 6), *(a + 6)], fill=col, outline=DARK, width=2)


def compose(frame, shot, f, wire=False):
    frame = frame.convert("RGB")
    assert frame.size == (1920, 1080)
    cam = Camera("cross_" + shot)
    mask = np.interp(
        np.arange(1080), [0, 112, 228, 850, 984, 1079], [251, 211, 0, 0, 214, 249]
    )
    bg = Image.new("RGB", frame.size, DARK)
    frame = Image.composite(
        bg, frame, Image.fromarray(np.tile(mask.astype("uint8")[:, None], (1, 1920)))
    )
    d = ImageDraw.Draw(frame)

    def text(x, y, s, size=25, c=WHITE, bold=False, align="lm"):
        d.text((x, y), s, font=font(size, bold), fill=c, anchor=align, stroke_width=0)

    if shot == "lineup":
        text(63, 46, "G1–WORLDBENCH     /     CROSS-EMBODIMENT LOADED", 23, MINT, True)
        text(61, 105, "One controller, four humanoids", 51, WHITE, True)
        text(1855, 48, "SLIDING LOAD    /    5% BODY MASS", 22, WHITE, True, "rm")
        text(1855, 92, "Seed 300   /   All four kept the carton", 24, GREY, False, "rm")
    else:
        text(
            60,
            44,
            "UNITREE H1-2    /    SLIDING LOAD     +     3.35 KG",
            22,
            MINT,
            True,
        )
        text(60, 104, "Original    /    93,788 bytes", 46, WHITE, True)
        text(
            997,
            44,
            f"SEED 306     /     {f / 30:04.2f} s     /     "
            + ("WIRE" if wire else "CYCLES"),
            22,
            MINT,
            True,
        )
        text(997, 104, "With feedback    /    99,388 bytes", 46, WHITE, True)
        d.line([(960, 29), (960, 1051)], fill="#9facaf", width=2)
    for i, spec in enumerate(SHOTS[shot]):
        a = sources(spec)
        shift = np.array([0, spec[-1], 0])
        if shot == "lineup":
            x = int(cam.project(shift[None, :], 1920)[0, 0])
            meta = json.loads(str(a["meta"]))
            text(x, 981, NAMES[i], 35, WHITE, True, "mm")
            text(
                x,
                1028,
                f"{float(meta['kg']):.1f} kg    /    {meta['max_gap_ms']} ms grip gap",
                24,
                MINT,
                False,
                "mm",
            )
        if shot == "compare" or wire:
            for j, (pt, F) in enumerate(
                zip(a["centers"][f], a["forces"][f], strict=True)
            ):
                force(d, cam, pt + shift, F, MINT if j < 2 else GOLD, j < 2)
            u, v = cam.project((a["com"][f] + shift)[None, :], 1920)[0].astype(int)
            d.ellipse(
                (u - 11, v - 11, u + 11, v + 11), fill=DARK, outline=WHITE, width=3
            )
            d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=WHITE)
            if shot == "compare":
                d.line(
                    [(u - 10, v), (u - 59, v - 26), (u - 97, v - 26)],
                    fill=WHITE,
                    width=2,
                )
                d.text(
                    (u - 101, v - 26),
                    "CoM",
                    anchor="rm",
                    font=font(21, True),
                    fill=WHITE,
                    stroke_width=3,
                    stroke_fill=DARK,
                )
                x = 62 + 940 * i
                L, R = a["normals"][f, 2:]
                margin = a["metrics"][f, 7]
                support = f"{margin:+.0f} mm" if np.isfinite(margin) else "airborne"
                text(x, 990, f"Palm normal   {L:.0f} / {R:.0f} N", 28, GOLD, True)
                text(x + 392, 990, f"Support margin   {support}", 28, MINT, True)
                text(
                    x,
                    1033,
                    "Full run    /    Dropped   ·   grip lost at 20 ms"
                    if i == 0
                    else "Full run    /    Passed   ·   no grip gap",
                    25,
                    WHITE,
                )
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=Path("frames/cross-bounded"))
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shot", choices=list(SHOTS))
    a = ap.parse_args()
    for idx, shot in enumerate(SHOTS):
        if a.shot and a.shot != shot:
            continue
        out = a.frames / "composed"
        out.mkdir(exist_ok=True)
        frames = range(192) if a.film else (STILLS[shot],)
        if a.smoke:
            out = a.frames / "smoke"
            out.mkdir(exist_ok=True)
            frames = range(STILLS[shot], STILLS[shot] + 2)
        for f in frames:
            dest = (
                out / f"{idx * 192 + f:04}.png"
                if a.film
                else Path(f"gallery/cross-load-{shot}.png")
            )
            if a.smoke:
                dest = out / f"{idx * 2 + f - STILLS[shot]:04}.png"
            if (a.film or a.smoke) and dest.exists():
                continue
            frame = Image.open(a.frames / shot / f"{f:04}.png").convert("RGB")
            if a.film and 119 <= f <= 171:
                x = round(min(1, (f - 119) / 12, (171 - f) / 12) * 1920)
                wire = skeleton(shot, f)
                frame.paste(wire.crop((0, 0, x, 1080)), (0, 0))
                if x < 1920:
                    ImageDraw.Draw(frame).line([(x, 0), (x, 1080)], fill=MINT, width=4)
            compose(frame, shot, f, a.film and 131 <= f <= 159).save(
                dest.with_suffix(".tmp.png"), compress_level=3
            )
            dest.with_suffix(".tmp.png").replace(dest)
            if not (a.film or a.smoke) and shot == "compare":
                compose(skeleton(shot, f), shot, f, True).save(
                    "gallery/cross-load-wire.png"
                )


if __name__ == "__main__":
    main()
