"""Paired replay of actual MuJoCo poses and full-rate audit events. No new physics."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.warehouse_discovery import inspect_trial
from studio.cameras import EXTERNAL
from studio.wireframe import Camera, Wireframe

BG = "#091522"
TEXT = "#f3f5ef"
DIM = "#a5bace"
MINT = "#82f6cb"
GOLD = "#ffc66a"
RED = "#ff8d79"
GRID = "#2a4256"
ROOT = Path("showcase/mystery/2003")


@lru_cache(None)
def font(size, style):
    name = ["Arial", "Arial Bold", "Courier New Bold"][style]
    mac = Path("/System/Library/Fonts/Supplemental") / (name + ".ttf")
    fallback = [
        "LiberationSans-Regular.ttf",
        "LiberationSans-Bold.ttf",
        "LiberationMono-Bold.ttf",
    ][style]
    return ImageFont.truetype(str(mac) if mac.exists() else fallback, size)


class Panel:
    def __init__(self, case):
        path = ROOT / case
        meta = json.loads((path / "meta.json").read_text())
        self.r = json.loads((path / "results.json").read_text())
        self.gaps = inspect_trial(path)["gaps"]
        self.raw = np.load(path / "trajectories.npz")
        self.rail = self.raw["rail_m"] * 1000
        self.wire = Wireframe(
            dict(meta, world="warehouse"),
            {k: self.raw[k] for k in ["xpos", "xquat", "contacts"]},
        )
        # Look across the shelf so the whole rotation remains in view.
        EXTERNAL["close"] = ((1.78, -0.38, 1.46), (0.18, 0.00, 1.02), 40)
        self.wire.camera = Camera("close")
        self.condition = case


def frame(both, idx):
    out = Image.new("RGB", (1440, 900), BG)
    d = ImageDraw.Draw(out)

    def label(x, y, s, size, color=TEXT, style=0, anchor="la"):
        d.text((x, y), s, font=font(size, style), fill=color, anchor=anchor)

    label(46, 27, "G1-WORLDBENCH    /    PACKING TEST     •     2003", 20, MINT, 2)
    label(1394, 27, f"{idx / 60:04.2f} s    /    8.37 s", 20, DIM, 2, "ra")
    label(46, 62, "What changes when the load can slide?", 46, TEXT, 1)
    label(
        46,
        125,
        "Same 3.70 kg carton, same grip controller. Only the resistance to sliding changes.",
        25,
        DIM,
    )
    for panel, x in zip(both, [46, 738]):
        k = idx * 10
        loose = panel.condition == "original"
        hue = GOLD if loose else MINT
        label(x, 181, "Loose cargo" if loose else "Restrained cargo", 29, hue, 1)
        lost = panel.gaps[panel.gaps <= k]
        label(
            x + 656,
            185,
            f"{len(lost) * 1000 / 600:.1f} ms without full support",
            22,
            RED if len(lost) else DIM,
            0,
            "ra",
        )
        view = panel.wire.frame(idx, 1312).resize((656, 369), Image.Resampling.LANCZOS)
        out.paste(view, (x, 228))
        label(x + 14, 244, "CONTACT FORCES", 16, GOLD, 2)
        # Position along the actual rail, centered in body coordinates.
        label(x, 615, "Inside the box", 22, TEXT, 1)
        label(x + 656, 615, f"{panel.rail[k]:+.2f} mm from center", 21, hue, 2, "ra")
        d.rounded_rectangle((x, 652, x + 656, 709), radius=6, outline=GRID, width=2)
        d.line((x + 328, 654, x + 328, 708), fill=DIM, width=2)
        center = x + 328 + int(2.61 * panel.rail[k])
        d.rounded_rectangle((center - 81, 660, center + 81, 701), radius=4, fill=hue)
        label(center, 680, "LOAD", 18, BG, 2, "mm")
        label(x, 727, "Grip history", 19, DIM, 1)
        d.line((x + 142, 739, x + 656, 739), fill=GRID, width=6)
        d.line((x + 142, 739, x + 142 + 514 * k / 5022, 739), fill=MINT, width=6)
        for tick in lost:
            z = x + 142 + 514 * tick / 5022
            d.line((z, 728, z, 750), fill=RED, width=6)
    d.line((46, 776, 1394, 776), fill=GRID, width=2)
    if idx < 116:
        s = "The robot feels the sides of the carton with both palms."
    elif idx < 199:
        s = "Both hands lift. The bars show how far the contents slide."
    elif idx < 341:
        s = "The load shifts during the turn. Red marks show brief losses of support."
    else:
        s = "Both land on the shelf. Only the restrained load kept support throughout."
    label(46, 799, s, 29, TEXT, 1)
    label(
        46,
        849,
        "MuJoCo replay     /     Wrist feedback     /     600 checks per second     /     Arrows show contact direction",
        20,
        DIM,
    )
    return out


if __name__ == "__main__":
    panels = [Panel(c) for c in ["original", "damped"]]
    frame(panels, 282).save("gallery/mystery.png")
    if "--still" not in sys.argv:
        cmd = "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 1440x900 -r 15 -i - -c:v libx264 -pix_fmt yuv420p -threads 2 -crf 17 -movflags +faststart gallery/mystery.mp4"
        with subprocess.Popen(cmd.split(), stdin=subprocess.PIPE) as p:
            for idx in range(0, 503, 4):
                p.stdin.write(frame(panels, idx).tobytes())
            end = frame(panels, 502).tobytes()
            for _ in range(35):
                p.stdin.write(end)
        assert p.returncode == 0
