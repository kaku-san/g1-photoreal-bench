"""Draw a contact timeline from one paired development run."""

from PIL import Image, ImageDraw, ImageFont
from heuristic_report import ROOT, RESULTS, model, np
from pathlib import Path

paper, ink, teal, blue, rust = "#fbfaf5", "#18342b", "#04755e", "#285995", "#a8431c"
im = Image.new("RGB", (1440, 890), paper)
draw = ImageDraw.Draw(im)


def label(x, y, s, n, color=ink, bold=False, align="lm"):
    folder = Path("/System/Library/Fonts/Supplemental")
    face = folder / ("Arial Bold.ttf" if bold else "Arial.ttf")
    font = ImageFont.truetype(
        str(face)
        if face.exists()
        else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        n,
    )
    draw.text((x, y), s, font=font, fill=color, anchor=align)


def trace(m, variant):
    file = ROOT / "runs" / "heuristic" / variant / "02" / "trajectories.npz"
    with np.load(file) as t:
        c = t["contacts"]
        b = m.geom_bodyid[c[:, 1:3].astype(int)]
        selected = c[(b == m.body("item").id).any(1) & (b == m.body("dest").id).any(1)]
        force = np.bincount(
            selected[:, 0].astype(int), weights=selected[:, 9], minlength=len(t["time"])
        )
        return t["digits"] > 0, force


def draw_plot():
    m = model("coffee")
    label(
        55,
        53,
        "G1   /   DEX3                                      MOVING CUP     •     DEVELOPMENT SEED 02",
        23,
        teal,
        True,
    )
    label(55, 125, "Did the fingers let go too soon?", 55, ink, True)
    label(
        55,
        188,
        "Both cups landed upright. Only the second was supported all the way down.",
        31,
    )
    ticks = range(234, 259)
    start = 420
    step = 39
    for k in ticks:
        x = start + (k - ticks.start) * step
        if k % 6 == 0:
            label(x, 256, f"{k / 60:.1f} s", 23, ink, False, "mm")
            draw.line([(x, 278), (x, 714)], fill="#ced8ce", width=2)
    for i, variant in enumerate(("original", "gentle")):
        y = 315 + i * 236
        finger, force = trace(m, variant)
        n = sum(bool(finger[j]) and force[j] > 0 for j in ticks)
        gap = sum(not finger[j] and force[j] == 0 for j in ticks)
        label(55, y, ["Original", "Revised"][i], 32, ink, True)
        label(55, y + 46, "Finger contact", 25, blue, True)
        label(55, y + 94, "Table contact", 25, teal, True)
        for k in ticks:
            x = start + (k - ticks.start) * step
            if not finger[k] and not force[k]:
                draw.rounded_rectangle(
                    (x - 18, y + 24, x + 18, y + 116), 5, fill="#fcd8c4"
                )
            for off, on, c in [(46, finger[k], blue), (94, force[k] > 0, teal)]:
                draw.rounded_rectangle(
                    (x - 16, y + off - 17, x + 16, y + off + 17),
                    4,
                    fill=c
                    if on
                    else ("#fcd8c4" if not finger[k] and not force[k] else "#e9eee9"),
                )
        note = (
            f"{gap} frames with neither contact"
            if gap
            else f"{n} frames with both contacts"
        )
        label(55, y + 157, note, 25, rust if gap else teal, True)
        label(
            1380,
            y + 157,
            f"Peak sampled load  {force.max():.2f} N",
            23,
            ink,
            False,
            "rm",
        )
    draw.line([(55, 759), (1380, 759)], fill="#cfdad4", width=2)
    label(
        55,
        803,
        "One square per 60 Hz sample. The revised wrist target is 10 mm lower during placement.",
        25,
    )
    label(
        55,
        847,
        "MuJoCo simulation. Finger contact means at least one digit touches the cup.",
        23,
    )
    im.save(RESULTS / "contact-timeline.png")


if __name__ == "__main__":
    draw_plot()
