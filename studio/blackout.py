"""Illustrated diagnostic replay of the first branched test, not a robot render."""

from pathlib import Path
from functools import lru_cache
import subprocess
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from scripts.blackout import observe, disturbances, basis
from scripts.blackout_alternate import difference
from scripts.blackout_calibration import P, record
from scripts.blackout_retry import decide
from worlds.blackout.physics import simulate, pulses, EDGES


@lru_cache(None)
def font(size, bold):
    path = Path("/System/Library/Fonts/Supplemental") / (
        "Arial Bold.ttf" if bold else "Arial.ttf"
    )
    return ImageFont.truetype(
        str(path)
        if path.exists()
        else ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
        size,
    )


def replay():
    a, b = basis("fork", range(13000, 13010))
    rng = np.random.default_rng(20000)
    refs = record(a, rng)[:, :4]
    taps, idx, noise = disturbances(10, rng)
    dist = [(taps, idx, noise)] + [
        (taps, idx, rng.normal(0, 0.10, noise.shape)) for _ in range(3)
    ]
    runs = []
    for code in [[2] * 4, [2, 3] * 2]:
        drives = pulses(P[code] + 0.35 * taps[0])
        pos, acc, s = simulate("fork", [13000] * 4, drives)
        traces = []
        for i, condition in enumerate(dist):
            received = observe(
                a, P if code[i] == 2 else np.roll(P, -1, axis=0), condition
            )
            y = (a[0] @ taps[0]) * 0.35
            measured = received[0, 2] + np.where(
                (idx[0, 2] >= 0) & (idx[0, 2] < 75), y[idx[0, 2].clip(0, 74)], 0
            )
            traces.append(measured)
        traces = np.array(traces)
        arr = traces[:, None, None, :]
        verdict = (
            decide(arr, refs[:1])[1] if code[1] == 2 else difference(arr, refs[:1])
        )[0, 0]
        runs.append((pos, traces, verdict))
    assert [r[2] for r in runs] == [4, 2]
    return drives, runs


def main():
    drives, runs = replay()
    pos, traces, result = runs[1]
    bg = "#091622"
    muted = "#a4bbca"
    light = "#f3f6ed"
    gold = "#ffbc64"
    teal = "#6de1c2"
    cmd = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1440x810 -r 24 -i - -c:v libx264 -threads 2 -crf 17 -pix_fmt yuv420p -movflags +faststart gallery/blackout.mp4"
    with subprocess.Popen(cmd.split(), stdin=subprocess.PIPE) as p:
        for frame in range(360):
            canvas = Image.new("RGB", (1440, 810), bg)
            d = ImageDraw.Draw(canvas)

            def label(x, y, t, size, c=light, b=True, anchor="la"):
                d.text((x, y), t, font=font(size, b), fill=c, anchor=anchor)

            tm = min(5.999, frame / 48)
            win = int(tm / 1.5)
            tick = int((tm - win * 1.5) * 500)
            done = frame >= 288
            label(48, 30, "BLACKOUT    /    BRANCHED PIPE    /    CASE 13000", 19, teal)
            label(
                1392,
                30,
                "MECHANICAL SIMULATION     •     HALF SPEED",
                18,
                muted,
                True,
                "ra",
            )
            label(48, 75, "Can a scout send a rescue call through a pipe?", 45)
            label(
                48,
                140,
                "The scout needs route C. The dispatcher hears only vibrations, including unrelated knocks.",
                25,
                muted,
                False,
            )
            for y in (197, 462, 680):
                d.line((48, y, 1392, y), fill="#30495b", width=2)
            label(48, 218, "SCOUT", 19, gold)
            label(1392, 218, "DISPATCHER", 19, teal, True, "ra")
            label(704, 218, "Sealed door", 18, muted, True, "ma")
            for x in range(678, 724, 10):
                d.line((x, 252, x, 412), fill="#324759", width=4)
            pts = [(180 + i * 106, 320) for i in range(11)] + [
                (498, 378),
                (498, 420),
                (816, 262),
            ]
            for a, b in EDGES["fork"]:
                d.line((pts[a], pts[b]), fill="#2e4c5e", width=10)
            xy = [
                (x, y - (0 if done else int(72000 * pos[win, tick, i])))
                for i, (x, y) in enumerate(pts)
            ]
            for a, b in EDGES["fork"]:
                d.line((xy[a], xy[b]), fill="#7ec5d7", width=4)
            for i, (x, y) in enumerate(xy):
                radius = 13 if i >= 11 else 8
                d.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=teal if i == 10 else gold if i == 0 else "#b5e0ed",
                    outline=bg,
                    width=2,
                )
            d.rounded_rectangle((48, 288, 134, 352), 8, outline=gold, width=3)
            label(91, 320, "C", 32, gold, True, "mm")
            stroke = 0 if done else drives[win, tick]
            d.line((134, 320, 147 + int(stroke * 32), 320), fill=gold, width=9)
            d.rounded_rectangle((1280, 288, 1392, 352), 8, outline=teal, width=3)
            label(1336, 320, "C" if done else "?", 32, teal, True, "mm")
            label(
                1392,
                422,
                "Motion exaggerated    /    500 physics steps per second",
                17,
                muted,
                False,
                "ra",
            )
            for i in range(4):
                x = 48 + 340 * i
                hue = gold if i % 2 == 0 else teal
                label(
                    x,
                    488,
                    "Pattern " + ("A" if i % 2 == 0 else "B"),
                    21,
                    hue if i <= win else muted,
                )
                for j, value in enumerate(P[[2, 3, 2, 3][i]]):
                    d.rectangle(
                        (x + j * 25, 530, x + j * 25 + 16, 541),
                        fill=hue if value and i <= win else "#273e4c",
                    )
                d.line((x, 603, x + 300, 603), fill="#355366")
                n = 75 if i < win else int(tick / 10) + 1 if i == win else 0
                if n > 1:
                    d.line(
                        [(x + j * 4, 603 - int(112 * traces[i, j])) for j in range(n)],
                        fill=hue,
                        width=3,
                    )
            if done:
                label(48, 708, "Repeated signal    /    No dispatch", 27, gold)
                label(756, 708, "Alternating signal    /    Route C", 27, teal)
                label(
                    48,
                    756,
                    "One selected success. On this layout with interference, 283 of 400 calls passed all checks.",
                    21,
                    muted,
                    False,
                )
            else:
                label(
                    48,
                    706,
                    [
                        "Send the first rhythm.",
                        "Switch rhythms. Repeating noise stays similar.",
                        "Return to the first rhythm.",
                        "Subtract the two averages to isolate the call.",
                    ][win],
                    30,
                )
                label(
                    48,
                    756,
                    "Bars show commanded taps. The trace below each pattern is the noisy accelerometer reading.",
                    21,
                    muted,
                    False,
                )
            if frame == 272:
                canvas.save("gallery/blackout.png")
            p.stdin.write(canvas.tobytes())
    assert p.returncode == 0


if __name__ == "__main__":
    main()
