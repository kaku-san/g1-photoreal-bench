"""Assemble three synchronized cameras and a contact wipe from one recorded run."""

import subprocess, argparse
from proof import Proof
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache


@lru_cache(None)
def font(size, mono=False):
    path = Path("/System/Library/Fonts/Supplemental") / (
        "Courier New Bold.ttf" if mono else "Arial Bold.ttf"
    )
    return ImageFont.truetype(str(path) if path.exists() else "DejaVuSans.ttf", size)


def compose(run, frames, target, width=1280, stride=5, first=0, last=335, still=False):
    proof = Proof(run)
    data = proof.data
    H = width * 9 // 16
    scale = width / 1920
    num = lambda v: round(v * scale)
    if not still:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{H}",
            "-r",
            str(60 / stride),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            target,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(first, last + 1, stride):
        bg = Image.new("RGB", (width, H), "#101a1e")
        draw = ImageDraw.Draw(bg)
        pale = "#f4f6ed"
        mint = "#8be6c3"
        gray = "#a8b9bd"
        gold = "#ffc36b"

        def label(x, y, s, size=29, color=pale, mono=False, anchor="lm"):
            draw.text(
                (num(x), num(y)),
                s,
                font=font(num(size), mono),
                anchor=anchor,
                fill=color,
            )

        label(32, 56, "G1   /   DEX3", 39, mint, True)
        label(
            410,
            56,
            "Moving counter     •     Cup transfer"
            if proof.kind == "coffee"
            else "Moving counter     •     Capped bottle",
            34,
        )
        label(1885, 56, f"MUJOCO    /    {i / 60:05.2f} s", 34, mint, True, "rm")
        for n, x, y, w, title in [
            ("main", 32, 114, 1220, "01   /   EXTERNAL    35 mm"),
            ("head", 1268, 114, 620, "02   /   HEAD"),
            ("wrist", 1268, 466, 620, "03   /   RIGHT WRIST"),
        ]:
            xy = (num(x), num(y))
            wh = (num(w), num(w * 9 / 16))
            fr = (
                Image.open(Path(frames) / n / f"{i:04d}.png")
                .convert("RGB")
                .resize(wh, Image.Resampling.LANCZOS)
            )
            if n == "main" and not still and 88 <= i <= 196:
                blend = min(1.0, (i - 88) / 28, (196 - i) / 42)
                px = int(wh[0] * blend)
                wire = Image.fromarray(proof.frame(i, wh[0])[:, :, ::-1])
                fr.paste(wire.crop((0, 0, px, wh[1])))
                if 0 < px < wh[0]:
                    ImageDraw.Draw(fr).line((px, 0, px, wh[1]), fill=mint, width=3)
                if blend > 0.55:
                    title = "01   /   MUJOCO    •    CONTACTS"
            bg.paste(fr, xy)
            tw = draw.textlength(title, font=font(num(24), True))
            draw.rectangle(
                (num(x + 12), num(y + 12), num(x + 43) + tw, num(y + 55)),
                fill="#101a1e",
            )
            label(x + 27, y + 34, title, 24, pale, True)
        phases = ["Reach", "Align", "Grip", "Lift", "Carry", "Place", "Clear"]
        stage = str(data["phase"][i])
        idx = phases.index(stage) if stage in phases else -1
        for j, n in enumerate(phases):
            x = 32 + j * 266
            draw.rectangle(
                (num(x), num(877), num(x + 258), num(884)),
                fill=mint if j <= idx else "#364548",
            )
            label(x, 845, n.upper(), 27, mint if j == idx else gray, True)
        count = int(data["spill"][i])
        label(
            32,
            959,
            "BEADS SPILLED" if proof.kind == "coffee" else "PAYLOAD",
            24,
            gray,
            True,
        )
        label(
            32,
            1014,
            f"{count} / 28" if proof.kind == "coffee" else "Capped",
            47,
            gold if count else pale,
        )
        label(520, 959, "FINGERS IN CONTACT", 24, gray, True)
        label(520, 1014, str(data["digits"][i]) + " / 3", 47, pale)
        label(1020, 959, "TILT", 24, gray, True)
        label(1020, 1014, f"{data['tilt'][i]:.1f}°", 47)
        label(1880, 959, "RECORDED SIMULATION", 24, gray, True, "rm")
        label(1880, 1014, "Cycles   /   Metal", 34, pale, False, "rm")
        if still:
            bg.save(target)
            return
        proc.stdin.write(bg.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="examples/cup")
    p.add_argument("--frames", default="frames/preview")
    p.add_argument("--target", default="gallery/cafe.mp4")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, default=335)
    p.add_argument("--still", action="store_true")
    compose(**vars(p.parse_args()))
