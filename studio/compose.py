"""Offline, source-indexed Cycles replays. Run with python -m studio.compose.

--frames points to main/, head/, wrist/ and left/ for a single clip, or to
their parent containing one directory per world for --reel. Each filename is
a zero-padded 60 Hz sample index. The audit always covers the complete run.
"""

import argparse
import csv
import json
import subprocess
import sys
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.audit import score
from studio.cameras import EXTERNAL
from studio.wireframe import PAYLOAD, Wireframe

ROOT = Path("runs/worldbench")
SHOTS = {
    "server_rack": ("bimanual/000", 8, "Server rack", "Cable insertion"),
    "cafe": ("smoke/vision/000", 10, "Café", "Glass transfer"),
    "warehouse": ("validation/heuristic", 7, "Warehouse", "Box to shelf"),
}
INK, WHITE, GRAY = "#08131c", "#f7f9f4", "#acbfc9"
MINT, GOLD, RED, LINE = "#85f3ce", "#ffc968", "#ff8d77", "#2a424e"


def legacy_run(path):
    """V1 recordings store contacts at 60 Hz and do not include meta.json."""
    from audit import verify
    from scene import model

    audit = verify(path)
    if audit["item"] != "coffee":
        raise ValueError("Only legacy cup recordings are supported")
    m = model("coffee")
    meta = {
        "world": "cafe",
        "mode": "legacy",
        "hz": 60,
        "seed": audit["seed"],
        "body_names": [m.body(i).name for i in range(m.nbody)],
        "mesh_names": [m.mesh(i).name for i in range(m.nmesh)],
    }
    for k in (
        "geom_bodyid",
        "geom_quat",
        "geom_pos",
        "geom_type",
        "geom_group",
        "geom_size",
        "geom_dataid",
    ):
        meta[k] = getattr(m, k).tolist()
    return meta, audit


class Trial:
    def __init__(self, path):
        self.legacy = not (path / "meta.json").exists()
        if self.legacy:
            self.meta, self.result = legacy_run(path)
        else:
            self.result = score(path)
            self.meta = json.loads((path / "meta.json").read_text())
        m = self.meta
        self.world = m["world"]
        self.mode = m["mode"].replace("_", " ").upper()
        self.seed = m["seed"]
        self.supervisor = "NO ASTRA"
        if m["mode"] == "astra_vision":
            log = path / "decisions.jsonl"
            events = (
                {json.loads(line)["event"] for line in log.read_text().splitlines()}
                if log.is_file()
                else set()
            )
            self.supervisor = (
                "ASTRA ACCEPTED" if "accepted" in events else "NO ACCEPTED REPLY"
            )
        self.title = "Café v1" if self.legacy else SHOTS[self.world][2]
        with np.load(path / "trajectories.npz", allow_pickle=False) as a:
            self.data = {
                k: a[k] for k in ("time", "phase", "xpos", "xquat", "contacts")
            }
            self.phases = list(dict.fromkeys(self.data["phase"]))
            self.metrics = self.telemetry(a)

    @cached_property
    def wire(self):
        return Wireframe(self.meta, self.data)

    def telemetry(self, a):
        m = self.meta
        names = m["body_names"]
        item = names.index(PAYLOAD[self.world])
        c = self.data["contacts"]
        tick = c[:, 0].astype(int)
        every = m["hz"] // 60
        n = len(self.data["time"]) * every
        b = np.array(m["geom_bodyid"])[c[:, 1:3].astype(int)]
        other = np.where(b[:, 0] == item, b[:, 1], b[:, 0])
        touching = (b == item).any(1)

        def load(prefix, force=c[:, 9]):
            hits = touching & np.array([v.startswith(prefix) for v in names])[other]
            return np.bincount(tick[hits], weights=force[hits], minlength=n)

        hand = load(("left_hand", "right_hand", "left_wrist", "right_wrist"))
        position = self.data["xpos"][:, item]
        if self.world == "server_rack":
            socket = load(("port", "latch"), np.hypot(c[:, 9], c[:, 10]))
            depth = position[:, 0] - self.data["xpos"][:, names.index("port"), 0]
            pull = -a["watch_wrench"][:, m["watch"].index("plug"), 0]
            return [
                ("Hand normal", hand[::every], ".2f", " N"),
                ("Socket load", socket[::every], ".2f", " N"),
                ("Plug depth", depth * 1000, ".1f", " mm"),
                ("Pull test", abs(pull[::every]), ".1f", " N"),
            ]
        if self.world == "warehouse":
            # Same conservative support rectangle and airborne payload inclusion
            # as the offline verifier, evaluated at each displayed sample.
            xyz = self.data["xpos"]
            left, right = [
                xyz[:, names.index(s + "_ankle_roll_link")] for s in ("left", "right")
            ]
            com = a["watch_com"][::every]
            robot = com[:, m["watch"].index("pelvis"), :2]
            box = com[:, m["watch"].index("box"), :2]
            mass = m["body_mass"][item]
            g1 = sum(m["body_mass"][names.index("pelvis") : names.index("trolley")])
            airborne = load(("trolley", "shelf"))[::every] < 0.1
            combined = np.where(
                airborne[:, None], (g1 * robot + mass * box) / (g1 + mass), robot
            )
            x, y = combined.T
            margin = np.minimum.reduce(
                [
                    x - np.maximum(left[:, 0], right[:, 0]) + 0.044,
                    np.minimum(left[:, 0], right[:, 0]) + 0.123 - x,
                    left[:, 1] - y,
                    y - right[:, 1],
                ]
            )
            return [
                ("Hand normal", hand[::every], ".1f", " N"),
                ("CoM margin", margin * 1000, ".1f", " mm"),
                ("Box lift", (position[:, 2] - position[0, 2]) * 1000, ".0f", " mm"),
                ("Pelvis height", xyz[:, names.index("pelvis"), 2], ".3f", " m"),
            ]
        if self.legacy:
            spills, tilt = a["spill"], a["tilt"]
        else:
            j = m["watch"].index("item")
            rot = Rotation.from_quat(
                a["watch_xquat"][:, j], scalar_first=True
            ).as_matrix()
            tilt = np.degrees(np.arccos(rot[::every, 2, 2].clip(-1, 1)))
            local = (a["bean_xpos"] - a["watch_xpos"][:, j, None]) @ rot
            s = m["stress"]
            escaped = (
                (np.linalg.norm(local[:, :, :2], axis=2) > s["radius"])
                | (local[:, :, 2] < 0)
                | (local[:, :, 2] > s["height"])
            )
            spills = np.maximum.accumulate(escaped, axis=0).sum(1)[::every]
        return [
            ("Hand normal", hand[::every], ".1f", " N"),
            ("Glass lift", (position[:, 2] - 0.8) * 1000, ".0f", " mm"),
            ("Tilt", tilt, ".1f", "°"),
            ("Spills", spills, "d", " / 28"),
        ]

    def caption(self, ending):
        r, m = self.result, self.meta
        if self.world == "server_rack":
            if ending:
                return f"{r['pull_steps'] / 600:.2f} s pull test     /     {r['min_retention_mm']:.1f} mm minimum depth"
            return f"{sum(n.startswith('cable_') for n in m['body_names'])} cable links     /     {r['peak_force_n']:.1f} N peak contact"
        if self.world == "cafe":
            if ending:
                return f"{r['spills']} of 28 spilled     /     {r['unsupported_steps']} unsupported steps"
            s = m["stress"]
            return f"{s['mass'] * 1000:.0f} g loaded glass     /     Counter stopped at {s['stop_time']:.2f} s"
        if ending:
            return f"{r['lift_mm']:.0f} mm peak lift     /     {r['min_com_margin_mm']:.1f} mm minimum CoM margin"
        return f"Free base     /     {r['mass_kg']:.2f} kg box     /     {np.linalg.norm(m['spec']['offset']) * 1000:.0f} mm mass offset"


@lru_cache(None)
def font(size, face):
    files = {
        "bold": "Arial Bold.ttf",
        "mono": "Andale Mono.ttf",
        "display": "DIN Alternate Bold.ttf",
    }
    path = Path("/System/Library/Fonts/Supplemental") / files[face]
    if not path.exists():
        path = "DejaVuSansMono.ttf" if face == "mono" else "DejaVuSans-Bold.ttf"
    return ImageFont.truetype(str(path), size)


class Canvas:
    """Draw in a 1920 by 1080 design grid at final output resolution."""

    def __init__(self, width, image=None):
        self.width = width
        self.image = (
            image
            if image is not None
            else Image.new("RGB", (width, width * 9 // 16), INK)
        )
        self.draw = ImageDraw.Draw(self.image)

    def px(self, x):
        return round(self.width * x / 1920)

    def rect(self, x, y, w, h, color):
        self.draw.rectangle(
            (self.px(x), self.px(y), self.px(x + w), self.px(y + h)), color
        )

    def text(
        self, x, y, value, size=28, color=WHITE, face="mono", right=False, limit=None
    ):
        f = font(self.px(size), face)
        if limit and self.draw.textlength(value, font=f) > self.px(limit):
            f = font(
                int(
                    self.px(size) * self.px(limit) / self.draw.textlength(value, font=f)
                ),
                face,
            )
        self.draw.text(
            (self.px(x), self.px(y)),
            value,
            font=f,
            fill=color,
            anchor="rm" if right else "lm",
        )

    def brand(self, x, y):
        for j in range(3):
            self.rect(x + 12 * j, y + 8 - 8 * j, 7, 14 + 8 * j, MINT)
        self.text(x + 49, y, "G1 WorldBench", 39, WHITE, "bold")

    def tag(self, x, y, label, color=WHITE):
        w = (
            self.draw.textlength(label, font=font(self.px(25), "mono"))
            * 1920
            / self.width
        )
        self.rect(x, y, w + 30, 46, INK)
        self.text(x + 15, y + 23, label, 25, color)

    def stamp(self, trial, x, y):
        ok = trial.result["verified"]
        self.rect(x, y, 316, 54, MINT if ok else RED)
        self.text(
            x + 18,
            y + 27,
            "AUDIT  /  VERIFIED" if ok else "AUDIT  /  FAILED",
            26,
            INK,
            "bold",
        )

    def phase(self, trial, i):
        phase = trial.data["phase"][i]
        active = trial.phases.index(phase)
        slot = 1872 / len(trial.phases)
        for j, name in enumerate(trial.phases):
            x = 28 + slot * j
            self.rect(x, 926, slot - 10, 6, MINT if j <= active else LINE)
            self.text(
                x,
                895,
                name.upper(),
                27,
                MINT if j == active else GRAY,
                "bold" if j == active else "mono",
                limit=slot - 12,
            )

    def metrics(self, trial, i):
        for k, (label, values, fmt, unit) in enumerate(trial.metrics):
            x = 28 + 470 * k
            self.text(x, 973, label.upper(), 26, GRAY)
            self.text(x, 1025, f"{values[i]:{fmt}}{unit}", 48, WHITE, "display")
            # Sparkline includes only samples already reached in this replay.
            span = np.ptp(values)
            if span > 1e-5 and i > 0:
                part = values[max(i - 59, 0) : i + 1]
                points = [
                    (
                        self.px(x + 414 - (len(part) - 1 - j) * 2.7),
                        self.px(1036 - (v - values.min()) * 52 / span),
                    )
                    for j, v in enumerate(part)
                ]
                self.draw.line(points, fill=MINT, width=max(1, self.px(3)))
            if k:
                self.rect(x - 28, 966, 2, 84, LINE)


@lru_cache(10)
def read_frame(folder, cam, i, width):
    with Image.open(folder / cam / f"{i:04d}.png") as src:
        frame = src.convert("RGB").resize(
            (width, round(width * 9 / 16)), Image.Resampling.LANCZOS
        )

    # Keep lens effects in the replay stage. No policy observes these pixels.
    import cv2

    rgb = np.asarray(frame)
    h, w = rgb.shape[:2]
    result = rgb.copy()
    for channel, sign in ((0, 1), (2, -1)):
        scale = 1 + sign * 0.00054
        matrix = np.float32(
            [[scale, 0, w * (1 - scale) / 2], [0, scale, h * (1 - scale) / 2]]
        )
        result[:, :, channel] = cv2.warpAffine(
            rgb[:, :, channel], matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
    grain = np.random.default_rng(7713 + i).standard_normal((h, w), dtype=np.float32)
    return Image.fromarray(
        np.clip(
            result.astype(np.int16)
            + np.rint(1.35 * grain).astype(np.int16)[:, :, None],
            0,
            255,
        ).astype(np.uint8)
    )


def hud(trial, folder, i, width, wipe=1):
    c = Canvas(width)
    c.brand(28, 50)
    c.rect(405, 26, 2, 48, LINE)
    c.text(
        442, 49, f"{trial.title}    /    {SHOTS[trial.world][3]}", 41, WHITE, "display"
    )
    c.text(
        1537,
        50,
        f"{trial.mode}   /   SEED {trial.seed:03d}",
        28,
        GRAY,
        right=True,
        limit=495,
    )
    c.stamp(trial, 1576, 22)
    main = read_frame(folder, "main", i, c.px(1392))
    if wipe < 1:
        main = trial.wire.wipe(i, main, wipe)
    c.image.paste(main, (c.px(28), c.px(92)))
    label = (
        f"EXTERNAL  /  {EXTERNAL[trial.world][2]} mm"
        if wipe >= 1
        else "MUJOCO  /  NORMAL FORCE  /  LOG SCALE"
    )
    c.tag(46, 108, label, WHITE if wipe >= 1 else GOLD)
    c.tag(
        46,
        811,
        f"SIM REPLAY   /   {trial.data['time'][i]:05.2f} s   /   {trial.supervisor}",
    )
    c.tag(1090, 811, "SHA256 " + trial.result["sha256"][:10], GRAY)
    rows = [("head", "HEAD POV"), ("left", "LEFT WRIST"), ("wrist", "RIGHT WRIST")]
    if trial.legacy and not (folder / "left").exists():
        rows[1] = ("wire", "CONTACT NORMALS")
    for k, (cam, label) in enumerate(rows):
        y = 92 + k * 264
        w = c.px(454)
        image = (
            trial.wire.frame(i, w) if cam == "wire" else read_frame(folder, cam, i, w)
        )
        c.image.paste(image, (c.px(1438), c.px(y)))
        c.tag(1450, y + 11, label)
    c.phase(trial, i)
    c.metrics(trial, i)
    return c.image


@lru_cache(4)
def vignette(width, world):
    """Leave the glass (lower left) and the robot's feet (center) unobscured."""
    h = width * 9 // 16
    y, x = np.ogrid[0 : 1 : complex(h), 0 : 1 : complex(width)]
    top = 218 * np.clip(1 - y * 4.8, 0, 1)
    if world == "cafe":
        shade = (
            212 * np.clip((0.57 - y) / 0.22, 0, 1) * np.clip((0.61 - x) / 0.23, 0, 1)
        )
    elif world == "warehouse":
        shade = (
            224 * np.clip((y - 0.45) / 0.26, 0, 1) * np.clip((0.46 - x) / 0.16, 0, 1)
        )
    else:
        shade = 235 * np.clip((y - 0.51) / 0.39, 0, 1)
    mask = Image.fromarray(np.uint8(np.maximum(shade, top) + 0 * x))
    layer = Image.new("RGBA", (width, h), INK)
    layer.putalpha(mask)
    return layer


def hero(trial, folder, i, width, chapter, progress):
    """Use only the recorded external view for the two bookends of each shot."""
    image = read_frame(folder, "main", i, width)
    ending = progress > 0.65
    rack = trial.world == "server_rack"
    wipe = (progress * 8 - 0.9) / 1.5 if rack else 1
    if wipe < 1:
        image = trial.wire.wipe(i, image, wipe)
    # Crop around the actual action. The warehouse opening stays wide to show feet.
    amount = (progress - 0.65) / 0.35 if ending else progress / 0.34
    zoom = 1.15 + 0.21 * amount if ending else 1 + 0.08 * amount
    if trial.world == "warehouse" and not ending:
        zoom = 1
    center = {
        "warehouse": (0.51, 0.36),
        "server_rack": (0.52, 0.49),
        "cafe": (0.31, 0.67),
    }[trial.world]
    dx, dy = (v * (1 - 1 / zoom) for v in image.size)
    x, y = dx * center[0], dy * center[1]
    image = image.resize(
        image.size,
        Image.Resampling.LANCZOS,
        box=(x, y, image.width - dx + x, image.height - dy + y),
    )
    image = Image.alpha_composite(
        image.convert("RGBA"), vignette(width, trial.world)
    ).convert("RGB")
    c = Canvas(width, image)
    c.brand(54, 66)
    c.text(
        1862,
        66,
        f"SIM REPLAY  /  {trial.mode}  /  {trial.supervisor}  /  {trial.data['time'][i]:05.2f} s",
        32,
        WHITE,
        right=True,
    )
    if wipe < 1:
        c.tag(54, 127, "MUJOCO   /   CONTACT NORMALS   /   LOG SCALE", GOLD)
    if ending:
        c.stamp(trial, 1544, 908)
    intro = f"0{chapter}   /   {trial.title.upper()}"
    if rack:
        c.text(55, 808, intro, 34, MINT)
        c.text(51, 899, SHOTS[trial.world][3], 107, WHITE, "display")
        c.text(56, 994, trial.caption(ending), 37, WHITE, "bold", limit=1440)
    else:
        y = 180 if trial.world == "cafe" else 728
        c.text(55, y, intro, 34, MINT)
        c.text(51, y + 82, SHOTS[trial.world][3], 88, WHITE, "display")
        for j, detail in enumerate(trial.caption(ending).split("     /     ")):
            c.text(56, y + 167 + 46 * j, detail, 36, WHITE, "bold", limit=665)
    c.rect(0, 1073, 1920 * progress, 7, MINT)
    return c.image


def table(width, csv_path):
    """Use counts to preserve denominators, including partial and absent cells."""
    modes = {
        "oracle": "Oracle",
        "vision": "Vision",
        "astra_vision": "Astra vision",
        "heuristic": "Heuristic",
        "bimanual": "Bimanual",
    }
    entries = {}
    deadlines = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["world"], row["mode"]
            if key[0] not in SHOTS or key[1] not in modes:
                continue
            n = int(row["trials"])
            if not n:
                continue
            k = int(row["verified"])
            if (
                key in entries
                or not 0 <= k <= n
                or abs(float(row["rate"]) - k / n) > 0.0051
            ):
                raise ValueError(f"Inconsistent leaderboard data for {key}")
            entries[key] = (k, n)
            if key[1] == "astra_vision" and row.get("accepted"):
                timely = int(row["accepted"])
                if not 0 <= timely <= n:
                    raise ValueError("Invalid deadline count")
                deadlines[key[0]] = f"{timely}/{n}"
    c = Canvas(width)
    c.brand(54, 72)
    c.text(1864, 72, "OFFLINE AUDIT    /    600 Hz", 32, GRAY, right=True)
    c.rect(54, 132, 1810, 2, LINE)
    c.text(51, 212, "Stress tests", 79, WHITE, "display")
    c.text(1174, 225, "VERIFIED  /  TRIALS", 29, MINT, right=True)
    for col, world in enumerate(SHOTS):
        c.text(397 + 272 * col, 331, SHOTS[world][2], 34, WHITE, "bold")
    for j, (mode, title) in enumerate(modes.items()):
        y = 414 + j * 102
        c.text(56, y, title, 38, WHITE, "display")
        for col, world in enumerate(SHOTS):
            x = 397 + 272 * col
            if (world, mode) not in entries:
                c.text(x, y, "—", 33, GRAY, "bold")
                continue
            k, n = entries[world, mode]
            c.text(x, y, f"{k} / {n}", 34)
            c.rect(x, y + 31, 219, 7, LINE)
            if k:
                c.rect(x, y + 31, 219 * k / n, 7, MINT)
    c.rect(54, 899, 1810, 2, LINE)
    note = "On-time Astra replies     " + "      ".join(
        f"{SHOT[2]}  {deadlines.get(w, '—')}" for w, SHOT in SHOTS.items()
    )
    c.text(55, 951, note, 34, GOLD, "bold")
    c.text(
        55,
        1014,
        "Late replies ran on local control. Compare matched starts in the study.",
        30,
        GRAY,
    )
    return c.image


def failure_window(trial):
    """Center each replay on a failed 600 Hz check, even between display frames."""
    r = trial.result
    m = trial.meta
    if r["verified"]:
        raise ValueError("A verified run cannot be used as failure evidence")
    c = trial.data["contacts"]
    pair = c[:, 1:3].astype(int)
    body = np.array(m["geom_bodyid"])[pair]
    names = m["body_names"]
    if trial.world == "cafe":
        obstacle = np.array([s.startswith("clutter") for s in names])[body].any(1)
        hit = np.array(
            [
                s.startswith(
                    ("left_", "right_", "torso", "pelvis", "item", "drop", "tray")
                )
                for s in names
            ]
        )[body].any(1)
        hits = obstacle & hit
        event = np.bincount(c[hits, 0].astype(int), weights=c[hits, 9]) > 0.001
        label = "Clutter contact"
        count = r["collision_steps"]
    else:
        floor = (pair == m["geom_names"].index("floor")).any(1)
        support = []
        for side in ("left", "right"):
            foot = names.index(side + "_ankle_roll_link")
            hits = (body == foot).any(1) & floor
            support.append(
                np.bincount(
                    c[hits, 0].astype(int), weights=c[hits, 9], minlength=r["steps"]
                )
            )
        event = np.minimum(*support) < 1
        label = "Foot load below 1 N"
        count = r["unsupported_foot_steps"]
    if not count or event.sum() != count:
        raise ValueError("Failure evidence no longer matches the audit")
    return np.flatnonzero(event), label


def closing(width, fps, leaderboard):
    base = table(width, leaderboard)
    # Development cases are separate from the leaderboard and identified by hash.
    failures = [ROOT / "cafe/smoke/vision/002", ROOT / "warehouse/dev6"]
    total = 5 * fps
    for j, path in enumerate(failures):
        trial = Trial(path)
        events, label = failure_window(trial)
        center = events[0] // 10
        length = (j + 1) * total // 2 - j * total // 2
        start = max(0, min(center - 45, len(trial.data["time"]) - 90))
        for k in range(length):
            i = start + round(89 * k / (length - 1))
            c = Canvas(width, base.copy())
            c.text(1230, 224, "FAILED DEVELOPMENT RUN", 32, RED, "bold", limit=637)
            c.image.paste(trial.wire.frame(i, c.px(635)), (c.px(1230), c.px(296)))
            c.text(
                1230,
                702,
                f"{trial.title.upper()}   /   {trial.mode}   /   {trial.result['sha256'][:8]}",
                26,
                GRAY,
                limit=634,
            )
            c.text(1230, 773, label, 48, WHITE, "display")
            c.text(1230, 839, f"{len(events)} steps at 600 Hz", 31, RED)
            # Keep sub-frame failures visible, even when the nearest displayed
            # sample is several milliseconds away.
            c.rect(1230, 655, 635, 11, LINE)
            for tick in events[(events >= 10 * start) & (events < 10 * (start + 90))]:
                c.rect(1230 + (tick - 10 * start) * 635 / 900, 655, 3, 11, RED)
            c.rect(1230 + (i - start) * 635 / 90, 650, 4, 21, WHITE)
            yield c.image


def reel(folder, width, stride, leaderboard):
    fps = 60 // stride
    for chapter, (world, (run, duration, _, _)) in enumerate(SHOTS.items(), 1):
        trial = Trial(ROOT / world / run)
        frames = folder / world
        indices = sorted(
            int(p.stem) for p in (frames / "main").glob("*.png") if p.stem.isdecimal()
        )
        if (
            len(indices) < 3 * fps
            or indices[-1] >= len(trial.data["time"])
            or not np.all(np.diff(indices) == stride)
        ):
            raise ValueError(
                f"Need at least 3s of contiguous frames at stride {stride} in {frames}/main"
            )
        n = fps * duration
        for k in range(n):
            progress = k / (n - 1)
            i = indices[round(progress * (len(indices) - 1))]
            if 0.34 <= progress <= 0.65:
                yield hud(trial, frames, i, width)
            else:
                yield hero(trial, frames, i, width, chapter, progress)
    yield from closing(width, fps, leaderboard)


def clip(path, frames, width, first, last, stride, still):
    trial = Trial(path)
    if last is None:
        last = len(trial.data["time"]) - 1
    if not 0 <= first <= last < len(trial.data["time"]):
        raise ValueError("Requested interval exceeds recording")
    if still:
        yield hud(trial, frames, first, width)
        return
    for i in range(first, last + 1, stride):
        t = (i - first) / 60
        yield hud(trial, frames, i, width, (t - 0.42) / 1.0)


def encode(images, target, width, fps):
    """Publish only complete files. Keep an earlier good preview on input error."""
    tmp = target.with_suffix(".partial.mp4")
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
        f"{width}x{width * 9 // 16}",
        "-r",
        str(fps),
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
        str(tmp),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for frame in images:
                proc.stdin.write(frame.tobytes())
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--reel", action="store_true")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--target", type=Path)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, help="Inclusive source frame")
    p.add_argument(
        "--still", action="store_true", help="Save --first with the four-camera HUD"
    )
    p.add_argument(
        "--leaderboard", type=Path, default=Path("results/worldbench_leaderboard.csv")
    )
    a = p.parse_args()
    if a.stride <= 0 or 60 % a.stride or a.width < 640 or a.width % 32:
        p.error("Use a stride dividing 60 and a width divisible by 32, at least 640")
    if a.reel and (a.still or a.first or a.last is not None):
        p.error("The reel uses every available source interval")
    if a.target is None:
        if not a.reel:
            p.error("--target is required for a single clip or still")
        a.target = Path("gallery/worldbench-flagship.mp4")
    if not a.still and a.target.suffix.lower() != ".mp4":
        p.error("Video output requires an .mp4 target")
    a.target.parent.mkdir(parents=True, exist_ok=True)
    if a.reel:
        frames = reel(a.frames, a.width, a.stride, a.leaderboard)
    else:
        frames = clip(a.run, a.frames, a.width, a.first, a.last, a.stride, a.still)
    if a.still:
        next(frames).save(a.target)
    else:
        encode(frames, a.target, a.width, 60 // a.stride)


if __name__ == "__main__":
    main()
