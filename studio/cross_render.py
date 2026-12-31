"""Render frozen 200 Hz trajectories in Cycles. No motion synthesis or retargeting."""

import argparse
import json
import random
import sys
from math import pi
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.cameras import EXTERNAL
from studio.cross_shots import CACHE, SHOTS, STILLS, trace
from studio.materials import ROOT, brushed, mat, scan

parser = argparse.ArgumentParser()
parser.add_argument("shot", choices=SHOTS)
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--samples", type=int, default=16)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--out", type=Path, default=Path("frames/cross-bounded"))
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
from studio.geometry import cube, finish, mesh, obj

sc = bpy.context.scene
sc.render.engine = "CYCLES"
dev = bpy.context.preferences.addons["cycles"].preferences
dev.compute_device_type = "METAL"
dev.refresh_devices()
for device in dev.devices:
    device.use = device.type == "METAL"
    if device.use:
        print("Metal Cycles", device.name, flush=True)
assert any(x.use for x in dev.devices)
sc.cycles.device = "GPU"
sc.cycles.samples = args.samples
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 3
sc.cycles.glossy_bounces = 4
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.resolution_percentage = 100
sc.render.resolution_x = args.width
sc.render.resolution_y = args.width * 9 // 16
sc.render.fps = 30
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.world = bpy.data.worlds.new("Logistics hall")
sc.world.use_nodes = True
tree = sc.world.node_tree
env = tree.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(str(ROOT / "bay_hdri.hdr"))
bg = tree.nodes.get("Background")
tree.links.new(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.13


def aim(ob, p, t):
    ob.location = p
    ob.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


def light(p, t, power, w, col):
    lamp = bpy.data.lights.new("Bay light", "AREA")
    lamp.energy = power
    lamp.size = w
    lamp.color = col
    aim(obj("Softbox", lamp), p, t)


def ink(p, txt, h, m, parent=None):
    data = bpy.data.curves.new("Lettering", "FONT")
    data.body = txt
    data.align_x = "CENTER"
    data.align_y = "CENTER"
    data.size = h
    ob = finish(obj("Print", data), p, m, parent=parent)
    ob.rotation_euler = (pi / 2, 0, pi / 2)
    return ob


graphite = brushed(mat("Carbon", (0.025, 0.033, 0.041), 0.31, 0.48))
alloy = brushed(mat("Alloy", (0.36, 0.42, 0.48), 0.27, 0.79))
ivory = brushed(mat("Pearl", (0.76, 0.76, 0.71), 0.27, 0.19))
teal = brushed(mat("Ceramic", (0.07, 0.26, 0.31), 0.27, 0.42))
visor = mat("Smoked glass", (0.008, 0.015, 0.022), 0.135, 0.57)
rubber = brushed(mat("Rubber", (0.027, 0.028, 0.026), 0.67), 0.22)
stripe = mat("Safety paint", (0.96, 0.45, 0.036), 0.46)
label = mat("Shipping note", (0.64, 0.65, 0.60), 0.49)
stock = scan("kraft", 1.9, 0, (0.198, 0.102, 0.044))
card = scan("kraft", 2.2, 0, (0.48, 0.241, 0.087))
tape = mat("Tape", (0.30, 0.139, 0.046), 0.24)
steel = scan("steel", 0.85, 0.56, (0.084, 0.14, 0.16))
floor = scan("concrete", 0.34)
blue = mat("Rack enamel", (0.027, 0.125, 0.17), 0.36, 0.54)
orange = mat("Shelf beams", (0.32, 0.052, 0.01), 0.38, 0.29)
lamp = mat("Bay strip", (0.95, 0.82, 0.58), 0.12, 0, 4)
rng = random.Random(882)
cube((0, 0, -0.05), (26, 24, 0.1), floor)
cube((-3.4, 0, 2.1), (0.1, 23, 4.2), steel)
for y in [-2.11, -1.05, 0, 1.05, 2.11] if args.shot == "lineup" else [-1.82, 0, 1.82]:
    cube((0, y, 0.0002), (7, 0.024, 0.00031), stripe, 0)
for x in [-1.18, 0.83]:
    for i in range(-15, 16):
        cube((x, i * 0.226, 0.00024), (0.022, 0.144, 0.00034), stripe, 0)
for j in range(-4, 4):
    y = j * 1.4 + 0.7
    for off in [-0.67, 0.67]:
        cube((-2.04, y + off, 1.88), (0.09, 0.064, 3.76), blue)
        for h in range(16):
            cube((-1.993, y + off, 0.15 + h * 0.18), (0.002, 0.014, 0.029), graphite, 0)
    for k in range(5):
        z = 0.12 + 0.723 * k
        cube((-2.38, y, z), (0.76, 1.35, 0.082), orange)
        cube((-1.997, y - 0.47, z), (0.007, 0.25, 0.053), label, 0)
        ink((-1.991, y - 0.47, z), f"A{j + 5}  /  0{k + 1}", 0.037, graphite)
        for slot in range(3):
            cy = y + 0.424 * (slot - 1)
            height = rng.uniform(0.29, 0.58)
            cx = -2.37 + rng.uniform(-0.016, 0.02)
            cube((cx, cy, z + 0.042 + height / 2), (0.58, 0.394, height), stock, 0.006)
            cube(
                (cx + 0.291, cy, z + 0.042 + height / 2),
                (0.003, 0.045, height + 0.001),
                tape,
                0,
            )
            cube(
                (cx + 0.292, cy + 0.091, z + 0.042 + height * 0.68),
                (0.003, 0.122, 0.076),
                label,
                0,
            )
            for a in range(8):
                cube(
                    (cx + 0.294, cy + 0.05 + 0.011 * a, z + 0.042 + height * 0.68),
                    (0.001, rng.uniform(0.001, 0.007), 0.044),
                    graphite,
                    0,
                )
    cube((-1.93, y, 3.36), (0.12, 1.27, 0.038), lamp)
for s in (-1, 1):
    cube((0, 3.64 * s, 2), (14, 0.055, 4), steel)
    light((-1.35, s * 1.68, 2.36), (0, s * 0.9, 0.8), 132, 1.42, (0.72, 0.85, 1))
light((1.59, -1.86, 3.37), (0, -0.66, 0.7), 238, 1.82, (1, 0.88, 0.73))
light((1.21, 1.64, 3.66), (0, 1.41, 0.8), 160, 2.21, (1, 0.93, 0.81))
light((2.7, 1.6, 1.19), (0, 0, 1), 45, 2.26, (0.74, 0.84, 1))


def coat(name, robot):
    n = name.lower()
    if any(f in n for f in ("head_link", "head_2", "h2", "logo", "contour")):
        return visor
    if any(f in n for f in ("foot", "ankle_roll", "rubber", "hand", "wrist")):
        return rubber
    if any(
        f in n
        for f in (
            "waist",
            "hip_roll",
            "elbow",
            "shoulder_yaw",
            "ankle",
            "hip_yaw",
            "arm_2",
            "al2",
            "ar2",
        )
    ):
        return graphite
    if robot == "unitree_h1_2":
        return alloy if "torso" not in n else graphite
    if robot == "booster_k1" and n in ("trunk", "head_1"):
        return teal
    return ivory


casts = []
for spec in SHOTS[args.shot]:
    robot, seed, arm, offset = spec
    with np.load(trace(spec)) as tr:
        pos = tr["pos"].copy()
        pos[:, :, 1] += offset
        quat = tr["quat"]
    nodes = [obj("Link", None) for _ in range(pos.shape[1])]
    for ob in nodes:
        ob.rotation_mode = "QUATERNION"
    casts.append((nodes, pos, quat))
    with np.load(CACHE / (robot + ".npz")) as geos:
        for key, name, b in json.loads(str(geos["meta"])):
            ob = mesh(name, geos[key + "v"], geos[key + "f"])
            finish(ob, (0, 0, 0), coat(name, robot), parent=nodes[b])
            ob.data.set_sharp_from_angle(angle=0.72)
            mod = ob.modifiers.new("Smooth shell", "WEIGHTED_NORMAL")
            mod.keep_sharp = True
            # The open head shells omit the glass. Add a visual-only smoked insert.
            if name == "head_link" or (
                robot == "unitree_h1_2" and name == "torso_link"
            ):
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=48, ring_count=32, radius=1
                )
                cover = bpy.context.object
                for face in cover.data.polygons:
                    face.use_smooth = True
                location = (
                    (0.006, 0, 0.398) if name == "head_link" else (0.038, 0, 0.649)
                )
                finish(cover, location, visor, parent=nodes[b])
                cover.scale = (
                    (0.056, 0.049, 0.065)
                    if name == "head_link"
                    else (0.061, 0.065, 0.079)
                )
        for b, points, r in json.loads(str(geos["pads"])):
            for point in points:
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=20, ring_count=12, radius=r
                )
                pad = bpy.context.object
                for poly in pad.data.polygons:
                    poly.use_smooth = True
                finish(pad, point, rubber, parent=nodes[b])
            a, b1, c, e = np.array(points)
            width = (c - a) / np.linalg.norm(c - a)
            up = (b1 - a) / np.linalg.norm(b1 - a)
            from mathutils import Matrix

            plate = cube(
                np.mean(points, axis=0),
                (
                    np.linalg.norm(c - a) + r * 1.55,
                    r * 1.2,
                    np.linalg.norm(b1 - a) + r * 1.5,
                ),
                graphite,
                0.005,
                nodes[b],
            )
            plate.rotation_euler = Matrix(
                np.stack([width, np.cross(up, width), up], axis=1)
            ).to_euler()
        box = nodes[int(geos["box"])]
        x, y, z = geos["half"]
        cube((0, 0, 0), (2 * x, 2 * y, 2 * z), card, 0.003, box)
        cube((0, 0, z + 0.0004), (2 * x, 0.028, 0.0008), tape, 0, box)
        cube((x + 0.0004, 0, 0.035), (0.0008, 0.028, 2 * (z - 0.035)), tape, 0, box)
        cube((x + 0.0006, -0.046, 0.008), (0.001, 0.078, 0.054), label, 0.0003, box)
        ink((x + 0.0013, -0.046, 0.02), "WB / 04", 0.012, graphite, box)
        for j in range(17):
            cube(
                (x + 0.0013, -0.076 + j * 0.0036, -0.002),
                (0.0005, 0.0007 + 0.001 * (j % 3), 0.014),
                graphite,
                0,
                box,
            )
        ink((x + 0.001, 0.055, 0), "UP", 0.031, graphite, box)

cam = bpy.data.cameras.new("Bench")
sc.camera = obj("Camera", cam)
eye, target, cam.lens = EXTERNAL["cross_" + args.shot]
aim(sc.camera, eye, target)
cam.dof.use_dof = True
cam.dof.focus_distance = (Vector(target) - Vector(eye)).length
cam.dof.aperture_fstop = 1.9
cam.dof.aperture_blades = 8
folder = args.out / args.shot
folder.mkdir(parents=True, exist_ok=True)
start = STILLS[args.shot] if args.start is None else args.start
stop = start + 1 if args.end is None else args.end
for f in range(start, stop):
    out = folder / f"{f:04}.png"
    if out.is_file() and out.stat().st_size > 0:
        continue
    for nodes, pos, quat in casts:
        for i, ob in enumerate(nodes):
            ob.location = pos[f, i]
            ob.rotation_quaternion = quat[f, i]
    sc.render.filepath = str(out.with_suffix(".partial.png"))
    bpy.ops.render.render(write_still=True)
    Path(sc.render.filepath).replace(out)
