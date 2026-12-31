"""Recorded transforms only. Blender has no authority over task outcomes."""

import argparse, sys, json, random, bpy, bmesh, numpy as np
from math import pi, sin, cos, radians
from mathutils import Vector
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.cameras import EXTERNAL
from studio.materials import ROOT, mat, brushed, scan

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--cams", default="main,head,wrist,left")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int)
ap.add_argument("--stride", type=int, default=5)
ap.add_argument("--inset", type=int)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
run = a.run
with np.load(run / "trajectories.npz") as tr:
    pos, quat = tr["xpos"], tr["xquat"]
model = np.load(".cache/coffee.npz")
legacy = not (run / "meta.json").exists()
meta = (
    json.loads((run / "meta.json").read_text())
    if not legacy
    else dict(world="cafe", body_names=list(model["names"]))
)
world = meta["world"]
names = meta["body_names"]
assert len(names) == pos.shape[1] and names[:45] == list(model["names"][:45])
bpy.ops.wm.read_factory_settings(use_empty=True)
from studio.geometry import cube, mesh, cyl, obj, finish

sc = bpy.context.scene
ctx = bpy.context
sc.render.engine = "CYCLES"
dev = ctx.preferences.addons["cycles"].preferences
dev.compute_device_type = "METAL"
dev.refresh_devices()
for device in dev.devices:
    device.use = device.type == "METAL"
assert any(x.use for x in dev.devices)
sc.cycles.device = "GPU"
sc.cycles.samples = a.samples
sc.cycles.max_bounces = 8
sc.cycles.diffuse_bounces = 4
sc.cycles.glossy_bounces = 4
sc.cycles.transmission_bounces = 8
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.render.use_persistent_data = True
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.35
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.fps = 60
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 16
sc.world = bpy.data.worlds.new("Interior")
sc.world.use_nodes = True
t = sc.world.node_tree
env = t.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(
    str(ROOT / ("studio_hdri.hdr" if world == "cafe" else "bay_hdri.hdr"))
)
bg = t.nodes.get("Background")
t.links.new(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.32
oak = scan("oak", 0.94)
stone = scan("concrete", 0.43)
blue = mat("Petrol enamel", (0.025, 0.18, 0.21), 0.31, 0.34)
silver = brushed(mat("Satin alloy", (0.6, 0.64, 0.68), 0.28, 0.8))
poly = brushed(mat("Ivory composite", (0.75, 0.73, 0.68), 0.29, 0.14))
steel = scan("steel", 1.2, 0.82, (0.36, 0.39, 0.4))
visor = mat("Visor", (0.009, 0.014, 0.022), 0.11, 0.53)
black = brushed(mat("Graphite", (0.024, 0.027, 0.034), 0.36, 0.47))
rubber = brushed(mat("Grip", (0.031, 0.036, 0.036), 0.57), 0.35)
glow = mat("LED", (1, 0.62, 0.27), 0.27, 0, 5)
brass = mat("Brass", (0.56, 0.27, 0.07), 0.26, 0.85)
white = mat("Glaze", (0.9, 0.86, 0.71), 0.17)
jade = mat("Jade", (0.05, 0.28, 0.185), 0.3)
clay = mat("Terracotta", (0.34, 0.12, 0.052), 0.48)
coffee = brushed(mat("Roast", (0.09, 0.019, 0.006), 0.37), 0.32)
parts = [obj(n, None) for n in names]


def by(n):
    return parts[names.index(n)]


for p in parts:
    p.rotation_mode = "QUATERNION"
for name, (idx, x, q, mi) in json.loads(str(model["meta"])).items():
    ob = mesh(name, model[name + "_v"], model[name + "_f"])
    material = (
        black
        if mi == 1
        else (silver if any(k in name for k in ("yaw", "roll", "elbow")) else poly)
    )
    if name == "head_link":
        material = visor
    if "hand" in name:
        material = black if "palm" in name or "_0_" in name else rubber
    if (
        "hand" in name
        or "wrist" in name
        or "arm" in name
        or "elbow" in name
        or "shoulder" in name
    ):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.000003)
        for e in bm.edges:
            e.smooth = e.calc_face_angle(0) < radians(42)
        bm.to_mesh(ob.data)
        bm.free()
        normal = ob.modifiers.new("Panel normals", "WEIGHTED_NORMAL")
        normal.keep_sharp = True
    finish(ob, x, material, parent=parts[idx])
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = q


def sphere(p, r, m, parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, radius=r)
    ob = ctx.object
    for f in ob.data.polygons:
        f.use_smooth = True
    return finish(ob, p, m, parent=parent)


sphere((0.006, 0, 0.398), 1, visor, by("torso_link_rev_1_0")).scale = (
    0.056,
    0.049,
    0.065,
)


def label(p, text, size, material, rotation=(pi / 2, 0, -pi / 2), parent=None):
    curve = bpy.data.curves.new("Screen print", "FONT")
    curve.body = text
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    ob = obj("Mark", curve)
    finish(ob, p, material, parent=parent)
    ob.rotation_euler = rotation
    return ob


def aim(o, p, target):
    o.location = p
    o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


def light(p, target, power, width, color):
    data = bpy.data.lights.new("Softbox", "AREA")
    data.energy = power
    data.size = width
    data.color = color
    aim(obj("Light", data), p, target)


def recorded(select):
    for i, n in enumerate(meta["geom_names"]):
        body = meta["geom_bodyid"][i]
        b = parts[body]
        if body < 45 and n not in ("left_pad", "right_pad"):
            continue
        m = select(n, tuple(meta["geom_rgba"][i][:3]))
        if m is None:
            continue
        size = np.array(meta["geom_size"][i])
        x = meta["geom_pos"][i]
        q = meta["geom_quat"][i]
        g = meta["geom_type"][i]
        if g == 6:
            o = cube(x, 2 * size, m, min(0.002, min(size) * 0.23), b)
        elif g == 2:
            o = sphere(x, size[0], m, b)
        elif g in [3, 5]:
            o = cyl(x, size[0], size[1] * 2, m, min(0.00055, size[0] / 8), b)
            if g == 3:
                for sign in (-1, 1):
                    sphere((0, 0, sign * size[1]), size[0], m, o)
        else:
            continue
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = q


random.seed(86)
exec(compile(Path("worlds", world, "stage_blender.py").read_text(), world, "exec"))
cams = {}
eye, target, lens = EXTERNAL[world] if world != "kirana" else kirana_camera(0)
for n, loc, dst, fl, par in [
    ("main", eye, target, lens, None),
    (
        "head",
        (0.102, 0, 0.422),
        (
            0.42,
            -0.17 if world != "warehouse" else 0,
            0.17 if world == "server_rack" else 0.055,
        ),
        15,
        by("torso_link_rev_1_0"),
    ),
    (
        "wrist",
        (-0.035, 0.034, 0.089),
        (0.145, 0.035, -0.005),
        14,
        by("right_wrist_yaw_link"),
    ),
    (
        "left",
        (-0.035, -0.034, 0.089),
        (0.145, -0.035, -0.005),
        14,
        by("left_wrist_yaw_link"),
    ),
]:
    cam = bpy.data.cameras.new(n)
    cam.lens = fl
    cam.clip_start = 0.004
    cam.clip_end = 25
    o = obj(n, cam)
    o.parent = par
    aim(o, loc, dst)
    cams[n] = o
    if n != "main":
        cam.type = "PANO"
        cam.panorama_type = "FISHEYE_EQUISOLID"
        cam.fisheye_lens = 14.5
        cam.fisheye_fov = pi
    else:
        cam.dof.use_dof = True
        cam.dof.focus_distance = (Vector(eye) - Vector(target)).length
        cam.dof.aperture_fstop = 7.1
# Key every recorded pose, with quaternion hemisphere continuity. Blender
# samples either side of the shutter for velocity. Never drive an unrecorded pose.
for j, p in enumerate(parts):
    if world == "kirana":
        break  # no shutter interpolation, load measured poses directly at render time
    q = quat[:, j].copy()
    signs = np.sign((q[1:] * q[:-1]).sum(axis=1))
    signs[signs == 0] = 1
    q[1:] *= np.cumprod(signs)[:, None]
    frames = (
        [0]
        if (np.ptp(pos[:, j], axis=0).max() < 1e-9 and np.ptp(q, axis=0).max() < 1e-9)
        else range(len(pos))
    )
    for i in frames:
        p.location = pos[i, j]
        p.rotation_quaternion = q[i]
        if len(frames) > 1:
            p.keyframe_insert("location", frame=i)
            p.keyframe_insert("rotation_quaternion", frame=i)
for cam in a.cams.split(","):
    sc.camera = cams[cam]
    width = (a.inset or a.width) if cam != "main" else a.width
    sc.render.resolution_x = width
    sc.render.resolution_y = round(width * 9 / 16)
    target = a.out / cam
    target.mkdir(exist_ok=True, parents=True)
    for i in range(
        a.start, min(len(pos), 1 + (a.start if a.end is None else a.end)), a.stride
    ):
        path = target / f"{i:04}.png"
        if path.exists():
            continue
        sc.frame_set(i)
        if world == "kirana":
            for j, body in enumerate(parts):
                body.location = pos[i, j]
                body.rotation_quaternion = quat[i, j]
        if world == "kirana" and cam == "main":
            eye, look_at, lens = kirana_camera(i)
            aim(sc.camera, eye, look_at)
            sc.camera.data.lens = lens
            sc.camera.data.dof.focus_distance = (Vector(eye) - Vector(look_at)).length
        sc.render.filepath = str(path.resolve())
        print(path, flush=True)
        bpy.ops.render.render(write_still=True)
