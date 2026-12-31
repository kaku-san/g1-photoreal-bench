"""Blender 5.2 offline pass. Nothing in this file changes a simulated pose."""

import bpy, sys, numpy as np, json, argparse, random
from pathlib import Path
from mathutils import Vector
from math import pi, sin, cos

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--run", default="examples/cup")
ap.add_argument("--out", default="frames")
ap.add_argument("--width", type=int, default=768)
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--cams", default="main,head,wrist")
ap.add_argument("--start", type=int, default=163)
ap.add_argument("--end", type=int)
ap.add_argument("--stride", type=int, default=4)
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
root = Path(args.run)
kind = json.loads((root / "results.json").read_text())["kind"]
model = np.load(".cache/" + kind + ".npz")
names = list(model["names"])
with np.load(root / "trajectories.npz") as a:
    pos, quat = a["xpos"], a["xquat"]
bpy.ops.wm.read_factory_settings(use_empty=True)
ctx = bpy.context
sc = ctx.scene
sc.render.engine = "CYCLES"
dev = ctx.preferences.addons["cycles"].preferences
dev.compute_device_type = "METAL"
dev.refresh_devices()
for device in dev.devices:
    device.use = device.type == "METAL"
assert any(d.use for d in dev.devices)
sc.cycles.device = "CPU" if args.cpu else "GPU"
sc.cycles.samples = args.samples
sc.cycles.max_bounces = 4
sc.cycles.diffuse_bounces = 2
sc.cycles.glossy_bounces = 2
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.render.use_persistent_data = True
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.compression = 10
sc.render.fps = 60
sc.world = bpy.data.worlds.new("Daylight")
sc.world.use_nodes = True
tree = sc.world.node_tree
env = tree.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(
    str(
        Path(bpy.utils.resource_path("LOCAL"))
        / "datafiles/studiolights/world/interior.exr"
    )
)
bg = tree.nodes.get("Background")
tree.links.new(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.55


def mat(name, col, rough=0.3, metal=0.0, glow=0):
    a = bpy.data.materials.new(name)
    a.use_nodes = True
    b = a.node_tree.nodes.get("Principled BSDF")
    for key, v in [
        ("Base Color", (*col, 1)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Emission Color", (*col, 1)),
        ("Emission Strength", glow),
    ]:
        b.inputs[key].default_value = v
    return a


def textured(a, colors, scale, relief):
    t = a.node_tree
    n = t.nodes
    l = t.links
    uv = n.new("ShaderNodeTexCoord")
    mul = n.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale
    l.new(uv.outputs["Object"], mul.inputs[0])
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3
    noise.inputs["Detail"].default_value = 5
    l.new(mul.outputs[0], noise.inputs[0])
    ramp = n.new("ShaderNodeValToRGB")
    for i, c in enumerate(colors):
        e = ramp.color_ramp.elements[i]
        e.color = (*c, 1)
        e.position = [0.25, 0.78][i]
    l.new(noise.outputs[0], ramp.inputs[0])
    bs = n.get("Principled BSDF")
    l.new(ramp.outputs[0], bs.inputs["Base Color"])
    bump = n.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = relief
    bump.inputs["Strength"].default_value = 0.26
    l.new(noise.outputs[0], bump.inputs["Height"])
    l.new(bump.outputs[0], bs.inputs["Normal"])
    return a


oak = textured(
    mat("Walnut", (0.3, 0.1, 0.02), 0.34),
    [(0.08, 0.024, 0.009), (0.49, 0.23, 0.087)],
    (25, 2, 32),
    0.00035,
)
stone = textured(
    mat("Honed basalt", (0.2, 0.2, 0.2), 0.43),
    [(0.024, 0.04, 0.047), (0.155, 0.195, 0.21)],
    (22, 22, 22),
    0.00025,
)
blue = mat("Petrol enamel", (0.033, 0.145, 0.195), 0.29, 0.2)
silver = mat("Satin alloy", (0.59, 0.62, 0.64), 0.29, 0.62)
poly = mat("Ivory composite", (0.72, 0.72, 0.68), 0.29, 0.15)
steel = mat("Stainless", (0.43, 0.44, 0.45), 0.25, 0.9)
visor = mat("Black glass", (0.009, 0.013, 0.022), 0.13, 0.45)
black = mat("Graphite", (0.022, 0.027, 0.031), 0.38, 0.35)
rubber = mat("Soft grip", (0.034, 0.035, 0.035), 0.57)
clay = mat("Glaze", (0.76, 0.56, 0.32), 0.23)
coffee = mat("Coffee beads", (0.116, 0.036, 0.011), 0.21)
glow = mat("Task light", (1, 0.55, 0.21), 0.3, 0, 5)
brass = mat("Brass", (0.58, 0.287, 0.09), 0.27, 0.83)
jade = mat("Celadon", (0.05, 0.32, 0.28), 0.18)
white = mat("Porcelain", (0.89, 0.80, 0.63), 0.19)


def obj(name, data):
    o = bpy.data.objects.new(name, data)
    sc.collection.objects.link(o)
    return o


def finish(o, p, m, bev=0, parent=None):
    o.location = p
    o.data.materials.append(m)
    if parent:
        o.parent = parent
    if bev:
        b = o.modifiers.new("Rounded edges", "BEVEL")
        b.width = bev
        b.segments = 3
        b.harden_normals = True
    return o


def cube(p, size, m, bev=0.002, parent=None):
    a, b, c = np.array(size) / 2
    me = bpy.data.meshes.new("block")
    me.from_pydata(
        [(x, y, z) for x in (-a, a) for y in (-b, b) for z in (-c, c)],
        [],
        [
            (0, 1, 3, 2),
            (4, 6, 7, 5),
            (0, 4, 5, 1),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 5, 7, 3),
        ],
    )
    o = obj("block", me)
    return finish(o, p, m, bev, parent)


def cyl(p, r, h, m, bev=0.001, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=h)
    o = ctx.object
    for f in o.data.polygons:
        f.use_smooth = len(f.vertices) == 4
    return finish(o, p, m, bev, parent)


def mesh(name, v, f):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.loops.add(3 * len(f))
    me.loops.foreach_set("vertex_index", np.asarray(f, np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(len(f), dtype=np.int32) * 3)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.update()
    return obj(name, me)


parts = [obj(n, None) for n in names]
for part in parts:
    part.rotation_mode = "QUATERNION"
for name, (i, p, q, mi) in json.loads(str(model["meta"])).items():
    o = mesh(name, model[name + "_v"], model[name + "_f"])
    m = (
        black
        if mi == 1
        else (silver if "roll" in name or "yaw" in name or "elbow" in name else poly)
    )
    if name == "head_link":
        m = visor
    if "hand" in name:
        m = black if "palm" in name or "_0_" in name else rubber
    finish(o, p, m, parent=parts[i])
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = q
    if name.endswith("_link") and "hand" in name:
        weld = o.modifiers.new("STL seam", "WELD")
        weld.merge_threshold = 0.000005


def by(n):
    return parts[names.index(n)]


for n, m in [("source", oak), ("dest", blue)]:
    cube((0, 0, -0.018), (0.30, 0.198, 0.036), m, 0.004, by(n))
    cube((0, 0, -0.040), (0.27, 0.183, 0.010), steel, 0.002, by(n))
    cube((0, 0, -0.055), (0.16, 0.12, 0.02), black, 0.004, by(n))
# Dark visor insert behind the open shell in the source CAD.
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=1.0)
mask = ctx.object
mask.scale = (0.056, 0.049, 0.065)
for face in mask.data.polygons:
    face.use_smooth = True
finish(mask, (0.006, 0, 0.398), visor, parent=by("torso_link_rev_1_0"))
item = by("item")
if kind == "coffee":
    # Revolved cross-section, with an open top and 4 mm rim.
    profile = [
        (0.0001, 0),
        (0.0315, 0),
        (0.0335, 0.001),
        (0.034, 0.0035),
        (0.034, 0.081),
        (0.0335, 0.0825),
        (0.032, 0.083),
        (0.0305, 0.0825),
        (0.030, 0.081),
        (0.030, 0.008),
        (0.028, 0.006),
        (0.0001, 0.006),
    ]
    v = []
    f = []
    N = 96
    for j, (r, z) in enumerate(profile):
        for i in range(N):
            v.append((r * cos(i * 2 * pi / N), r * sin(i * 2 * pi / N), z))
            if j:
                a = (j - 1) * N + i
                b = (j - 1) * N + (i + 1) % N
                f.extend([(a, b, b + N), (a, b + N, a + N)])
    finish(mesh("Café cup", v, f), (0, 0, 0), white, parent=item)
    cyl((0, 0, 0.018), 0.03405, 0.002, brass, 0.0002, item)
    for n in names:
        if n.startswith("drop"):
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=20, ring_count=12, radius=0.009
            )
            o = ctx.object
            for face in o.data.polygons:
                face.use_smooth = True
            finish(o, (0, 0, 0), coffee, parent=by(n))
else:
    for z, r, h, a in [
        (0.062, 0.029, 0.124, jade),
        (0.138, 0.017, 0.028, jade),
        (0.159, 0.019, 0.014, brass),
        (0.055, 0.0292, 0.04, white),
    ]:
        cyl((0, 0, z), r, h, a, 0.001, item)
# Cabinetry, espresso machine and glossy tile wall, behind the working envelope.
cube((0.40, 0, 0.70), (0.44, 3, 0.07), stone, 0.006)
cube((0.40, 0, 0.34), (0.39, 3, 0.66), oak)
for i in range(-24, 25):
    cube((0.606, i * 0.06, 0.33), (0.018, 0.042, 0.65), oak, 0.004)
cube((0, 0, -0.03), (5, 6, 0.06), stone)
cube((-0.94, 0, 1.05), (0.1, 4, 2.5), stone)
cube((-0.69, 0, 0.39), (0.40, 3.7, 0.78), oak)
cube((-0.68, 0, 0.79), (0.47, 3.7, 0.04), stone)
random.seed(47)
tiles = [
    mat("Tile", (0.072 + i * 0.012, 0.159 + i * 0.015, 0.143 + i * 0.016), 0.22)
    for i in range(4)
]
for i in range(-11, 12):
    for j in range(8):
        cube(
            (-0.881, i * 0.166 + (j % 2) * 0.083, 0.862 + j * 0.103),
            (0.013, 0.163, 0.100),
            random.choice(tiles),
            0.002,
        )
for z in (1.27, 1.61):
    cube((-0.77, 0, z), (0.235, 3.5, 0.035), oak)
    cube((-0.68, 0, z - 0.02), (0.018, 3.46, 0.005), glow)
    for j in range(-9, 10):
        y = j * 0.16
        h = random.uniform(0.087, 0.188)
        cyl(
            (-0.762, y, z + 0.018 + h / 2),
            0.05,
            h,
            random.choice([black, white, clay, jade]),
            0.004,
        )
        cyl((-0.762, y, z + 0.025 + h), 0.051, 0.014, brass if j % 2 else oak)
for y in (-0.39, 0.65):
    cube((-0.681, y, 0.971), (0.27, 0.445, 0.32), steel, 0.02)
    cube((-0.533, y, 1.065), (0.064, 0.449, 0.14), black, 0.01)
    cube((-0.54, y, 0.833), (0.186, 0.428, 0.035), steel, 0.01)
    for dy in (-0.10, 0.1):
        cyl((-0.51, y + dy, 0.976), 0.044, 0.04, steel)
        cyl((-0.51, y + dy, 0.89), 0.032, 0.076, white, 0.004)
        cyl((-0.51, y + dy, 0.93), 0.029, 0.001, coffee, 0)
        for a in (-1, 1):
            o = cyl((-0.498, y + dy + a * 0.029, 1.065), 0.014, 0.015, brass)
            o.rotation_euler.y = pi / 2
for y in (-0.79, 0.55, 0.73, 0.91):
    cyl((0.41, y, 0.85), 0.055, 0.23, black if y < 0 else white, 0.004)
    cyl((0.41, y, 0.97), 0.056, 0.022, oak, 0.004)


def aim(o, p, target):
    o.location = p
    o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


for p, energy, size, tint in [
    ((0.85, -1, 2.3), 72, 1.0, (1.0, 0.86, 0.7)),
    ((-0.4, 0.75, 1.94), 54, 0.74, (1.0, 0.67, 0.39)),
    ((0.85, 1.0, 1.6), 30, 1.2, (0.74, 0.88, 1.0)),
]:
    light = bpy.data.lights.new("Softbox", "AREA")
    light.energy = energy
    light.shape = "DISK"
    light.size = size
    light.color = tint
    aim(obj("Softbox", light), p, (0.25, -0.1, 0.92))
# Window and sill across the counter
cube((1.74, 0, 0.445), (0.14, 5, 0.89), stone)
cube((1.74, 0, 0.90), (0.22, 5, 0.032), oak)
for y in range(-4, 5):
    cube((1.74, y * 0.49, 1.64), (0.069, 0.024, 1.48), black)
cube((1.74, 0, 1.28), (0.05, 5, 0.022), black)
cams = {}
for n, loc, target, lens, parent in [
    ("main", (1.24, 0.43, 1.29), (0.19, -0.118, 1.026), 35, None),
    ("head", (0.103, 0, 0.422), (0.36, -0.18, 0.16), 17, by("torso_link_rev_1_0")),
    (
        "wrist",
        (-0.05, 0.041, 0.094),
        (0.118, 0.059, -0.003),
        15,
        by("right_wrist_yaw_link"),
    ),
]:
    cam = bpy.data.cameras.new(n)
    cam.lens = lens
    cam.clip_start = 0.005
    cam.clip_end = 15
    o = obj(n, cam)
    cams[n] = o
    o.parent = parent
    aim(o, loc, target)
    if n == "main":
        cam.dof.use_dof = True
        cam.dof.focus_distance = 1.10
        cam.dof.aperture_fstop = 5.6


def update(i):
    for j, o in enumerate(parts):
        o.location = pos[i, j]
        o.rotation_quaternion = quat[i, j]


for n in args.cams.split(","):
    sc.camera = cams[n]
    sc.render.resolution_x = args.width
    sc.render.resolution_y = round(args.width * 9 / 16)
    out = Path(args.out) / n
    out.mkdir(exist_ok=True, parents=True)
    for i in range(args.start, (args.end or args.start) + 1, args.stride):
        path = out / f"{i:04d}.png"
        if path.exists():
            continue
        update(i)
        sc.render.filepath = str(path.resolve())
        print(path, sc.cycles.device, flush=True)
        bpy.ops.render.render(write_still=True)
