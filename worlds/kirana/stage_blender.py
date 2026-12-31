"""Nukkad Kirana. Executed by studio/render.py with recorded 60 Hz transforms."""

# Keep the exact G1 meshes and assign each instance its own recorded body track.
sc.cycles.max_bounces = 3
sc.cycles.diffuse_bounces = 1
sc.cycles.glossy_bounces = 2
sc.render.use_motion_blur = False
sc.view_settings.exposure = -0.55
bg.inputs[1].default_value = 0.28
nbody = len(parts) - 1
template = parts[:]
with np.load(run / "trajectories.npz") as archive:
    pos, quat = archive["all_xyz"], archive["all_quat"]
assert pos.shape[1] == (len(meta["names"]) if meta.get("service") else 1 + 5 * nbody)
for i in range(1, 5):
    for parent in template[1:]:
        cp = obj(f"R{i + 1} " + parent.name, None)
        cp.rotation_mode = "QUATERNION"
        parts.append(cp)
        for child in parent.children:
            clone = child.copy()
            sc.collection.objects.link(clone)
            clone.parent = cp
red = mat("Vermilion", (0.69, 0.036, 0.017), 0.42)
turmeric = mat("Haldi", (0.94, 0.42, 0.017), 0.36)
green = mat("Jade enamel", (0.016, 0.28, 0.16), 0.23, 0.1)
teak = mat("Teak", (0.24, 0.07, 0.022), 0.41)
paper = scan("kraft", 3, 0, (0.59, 0.34, 0.135))
cream = mat("Ivory", (0.94, 0.76, 0.41), 0.5)
orange = mat("Marigold", (1, 0.185, 0.006), 0.52)
cobalt = mat("Ink blue", (0.022, 0.092, 0.42), 0.31)
palette = [red, turmeric, green, clay, orange, cobalt, red, blue]


def printed(key):
    m = mat(str(key), (0.7, 0.6, 0.3), 0.45)
    t = m.node_tree
    pic = t.nodes.new("ShaderNodeTexImage")
    pic.image = bpy.data.images.load(
        str(Path(".cache/kirana-art", str(key) + ".png").resolve())
    )
    t.links.new(pic.outputs[0], t.nodes["Principled BSDF"].inputs["Base Color"])
    return m


prints = [printed(j) for j in range(8)]


def poster(p, w, h, m, parent=None):
    me = bpy.data.meshes.new("front")
    me.from_pydata(
        [
            (0, -w / 2, -h / 2),
            (0, w / 2, -h / 2),
            (0, w / 2, h / 2),
            (0, -w / 2, h / 2),
        ],
        [],
        [(0, 1, 2, 3)],
    )
    uv = me.uv_layers.new()
    for j, q in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[j].uv = q
    return finish(obj("print", me), p, m, 0, parent)


def retail(n, col):
    if n == "cardboard":
        return paper
    if n.startswith(("tag", "label")):
        return cream
    if n.startswith(("slot", "bar", "tyre")) or n.endswith("_pad"):
        return rubber
    if n.startswith("tape"):
        return turmeric
    if n.startswith("file"):
        return palette[int(n[-1])]
    if n.startswith(("column", "level", "foot", "bay")):
        return green
    if n.startswith(("beam", "handle", "hub")):
        return brass
    return red


for i, (spec, ticket) in enumerate(zip(meta.get("stations", []), meta["tickets"])):
    parts_local = [template[0]] + parts[1 + i * nbody : 1 + (i + 1) * nbody]
    meta["geom_size"][meta["geom_names"].index("cardboard")] = spec["half"]

    # Recreate each free payload with its own dimensions and printed label.
    def pick(n, col):
        if n.startswith(("tape", "label", "bar_")):
            return None
        return retail(n, col)

    all_parts = parts
    parts = parts_local
    recorded(pick)
    dx, dy, dz = spec["half"]
    carton = by("box")
    cube((dx + 0.0007, 0, 0), (0.001, dy * 1.86, dz * 1.6), green, 0.0001, carton)
    cube((0, 0, dz + 0.0003), (2 * dx, 0.031, 0.0006), turmeric, 0, carton)
    for s, z, size in [
        ("NUKKAD", 0.037, 0.025),
        ("#" + str(ticket["order"]), 0, 0.049),
        (ticket["label"].upper(), -0.041, 0.021),
    ]:
        label((dx + 0.0016, 0, z), s, size, cream, (pi / 2, 0, pi / 2), carton)
    shelf = by("shelf")
    for k in [0, 2]:
        for j in range(6):
            poster(
                (0.101, j * 0.07 - 0.175, (0.446 if k else -0.542) + 0.14),
                0.061,
                0.275,
                prints[(j + i + k) % 8],
                shelf,
            )
    cube((0.168, 0, -0.15), (0.009, 0.39, 0.087), red, 0.003, shelf)
    label(
        (0.174, 0, -0.15),
        "PICKUP   0" + str(i + 1),
        0.049,
        cream,
        (pi / 2, 0, pi / 2),
        shelf,
    )
    parts = all_parts

# Shop fixtures outside the manipulation envelope.
cube((1, 2.78, -0.025), (13, 16, 0.05), stone)
cube((-1.39, 2.78, 1.92), (0.12, 10, 3.92), teak)
for side in [-1.62, 7.18]:
    cube((0.6, side, 1.35), (4, 0.12, 2.7), teak)
for j in range(-4, 14):
    cube((1, j * 0.56, 0.0003), (11, 0.005, 0.0006), rubber, 0)
for j in range(-2, 10):
    cube((j * 0.56, 2.78, 0.0003), (0.005, 10, 0.0006), rubber, 0)


def bead(p, r, m):
    mesh = beads[m]
    ob = obj("petal", mesh)
    ob.location = p
    ob.scale = (r, r, r)


beads = {}
for m in (turmeric, orange, glow):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    me = bpy.data.meshes.new("Marigold")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(m)
    beads[m] = me
for j in range(10):
    y = -1.12 + j * 0.86
    cube((-1.06, y - 0.43, 1), (0.4, 0.04, 2.02), green)
    for k in range(7):
        z = 0.06 + k * 0.269
        cube((-1.04, y, z), (0.44, 0.851, 0.035), teak)
        cube((-0.812, y, z), (0.012, 0.851, 0.022), turmeric, 0)
        for u in range(7):
            f = (j * 3 + k + u // 4) % 8
            h = random.uniform(0.175, 0.23)
            coord = y + (u - 3) * 0.116
            cube((-1.008, coord, z + 0.018 + h / 2), (0.21, 0.109, h), palette[f], 0)
            poster((-0.901, coord, z + 0.018 + h / 2), 0.106, h, prints[f])
    if j % 2 == 0:
        for v in range(3):
            for k in range(8):
                poster(
                    (-0.71 + 0.02 * sin(k), y - 0.37 + v * 0.084, 1.89 - 0.11 * k),
                    0.081,
                    0.108,
                    prints[(j + v) % 8],
                )
for j in range(46):
    y = -1.36 + 0.184 * j
    cloth = cream if j % 2 else red
    cube((-0.78, y, 2.07), (0.71, 0.185, 0.055), cloth, 0.003).rotation_euler[1] = 0.13
    cube((-0.434, y, 1.977), (0.039, 0.184, 0.11), cloth, 0.016)
cube((-0.869, 2.78, 2.48), (0.094, 8.43, 0.80), green)
poster((-0.817, 2.78, 2.48), 6.40, 0.756, printed("sign"))
for y in [-1.02, 6.59]:
    for j in range(6):
        cube(
            (-0.81, y - 0.35 + j * 0.14, 2.47),
            (0.045, 0.08, 0.6),
            [red, turmeric][j % 2],
        )
for i in range(10):
    for j in range(17):
        y = -1.4 + (i + j / 17) * 0.84
        bead(
            (-0.4, y, 1.978 - 0.17 * sin(pi * j / 17)),
            0.033,
            orange if j % 4 else turmeric,
        )
    bead((-0.366, -1.4 + 0.84 * i, 1.88), 0.031, glow)
for y in [-0.04, 2.77, 5.63]:
    cube((-0.48, y, 1.894), (0.064, 1.09, 0.036), glow)
    light((1.02, y - 0.4, 2.78), (0.15, y, 0.8), 81, 1.65, (1, 0.85, 0.63))
light((2.5, 0.2, 1.8), (0, 2.78, 0.95), 160, 3.5, (0.83, 0.92, 1))
light((-0.51, 3, 1.92), (0.1, 3, 1), 85, 3.55, (1, 0.68, 0.36))


def kirana_camera(frame):
    if frame < 72 or frame >= 420:
        t = frame / 480
        return (6.63, 2.36 + 0.94 * t, 1.88), (0, 2.78, 1.19), 31
    if frame < 197:
        return (1.46, -0.98 + 0.28 * (frame - 72) / 125, 1.39), (0.19, -0.14, 0.99), 39
    if frame < 289:
        return (2.10, 2.37 + 0.55 * (frame - 197) / 92, 1.56), (0.18, 2.78, 0.92), 40
    return (1.61, -0.55 + 0.22 * (frame - 289) / 131, 1.23), (0.23, 0.13, 1.01), 39


if meta.get("walking"):
    sc.render.fps = 50
    cube((4.94, 2.78, 1.95), (0.12, 11, 4.0), green)
    cube((-1.47, 2.78, 2.0), (0.12, 14, 5.0), teak)
    poster((4.87, 2.78, 2.02), 6.4, 0.756, printed("sign")).rotation_euler[2] = pi
    for side in (-1.65, 7.21):
        cube((1.3, side, 2), (7.5, 0.15, 4.3), teak)
        for level in range(6):
            z = 0.1 + level * 0.31
            cube((1.5, side, z), (5.85, 0.35, 0.045), green, 0)
            for j in range(27):
                x = -1.0 + j * 0.205
                cube(
                    (x, side, z + 0.15),
                    (0.17, 0.31, 0.25),
                    palette[(j // 3 + level) % 8],
                    0,
                )
                poster(
                    (x, side + (0.161 if side < 0 else -0.161), z + 0.15),
                    0.16,
                    0.243,
                    prints[(j // 3 + level) % 8],
                ).rotation_euler[2] = pi / 2 if side < 0 else -pi / 2
    for j in range(36):
        cube(
            (4.75, -1.23 + j * 0.23, 1.547),
            (0.36, 0.231, 0.135),
            cream if j % 2 else red,
            0.01,
        )
    for i in range(5):
        cube((4.82, i * 1.39, 0.74), (0.2, 1.33, 1.45), oak, 0.012)
        for k in range(4):
            cube((4.7, i * 1.39, k * 0.33 + 0.22), (0.23, 1.15, 0.27), green, 0.008)
            for j in range(9):
                poster(
                    (4.58, i * 1.39 - 0.50 + j * 0.125, k * 0.33 + 0.22),
                    0.117,
                    0.24,
                    prints[(j // 2 + k) % 8],
                ).rotation_euler[2] = pi

    # Lane markings, thin painted targets and numbered pickup pads.
    for i in range(5):
        y = i * 1.39
        for j in range(9):
            for side in [-1, 1]:
                cube(
                    (0.075 + 0.36 * j, y + side * 0.55, 0.001),
                    (0.19, 0.019, 0.001),
                    turmeric,
                    0,
                )
        x = meta["destination"]
        cube((x, y, 0.001), (0.59, 0.89, 0.001), green, 0.0)
        for sign in [-1, 1]:
            cube((x + 0.285 * sign, y, 0.0018), (0.015, 0.89, 0.001), cream, 0)
            cube((x, y + 0.435 * sign, 0.0018), (0.575, 0.016, 0.001), cream, 0)
        label((x - 0.18, y, 0.0026), "0" + str(i + 1), 0.14, cream, (0, 0, -pi / 2))
        for j in [-1, 1]:
            cube(
                (1.2, y + 0.05 * j, 0.001), (0.165, 0.034, 0.0006), cream, 0
            ).rotation_euler[2] = -j * 0.68
    for y in [0.1, 2.76, 5.52]:
        light((4.35, y, 2.85), (2.6, y, 0.91), 110, 1.9, (1, 0.91, 0.78))

    def kirana_camera(frame):
        t = frame / 50
        if t < 1.46:
            return (3.59 - 0.09 * t, 2.74, 1.66), (0.1 + 0.47 * t, 2.78, 1.04), 14
        if t < 3.6:
            x = float(pos[frame, names.index("pelvis"), 0])
            return (x + 1.09 - 0.32 * (t - 1.46), -1.36, 0.73), (x + 0.03, 0, 0.666), 18
        if t < 5.04:
            return (1.73, -1.36, 1.39), (2.90, 0.02, 0.68), 21
        return (0.13 + 0.24 * (t - 5), -1.33, 2.78), (3.18, 1.84, 0.74), 21

if meta.get("service"):
    exec(compile(Path("worlds/kirana/stage_service.py").read_text(), "service", "exec"))
