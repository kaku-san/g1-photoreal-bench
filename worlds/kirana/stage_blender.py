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
assert pos.shape[1] == 1 + 5 * nbody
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


for i, (spec, ticket) in enumerate(zip(meta["stations"], meta["tickets"])):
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
