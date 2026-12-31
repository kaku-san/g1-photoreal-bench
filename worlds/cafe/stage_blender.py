"""Glass geometry tracks the cup. Each bean inherits one simulated sphere pose."""


def select(n, col):
    if n == "source":
        return oak
    if n == "dest":
        return stone
    if n == "tray":
        return blue
    if n == "handle":
        return brass
    if n.startswith("can"):
        return steel
    if n.startswith("lid"):
        return black


if legacy:
    for n, m in [("source", oak), ("dest", blue)]:
        cube((0, 0, -0.018), (0.30, 0.198, 0.036), m, 0.004, by(n))
else:
    recorded(select)
for n in ("source", "dest"):
    cube((0, 0, -0.041), (0.27, 0.18, 0.01), steel, 0.002, by(n))
    cube((0, 0, -0.054), (0.18, 0.1, 0.024), black, 0.004, by(n))
item = by("item")
glass = mat("Borosilicate", (0.985, 0.997, 1), 0.042)
bs = glass.node_tree.nodes["Principled BSDF"]
bs.inputs["Transmission Weight"].default_value = 1
bs.inputs["IOR"].default_value = 1.47
r = meta.get("stress", {}).get("radius", 0.034)
h = meta.get("stress", {}).get("height", 0.083)
profile = [
    (0.00001, 0.0004),
    (r - 0.002, 0.0004),
    (r - 0.0006, 0.001),
    (r, 0.003),
    (r, h - 0.001),
    (r - 0.0005, h),
    (r - 0.0034, h),
    (r - 0.004, h - 0.001),
    (r - 0.004, 0.007),
    (r - 0.005, 0.006),
    (0.00001, 0.006),
]
v = []
f = []
N = 96
for j, (rad, z) in enumerate(profile):
    for i in range(N):
        v.append((rad * cos(2 * pi * i / N), rad * sin(2 * pi * i / N), z))
        if j:
            e = (j - 1) * N + i
            b = (j - 1) * N + (i + 1) % N
            f.extend([(e, b, e + N), (e + N, b, b + N)])
finish(mesh("Open glass", v, f), (0, 0, 0), glass, parent=item)
if not legacy:
    bpy.ops.mesh.primitive_torus_add(
        major_radius=r - 0.002, minor_radius=0.0021, major_segments=64
    )
    finish(
        ctx.object,
        (0, 0, h - 0.002),
        mat("Rim marker", (0.63, 0.006, 0.35), 0.24),
        parent=item,
    )
for i, n in enumerate(names):
    if not n.startswith("drop"):
        continue
    b = sphere((0, 0, 0), 0.009, coffee, by(n))
    # An indented crease and flattened bean sides stay within the sphere envelope.
    for vertex in b.data.vertices:
        p = vertex.co
        p.z *= 0.77
        p.y *= 0.86
        if p.z > 0:
            p.z -= 0.0017 * np.exp(-(((p.y + 0.00062 * sin(530 * p.x)) / 0.0013) ** 2))
tile = scan("tile", 0.54)
cube((0.41, 0, 0.70), (0.57, 3, 0.064), stone, 0.007)
cube((0.41, 0, 0.33), (0.49, 3, 0.665), oak)
for i in range(-25, 26):
    cube((0.659, i * 0.059, 0.33), (0.018, 0.044, 0.65), oak, 0.0035)
cube((0, 0, -0.03), (7, 7, 0.06), stone)
cube((-0.944, 0, 1.26), (0.1, 5, 2.54), tile)
cube((-0.7, 0, 0.39), (0.39, 3.7, 0.78), oak)
cube((-0.68, 0, 0.79), (0.48, 3.8, 0.04), stone)
for z in (1.29, 1.69):
    cube((-0.769, 0, z), (0.25, 3.62, 0.033), oak)
    cube((-0.675, 0, z - 0.02), (0.011, 3.46, 0.006), glow)
    for j in range(-9, 10):
        y = 0.159 * j
        if j % 4 == 0:
            for k in range(3):
                cyl((-0.752, y, z + 0.048 + k * 0.043), 0.044, 0.057, white, 0.004)
        else:
            hh = random.uniform(0.092, 0.181)
            cyl(
                (-0.762, y, z + 0.018 + hh / 2),
                0.053,
                hh,
                random.choice([black, clay, jade, white]),
                0.005,
            )
            cyl((-0.762, y, z + 0.022 + hh), 0.054, 0.012, brass if j % 2 else oak)
            label(
                (-0.707, y, z + 0.07),
                "ROAST  /  %02d" % (j + 12),
                0.009,
                white,
                (pi / 2, 0, pi / 2),
            )
for y in (-0.39, 0.65):
    cube((-0.69, y, 0.974), (0.29, 0.467, 0.32), steel, 0.024)
    cube((-0.525, y, 1.076), (0.091, 0.49, 0.117), black, 0.014)
    cube((-0.544, y, 0.832), (0.198, 0.47, 0.035), steel, 0.006)
    for j in range(32):
        cube(
            (-0.516, y + 0.013 * (j - 16), 0.851), (0.133, 0.007, 0.002), black, 0.0006
        )
    for dy in (-0.10, 0.1):
        cyl((-0.511, y + dy, 0.985), 0.044, 0.058, steel)
        cyl((-0.511, y + dy, 0.894), 0.032, 0.076, white, 0.004)
        cyl((-0.511, y + dy, 0.932), 0.029, 0.001, coffee, 0)
        for k in (-1, 1):
            cyl(
                (-0.474, y + dy + k * 0.029, 1.075), 0.014, 0.015, brass
            ).rotation_euler.y = pi / 2
        cyl((-0.436, y + dy, 0.978), 0.011, 0.11, black).rotation_euler.y = pi / 2
    label((-0.478, y, 1.078), "BAR", 0.019, white, (pi / 2, 0, pi / 2))
light((0.94, -1, 2.35), (0.32, -0.2, 0.84), 74, 1, (1, 0.89, 0.73))
light((-0.4, 0.88, 1.9), (0.21, 0, 1), 63, 0.8, (1, 0.69, 0.39))
light((0.72, 1.08, 1.48), (0.34, 0, 0.82), 28, 0.73, (0.73, 0.87, 1))
