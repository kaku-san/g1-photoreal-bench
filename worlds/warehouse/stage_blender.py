"""Aisle, taped carton, label, loaded rolling cart and shelving."""

card = scan("kraft", 2.3, 0, (0.46, 0.235, 0.085))
tape = mat("Packing tape", (0.34, 0.185, 0.055), 0.18)
stamp = mat("Ink", (0.26, 0.034, 0.013), 0.6)
coats = {}


def select(n, col):
    if n == "cardboard":
        return card
    if n.startswith("tape"):
        return tape
    if n.startswith(("tyre", "bar", "slot")) or n.endswith("_pad"):
        return rubber
    if n.startswith(("handle", "hub")):
        return brass
    if col not in coats:
        coats[col] = mat(n, tuple(v**1.5 for v in col), 0.34, 0.35)
    return coats[col]


recorded(select)
dx, dy, dz = meta["spec"]["half"]
for sign in (-1, 1):
    for line, z in [("FRAGILE", 0.02), ("G L A S S", -0.014)]:
        label(
            (sign * (dx + 0.0008), 0, z),
            line,
            0.026,
            stamp,
            (pi / 2, 0, sign * pi / 2),
            by("box"),
        )
    for z in [-0.044, 0.047]:
        cube(
            (sign * (dx + 0.00077), 0, z), (0.0002, 0.159, 0.0024), stamp, 0, by("box")
        )
cube((0, 0, -0.024), (15, 16, 0.048), stone)
yellow = mat("Aisle", (0.9, 0.47, 0.054), 0.49)
for y in [-0.78, 0.94]:
    cube((0, y, 0.0001), (12, 0.036, 0.0002), yellow, 0)
for x in (-2.43, -1.35, 0.9, 1.95):
    for y in (-1.95, 1.65):
        if y < 0 and x in (-1.35, 0.9):
            continue
        for off in (-0.51, 0.51):
            cube((x + off, y, 1.54), (0.067, 0.53, 3.08), blue)
        for k in range(5):
            z = 0.61 * k + 0.12
            cube((x, y, z), (1, 0.57, 0.076), yellow)
            for j in range(3):
                w = random.uniform(0.2, 0.29)
                h = random.uniform(0.2, 0.49)
                cube((x - 0.31 + 0.31 * j, y, z + 0.038 + h / 2), (w, 0.45, h), card)
                cube(
                    (x - 0.31 + 0.31 * j, y, z + 0.039 + h), (0.041, 0.45, 0.002), tape
                )
                cube(
                    (x - 0.31 + 0.31 * j, y - np.sign(y) * 0.226, z + 0.038 + h * 0.36),
                    (0.127, 0.002, 0.062),
                    white,
                )
for k in range(7):
    cube((k - 3, 0.45, 3.25), (0.22, 4, 0.045), white, 0.005)
light((1, -0.4, 2.75), (0.12, 0, 0.78), 115, 1.43, (1, 0.93, 0.76))
light((-1.6, 1.2, 2.24), (0.35, -0.25, 0.72), 110, 1, (0.66, 0.79, 1))
