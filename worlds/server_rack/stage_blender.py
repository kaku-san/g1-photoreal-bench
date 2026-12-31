"""Rack dressings. Service rails, latch, plug and live cable use recorded bodies."""

pcb = mat("Solder mask", (0.008, 0.15, 0.064), 0.37)
over = mat("Connector", (0.024, 0.124, 0.38), 0.29)
led = mat("Activity", (0.09, 0.94, 0.35), 0.24, 0, 4)
orange = mat("Tab", (0.95, 0.18, 0.02), 0.4)
red = mat("Red", (0.48, 0.015, 0.012), 0.38)


def select(n, col):
    if n.startswith(("blade", "rail")):
        return black
    if n.startswith("harness"):
        return red if col[0] > 0.5 else rubber
    if n.startswith("board"):
        return pcb
    if n.startswith(("cable", "die", "runner", "relief", "nose")):
        return rubber
    if n.startswith(("pull_flange", "overmold")):
        return over
    if n.startswith(("shoulder", "latch")):
        return brass
    return steel


recorded(select)
cube((0, 0, -0.02), (8, 8, 0.04), stone)
for row in range(-10, 11):
    if row == 0:
        continue
    z = 1 + 0.089 * row
    cube((0.531, -0.13, z), (0.009, 0.44, 0.083), black, 0.002)
    for k in range(7):
        y = -0.306 + 0.059 * k
        cube((0.524, y, z), (0.009, 0.055, 0.075), silver if k == 6 else steel, 0.002)
        cube((0.518, y, z), (0.006, 0.05, 0.068), rubber, 0.001)
        for part in range(7):
            cube(
                (0.5145, y, z + 0.007 * part - 0.014),
                (0.002, 0.043, 0.0013),
                black,
                0.0001,
            )
        cube(
            (0.513, y - 0.011, z - 0.025),
            (0.003, 0.017, 0.005),
            orange if k == 6 else silver,
            0.0004,
        )
        cube(
            (0.513, y + 0.016, z - 0.025),
            (0.004, 0.004, 0.004),
            led if (row + k) % 5 else glow,
            0.0005,
        )
    label((0.516, 0.078, z), "U%02d" % (row + 18), 0.011, white)
for y in (-0.299, -0.088):
    for i in range(10):
        cube(
            (0.5448, y - 0.02 + i * 0.004, 1.023),
            (0.0003, 0.0006, 0.022),
            brass,
            0.00005,
        )
    for z in [1.03, 0.97]:
        for k in range(5):
            cube(
                (0.543, y - 0.036 + k * 0.013, z), (0.003, 0.009, 0.006), black, 0.0002
            )
for i in range(4):
    cube((-0.44 + i * 0.39, -1.24, 1.25), (0.38, 0.41, 2.5), black, 0.003)
for i in (-1, 1):
    y = -0.13 + i * 0.246
    for k in range(9):
        cube((0.522, y, 0.61 + 0.1 * k), (0.022, 0.018, 0.018), steel, 0.003)
    for k in range(3):
        curve = bpy.data.curves.new("Harness", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.0038
        curve.bevel_resolution = 3
        s = curve.splines.new("BEZIER")
        s.bezier_points.add(5)
        for j, p in enumerate(s.bezier_points):
            p.co = (
                0.49 - 0.014 * k - 0.04 * sin(j * 1.03),
                y - i * (0.01 * k + 0.015 * cos(j)),
                0.385 + 0.239 * j,
            )
            p.handle_left_type = "AUTO"
            p.handle_right_type = "AUTO"
        o = obj("Loom", curve)
        curve.materials.append([red, rubber, orange][k])
for k in range(6):
    cube((-0.2, k - 0.37, 2.36), (0.38, 0.82, 0.022), white)
light((-0.24, -0.48, 1.7), (0.47, -0.22, 1), 38, 0.47, (0.68, 0.84, 1))
light((0.34, 0.39, 1.29), (0.44, -0.21, 0.98), 15, 0.29, (0.47, 0.76, 1))
light((0.31, -0.43, 1.08), (0.52, -0.21, 0.96), 1.5, 0.11, (1, 0.68, 0.39))
