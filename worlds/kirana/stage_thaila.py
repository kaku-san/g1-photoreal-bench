"""Blender set dressing attached to recorded MuJoCo body transforms."""

jute = mat("Golden jute", (0.70, 0.412, 0.136), 0.91)
brushed(jute, 0.66)
webbing = mat("Bottle green webbing", (0.012, 0.122, 0.066), 0.84)


def thaila_station(ticket, p, y, basket):
    # Small independent cross-slides on the packing bench. No moving proxies for stock.
    cube((0.70, y - 0.585, 0.775), (0.93, 0.22, 0.074), teak, 0.012)
    for x in [0.29, 1.10]:
        cube((x, y - 0.59, 0.37), (0.06, 0.14, 0.74), webbing, 0.008)
    for j, u in enumerate(ticket["slots"]):
        deck = link(p + f"counter{j}")
        cube((0, 0.009, -0.012), (0.120, 0.218, 0.024), webbing, 0.005, deck)
        cube((0, 0.009, -0.0008), (0.114, 0.208, 0.002), teak, 0.001, deck)
        cube((0, 0.11, -0.012), (0.116, 0.007, 0.014), turmeric, 0.001, deck)
        pack = link(p + f"item{j}")
        c = palette[u["id"] % 8]
        cube((0, 0, 0), (0.058, 0.054, 0.024), c, 0.007, pack)
        cube((0, 0, 0.012), (0.049, 0.030, 0.0006), cream, 0.0002, pack)
        for s in [-1, 1]:
            cube((0, 0.022 * s, 0.010), (0.05, 0.002, 0.001), turmeric, 0.0002, pack)
        for k, word in enumerate(u["name"].split()):
            label(
                (0.006 * (len(u["name"].split()) - 1) - k * 0.012, 0, 0.0126),
                word.upper(),
                min(0.010, 0.064 / len(word)),
                black,
                (0, 0, -pi / 2),
                pack,
            )
    cube((0, 0, -0.070), (0.146, 0.248, 0.010), jute, 0.003, basket)
    for s in [-1, 1]:
        cube((s * 0.069, 0, 0.005), (0.008, 0.248, 0.14), jute, 0.002, basket)
        cube((0, s * 0.119, 0.005), (0.13, 0.01, 0.14), jute, 0.003, basket)
        cube((0, s * 0.133, 0.068), (0.146, 0.018, 0.014), webbing, 0.003, basket)
        cube((s * 0.069, 0, 0.071), (0.009, 0.248, 0.008), webbing, 0.001, basket)
        for z, r, c in [
            (-0.062, 0.013, webbing),
            (-0.052, 0.004, red),
            (0.058, 0.004, red),
        ]:
            cube((s * 0.0733, 0, z), (0.001, 0.246, r), c, 0.0002, basket)
            cube((0, s * 0.1243, z), (0.144, 0.001, r), c, 0.0002, basket)
        for edge in [-1, 1]:
            cube(
                (s * 0.0736, edge * 0.109, 0.003),
                (0.001, 0.004, 0.13),
                cream,
                0.0003,
                basket,
            )
        pts = [
            (s * 0.077, u, v)
            for u, v in [
                (-0.076, 0.067),
                (-0.060, -0.036),
                (-0.041, -0.049),
                (0.041, -0.049),
                (0.060, -0.036),
                (0.076, 0.067),
            ]
        ]
        for a, b in zip(pts, pts[1:]):
            c = cube(
                (Vector(a) + Vector(b)) / 2,
                (0.005, 0.011, (Vector(a) - Vector(b)).length + 0.003),
                webbing,
                0.001,
                basket,
            )
            c.rotation_mode = "QUATERNION"
            c.rotation_quaternion = (Vector(b) - Vector(a)).to_track_quat("Z", "X")
        mark = text_front if s == 1 else text_back
        mark((s * 0.0745, 0, 0.034), "NUKKAD", 0.017, red, basket)
        mark((s * 0.0745, 0, 0.006), "#" + str(ticket["order"]), 0.030, webbing, basket)
        mark((s * 0.0745, 0, -0.021), ticket["guest"].upper(), 0.014, red, basket)


def thaila_camera(frame):
    t = frame / 40
    x = pos[frame, 1, 0]
    if t < 1.45:
        return (1.6, -1.14, 1.48), (0.18, 0.64, 1.02), 24
    if t < 3.44:
        return (0.84, 0.10, 1.56), (0.39, -0.117, 0.974), 41
    if t < 5.49:
        return (0.87, -0.08, 1.41), (0.38, -0.105, 0.965), 36
    if t < 7.7:
        return (1.21, 2.52, 1.35), (0.2, 3.08, 1.004), 31
    if t < 9.73:
        return (2.82, 1.23, 2.15), (0.38, 3.12, 0.91), 15
    if t < 12.53:
        return (0.998, 0.208, 1.247), (0.36, -0.079, 0.977), 35
    if t < 15.27:
        return (1.027, -0.473, 1.235), (0.238, -0.02, 0.99), 36
    if t < 18.2:
        # Stay between adjacent tray rails so the loaded hand and feet remain visible.
        return (x + 0.62 - 0.18 * (t - 15.27), 0.81, 0.86), (x + 0.14, 0, 0.70), 10.5
    if t < 19.58:
        return (2.65, -1.36, 1.97), (2.53, 0.50, 0.98), 22
    if t < 21.7:
        return (2.90, -0.86, 1.36), (3.024, 0, 0.98), 31
    if t < 23.25:
        # Look over the rim as the tray moves. The five items sit low in the bag.
        bx = pos[frame, meta["names"].index("basket"), 0]
        return (bx - 0.09, -0.235, 1.69), (bx, 0, 0.881), 39
    return (1.36, 3.09, 3.23), (3.42, 3.10, 1.1), 13.5
