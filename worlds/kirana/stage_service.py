"""Shop fit-out for the continuous order experiment, plus illustrative customers."""

sc.render.fps = 40
sc.view_settings.exposure = -0.47
sc.cycles.max_bounces = 2
sc.cycles.glossy_bounces = 1
for name in meta["names"][len(parts) :]:
    ob = obj(name, None)
    ob.rotation_mode = "QUATERNION"
    parts.append(ob)
assert len(parts) == pos.shape[1]


def link(name):
    return parts[meta["names"].index(name)]


bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=14, radius=1.0)
for face in bm.faces:
    face.smooth = True
unit = bpy.data.meshes.new("soft form")
bm.to_mesh(unit)
bm.free()


def ball(p, s, m, parent=None):
    b = finish(obj("Form", unit.copy()), p, m, parent=parent)
    b.scale = s
    return b


def rod(p, q, r, m, parent=None):
    d = Vector(q) - Vector(p)
    ob = ball((Vector(p) + Vector(q)) / 2, (r, r, d.length / 2 + r * 0.46), m, parent)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = d.to_track_quat("Z", "Y")
    return ob


def text_front(pt, txt, size, m, parent=None):
    return label(pt, txt, size, m, (pi / 2, 0, pi / 2), parent)


def text_back(pt, txt, size, m, parent=None):
    return label(pt, txt, size, m, (pi / 2, 0, -pi / 2), parent)


saffron = mat("Orange cotton", (0.95, 0.225, 0.018), 0.63)
berry = mat("Rani pink", (0.69, 0.018, 0.124), 0.53)
cotton = mat("Cotton", (0.79, 0.75, 0.615), 0.75)
indigo = mat("Indigo", (0.019, 0.055, 0.13), 0.65)
hair = mat("Hair", (0.019, 0.008, 0.006), 0.59)
skin = [
    mat("Skin" + str(i), rgb, 0.58)
    for i, rgb in enumerate(
        [
            (0.47, 0.201, 0.086),
            (0.62, 0.302, 0.16),
            (0.33, 0.128, 0.058),
            (0.51, 0.246, 0.117),
            (0.62, 0.275, 0.131),
        ]
    )
]
signwhite = mat("Printed white", (0.95, 0.96, 0.88), 0.48, 0, 0.22)
jade = mat("Paid", (0.02, 0.81, 0.35), 0.27, 0, 1.2)
if meta.get("bagging"):
    exec(compile(Path("worlds/kirana/stage_thaila.py").read_text(), "thaila", "exec"))
guests = []
for i, ticket in enumerate(meta["tickets"]):
    p = f"s{i}_" if i else ""
    y = i * 1.55
    desk = ticket["dest"] + 0.385
    feed = link(p + "feed")
    guest = link(p + "guest")
    basket = link(p + "basket")
    for sign, side in [(1, "left"), (-1, "right")]:
        sweep = meta.get("bagging") and side == "right"
        cube(
            (0.105, -sign * 0.049, -0.010 if sweep else 0),
            (0.106, 0.052, 0.078 if sweep else 0.058),
            rubber,
            0.006,
            link(p + side + "_wrist_yaw_link"),
        )
    cube((0, 0, -0.017), (0.228, 0.318, 0.034), red, 0.005, feed)
    cube((0, 0, -0.40), (0.118, 0.12, 0.732), green, 0.005, feed)
    cube((0.395, y - 0.282, 0.029), (0.25, 0.96, 0.055), brass, 0.009)
    cube((0.395, y - 0.282, 0.056), (0.103, 0.925, 0.012), black, 0.004)
    if meta.get("bagging"):
        thaila_station(ticket, p, y, basket)
    else:
        # Magazine at the rear of each lane. The moving split gates and every pack have their own recorded transforms.
        for side in [-1, 1]:
            cube(
                (0.395, y - 0.565 + side * 0.15, 1.02),
                (0.36, 0.024, 0.041),
                green,
                0.003,
            )
            cube(
                (0.395 + side * 0.18, y - 0.565, 1.012),
                (0.024, 0.31, 0.035),
                green,
                0.004,
            )
        cube((0.214, y - 0.565, 0.50), (0.04, 0.20, 1.0), green, 0.006)
        cube((0.207, y - 0.565, 1.14), (0.05, 0.30, 0.25), teak, 0.009)
        cube((0.205, y - 0.565, 1.264), (0.13, 0.32, 0.04), red, 0.003)
        text_front((0.234, y - 0.565, 1.214), "BAY   0" + str(i + 1), 0.043, cream)
        for j, u in enumerate(ticket["slots"]):
            for side in ["a", "b"]:
                cube(
                    (0, 0, 0),
                    (0.052, 0.04, 0.01),
                    turmeric,
                    0.0008,
                    link(p + side + str(j)),
                )
            pack = link(p + "item" + str(j))
            c = palette[u["id"] % 8]
            cube((0, 0, 0), (0.092, 0.036, 0.110), c, 0.002, pack)
            cube((0, 0, 0.055), (0.091, 0.035, 0.001), cream, 0.0002, pack)
            label(
                (0, 0, 0.0558),
                u["name"].upper(),
                min(0.014, 0.124 / max(1, len(u["name"]))),
                black,
                (0, 0, 0),
                pack,
            )
            for s in [-1, 1]:
                cube((s * 0.0464, 0, 0), (0.0008, 0.031, 0.091), cream, 0.0001, pack)
                tag = label(
                    (s * 0.04695, 0, 0),
                    u["name"].upper(),
                    min(0.012, 0.126 / len(u["name"])),
                    red,
                    (pi / 2, 0, s * pi / 2),
                    pack,
                )
                tag.rotation_mode = "QUATERNION"
                tag.rotation_quaternion = tag.rotation_euler.to_quaternion()
                from mathutils import Quaternion

                tag.rotation_quaternion = (
                    Quaternion((1, 0, 0), s * pi / 2) @ tag.rotation_quaternion
                )
                cube(
                    (0, s * 0.0182, 0.008), (0.083, 0.0006, 0.034), cream, 0.0001, pack
                )
                label(
                    (0, s * 0.0186, 0.008),
                    u["name"].upper(),
                    min(0.014, 0.122 / len(u["name"])),
                    black,
                    (pi / 2, 0, pi if s == 1 else 0),
                    pack,
                )
        cube((0, 0, -0.070), (0.146, 0.248, 0.01), turmeric, 0.001, basket)
        for s in [-1, 1]:
            cube((s * 0.069, 0, 0.005), (0.008, 0.248, 0.14), green, 0.001, basket)
            cube((0, s * 0.119, 0.005), (0.13, 0.01, 0.14), green, 0.001, basket)
            cube((0, s * 0.133, 0.068), (0.146, 0.018, 0.014), turmeric, 0.002, basket)
            cube((s * 0.0735, 0, 0.004), (0.001, 0.198, 0.095), cream, 0.0002, basket)
            mark = text_front if s == 1 else text_back
            mark(
                (s * 0.0743, 0, 0.022), "#" + str(ticket["order"]), 0.046, green, basket
            )
            mark((s * 0.0743, 0, -0.018), ticket["guest"].upper(), 0.024, red, basket)
    # Return rails and green tray. Contact surface follows the simulated slide.
    cube((desk + 0.24, y, 0.36), (0.836, 0.624, 0.72), green, 0.022)
    for j in range(10):
        cube(
            (desk - 0.179, y - 0.261 + j * 0.058, 0.388),
            (0.018, 0.038, 0.622),
            teak,
            0.007,
        )
    cube((desk + 0.24, y, 0.744), (0.916, 0.68, 0.054), oak, 0.012)
    for dy in [-0.19, 0.19]:
        cube((desk + 0.24, y + dy, 0.77), (0.87, 0.024, 0.009), brass, 0.002)
    cube((0, 0, -0.018), (0.432, 0.572, 0.036), green, 0.008, guest)
    cube((0, 0, 0.0001), (0.422, 0.553, 0.0002), turmeric, 0, guest)
    for s in [-1, 1]:
        cube((0, s * 0.278, -0.002), (0.408, 0.012, 0.016), brass, 0.002, guest)
    cube((desk - 0.201, y, 0.512), (0.021, 0.534, 0.196), red, 0.008)
    text_back((desk - 0.215, y, 0.548), "PICKUP   0" + str(i + 1), 0.068, cream)
    text_back((desk - 0.215, y, 0.472), ticket["guest"].upper(), 0.052, signwhite)
    for s in [-1, 1]:
        for j in range(7):
            cube(
                (0.80 + 0.25 * j, y + s * 0.51, 0.001),
                (0.15, 0.016, 0.001),
                turmeric,
                0,
            )
    label((1.44, y, 0.002), "0" + str(i + 1), 0.21, green, (0, 0, -pi / 2))
    # Original stylized customers. Heads and forearms follow the order timeline for presentation only.
    woman = ticket["guest"] in ("Meera", "Asha")
    base = obj("Guest " + ticket["guest"], None)
    base.location = (desk + 0.885, y, 0)
    coat = [saffron, blue, cotton, berry, green][i]
    cloth = [indigo, green, teak, turmeric, red][i]
    tone = skin[i]
    high = [1.48, 1.445, 1.46, 1.382, 1.404][i]
    for s in [-1, 1]:
        rod((0, 0.10 * s, 0.09), (0, 0.09 * s, 0.84), 0.081, indigo, base)
        ball((-0.061, 0.10 * s, 0.052), (0.133, 0.067, 0.053), black, base)
    cube((0, 0, high - 0.456), (0.242, 0.39, 0.617), coat, 0.094, base)
    ball((0, 0, high - 0.238), (0.127, 0.204, 0.128), coat, base)
    ball((0, 0, high - 0.115), (0.064, 0.064, 0.12), tone, base)
    head = obj("Guest head", None)
    head.parent = base
    head.location = (0, 0, high)
    ball((0, 0, 0.033), (0.121, 0.108, 0.143), tone, head)
    ball((0.026, 0, 0.098), (0.119, 0.118, 0.113), hair, head)
    ball((-0.059, -0.029, 0.151), (0.079, 0.104, 0.056), hair, head)
    if woman:
        ball((0.144, 0, 0.082), (0.073, 0.079, 0.082), hair, head)
        ball((-0.115, 0, 0.084), (0.007, 0.006, 0.006), red, head)
        for s in [-1, 1]:
            ball((0, s * 0.107, -0.005), (0.012, 0.012, 0.022), brass, head)
            rod(
                (-0.09, s * 0.075, high - 0.125),
                (-0.132, s * 0.118, high - 0.73),
                0.039,
                cloth,
                base,
            )
        rod(
            (-0.144, -0.113, high - 0.45),
            (-0.127, 0.136, high - 0.147),
            0.046,
            cloth,
            base,
        )
    else:
        for j in range(4):
            ball(
                (-0.124, 0, high - 0.273 - j * 0.073),
                (0.008, 0.008, 0.008),
                brass,
                base,
            )
        if i % 2 == 0:
            for s in [-1, 1]:
                rod((-0.12, 0, 0.012), (-0.109, s * 0.051, -0.002), 0.011, hair, head)
    for s in [-1, 1]:
        ball((-0.112, s * 0.046, 0.051), (0.009, 0.008, 0.012), hair, head)
        ball((-0.114, s * 0.046, 0.055), (0.008, 0.004, 0.004), signwhite, head)
        rod((-0.109, s * 0.026, 0.073), (-0.101, s * 0.065, 0.077), 0.005, hair, head)
        ball((0, s * 0.105, 0.026), (0.027, 0.016, 0.036), tone, head)
        rod((-0.114, 0, -0.012), (-0.104, 0.031 * s, -0.006), 0.0035, teak, head)
    ball((-0.118, 0, 0.027), (0.021, 0.017, 0.019), tone, head)
    limbs = []
    for s in [-1, 1]:
        limbs.append(
            (
                s,
                ball((0, 0, 0), (1, 1, 1), coat, base),
                ball((0, 0, 0), (1, 1, 1), tone, base),
                ball((0, 0, 0), (0.063, 0.037, 0.029), tone, base),
            )
        )
    guests.append((head, limbs, high, ticket))
    light(
        (desk + 0.025, y - 0.36, 2.41),
        (desk + 0.64, y, 1.04),
        54,
        1.42,
        (1, 0.84, 0.68),
    )

cube((2.1, 3.1, 4.26), (8, 10, 0.1), cream)
for y in (-0.32, 1.44, 3.1, 4.74, 6.43):
    cube((1.69, y, 4.17), (4.5, 0.084, 0.043), glow, 0.004)
cube((5.21, 3.1, 1.8), (0.16, 11, 3.62), green, 0.01)
poster((5.126, 3.1, 2.47), 6.6, 0.806, printed("sign")).rotation_euler[2] = pi
for j in range(42):
    cube(
        (5.015, -1.12 + j * 0.207, 1.964),
        (0.34, 0.207, 0.12),
        cream if j % 2 else red,
        0.005,
    )
for i in range(5):
    y = i * 1.55
    for k in range(5):
        z = 0.18 + 0.34 * k
        cube((4.985, y, z - 0.151), (0.28, 1.55, 0.034), teak, 0)
        for j in range(12):
            u = (j // 3 + 2 * k + 3 * i) % 8
            pt = y + (j - 5.5) * 0.126
            cube((4.98, pt, z), (0.21, 0.12, 0.26), palette[u], 0)
            poster((4.874, pt, z), 0.117, 0.254, prints[u]).rotation_euler[2] = pi
for side in [-1.61, 7.18]:
    cube((2.25, side, 2.1), (7.45, 0.12, 4.25), teak)
    for level in [1.99, 2.46, 3.07]:
        cube((2.25, side, level), (7.45, 0.155, 0.4), green, 0.006)
        cube((2.25, side, level + 0.18), (7.45, 0.16, 0.025), turmeric, 0)
    poster(
        (2.19, side + (0.082 if side < 0 else -0.082), 2.46),
        5.56,
        0.67,
        printed("sign"),
    ).rotation_euler[2] = pi / 2 if side < 0 else -pi / 2
    for k in range(6):
        z = 0.08 + k * 0.31
        cube((2.2, side, z), (5.9, 0.39, 0.03), green, 0)
        for j in range(26):
            u = (k + 4 + j // 4) % 8
            x = -0.63 + j * 0.221
            cube((x, side, z + 0.147), (0.21, 0.34, 0.258), palette[u], 0)
            poster(
                (x, side + (0.171 if side < 0 else -0.171), z + 0.147),
                0.20,
                0.254,
                prints[u],
            ).rotation_euler[2] = pi / 2 if side < 0 else -pi / 2


def kirana_camera(frame):
    t = frame / 40
    for head, limbs, h, ticket in guests:
        e = ticket["events"]

        def blend(time, length=0.6):
            if time is None:
                return 0
            v = max(0, min(1, (t - time) / length))
            return v * v * (3 - 2 * v)

        present = blend(ticket["arrival"])
        receiving = blend(e["arrived"], 1.05)
        grab = blend(e["collect"], 1.1)
        head.rotation_euler[1] = (
            -0.11
            - 0.16 * present
            + 0.16 * receiving
            - 0.19 * grab
            + 0.026 * sin(4 * t + h * 22)
        )
        head.rotation_euler[2] = 0.10 * sin(2 * t + h * 32)
        for s, upper, lower, hand in limbs:
            q = Vector((-0.01, 0.178 * s, h - 0.199))
            wrist = Vector(
                (
                    -0.24 - 0.177 * receiving + 0.088 * grab,
                    s * (0.221 + 0.046 * receiving),
                    0.866 - 0.027 * grab,
                )
            )
            elbow = Vector((-0.061 - 0.06 * receiving, s * 0.247, h - 0.491))
            for o, st, en, r in [
                (upper, q, elbow, 0.071),
                (lower, elbow, wrist, 0.041),
            ]:
                o.location = (st + en) / 2
                o.rotation_mode = "QUATERNION"
                o.rotation_quaternion = (en - st).to_track_quat("Z", "Y")
                o.scale = (r, r, (en - st).length / 2 + 0.03)
            hand.location = wrist
    if meta.get("bagging"):
        return thaila_camera(frame)
    if t < 0.95:
        return (2.43, 0.29, 1.53), (3.775, 1.65, 1.188), 31
    if t < 2.20:
        return (0.976, -0.929 + 0.12 * t, 1.466), (0.394, -0.55, 0.974), 39
    if t < 3.51:
        return (1.165, -0.822, 1.435), (0.255, -0.263, 1.013), 32
    if t < 5.62:
        return (1.24, -0.558 + 0.12 * (t - 3.51), 1.214), (0.185, 0, 0.968), 34
    if t < 7.35:
        return (3.61, 3.052, 1.89), (0.76 + 0.46 * (t - 5.62), 3.1, 0.934), 12.5
    if t < 9.31:
        x = pos[frame, 1, 0]
        return (
            (x + 0.42 - 0.38 * (t - 7.35), -1.313, 0.87),
            (x + 0.18, 0.008, 0.671),
            16.5,
        )
    if t < 10.58:
        return (1.28, -1.368, 2.25), (3.03, 1.12, 1.018), 24
    if t < 13.42:
        return (2.952, -1.312, 1.40), (3.04 + 0.20 * blend_ticket(t), 0, 1.041), 22
    if t < 14.82:
        return (2.875, -0.538, 1.34), (3.58, 0, 1.14), 19
    return (1.46, 3.08, 3.12 + 0.41 * (t - 14.82)), (3.392, 3.10, 1.10), 13.5


def blend_ticket(t):
    return min(1, max(0, t - 12))
