"""Warehouse MJCF props. Dimensions in metres, angles in radians."""

import math
import xml.etree.ElementTree as E

import numpy as np

YAW = 0.68
SOURCE = 0.397
TARGET = 0.417
DECK = 0.752
SHELF = 0.804
BAY = (0.132, 0.26)
RED = ".69 .033 .022 1"
STEEL = ".19 .26 .30 1"
RUBBER = ".048 .052 .063 1"
BRASS = ".67 .43 .13 1"


def vec(v):
    return " ".join(map(str, v))


def pose(r, yaw, h):
    return {
        "pos": vec([r * math.cos(yaw), r * math.sin(yaw), h]),
        "quat": vec([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
    }


def part(body, name, center, size, rgba, kind="box", **attrs):
    return E.SubElement(
        body,
        "geom",
        name=name,
        type=kind,
        pos=vec(center),
        size=vec(size),
        rgba=rgba,
        **attrs,
    )


def detail(*args, **kwargs):
    return part(*args, **kwargs, contype="0", conaffinity="0", mass="0")


def build_blender_stage(world, spec):
    """The renderer and simulator share geometry, including all four rolling wheels."""
    E.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="4 4 .05",
        friction="1 .004 .0001",
        rgba=".40 .42 .41 1",
        solref=".006 1",
    )
    E.SubElement(world, "light", pos=".6 -.6 3", dir="-.2 .1 -1", diffuse=".45 .5 .6")
    cart = E.SubElement(world, "body", name="trolley", **pose(SOURCE, -YAW, DECK))
    E.SubElement(cart, "freejoint", name="cart_base")
    part(
        cart,
        "deck",
        (0, 0, -0.018),
        (0.15, 0.18, 0.018),
        RED,
        mass="5",
        solref=".006 1",
    )
    part(cart, "cart_lower", (0, 0, 0.126 - DECK), (0.15, 0.18, 0.013), RED, mass="7")
    for j, y in enumerate([-0.158, 0.158]):
        for i, x in enumerate([-0.128, 0.128]):
            h = (0.14 - DECK - 0.036) / 2
            part(
                cart,
                f"strut_{i}_{j}",
                (x, y, h),
                (0.013, 0.013, -h - 0.036),
                RED,
                mass=".7",
            )
            detail(
                cart,
                f"caster_{i}_{j}",
                (x * 0.9, y * 0.9, 0.085 - DECK),
                (0.023, 0.016, 0.03),
                STEEL,
            )
            wheel = E.SubElement(
                cart,
                "body",
                name=f"wheel_{i}_{j}",
                pos=vec([x * 0.9, y * 0.9, 0.046 - DECK - 0.00007]),
            )
            E.SubElement(
                wheel,
                "joint",
                name=f"axle_{i}_{j}",
                axis="0 1 0",
                damping=".015",
                frictionloss=".035",
                armature=".0002",
            )
            part(
                wheel,
                f"tyre_{i}_{j}",
                (0, 0, 0),
                (0.046, 0.015),
                RUBBER,
                "cylinder",
                euler="1.570796327 0 0",
                friction=".9 .004 .00015",
                mass=".24",
                solref=".006 1",
                condim="6",
            )
            detail(
                wheel,
                f"hub_{i}_{j}",
                (0, 0, 0),
                (0.021, 0.017),
                STEEL,
                "cylinder",
                euler="1.570796327 0 0",
            )
        part(
            cart,
            f"handle_{j}",
            (0.15, y, 0.091),
            (0.009, 0.106),
            BRASS,
            "cylinder",
            mass=".16",
        )
    part(
        cart,
        "cart_grip",
        (0.15, 0, 0.193),
        (0.011, 0.168),
        BRASS,
        "cylinder",
        euler="1.570796327 0 0",
        mass=".25",
    )
    shelf = E.SubElement(world, "body", name="shelf", **pose(TARGET, YAW, SHELF))
    for i, y in enumerate([-0.249, 0.249]):
        part(
            shelf, f"column_{i}", (0.146, y, 0.01), (0.021, 0.018, SHELF + 0.01), STEEL
        )
        for k in range(24):
            detail(
                shelf,
                f"slot_{i}_{k}",
                (0.124, y, k * 0.064 - 0.75),
                (0.001, 0.005, 0.009),
                RUBBER,
            )
        part(shelf, f"foot_{i}", (0.00, y, 0.012 - SHELF), (0.17, 0.034, 0.012), STEEL)
    for i, h in enumerate([-0.542, 0, 0.446, 0.789]):
        part(
            shelf,
            "bay" if h == 0 else f"level_{i}",
            (0, 0, h - 0.013),
            (*BAY, 0.013),
            ".34 .4 .43 1",
            solref=".006 1",
        )
        detail(
            shelf,
            f"beam_{i}",
            (-BAY[0] - 0.001, 0, h - 0.015),
            (0.0015, 0.257, 0.009),
            ".94 .39 .046 1",
        )
        if h in (-0.542, 0.446):
            for j in range(6):
                y = 0.07 * j - 0.175
                color = [".132 .27 .38 1", ".57 .44 .31 1", ".14 .21 .27 1"][j % 3]
                part(
                    shelf, f"file_{i}_{j}", (0, y, h + 0.14), (0.10, 0.031, 0.14), color
                )
                detail(
                    shelf,
                    f"tag_{i}_{j}",
                    (-0.101, y, h + 0.19),
                    (0.001, 0.022, 0.051),
                    ".84 .81 .69 1",
                )
    dx, dy, dz = spec["half"]
    payload = E.SubElement(
        world, "body", name="box", **pose(SOURCE, -YAW, DECK + dz - 0.00003)
    )
    E.SubElement(payload, "freejoint", name="cargo")
    mass = spec["mass"]
    inertia = (
        mass / 3 * np.array([dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy])
    )
    E.SubElement(
        payload,
        "inertial",
        pos=vec(spec["offset"]),
        mass=str(mass),
        diaginertia=vec(inertia),
    )
    part(
        payload,
        "cardboard",
        (0, 0, 0),
        (dx, dy, dz),
        ".68 .43 .205 1",
        solref=".005 1",
        solimp=".96 .99 .001",
        friction=".72 .003 .0001",
    )
    for s in [-1, 1]:
        detail(
            payload, f"tape_{s}", (dx * s, 0, 0), (0.0005, 0.021, dz), ".48 .28 .12 1"
        )
    detail(payload, "tape_top", (0, 0, dz), (dx, 0.021, 0.0005), ".5 .30 .14 1")
    detail(
        payload, "label", (0, dy * 0.54, dz), (0.034, 0.031, 0.0005), ".93 .91 .83 1"
    )
    for i in range(12):
        detail(
            payload,
            f"bar_{i}",
            (-0.022 + i * 0.004, dy * 0.54, dz + 0.0006),
            (0.0006 + 0.00025 * (i % 3), 0.012, 0.0002),
            RUBBER,
        )
