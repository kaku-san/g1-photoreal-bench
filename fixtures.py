"""From robot-manipulation-bench/cafe/cafe.py and moving/environment.py."""

import numpy as np, math
from xml.etree.ElementTree import SubElement


def vec(v):
    return " ".join(str(float(x)) for x in v)


def body(world, name, xyz):
    obj = SubElement(world, "body", name=name, pos=vec(xyz))
    SubElement(obj, "freejoint", name=name + "_free")
    return obj


def shape(obj, name, kind, xyz, size, rgb, mass, **kwargs):
    if mass:
        SubElement(
            obj,
            "geom",
            type=kind,
            name=name + "_vis",
            group="1",
            pos=vec(xyz),
            size=vec(size),
            rgba=vec((*rgb, 1)),
            mass="0",
            contype="0",
            conaffinity="0",
            **{k: v for k, v in kwargs.items() if k == "quat"},
        )
    return SubElement(
        obj,
        "geom",
        type=kind,
        name=name,
        group="0" if mass else "1",
        pos=vec(xyz),
        size=vec(size),
        rgba=vec((*rgb, 1)),
        mass=str(mass),
        friction="1.1 0.005 0.0001",
        **kwargs,
    )


def ring(obj, radius, thickness, bottom, height, n, rgb, mass):
    for j in range(n):
        a = j * 2 * np.pi / n
        shape(
            obj,
            f"wall{j}",
            "box",
            (radius * np.cos(a), radius * np.sin(a), bottom + height / 2),
            (thickness / 2, (radius + thickness / 2) * np.tan(np.pi / n), height / 2),
            rgb,
            mass / n,
            quat=vec((np.cos(a / 2), 0, 0, np.sin(a / 2))),
        )


def add_item(world, kind, bottle_mass, start):
    item = body(world, "item", start)
    cream = (0.99, 0.94, 0.82)
    contents = []
    if kind == "bottle":
        shape(
            item,
            "glass",
            "cylinder",
            (0, 0, 0.062),
            (0.029, 0.062),
            (0.06, 0.46, 0.31),
            bottle_mass - 0.032,
        )
        shape(
            item,
            "neck",
            "cylinder",
            (0, 0, 0.138),
            (0.017, 0.014),
            (0.05, 0.35, 0.24),
            0.025,
        )
        shape(
            item,
            "cap",
            "cylinder",
            (0, 0, 0.159),
            (0.019, 0.007),
            (0.96, 0.65, 0.18),
            0.007,
        )
        shape(
            item,
            "label",
            "cylinder",
            (0, 0, 0.055),
            (0.0292, 0.02),
            cream,
            0,
            contype="0",
            conaffinity="0",
        )
    elif kind == "coffee":
        shape(item, "cupbase", "cylinder", (0, 0, 0.003), (0.034, 0.003), cream, 0.045)
        ring(item, 0.032, 0.004, 0.006, 0.077, 16, cream, 0.075)
        # A gravity-driven granular proxy. It can leave the cup but has no fluid dynamics.
        for layer in range(4):
            for j in range(7):
                a = j * np.pi / 3 + layer * 0.24
                r = 0.019 if j != 6 else 0
                name = f"drop{layer}_{j}"
                contents.append(name)
                pos = start + (r * np.cos(a), r * np.sin(a), 0.0155 + 0.0185 * layer)
                shape(
                    body(world, name, pos),
                    name,
                    "sphere",
                    (0, 0, 0),
                    (0.009,),
                    (0.32, 0.125, 0.045),
                    0.004,
                    solref=".006 1",
                )
    else:
        raise ValueError(kind)
    return contents


def drive(i, seconds):
    t = max(0.0, seconds)
    w = 2 * math.pi / (7.6, 8.4, 9.2)[i % 3]
    A = (1 if i % 2 == 0 else -1) * 0.055
    blend = math.exp(-4 * t)
    return (
        A * math.sin(w * t) * (1 - blend),
        A * (w * math.cos(w * t) * (1 - blend) + 4 * math.sin(w * t) * blend),
    )
