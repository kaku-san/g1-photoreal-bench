"""Dimensions in metres. The plug's local origin is the centre of the leading face."""

from xml.etree.ElementTree import SubElement

import numpy as np

from fixtures import vec

PORT = np.array([0.53, -0.21, 1.0])
GAP = 0.055
LENGTH = 0.070
CABLE_COUNT = 18
HALF_WIDTH = 0.011
HALF_HEIGHT = 0.008
HALF_PLAY = 0.0009
SHELF = 0.017
STEEL = (0.40, 0.46, 0.52)
DARK = (0.055, 0.073, 0.094)
BLUE = (0.065, 0.32, 0.56)
AMBER = (0.94, 0.39, 0.045)


def geom(body, name, pos, size, color, mass=0.10, kind="box", **attrs):
    params = {
        "type": kind,
        "name": name,
        "pos": vec(pos),
        "size": vec(size),
        "rgba": vec((*color, 1)),
        "mass": str(mass),
        "friction": ".29 .001 .0001",
        "solref": ".004 1",
        "solimp": ".95 .99 .0004",
    }
    return SubElement(body, "geom", params | attrs)


def sample_seed(seed):
    rng = np.random.default_rng(seed)
    delta = np.r_[0, rng.uniform(-0.002, 0.002), rng.uniform(-0.00065, 0.00065)]
    return {
        "port": (PORT + delta if seed else PORT).tolist(),
        "cable_kg": float(rng.uniform(0.038, 0.093)) if seed else 0.061,
    }


def cable(plug, cfg):
    """A right-angle overmold followed by a serial ball-joint power lead."""
    parent = plug
    for i in range(CABLE_COUNT):
        name = f"cable_{i:02}"
        p = [-LENGTH - 0.005, 0, -0.010] if not i else [0, 0, -0.024]
        parent = SubElement(parent, "body", name=name, pos=vec(p))
        SubElement(
            parent,
            "joint",
            type="ball",
            name=name + "_bend",
            damping=".000065",
            stiffness=".009",
            armature=".00000045",
        )
        geom(
            parent,
            name,
            [0, 0, -0.012],
            [0.004, 0.012],
            DARK,
            cfg["cable_kg"] / CABLE_COUNT,
            kind="capsule",
            friction=".58 .002 .0001",
        )


def connector(world, cfg):
    plug = SubElement(world, "body", name="plug", pos=vec(PORT - [GAP, 0, 0.00001]))
    SubElement(plug, "freejoint", name="plug_free")
    geom(plug, "overmold", [-0.0465, 0, 0], [0.0235, 0.021, SHELF - 0.001], BLUE, 0.072)
    geom(
        plug,
        "pull_flange",
        [-0.064, 0, 0],
        [0.006, 0.039, SHELF - 0.001],
        BLUE,
        0.035,
        friction=".53 .002 .0001",
        priority="1",
        solref=".009 1",
        solimp=".84 .98 .0006",
    )
    for x in (-0.066, -0.027):
        for side in (-1, 1):
            geom(
                plug,
                f"runner_{x}_{side}",
                [x, side * 0.017, -SHELF + 0.003],
                [0.003],
                DARK,
                0.0005,
                kind="sphere",
            )
    geom(plug, "relief", [-0.075, 0, -0.004], [0.006, 0.006, 0.008], DARK, 0.004)
    geom(
        plug,
        "nose",
        [-0.0115, 0, 0],
        [0.0115, 0.0096, HALF_HEIGHT],
        DARK,
        0.012,
        friction=".15 .001 .0001",
    )
    # Rounded shoulders on the nose lift the two spring plungers and let them
    # drop back into the narrower part of the moulding as the plug seats.
    for side in (-1, 1):
        geom(
            plug,
            f"shoulder_{side}",
            [-0.0032, side * 0.0082, 0],
            [0.0028, 0.00795],
            AMBER,
            0.001,
            kind="cylinder",
            friction=".15 .001 .0001",
        )
    cable(plug, cfg)


def socket(world, cfg):
    port = SubElement(world, "body", name="port", pos=vec(cfg["port"]))
    limits = (HALF_WIDTH + HALF_PLAY, HALF_HEIGHT + HALF_PLAY)
    for side in (-1, 1):
        for i, lim in enumerate(limits):
            j = i + 1
            size = [0.009, 0.019, 0.016]
            size[j] = 0.003
            pos = [0.011, 0, 0]
            pos[j] = side * (lim + 0.003)
            geom(port, f"throat_{i}_{side}", pos, size, DARK, friction=".18 .001 .0001")
            # The inner face runs from +2 mm clearance to flush along 2 mm of X.
            size[0] = np.sqrt(2) * 0.001
            size[j] = 0.001
            pos[0] = 0.001 + 0.001 / np.sqrt(2)
            pos[j] = side * (lim + 0.001 + 0.001 / np.sqrt(2))
            euler = [0, 0, -side * np.pi / 4] if not i else [0, side * np.pi / 4, 0]
            geom(port, f"chamfer_{i}_{side}", pos, size, STEEL, euler=vec(euler))
        # Channels in the side walls let the plungers move in Y. Only the
        # detent/wall pair is excluded, via the explicit contact exclusion.
        name = f"latch_{side}"
        latch = SubElement(
            world,
            "body",
            name=name,
            pos=vec(np.array(cfg["port"]) + [0.0105, side * 0.0117, 0]),
        )
        SubElement(
            latch,
            "joint",
            type="slide",
            name=name + "_slide",
            axis=vec([0, side, 0]),
            springref="0",
            stiffness="2200",
            damping="5",
        )
        geom(
            latch,
            name,
            [0, 0, 0],
            [0.0025, 0.005],
            AMBER,
            0.011,
            kind="capsule",
            friction=".15 .001 .0001",
        )
    geom(port, "stop", [0.022, 0, 0], [0.002, 0.014, 0.012], STEEL)


def environment(world):
    rack = SubElement(world, "body", name="rack", pos=vec(PORT))
    for side in (-1, 1):
        geom(
            rack,
            f"service_{side}",
            [-0.081, side * 0.036, -SHELF - 0.003],
            [0.080, 0.024, 0.003],
            STEEL,
            friction=".16 .001 .0001",
            priority="2",
            solref=".018 1",
            solimp=".62 .83 .0012",
        )
        geom(
            rack,
            f"rail_{side}",
            [0.057, 0.080 + side * 0.2333, 0],
            [0.057, 0.008, 0.94],
            DARK,
        )
        geom(
            rack,
            f"blade_{side}",
            [0.210, 0.080, side * 0.477],
            [0.205, 0.224, 0.431],
            STEEL,
        )
        geom(
            rack,
            f"harness_{side}",
            [-0.009, 0.080 + side * 0.206, 0],
            [0.008, 0.39],
            (0.61, 0.04, 0.02) if side == 1 else DARK,
            kind="capsule",
        )
    pcb = SubElement(world, "body", name="pcb", pos=vec(PORT))
    for y, r in ((-0.089, 0.054), (0.122, 0.087)):
        geom(pcb, f"board_{y}", [0.018, y, 0], [0.003, r, 0.040], (0.015, 0.26, 0.17))
        geom(pcb, f"die_{y}", [0.009, y, 0], [0.006, 0.019, 0.019], DARK)
        for i in range(4):
            geom(
                pcb,
                f"cap_{y}_{i}",
                [0.006, y + 0.033, (i - 1.5) * 0.016],
                [0.006, 0.009],
                STEEL,
                kind="cylinder",
                euler="0 1.5707963 0",
            )
    geom(world, "floor", [0, 0, 0], [2, 2, 0.1], (0.19, 0.21, 0.25), kind="plane")
    SubElement(world, "light", pos="0 -.5 2.5", dir=".1 .2 -1")


def add_rack(root, cfg):
    world = root.find("worldbody")
    environment(world)
    socket(world, cfg)
    connector(world, cfg)
    for side in (-1, 1):
        SubElement(root.find("contact"), "exclude", body1="port", body2=f"latch_{side}")
