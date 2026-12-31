"""Identical outer cartons, hidden mechanics. All variability belongs to the plant."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from worlds.warehouse.physics import build_mjcf
from worlds.warehouse.stage import vec

HALF = [0.052, 0.125, 0.088]
KINDS = (
    "light",
    "heavy",
    "offset",
    "sliding",
    "slippery",
    "fragile",
    "soft_fill",
    "mixed",
    "dense",
    "combination",
)
MODES = ("nominal", "strong", "adaptive", "dwell", "probe", "recover")


# Within each block every case family appears once. Production blocks never tune policies.
def sample(seed):
    kind = KINDS[seed % 10]
    rng = np.random.default_rng(seed)

    def u(a, b):
        return float(rng.uniform(a, b))

    sign = float(rng.choice([-1, 1]))
    mass = u(1.5, 4.0)
    offset = [u(-0.005, 0.005), u(-0.012, 0.012), u(-0.01, 0.01)]
    fraction = 0.0
    friction = u(1.05, 1.35)
    if kind == "light":
        mass = u(0.7, 1.45)
    if kind in ("heavy", "dense", "combination"):
        mass = u(3.3, 4.0)
    if kind in ("offset", "dense", "mixed"):
        offset[1] = sign * u(0.032, 0.052)
    if kind in ("slippery", "mixed", "combination"):
        friction = u(0.48, 0.85)
    if kind in ("sliding", "soft_fill", "combination"):
        fraction = u(0.34, 0.62)
    if kind == "fragile":
        mass = u(1.0, 2.4)
    return dict(
        seed=seed,
        kind=kind,
        half=HALF.copy(),
        mass=mass,
        offset=offset,
        friction=friction,
        fraction=fraction,
        stiffness=u(17.0, 38.0) if kind == "soft_fill" else u(0.15, 1.4),
        damping=u(1.6, 3.0) if kind == "soft_fill" else u(0.06, 0.25),
        force_limit=33.0 if kind in ("fragile", "mixed") else 54.0,
    )


def xml(spec):
    fraction = spec["fraction"]
    root = ET.fromstring(build_mjcf(dict(spec, mass=spec["mass"] * (1 - fraction))))
    obj = root.find(".//body[@name='box']")
    # The pad priority in the earlier study was 1. Make this interface explicitly
    # depend on the hidden surface. Keep pad contact regularization unchanged.
    obj.find("geom[@name='cardboard']").attrib.update(
        priority="2",
        friction=vec([spec["friction"], 0.003, 0.0001]),
        condim="4",
        solref=".005 1",
        solimp=".975 .99 .001",
    )
    if fraction:
        # An internal carriage, accelerated only by motion and gravity. The outer
        # shell is opaque. Range is shorter than the inner width by design.
        core = ET.SubElement(obj, "body", name="ballast", pos="0 0 0")
        ET.SubElement(
            core,
            "joint",
            type="slide",
            name="rail",
            axis="0 1 0",
            limited="true",
            range="-.078 .078",
            stiffness=str(spec["stiffness"]),
            damping=str(spec["damping"]),
            solreflimit=".004 1",
        )
        ET.SubElement(
            core,
            "geom",
            name="inner_mass",
            type="box",
            size=".029 .031 .047",
            mass=str(spec["mass"] * fraction),
            contype="0",
            conaffinity="0",
            rgba="0 0 0 0",
        )
    return ET.tostring(root, encoding="unicode")


def make(spec):
    return mj.MjModel.from_xml_string(xml(spec))
