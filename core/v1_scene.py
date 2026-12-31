"""Fixed lower body, actuated torso and two arms. All payloads have free joints."""

import xml.etree.ElementTree as E
from pathlib import Path
from fixtures import add_item, vec
import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parents[1]
Z = 0.8
SRC = np.array([0.372, -0.248, Z])
DST = np.array([0.372, -0.026, Z])
W = "right_wrist_yaw_link"


def build(kind):
    root = E.parse(HERE / "upstream/g1.xml").getroot()
    root.find("compiler").set("meshdir", str(HERE / "upstream/assets"))
    root.find("option").attrib.update(
        timestep=str(1 / 600),
        impratio="1",
        cone="pyramidal",
        solver="PGS",
        iterations="32",
        jacobian="sparse",
    )
    world = root.find("worldbody")
    base = world.find("body[@name='pelvis']")
    base.remove(base.find("freejoint"))
    base.set("pos", "0 0 .794")
    for side in ("left", "right"):
        leg = base.find(f"body[@name='{side}_hip_pitch_link']")
        for b in leg.iter("body"):
            for joint in b.findall("joint"):
                b.remove(joint)
    for b in base.iter("body"):
        if b.find("joint") is not None:
            b.set("gravcomp", "1")
        if "hand" in b.get("name", "") or "wrist_yaw" in b.get("name", ""):
            for g in b.findall("geom"):
                if g.get("contype") != "0" and g.get("class") != "visual":
                    g.attrib.update(
                        friction="1.3 .004 .0002",
                        condim="4",
                        solref=".006 1",
                        solimp=".95 .99 .001",
                    )
    act = root.find("actuator")
    for a in list(act):
        n = a.get("joint", "")
        j = base.find(f".//joint[@name='{n}']")
        if j is None:
            act.remove(a)
            continue
        kp, kv = (
            (2400, 90)
            if "waist" in n
            else (650, 23)
            if "shoulder" in n
            else (440, 10)
            if "elbow" in n
            else (150, 2.4)
            if "wrist" in n
            else (4, 0.085)
        )
        if "hand" in n:
            j.set("armature", ".00035")
        a.attrib.update(kp=str(kp), kv=str(kv))
    for n, pos in [("source", SRC), ("dest", DST)]:
        b = E.SubElement(world, "body", name=n, pos=vec(pos))
        if n == "source":
            E.SubElement(b, "joint", name="slide", type="slide", axis="1 0 0")
        E.SubElement(
            b,
            "geom",
            type="box",
            size=".15 .099 .018",
            pos="0 0 -.018",
            name=n,
            mass="8",
            rgba=".44 .23 .1 1" if n == "source" else ".07 .35 .47 1",
        )
    add_item(world, kind, 0.24, SRC + [0, 0, 0.001])
    for name in ("cupbase", "glass"):
        g = world.find(f".//geom[@name='{name}']")
        if g is not None:
            g.set("solref", ".006 1")
    for n in ("source", "dest"):
        world.find(f".//geom[@name='{n}']").set("solref", ".006 1")
    E.SubElement(
        world, "geom", name="floor", type="plane", size="2 2 .1", rgba=".3 .27 .24 1"
    )
    E.SubElement(world, "light", pos=".5 -1 2", dir="-.2 .4 -1")
    return mj.MjModel.from_xml_string(E.tostring(root, encoding="unicode"))


def model(kind):
    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    file = cache / (kind + ".mjb")
    if not file.exists() or file.stat().st_mtime < max(
        (HERE / n).stat().st_mtime
        for n in ["core/v1_scene.py", "fixtures.py", "upstream/g1.xml"]
    ):
        mj.mj_saveModel(build(kind), str(file), None)
    return mj.MjModel.from_binary_path(str(file))


if __name__ == "__main__":
    for k in ["coffee", "bottle"]:
        m = model(k)
        print(m.nbody, m.nq, m.nu, [m.joint(i).name for i in range(m.nu)])
