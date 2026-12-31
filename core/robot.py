"""Fixed lower body, actuated torso and two arms. All payloads have free joints."""

import xml.etree.ElementTree as E
from pathlib import Path

import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent.parent
Z = 0.8
SRC = np.array([0.372, -0.248, Z])
DST = np.array([0.372, -0.026, Z])
W = "right_wrist_yaw_link"


def tree(free_base=False,gravcomp=False):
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
    if not free_base:
        base.remove(base.find("freejoint"))
        base.set("pos", "0 0 .794")
        for side in ("left", "right"):
            leg = base.find(f"body[@name='{side}_hip_pitch_link']")
            for b in leg.iter("body"):
                for joint in b.findall("joint"):
                    b.remove(joint)
    for b in base.iter("body"):
        if b.find("joint") is not None:
            b.set("gravcomp", "1" if gravcomp else "0")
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
        if any(x in n for x in ("hip","knee","ankle")):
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
    add_sensors(root)
    return root


def add_sensors(root):
    """Sites measure distal contact and wrist reactions, in sensor coordinates."""
    if root.find(".//sensor/force[@name='left_force']") is not None:
        return root
    sensors=root.find('sensor')
    if sensors is None: sensors=E.SubElement(root,'sensor')
    head=root.find(".//camera[@name='head_cam']")
    if head is not None:
        head.attrib.update(xyaxes="0 -1 0 .88 0 .47",fovy="75")
    for side in ('left','right'):
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        site=side+'_load'
        E.SubElement(wrist,'site',name=site,size=".003",rgba="0 0 0 0")
        for k in ('force','torque'):
            E.SubElement(sensors,k,name=side+'_'+k,site=site)
        E.SubElement(wrist,'camera',name=side+'_wrist',pos='0.025 0 .085',
          xyaxes='0 -1 0 .55 0 .84',fovy='98')
        for digit,j in [('index',1),('middle',1),('thumb',2)]:
            node=root.find(f".//body[@name='{side}_hand_{digit}_{j}_link']")
            name=side+'_'+digit+'_touch'
            E.SubElement(node,'site',name=name,size=".064",rgba="0 0 0 0")
            E.SubElement(sensors,'touch',name=name,site=name)
    return root
