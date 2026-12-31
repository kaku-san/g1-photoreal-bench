"""Free-base G1 handling a free rigid carton on a wheeled trolley."""

import xml.etree.ElementTree as E
from pathlib import Path

import mujoco as mj
import numpy as np

from core.record import Recorder
from core.robot import add_sensors
from policies.wbc_balance import Balance, ease

from . import stage

UPSTREAM = Path(__file__).resolve().parents[2] / "upstream"
SIDES = ("left", "right")


def sample_seed(seed):
    rng = np.random.default_rng(seed)
    return {
        "mass": rng.uniform(1.5, 4.0),
        "offset": rng.uniform([-0.009, -0.034, -0.02], [0.009, 0.034, 0.02]).tolist(),
        "half": rng.uniform([0.048, 0.113, 0.08], [0.055, 0.138, 0.096]).tolist(),
    }


def build_mjcf(spec):
    root = E.parse(UPSTREAM / "g1.xml").getroot()
    root.find("compiler").set("meshdir", str(UPSTREAM / "assets"))
    root.find("option").attrib.update(
        timestep=str(1 / 600),
        cone="elliptic",
        impratio="4",
        iterations="24",
        jacobian="dense",
    )
    world = root.find("worldbody")
    base = world.find("body[@name='pelvis']")
    base.set("pos", "0 0 .78")
    for j in base.iter("joint"):
        if "hand" in j.get("name"):
            j.set("armature", ".00045")
    for a in root.find("actuator"):
        name = a.get("joint")
        if "hand" in name:
            gains = 7, 0.11
        elif "waist" in name:
            gains = 2000, 45
        elif "wrist" in name:
            gains = 240, 3
        elif "elbow" in name:
            gains = 640, 11
        elif "shoulder" in name:
            gains = 970, 24
        else:
            gains = 1750, 38
        limits = base.find(f".//joint[@name='{name}']").get("actuatorfrcrange")
        a.attrib.update(kp=str(gains[0]), kv=str(gains[1]), forcerange=limits)
    for s, side in zip((1, -1), SIDES):
        w = base.find(f".//body[@name='{side}_wrist_yaw_link']")
        stage.part(
            w,
            side + "_pad",
            (0.106, -s * 0.029, 0),
            (0.019, 0.016, 0.035),
            stage.RUBBER,
            friction="1.24 .003 .0001",
            priority="1",
            solref=".005 1",
            solimp=".975 .99 .001",
            condim="4",
        )
    for g in base.iter("geom"):
        if g.get("class") == "foot_capsule":
            g.attrib.update(
                friction="1 .004 .0001", solref=".010 1", solimp=".8 .94 .002"
            )
    stage.build_blender_stage(world, spec)
    add_sensors(root)
    return E.tostring(root, encoding="unicode")


class Transfer(Balance):
    def __init__(self, m, d, half, reactive):
        super().__init__(m)
        # Without fixture dimensions, sweep the palms inward until both
        # force sensors register contact and retain that measured gap.
        self.blind = half is None
        self.half = half if half is not None else [0, 0.111, 0.088]
        self.measured = None
        self.proprio = mj.MjData(m) if self.blind else None
        self.reactive = reactive
        self.targets(0, True)
        self.ref[:] = self.k.qpos
        d.qpos[:50] = self.ref[:50]
        d.ctrl[:] = d.qpos[self.qids]
        mj.mj_forward(m, d)

    def targets(self, t, init=False):
        approach = ease((t - 0.18) / 0.86)
        align = ease((t - 0.91) / 0.44)
        close = ease((t - 1.32) / 0.42)
        lift = ease((t - 1.85) / 0.83)
        pivot = ease((t - 2.72) / 1.92)
        carry = ease((t - 4.27) / 0.67)
        seat = ease((t - 5.0) / 0.84)
        release = ease((t - 5.98) / 0.45)
        clear = ease((t - 6.4) / 0.55)
        self.phase = (
            "Reach"
            if t < 0.91
            else "Align"
            if t < 1.32
            else "Tip/Clamp"
            if t < 1.85
            else "Lift"
            if t < 2.72
            else "Torso Pivot"
            if t < 4.27
            else "Carry"
            if t < 5.0
            else "Shelf Place"
        )
        yaw = stage.YAW * (2 * pivot - 1)
        # Anticipate the forward payload moment. Keep the hands on the same
        # arc by compensating for the backward hip translation in IK.
        lean = 0.014 * (ease((t - 1.5) / 1.36) - ease((t - 4.52) / 1.12))
        self.stance(lean)
        self.k.qpos[0] = -0.618 * lean
        self.k.qpos[19:22] = [yaw, 0, 0.088]
        width = (
            self.half[1]
            + 0.045
            + (0.161 - self.half[1]) * (1 - align)
            + 0.032 * release
        )
        if self.blind:
            width = 0.206 - 0.050 * align + 0.032 * release
            if self.measured is not None:
                width = self.measured + 0.032 * release
        height = (
            stage.DECK
            + self.half[2]
            + 0.052 * (1 - approach)
            + 0.167 * lift
            - 0.116 * seat
            + 0.018 * clear
        )
        radius = (
            stage.SOURCE
            - 0.118
            - 0.086 * (1 - approach)
            + 0.020 * carry
            - 0.062 * clear
        )
        self.arms_ik(yaw, radius, width, height, 30 if init else 2)
        self.squeeze = close - release

    def reconstruct(self, qpos, qvel, forces):
        """Robot-only feedback path for tactile and camera-supervised runs."""
        obs, m = self.proprio, self.m
        obs.qpos[:50] = qpos
        obs.qvel[:49] = qvel
        for side, force in zip(SIDES, forces):
            obs.sensor(side + "_force").data[:] = force
        mj.mj_kinematics(m, obs)
        mj.mj_comPos(m, obs)
        mj.mj_comVel(m, obs)
        mj.mj_rne(m, obs, 0, obs.qfrc_bias)
        return obs

    def act(self, d, step, delta=0):
        if self.blind:
            d = self.reconstruct(
                d.qpos[:50],
                d.qvel[:49],
                [d.sensor(side + "_force").data for side in SIDES],
            )
        self.sense(d)
        if (
            self.blind
            and self.measured is None
            and 660 <= step < 840
            and min(self.press) > 1.8
        ):
            left, right = d.xpos[self.wrists]
            self.measured = np.linalg.norm(left - right) * 0.5
        if step % 5 == 0:
            old = self.k.qpos.copy()
            self.targets(step / 600)
            self.dref = (self.k.qpos - old) * 120
            self.ref[:] = old
        self.ref += self.dref / 600
        if self.reactive:
            self.trim = np.clip(
                self.trim + 0.015 * (29 * self.squeeze - self.press.mean()), -6, 6
            )
        normal = self.squeeze * (29 + self.trim + delta)
        return self.servo(d, normal, self.reactive)


def run(out, seed=0, mode="oracle", **kwargs):
    if mode not in ("oracle", "heuristic", "tactile", "astra_vision"):
        raise ValueError(mode)
    spec = sample_seed(seed)
    m = mj.MjModel.from_xml_string(build_mjcf(spec))
    d = mj.MjData(m)
    dimensions = spec["half"] if mode in ("oracle", "heuristic") else None
    controller = Transfer(m, d, dimensions, mode != "oracle")
    watch = [
        "box",
        "trolley",
        "pelvis",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "shelf",
    ]
    rec = Recorder(
        m,
        out,
        "warehouse",
        seed,
        mode,
        meta={
            "spec": spec,
            "torque_limits": m.actuator_forcerange.copy(),
            "known_dimensions": dimensions is not None,
            "foot_friction": 1.0,
        },
        watch=watch,
    )
    vision = None
    if mode == "astra_vision":
        from core.vision import Observer

        vision = Observer(m, out, world="warehouse", live=True)
    for step in range(4380):
        if vision and step % 30 == 0:
            vision.estimate(d, step)
        delta = np.clip(vision.action.get("grip_delta", 0), -6, 6) if vision else 0
        d.ctrl[:] = controller.act(d, step, delta)
        mj.mj_step(m, d)
        rec.capture(d, controller.phase)
    if vision:
        vision.close()
    return rec.finish()
