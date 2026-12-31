"""Plant and motion generation. The tracker receives only a naked model and a reference."""

import os
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parents[2]
UP = BASE / ".cache/cbwbt_blog/code_cross"
sys.path[:0] = [str(UP), str(UP / "controller")]
import controller as cb
from cbwbt import motion, plant, sensors  # noqa: F401

ROBOT = os.environ["CBWBT_ROBOT"]
OUT = BASE / "results/cross_load"
T = 6.4
DT = 0.005


def vec(x):
    return " ".join(map(str, x))


def rot(a):
    return Rotation.from_euler("z", np.asarray(a)[..., None]).as_matrix()


def design(m):
    """Find a symmetric grasp in the neutral upper body by distal-link IK."""
    d = mj.MjData(m)
    d.qpos[:] = plant.DEFAULT_Q
    mj.mj_forward(m, d)
    r = cb.describe(m)
    L = r.len
    mid = np.array([0.285 * L, 0, d.qpos[2] + 0.105 * L])
    half = np.array([0.085 * L, max(0.122 * L, 0.103), 0.085 * L])
    pads = []
    for i, b in enumerate((r.track[10], r.track[13])):
        side = 1 - 2 * i
        # Distal end of the manufacturer's terminal collision capsule
        ends = []
        for g in np.flatnonzero(m.geom_bodyid == b):
            ends.extend(
                m.geom_pos[g]
                + np.outer(
                    [-1, 1],
                    Rotation.from_quat(np.roll(m.geom_quat[g], -1)).as_matrix()[:, 2],
                )
                * m.geom_size[g, 1]
            )
        off = max(ends, key=np.linalg.norm)
        ids = np.array(
            [
                j
                for j in range(m.nu)
                if r.kind[j] == cb.ARM and d.xanchor[j + 1, 1] * side > 0
            ]
        )
        goal = mid + [0, side * (half[1] + 0.039 * L), 0]
        q0 = d.qpos[7 + ids].copy()

        def residual(q, ids=ids, b=b, off=off, q0=q0, goal=goal):
            d.qpos[7 + ids] = q
            mj.mj_kinematics(m, d)
            pt = d.xpos[b] + d.xmat[b].reshape(3, 3) @ off
            return np.r_[(pt - goal) / L, 0.009 * (q - q0)]

        lo, hi = m.jnt_range[1 + ids].T
        sol = least_squares(
            residual,
            np.clip(q0, lo + 0.02, hi - 0.02),
            bounds=(lo + 0.01, hi - 0.01),
            max_nfev=150,
        )
        err = residual(sol.x)[:3]
        assert np.linalg.norm(err) < 0.07, (b, err)
        pads.append((b, d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(), ids))
    mj.mj_forward(m, d)
    return r, d, mid, half, pads


def path(m, r, d):
    """Smooth double-support squat, alternating pivot steps, final weight shift."""
    L = r.len
    t = np.arange(round(T * 50) + 1) / 50
    n = len(t)

    def smooth(x):
        u = np.clip(x, 0, 1)
        return u * u * (3 - 2 * u)

    q0 = d.qpos.copy()
    foot = d.xpos[list(r.foot)].copy()
    R0 = d.xmat[list(r.foot)].reshape(2, 3, 3).copy()
    offset = d.subtree_com[1, :2].copy()
    com0 = d.subtree_com[1, 2]
    z0 = min(
        d.geom_xpos[j, 2] - m.geom_size[j, 0]
        for j in range(m.ngeom)
        if m.geom_priority[j] == 1
    )
    yaw = np.zeros((n, 2))
    dz = np.zeros_like(yaw)
    forward = np.zeros_like(yaw)
    # 7 alternating foot landings to pivot and a short forward step.
    shifts = np.zeros(n)
    for k in range(8):
        i = k % 2
        s = (t - 1.84 - k * 0.47) / 0.47
        f = smooth((s - 0.16) / 0.68)
        yaw[:, i] += f * np.pi / 12 * (1 if k in (0, 6) else 0 if k == 7 else 2)
        if k == 7:
            forward[:, i] += 0.063 * L * f
        dz[:, i] += 0.037 * L * np.sin(np.pi * np.clip((s - 0.16) / 0.68, 0, 1)) ** 2
        shifts += (2 * i - 1) * (smooth((s + 0.17) / 0.34) - smooth((s - 0.83) / 0.34))
    psi = yaw.mean(1)
    R = rot(psi)
    targets = np.stack([rot(yaw[:, i]) @ foot[i] for i in range(2)], axis=1)
    targets[:, :, 2] += dz - z0
    targets[:, :, 1] += forward
    cop = (
        targets.mean(1)
        + shifts[:, None] * (targets[:, 0] - targets[:, 1]) * 0.50
        + R[:, :, 0] * r.cx
    )
    # Solve (1 - h/g * D2) c = pressure center with zero boundary velocity.
    k = com0 / 9.81 / 0.02**2
    A = np.eye(n) + k * np.diff(np.eye(n), axis=0).T @ np.diff(np.eye(n), axis=0)
    root = np.linalg.solve(A, cop[:, :2]) - R[:, :2, :2] @ offset
    root *= smooth(t / 0.38)[:, None]
    z = (
        q0[2]
        - z0
        - L
        * (
            0.079 * np.sin(np.pi * np.clip((t - 0.36) / 1.22, 0, 1)) ** 2
            + 0.026 * (smooth((t - 1.48) / 0.45) - smooth((t - 5.55) / 0.45))
        )
    )
    legs = np.where(np.array(r.kind) == cb.LEG)[0]
    jac = np.empty((12, m.nv))
    err = np.empty(12)
    poses = []
    for j in range(n):
        d.qpos[:3] = [*root[j], z[j]]
        d.qpos[3:7] = [np.cos(psi[j] / 2), 0, 0, np.sin(psi[j] / 2)]
        for _ in range(6):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for i, b in enumerate(r.foot):
                u = i * 6
                mj.mj_jacBody(m, d, jac[u : u + 3], jac[u + 3 : u + 6], b)
                err[u : u + 3] = targets[j, i] - d.xpos[b]
                err[u + 3 : u + 6] = Rotation.from_matrix(
                    rot(yaw[j, i]) @ R0[i] @ d.xmat[b].reshape(3, 3).T
                ).as_rotvec()
            J = jac[:, 6 + legs]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.00002 * np.eye(12), err)
            lo, hi = m.jnt_range[1 + legs].T
            d.qpos[7 + legs] = np.clip(d.qpos[7 + legs] + dq, lo + 0.005, hi - 0.005)
            if np.max(abs(err)) < 1e-5:
                break
        poses.append(d.qpos.copy())
    qs = np.array(poses)
    vs = np.empty((n, m.nv))
    states = []
    for j, row in enumerate(qs):
        a, b = max(0, j - 1), min(n - 1, j + 1)
        mj.mj_differentiatePos(m, vs[j], 0.02 * (b - a), qs[a], qs[b])
        d.qpos[:], d.qvel[:] = row, vs[j]
        mj.mj_forward(m, d)
        states.append(motion.body_state(m, d, list(r.track)))
    return motion.Reference(
        qs, vs, *(np.stack(col) for col in zip(*states, strict=True))
    )


def setup():
    m = plant.build()
    r, d, mid, half, pads = design(m)
    # Export MuJoCo's compiled plant, retaining the upstream motor and contact settings.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "plant.xml"
        mj.mj_saveLastXML(str(xml), m)
        root = ET.parse(xml).getroot()
    world = root.find("worldbody")
    root.find("option").attrib.update(cone="elliptic", impratio="1", iterations="24")
    for i, (b, pos, R, _) in enumerate(pads):
        body = world.find(f".//body[@name='{m.body(b).name}']")
        # Rubber pads mounted to the last arm link. Four contact patches per palm.
        for j, (dx, dz) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
            radius = 0.019 * r.len
            pt = mid + [
                dx * 0.033 * r.len,
                (1 - 2 * i) * (half[1] + radius - 0.00045),
                dz * 0.031 * r.len,
            ]
            ET.SubElement(
                body,
                "geom",
                name=f"pad{i}_{j}",
                type="sphere",
                size=str(radius),
                mass="0",
                pos=vec(R.T @ (pt - pos)),
                condim="4",
                contype="4",
                conaffinity="8",
            )
    ref = path(m, r, d)
    mid += ref.qpos[0, :3] - plant.DEFAULT_Q[:3]
    return m, root, ref, mid, half


def trial(base, seed, mode):
    import copy

    m, template, ref, mid, half = base
    root = copy.deepcopy(template)
    mass = m.body_mass.sum() * (0.05, 0.08, 0.12)[seed % 3]
    mu = np.random.default_rng(seed).uniform(0.6, 1.1)
    if mode != "empty":
        obj = ET.SubElement(root.find("worldbody"), "body", name="carton", pos=vec(mid))
        ET.SubElement(obj, "freejoint", name="free_box")
        ET.SubElement(
            obj,
            "geom",
            name="cardboard",
            type="box",
            size=vec(half),
            mass=str(0.45 * mass),
            condim="4",
            priority="3",
            contype="8",
            conaffinity="5",
            friction=f"{mu} .004 .0001",
            solref=".010 1",
            solimp=".975 .995 .002",
        )
        core = ET.SubElement(obj, "body", name="ballast")
        if mode == "sliding_load":
            ET.SubElement(
                core,
                "joint",
                name="rail",
                type="slide",
                axis="0 1 0",
                range="-.07 .07",
                limited="true",
                stiffness="0",
                damping="0",
                solreflimit=".01 1",
            )
        ET.SubElement(
            core,
            "geom",
            name="inner",
            type="box",
            size=vec([half[0] * 0.62, 0.025, half[2] * 0.68]),
            mass=str(0.55 * mass),
            contype="0",
            conaffinity="0",
        )
    sim = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert sim.neq == sim.nmocap == 0 and not sim.body_gravcomp.any()
    assert np.isclose(
        sim.body_mass.sum(),
        m.body_mass.sum() + (mass if mode != "empty" else 0),
        rtol=0.00001,
    )
    d = mj.MjData(sim)
    d.qpos[: m.nq] = ref.qpos[0]
    d.qvel[: m.nv] = ref.qvel[0]
    d.ctrl[:] = ref.qpos[0, 7:]
    mj.mj_forward(sim, d)
    return sim, d, float(mu), float(mass if mode != "empty" else 0)
