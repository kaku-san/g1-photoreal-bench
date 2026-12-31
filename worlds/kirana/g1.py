"""Five Unitree G1s in one MuJoCo model, loading the kirana pickup shelves."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from core.record import Recorder, dump
from policies.wbc_balance import ease
from scripts.warehouse_discovery import LoadGrip
from worlds.warehouse.audit import audit_trial
from worlds.warehouse.physics import Transfer, build_mjcf, sample_seed

WATCH = [
    "box",
    "trolley",
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "shelf",
]
SPACING = 1.39
N = 5


class SoftContact(LoadGrip):
    """Spend 140 ms longer converging on the carton, retain the normal lift time."""

    def targets(self, t, init=False):
        # Slow the tactile sweep while the pads meet the carton, then restore
        # normal timing before lift. The grip gap still comes from both wrists.
        if 0.91 < t < 1.85:
            t = float(np.interp(t, [0.91, 1.46, 1.85], [0.91, 1.32, 1.85]))
        super().targets(t, init)


class Settle(LoadGrip):
    """Seat the carton against the deck through contact, then recover 8 mm before lift."""

    def targets(self, t, init=False):
        self.half[2] = 0.088 - 0.008 * (
            ease((t - 1.0) / 0.40) - ease((t - 1.85) / 0.83)
        )
        super().targets(t, init)


class KeepOffset(LoadGrip):
    """Lower the grip through initial contact, retaining the offset until release."""

    def targets(self, t, init=False):
        self.half[2] = 0.088 - 0.008 * ease((t - 1.0) / 0.40)
        super().targets(t, init)


def build(specs):
    root = ET.fromstring(build_mjcf(specs[0]))
    for i, spec in enumerate(specs[1:], 1):
        extra = ET.fromstring(build_mjcf(spec))
        for tag in ["worldbody", "actuator", "contact", "sensor"]:
            for node in extra.find(tag):
                if tag == "worldbody":
                    if node.tag != "body":
                        continue  # one shared floor and light
                    xyz = np.fromstring(node.get("pos"), sep=" ")
                    xyz[1] += SPACING * i
                    node.set("pos", " ".join(map(str, xyz)))
                for element in node.iter():
                    for key in ("name", "joint", "site", "body1", "body2"):
                        if element.get(key):
                            element.set(key, f"s{i}_" + element.get(key))
                root.find(tag).append(node)
    root.find("option").set("jacobian", "sparse")
    return ET.tostring(root, encoding="unicode")


def run(args):
    tickets = json.loads(subprocess.check_output(["node", "worlds/kirana/tickets.js"]))
    specs = [sample_seed(args.seed + i) for i in range(N)]
    for spec, ticket in zip(specs, tickets):
        # Synthetic sealed orders, each with independent geometry and mass distribution.
        spec["mass"] = 0.45 + 0.45 * len(ticket["items"])
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "trajectories.npz").exists(), "use a fresh run directory"
    m = mj.MjModel.from_xml_string(build(specs))
    d = mj.MjData(m)
    assert not m.neq and not np.any(m.body_gravcomp)
    # One local model per servo is a kinematics scratchpad. Only the shared world steps.
    local = [mj.MjModel.from_xml_string(build_mjcf(spec)) for spec in specs]
    L = local[0]
    nb, ng = L.nbody - 1, L.ngeom - 1
    assert (m.nbody, m.ngeom, m.nq, m.nv, m.nu, m.nsensordata) == (
        1 + N * nb,
        1 + N * ng,
        N * L.nq,
        N * L.nv,
        N * L.nu,
        N * L.nsensordata,
    )
    assert L.geom("floor").id == 0 and m.geom("floor").id == 0
    state = [mj.MjData(x) for x in local]
    law = (
        KeepOffset
        if args.keep
        else Settle
        if args.settle
        else SoftContact
        if args.soft
        else LoadGrip
        if args.load
        else Transfer
    )
    policies = [law(x, y, None, True) for x, y in zip(local, state)]
    Q = d.qpos.reshape(N, -1)
    V = d.qvel.reshape(N, -1)
    U = d.ctrl.reshape(N, -1)
    S = d.sensordata.reshape(N, -1)
    records = []
    for i, (x, y) in enumerate(zip(local, state)):
        Q[i, :50] = y.qpos[:50]
        Q[i, 1] += SPACING * i
        U[i] = y.ctrl
        prefix = f"s{i}_" if i else ""
        assert all(
            m.body(nb * i + j).name == prefix + x.body(j).name
            for j in range(1, x.nbody)
        )
        assert all(
            m.geom(ng * i + j).name == prefix + x.geom(j).name
            for j in range(1, x.ngeom)
            if x.geom(j).name
        )
        assert np.allclose(
            m.actuator_forcerange[i * L.nu : (i + 1) * L.nu], x.actuator_forcerange
        )
        rec = Recorder(
            x,
            out / f"station{i + 1}",
            "warehouse",
            args.seed + i,
            law.__name__,
            meta={
                "spec": specs[i],
                "torque_limits": x.actuator_forcerange.copy(),
                "known_dimensions": False,
            },
            watch=WATCH,
        )
        records.append(rec)
    mj.mj_forward(m, d)
    starts = [round(t * 600) for t in (0.7, 0.35, 0, 0.55, 0.15)]
    steps = 4800
    contacts = np.empty(6)
    view = None
    if args.live:
        # Keep the interactive camera isolated from the solver and controls.
        from mujoco import viewer

        from .replay import camera

        copy = mj.MjData(m)
        view = viewer.launch_passive(m, copy, show_left_ui=False, show_right_ui=False)
        with view.lock():
            camera(view.cam)
            view.cam.distance = 4.2
    history = []
    ids = np.array([r.idx + nb * i for i, r in enumerate(records)])
    for k in range(steps):
        for i, (p, y) in enumerate(zip(policies, state)):
            y.qpos[:50] = Q[i, :50]
            y.qpos[1] -= SPACING * i
            y.qvel[:49] = V[i, :49]
            y.sensordata[:] = S[i]
            U[i] = p.act(y, max(0, k - starts[i]))
        mj.mj_step(m, d)
        assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
        if not k % 10:
            if view and view.is_running():
                with view.lock():
                    copy.qpos[:] = d.qpos
                    copy.qvel[:] = d.qvel
                    copy.ctrl[:] = d.ctrl
                    mj.mj_forward(m, copy)
                view.sync()
            history.append(
                (d.xpos.copy(), d.xquat.copy(), d.qpos.copy(), d.ctrl.copy())
            )
        for j, (a, b) in enumerate(d.contact.geom):
            members = {(int(v) - 1) // ng for v in (a, b) if v}
            if len(members) != 1:
                raise AssertionError("cross-station contact must be scored explicitly")
            i = members.pop()
            aa, bb = [int(v) - i * ng if v else 0 for v in (a, b)]
            r = records[i]
            if not (r.watched[aa] or r.watched[bb]):
                continue
            c = d.contact[j]
            mj.mj_contactForce(m, d, j, contacts)
            r.contacts.append(
                (k, aa, bb, *c.pos, *c.frame[:3], contacts[0], np.hypot(*contacts[1:3]))
            )
        for i, r in enumerate(records):
            for name, data in [
                ("watch_xpos", d.xpos),
                ("watch_xquat", d.xquat),
                ("watch_wrench", d.xfrc_applied),
                ("watch_com", d.subtree_com),
            ]:
                r.rows[name].append(data[ids[i]])
            r.rows["actuator_force"].append(d.actuator_force.reshape(N, -1)[i].copy())
            r.rows["qfrc_applied"].append(d.qfrc_applied.reshape(N, -1)[i].copy())
            r.rows["qvel"].append(V[i].copy())
    if view:
        view.close()
    assert abs(d.time - 8) < 1e-7 and np.isfinite(d.qpos).all()
    results = []
    for i, r in enumerate(records):
        arrays = {name: np.asarray(v) for name, v in r.rows.items()}
        arrays.update(contacts=np.array(r.contacts))
        np.savez_compressed(r.out / "audit.npz", **arrays)
        verdict = audit_trial(arrays, json.loads((r.out / "meta.json").read_text()))
        results.append(dict(**tickets[i], start_step=starts[i], **verdict))
        print(
            i + 1,
            verdict["verified"],
            verdict["lift_mm"],
            verdict["unsupported_steps"],
            verdict["released_on_shelf"],
            flush=True,
        )
    dump(
        out / "results.json",
        {
            "steps": steps,
            "seed": args.seed,
            "mode": law.__name__,
            "mujoco": mj.__version__,
            "robots": N,
            "actuators": m.nu,
            "results": results,
        },
    )
    meta = json.loads((records[0].out / "meta.json").read_text())
    meta.update(world="kirana", stations=specs, tickets=tickets)
    dump(out / "meta.json", meta)
    xyz, quat, qpos, ctrl = map(np.array, zip(*history))
    np.savez_compressed(
        out / "trajectories.npz",
        xpos=xyz[:, : L.nbody],
        xquat=quat[:, : L.nbody],
        all_xyz=xyz,
        all_quat=quat,
        qpos=qpos,
        ctrl=ctrl,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--live", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--keep", action="store_true")
    group.add_argument("--settle", action="store_true")
    group.add_argument("--soft", action="store_true")
    group.add_argument("--load", action="store_true")
    ap.add_argument("--seed", type=int, default=500)
    run(ap.parse_args())
