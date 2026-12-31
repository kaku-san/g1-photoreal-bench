"""Free-base walking to five pickup stations. All locomotion comes from actuator targets."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from core.record import dump

from .g1 import SPACING, N, build

HZ = 200
DEST = 3.1
STATION = 3.68
STEPS = 1400
PREFIX = [""] + [f"s{i}_" for i in range(1, N)]
CACHE = Path(".cache")


def make_model(specs):
    tree = ET.fromstring(build(specs))
    original = ET.parse("upstream/g1.xml")
    opts = tree.find("option")
    opts.attrib.update(original.find("option").attrib)
    opts.set("jacobian", "sparse")
    actuators = {a.get("joint"): a for a in original.find("actuator")}
    world = tree.find("worldbody")
    for prefix in PREFIX:
        for key in ["shelf", "trolley", "box"]:
            b = world.find(f"body[@name='{prefix}{key}']")
            xyz = np.fromstring(b.get("pos"), sep=" ")
            xyz[0] += STATION
            b.set("pos", " ".join(map(str, xyz)))
        base = world.find(f"body[@name='{prefix}pelvis']")
        for g in base.iter("geom"):
            if g.get("class") == "foot_capsule":
                for key in ("solref", "solimp", "friction"):
                    g.attrib.pop(key, None)
        for name, ref in actuators.items():
            a = tree.find(f"actuator/position[@joint='{prefix}{name}']")
            a.attrib.update(kp=ref.get("kp"), kv=ref.get("kv"))
    world.find("geom[@name='floor']").set("size", "10 10 .05")
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def indices(m, names):
    q = np.array([[m.joint(p + n).qposadr[0] for n in names] for p in PREFIX])
    v = np.array([[m.joint(p + n).dofadr[0] for n in names] for p in PREFIX])
    u = np.array([[m.actuator(p + n).id for n in names] for p in PREFIX])
    assert q.shape == (5, 29)
    assert np.array_equal(m.jnt_qposadr[m.actuator_trnid[u, 0]], q)
    return q, v, u


def navigate(t, x, y, rot, i):
    err = np.array([DEST - x, SPACING * i - y])
    heading = np.arctan2(rot[1, 0], rot[0, 0])
    limit = [0.82, 0.74, 0.88, 0.78, 0.85][i]
    start = [0.14, 0.37, 0.03, 0.28, 0.20][i]
    local = rot[:2, :2].T @ err
    if t < start or np.linalg.norm(err) < 0.075:
        return [0, 0, 0]
    return [
        np.clip(1.65 * local[0], -0.24, limit),
        np.clip(1.6 * local[1], -0.25, 0.25),
        np.clip(-2 * heading, -0.5, 0.5),
    ]


def run(out, live=False, seed=None):
    import onnxruntime as ort

    from .fetch_walk import fetch

    fetch()
    config = json.loads((CACHE / "model_config.json").read_text())
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    net = ort.InferenceSession(
        str(CACHE / "walker.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    inp = net.get_inputs()[0].name
    source = json.loads(Path("results/kirana/g1/meta.json").read_text())
    m = make_model(source["stations"])
    assert (
        abs(m.opt.timestep - 1 / HZ) < 1e-9 and m.neq == 0 and not m.body_gravcomp.any()
    )
    d = mj.MjData(m)
    names = config["joint_names"]
    qi, vi, ui = indices(m, names)
    rest, scale = [
        np.array([config[k][n] for n in names], np.float32)
        for k in ["default_joint_pos", "action_scales"]
    ]
    root = np.array([m.joint(p + "floating_base_joint").qposadr[0] for p in PREFIX])
    vel = np.array([m.joint(p + "floating_base_joint").dofadr[0] for p in PREFIX])
    feet = np.array(
        [
            [m.body(p + s + "_ankle_roll_link").id for s in ("left", "right")]
            for p in PREFIX
        ]
    )
    pelvis = np.array([m.body(p + "pelvis").id for p in PREFIX])
    d.qpos[root + 2] = 0.76
    d.qpos[qi] = rest
    if seed is not None:
        # Change only the initial pose. The walker gets no foreknowledge of the perturbation.
        rng = np.random.default_rng(seed)
        d.qpos[root] = rng.uniform(-0.15, 0.15, N)
        d.qpos[root + 1] += rng.uniform(-0.16, 0.16, N)
        half_heading = np.deg2rad(rng.uniform(-12, 12, N)) / 2
        d.qpos[root + 3] = np.cos(half_heading)
        d.qpos[root + 6] = np.sin(half_heading)
    mj.mj_forward(m, d)
    view = None
    if live:
        from mujoco import viewer

        from .walk_view import aim, paint

        copy = mj.MjData(m)
        view = viewer.launch_passive(m, copy, show_left_ui=False, show_right_ui=False)
        with view.lock():
            aim(view.cam, m, 0)
            paint(view.user_scn)
    prev = np.zeros((N, 29), np.float32)
    frames = []
    poses = []
    controls = []
    loads = []
    commands = []
    touches = []
    gid = m.geom("floor").id
    lookup = {int(v): (i, j) for (i, j), v in np.ndenumerate(feet)}
    robot = np.full(m.nbody, -1)
    for i, b in enumerate(pelvis):
        robot[b : b + 44] = i
    f = np.empty(6)
    for k in range(STEPS):
        if k % 4 == 0:
            cmd = []
            for i, (q, v, b) in enumerate(zip(root, vel, pelvis)):
                R = d.xmat[b].reshape(3, 3)
                command = navigate(k / HZ, *d.qpos[q : q + 2], R, i)
                obs = np.concatenate(
                    [
                        R.T @ d.qvel[v : v + 3],
                        d.qvel[v + 3 : v + 6],
                        -R[2],
                        d.qpos[qi[i]] - rest,
                        d.qvel[vi[i]],
                        prev[i],
                        command,
                    ]
                ).astype(np.float32)
                prev[i] = net.run(None, {inp: obs[None]})[0][0]
                target = rest + scale * prev[i]
                target[15:] = rest[15:]
                d.ctrl[ui[i]] = target
                cmd.append(command)
            commands.append(cmd)
            controls.append(d.ctrl.copy())
        # Save poses before the step at the same instant as its computed contacts.
        poses.append(d.qpos.copy())
        mj.mj_step(m, d)
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        load = np.zeros((N, 2))
        for j, (a, b) in enumerate(d.contact.geom):
            l, r = m.geom_bodyid[[a, b]]
            if gid in (a, b):
                other = r if a == gid else l
                if other in lookup:
                    mj.mj_contactForce(m, d, j, f)
                    load[lookup[other]] += f[0]
                elif robot[other] >= 0:
                    touches.append([k, int(robot[other]), "nonfoot_floor"])
            elif robot[l] != robot[r]:
                touches.append([k, int(max(robot[l], robot[r])), "collision"])
        loads.append(load)
        if k % 4 == 0:
            frames.append((d.xpos.copy(), d.xquat.copy()))
        if view and view.is_running() and k % 4 == 0:
            with view.lock():
                copy.qpos[:] = poses[-1]
                copy.ctrl[:] = d.ctrl
                mj.mj_forward(m, copy)
            view.sync()
        if k % 200 == 0:
            print(k, np.round(d.xpos[pelvis, :], 2).tolist(), flush=True)
    if view:
        view.close()
    xyz, quat = map(np.array, zip(*frames))
    out.mkdir(parents=True, exist_ok=True)
    details = {
        key: getattr(m, key)[:221].copy()
        for key in (
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_rgba",
            "geom_bodyid",
            "geom_type",
        )
    }
    details["geom_names"] = [m.geom(i).name for i in range(221)]
    dump(
        out / "meta.json",
        dict(
            **details,
            seed=seed,
            world="kirana",
            walking=True,
            body_names=[m.body(i).name for i in range(52)],
            stations=source["stations"],
            tickets=source["tickets"],
            hz=HZ,
            station=STATION,
            destination=DEST,
            touches=touches,
        ),
    )
    np.savez_compressed(
        out / "trajectories.npz",
        qpos=poses,
        ctrl=controls,
        loads=loads,
        commands=commands,
        xpos=xyz[:, :52],
        xquat=quat[:, :52],
        all_xyz=xyz,
        all_quat=quat,
        feet=xyz[:, feet],
        pelvis=xyz[:, pelvis],
    )
    print("last", np.round(xyz[-1, pelvis], 3), "contacts", len(touches))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/kirana/walk"))
    ap.add_argument(
        "--seed", type=int, help="Perturb the initial horizontal poses and headings"
    )
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    run(args.out, args.live, args.seed)
