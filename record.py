"""600 Hz dynamics. Physics is never paused waiting for a supervisor."""

from policy import IK, Plan
from scene import DST, SRC, W, Z, model
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from fixtures import drive
import argparse, time
from collections import defaultdict


def run(
    path,
    kind="coffee",
    seed=0,
    moving=True,
    cfg=None,
    live=False,
    wait=0.0,
    realtime=False,
    hz=600,
):
    out = Path(path)
    out.mkdir(exist_ok=True, parents=True)
    if live and (out / "action.json").exists():
        raise FileExistsError("Choose a fresh run folder to prevent stale supervision.")
    m = model(kind)
    assert hz in (300, 600)
    m.opt.timestep = 1 / hz
    d = mj.MjData(m)
    rng = np.random.default_rng(seed)
    offset = (
        np.r_[rng.uniform(-0.024, 0.024), rng.uniform(-0.022, 0.022), 0]
        if seed
        else np.zeros(3)
    )
    item = m.body("item").id
    payload = np.arange(item + 1, m.nbody)
    finger = np.array(
        [
            next(
                (
                    i + 1
                    for i, n in enumerate(("thumb", "middle", "index"))
                    if b.name.startswith("right_hand_" + n)
                ),
                0,
            )
            for b in (m.body(i) for i in range(m.nbody))
        ]
    )
    for b in range(item, m.nbody):
        j = m.jnt_qposadr[m.body_jntadr[b]]
        d.qpos[j : j + 3] += offset
    if kind == "bottle":
        m.body_mass[item] = 0.24
    ik = IK(m)
    plan = Plan(kind, SRC + offset, cfg)
    p, f = plan.target(0, SRC + offset, SRC)
    d.ctrl[:] = ik.solve(p, f, 60)
    d.qpos[: m.nu] = ik.k.qpos[: m.nu]
    mj.mj_step(m, d, nstep=hz // 2)
    mj.mj_forward(m, d)
    start = d.time
    frames = defaultdict(list)
    contacts = []
    lost = set()
    high = peak = 0.0
    stable = 0
    lifted = grasped = released = retouch = dropped = early = False
    last = d.xpos[item].copy()
    actual = []
    logs = []
    begin = time.monotonic()
    for tick in range(round((5.6 + wait) * 60) + 1):
        t = tick / 60
        if realtime or live:
            delay = t - (time.monotonic() - begin)
            if delay > 0:
                time.sleep(delay)
        w = d.body(W).xpos
        x = d.xpos[item]
        if live and (out / "action.json").exists() and not logs:
            cmd = json.loads((out / "action.json").read_text())
            applied = {
                k: float(v)
                for k, v in cmd.items()
                if k
                in [
                    "rim",
                    "pace",
                    "lift",
                    "curl",
                    "thumb",
                    "x",
                    "y",
                    "bend",
                    "tip",
                    "seat",
                ]
                and np.isfinite(float(v))
            }
            plan.cfg.update(applied)
            logs.append(
                dict(tick=tick, wall_s=time.monotonic() - begin, applied=applied)
            )
        if live and tick % 6 == 0:
            state = dict(
                t=t,
                wait=wait,
                phase=plan.mode,
                base_mm=(x * 1000).round(2).tolist(),
                wrist_mm=(w * 1000).round(2).tolist(),
                velocity_mm_s=(d.joint("item_free").qvel[:3] * 1000).round(2).tolist(),
            )
            (out / "obs.tmp").write_text(json.dumps(state))
            (out / "obs.tmp").replace(out / "obs.json")
        p, f = plan.target(max(t - wait, 0), x, w)
        if t < wait:
            plan.mode = "Observe"
        d.ctrl[:] = ik.solve(p, f)
        # Start-of-frame forces are from the last completed dynamics substep.
        gi = d.contact.geom
        bi = m.geom_bodyid[gi]
        mask = (bi == item).any(axis=1)
        others = np.where(bi[mask, 0] == item, bi[mask, 1], bi[mask, 0])
        digits = set(finger[others]) - {0}
        dest = m.body("dest").id in others
        hand = bool(digits) or ik.w in others
        held = 1 in digits and len(digits) > 1
        grasped |= held
        lifted |= held and x[2] > Z + 0.025
        if lifted and not released and not hand and not dest:
            early = True
        if lifted and dest and not hand and f[3] < 0.55:
            released = True
        if released and hand:
            retouch = True
        R = d.xmat[item].reshape(3, 3)
        angle = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
        high = max(high, x[2] - Z)
        peak = max(peak, angle)
        dropped |= bool(x[2] < Z - 0.035)
        rel = (d.xpos[payload] - x) @ R
        lost.update(
            payload[
                (np.linalg.norm(rel[:, :2], axis=1) > 0.037)
                | (rel[:, 2] < -0.005)
                | (rel[:, 2] > 0.095)
            ].tolist()
        )
        if tick % 3 == 0:
            good = (
                lifted
                and dest
                and not hand
                and abs(x[2] - Z) < 0.007
                and abs(x[0] - DST[0]) < 0.14
                and abs(x[1] - DST[1]) < 0.09
                and angle < 10
                and np.linalg.norm(last - x) < 0.0015
                and f[3] < 0.55
            )
            stable = stable + 1 if good else 0
            last = x.copy()
        actual.append(time.monotonic() - begin)
        for key, val in dict(
            time=t,
            phase=plan.mode,
            xpos=d.xpos,
            xquat=d.xquat,
            qpos=d.qpos,
            qvel=d.qvel,
            ctrl=d.ctrl,
            spill=len(lost),
            digits=len(digits),
            tilt=angle,
            goal=p,
        ).items():
            frames[key].append(np.copy(val))
        force = np.empty(6)
        for h in range(d.ncon):
            mj.mj_contactForce(m, d, h, force)
            contacts.append(
                (tick, *gi[h], *d.contact[h].pos, *d.contact[h].frame[:3], *force[:3])
            )
        if tick == round((5.6 + wait) * 60):
            break
        for j in range(hz // 60):
            if moving:
                d.qpos[m.nu], d.qvel[m.nu] = drive(seed, t + j / hz)
            mj.mj_step(m, d)
        mj.mj_kinematics(m, d)
    assert np.isfinite(d.qpos).all() and abs(d.time - start - t) < 1e-5
    clean = stable >= 10 and not lost and not dropped and peak <= 45
    result = dict(
        hz=hz,
        kind=kind,
        seed=seed,
        moving=moving,
        offset_mm=(offset * 1000).tolist(),
        controller=plan.cfg,
        grasped=grasped,
        lifted=lifted,
        peak_mm=round(high * 1000, 2),
        peak_tilt_deg=round(peak, 2),
        cup_upright=angle < 10 if kind == "coffee" else None,
        beads_spilled=len(lost),
        beads=len(payload),
        clock_time=t,
        wall_time=actual[-1],
        stable_checks=stable,
        clean_transfer=clean,
        early_loss=early,
        release=released,
        retouch=retouch,
        verified=clean
        and released
        and not early
        and not retouch
        and plan.mode == "Clear",
        realtime=realtime or live,
        max_lateness_ms=round(1000 * max(np.array(actual) - frames["time"]), 2)
        if realtime or live
        else None,
        live=live,
        decisions=logs,
    )
    np.savez_compressed(
        out / "trajectories.npz",
        **frames,
        wall_s=actual,
        contacts=np.array(contacts, np.float32),
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=2, default=lambda a: a.item())
    )
    print(
        path,
        kind,
        "lift",
        result["peak_mm"],
        "tilt",
        result["peak_tilt_deg"],
        "lost",
        len(lost),
        "release",
        released,
        "early",
        early,
        "verified",
        result["verified"],
        "wall",
        round(actual[-1], 2),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--kind", choices=["coffee", "bottle"], default="coffee")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--wait", type=float, default=0)
    parser.add_argument("--cfg", type=json.loads, default={})
    parser.add_argument("--hz", type=int, default=600)
    a = parser.parse_args()
    run(a.path, a.kind, a.seed, not a.static, a.cfg, a.live, a.wait, a.realtime, a.hz)
