"""One worker process per robot. The reference and plant assembly are shared between arms."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .audit import Audit, identity, sha
from .scene import ROBOT, UP, T, cb, plant, sensors, setup, trial


def run(base, seed, mode, folder, patch=False):
    nominal, _, ref, *_ = base
    sim, d, mu, mass = trial(base, seed, mode)
    ctrl = cb.Controller(nominal)
    r = ctrl.robot
    n = nominal.nq
    # Slice away carton and ballast before the stream sees a sample.
    measured = SimpleNamespace(qpos=d.qpos[:n], qvel=d.qvel[: n - 1])
    stream = sensors.Stream(
        nominal, np.random.default_rng(seed + 1000), ref.qpos[0, 3:7]
    )
    stream.sample(measured)
    recorder = Audit(sim, r, mode != "empty")
    ctrl.reset(None, ref.window(0, 51))
    issued = []
    poses = []
    vels = []
    torques = []
    estimates = []
    commands = []
    if patch:
        from .residual import Residual

        policy = Residual(ctrl)
    for k in range(len(ref) - 1):
        obs = stream.packet(k, np.array(issued).reshape(-1, sim.nu))
        preview = ref.window(k, k + 51)
        if patch:
            target, stats = policy.act(obs, preview)
            estimates.append(stats)
        else:
            target = ctrl.act(obs, preview)
        target = plant.full(target)
        issued.append(target.copy())
        d.ctrl[:] = target
        for _ in range(4):
            if patch:
                d.ctrl[:] = policy.servo(
                    d.qpos[7:n],
                    d.qvel[6 : n - 1],
                    d.qpos[3:7],
                    d.qvel[3:6],
                    d.actuator_force,
                    target,
                )
                if len(poses) % 4 == 0:
                    issued[-1] = d.ctrl.copy()
            if patch:
                commands.append(d.ctrl.copy())
            poses.append(d.qpos.copy())
            vels.append(d.qvel.copy())
            plant.limit_speed(sim, measured)
            mj.mj_step(sim, d)
            if d.warning.number.any() or d.xfrc_applied.any() or d.qfrc_applied.any():
                raise RuntimeError("solver or external forces")
            stream.sample(measured)
            torques.append(d.actuator_force.copy())
            recorder.tick(sim, d)
        if d.qpos[2] < 0.45 * ref.qpos[0, 2]:
            break
    summary, traces = recorder.finish(len(poses) == round(T * 200))
    name = f"{ROBOT}-{seed}-{mode}-{'residual' if patch else 'stock'}"
    dest = folder / (name + ".npz")
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(
        qpos=poses,
        qvel=vels,
        tau=torques,
        targets=issued,
        observer=estimates,
        commands=commands,
        **traces,
    )
    np.savez_compressed(
        dest,
        **{key: np.asarray(value, dtype=np.float32) for key, value in data.items()},
    )
    row = dict(
        robot=ROBOT,
        kg=round(float(nominal.body_mass.sum()), 6),
        seed=seed,
        condition=mode,
        controller="residual" if patch else "stock",
        payload_kg=mass,
        mu=mu,
        **summary,
        slider_peak_mm=float(max(abs(np.array(poses)[:, -1])) * 1000)
        if mode == "sliding_load"
        else 0.0,
        guards=ctrl.guards,
        faults=ctrl.planner.faults,
        **identity(
            UP / "controller",
            Path(__file__).with_name("residual.py") if patch else None,
        ),
        trajectory=dest.name,
        sha256=sha(dest),
    )
    dest.with_suffix(".json").write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("first", type=int)
    ap.add_argument("count", type=int)
    ap.add_argument("--arms", default="stock")
    ap.add_argument("--modes", default="empty,rigid_load,sliding_load")
    args = ap.parse_args()
    base = setup()
    for seed in range(args.first, args.first + args.count):
        for mode in args.modes.split(","):
            for arm in args.arms.split(","):
                row = run(base, seed, mode, args.folder, arm == "residual")
                print(
                    ROBOT,
                    seed,
                    mode,
                    arm,
                    *[
                        round(row[k], 2)
                        for k in (
                            "pass_strict",
                            "motion",
                            "turn_deg",
                            "squat_mm",
                            "max_gap_ms",
                            "first_gap_ms",
                            "peak_tilt_deg",
                            "drop",
                            "peak_normal_N",
                            "slip_mm",
                            "ticks",
                        )
                    ],
                    flush=True,
                )
