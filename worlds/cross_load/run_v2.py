"""One worker process per robot. The reference and plant assembly are shared between arms."""

import argparse  # noqa: I001
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .audit import Audit, identity, sha
from .scene import ROBOT, UP, T, cb, plant, sensors, setup, trial


from .stop import EndStop
from .residual_v2 import ResidualV2


def run(base, seed, mode, folder):
    if ROBOT == "booster_t1" or seed >= 300:
        from .seal_v2 import verify

        verify()
    stop = EndStop() if mode == "sliding_load" else None
    telemetry = []
    lateral = 0.0
    R = np.empty(9)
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
    policy = ResidualV2(ctrl)
    for k in range(len(ref) - 1):
        obs = stream.packet(k, np.array(issued).reshape(-1, sim.nu))
        preview = ref.window(k, k + 51)
        target, stats = policy.act(obs, preview)
        estimates.append(stats)
        target = plant.full(target)
        issued.append(target.copy())
        d.ctrl[:] = target
        for _ in range(4):
            d.ctrl[:] = policy.servo(
                d.qpos[7:n],
                d.qvel[6 : n - 1],
                d.qpos[3:7],
                d.qvel[3:6],
                d.actuator_force,
                target,
                lateral,
            )
            if len(poses) % 4 == 0:
                issued[-1] = d.ctrl.copy()
            commands.append(d.ctrl.copy())
            poses.append(d.qpos.copy())
            vels.append(d.qvel.copy())
            plant.limit_speed(sim, measured)
            # An ideal pelvis accelerometer. Rotate the last step's specific
            # force to the IMU frame. Only its lateral channel reaches the policy.
            mj.mju_quat2Mat(R, d.qpos[3:7])
            before = stop.impacts if stop else 0
            if stop:
                stop.mj_step(sim, d)
            else:
                mj.mj_step(sim, d)
            telemetry.append(
                [
                    lateral,
                    policy.shock,
                    policy.ratio,
                    policy.heavy,
                    int(bool(stop and stop.impacts > before)),
                ]
            )
            lateral = float((d.qacc[:3] - sim.opt.gravity) @ R.reshape(3, 3)[:, 1])
            if d.warning.number.any() or d.xfrc_applied.any() or d.qfrc_applied.any():
                raise RuntimeError("solver or external forces")
            stream.sample(measured)
            torques.append(d.actuator_force.copy())
            recorder.tick(sim, d)
        if d.qpos[2] < 0.45 * ref.qpos[0, 2]:
            break
    summary, traces = recorder.finish(len(poses) == round(T * 200))
    name = f"{ROBOT}-{seed}-{mode}-v2"
    dest = folder / (name + ".npz")
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(
        qpos=poses,
        qvel=vels,
        tau=torques,
        targets=issued,
        observer=estimates,
        telemetry=telemetry,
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
        controller="v2",
        payload_kg=mass,
        mu=mu,
        **summary,
        slider_peak_mm=float(max(abs(np.array(poses)[:, -1])) * 1000)
        if mode == "sliding_load"
        else 0.0,
        guards=ctrl.guards,
        impacts=stop.impacts if stop else 0,
        travel_mm=stop.peak * 1000 if stop else 0,
        faults=ctrl.planner.faults,
        **identity(
            UP / "controller",
            Path(__file__).with_name("residual_v2.py"),
        ),
        trajectory=dest.name,
        sha256=sha(dest),
    )
    dest.with_suffix(".json").write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("seeds")
    ap.add_argument("--modes", default="rigid_load,sliding_load")
    args = ap.parse_args()
    base = setup()
    for seed in map(int, args.seeds.split(",")):
        for mode in args.modes.split(","):
            row = run(base, seed, mode, args.folder)
            print(
                ROBOT,
                seed,
                mode,
                *[
                    round(row[k], 2)
                    for k in (
                        "pass_strict",
                        "motion",
                        "standing",
                        "drop",
                        "max_gap_ms",
                        "first_gap_ms",
                        "turn_deg",
                        "peak_tilt_deg",
                        "peak_normal_N",
                    )
                ],
                flush=True,
            )
