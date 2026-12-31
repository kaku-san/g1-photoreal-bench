"""Replay dev controls to construct causal features. Simulator labels stay in this file."""

import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from . import run as harness
from .audit import sha
from .scene import BASE, ROBOT, setup
from .shock_features import Features
from .stop import EndStop

DEV = ("booster_k1", "unitree_g1", "unitree_h1_2")
SEEDS = tuple(range(20))
MODES = ("rigid_load", "sliding_load")
ROOT = BASE / ".cache/shock_data"


def build():
    assert ROBOT in DEV
    base = setup()
    nominal = base[0]
    root = ROOT / ROBOT
    root.mkdir(parents=True, exist_ok=True)
    folder = BASE / ".cache/shock_demos"
    for i in SEEDS:
        for mode in MODES:
            stop = EndStop()
            harness.mj = SimpleNamespace(
                mj_step=stop.mj_step if mode == "sliding_load" else mj.mj_step
            )
            path = folder / f"{ROBOT}-{i}-{mode}-residual.npz"
            sample = root / f"{i}-{mode}.npz"
            if sample.exists():
                continue
            if not path.exists():
                harness.run(base, i, mode, folder, True)
            row = json.loads(path.with_suffix(".json").read_text())
            assert (
                row["robot"] == ROBOT
                and row["seed"] == i
                and row["sha256"] == sha(path)
            )
            features = Features(nominal)
            with np.load(path) as data:
                q, v, tau, n = data["qpos"], data["qvel"], data["tau"], data["normals"]
            n0 = nominal.nq
            xx = []
            yy = []
            # Frame t is before command t. All teacher torques end at t-1.
            missing = (n[:, 2:] <= 0.1).any(1)
            for k in range(len(q) - 9):
                x = features.read(
                    q[k, 7:n0],
                    v[k, 6 : n0 - 1],
                    q[k, 3:7],
                    v[k, 3:6],
                    tau[k - 1] if k else np.zeros(nominal.nu),
                )
                if k >= 10 and missing[k - 10 : k].all():
                    break
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, q[k, 3:7].astype(float))
                com = q[k, n0 : n0 + 3].astype(float)
                if mode == "sliding_load":
                    box_rot = np.empty(9)
                    mj.mju_quat2Mat(box_rot, q[k, n0 + 3 : n0 + 7].astype(float))
                    com += 0.55 * q[k, -1] * box_rot.reshape(3, 3)[:, 1]
                dx, dy, _ = rot.reshape(3, 3).T @ (com - q[k, :3])
                mass = row["payload_kg"] / row["kg"]
                risk = float(missing[k : k + 10].any())
                # Bounded corrective targets are engineering labels, not optimal actions.
                weak = np.clip(1 - n[k : k + 10, 2:].min() / (0.65 * row["kg"]), 0, 1)
                squeeze = 1 + 0.15 * weak + 0.05 * risk
                yaw = 1 - 0.23 * risk - 0.09 * weak
                xx.append(x)
                yy.append([risk, mass, dx, dy, squeeze, yaw])
            with sample.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f,
                    x=np.asarray(xx, "f"),
                    y=np.asarray(yy, "f"),
                    robot=ROBOT,
                    seed=i,
                    mode=mode,
                    trace_sha=row["sha256"],
                )
            sample.with_suffix(".tmp").replace(sample)
            print(ROBOT, i, mode, len(xx), flush=True)


if __name__ == "__main__":
    build()
