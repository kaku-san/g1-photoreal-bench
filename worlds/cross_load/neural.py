"""Learned correction on a frozen v2 reflex. Simulation and referee stay identical."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import run_v2
from .audit import sha
from .freeze import HERE, UP
from .predictor import ROOT, Predictor
from .residual_v2 import ResidualV2
from .scene import plant
from .shock_features import Features


class Learned(ResidualV2):
    def __init__(self, ctrl):
        super().__init__(ctrl)
        self.sensor = Features(ctrl.nominal)
        self.net = Predictor()
        self.yaw = 1.0
        self.predictions = []

    def act(self, obs, view):
        v = view.qvel.copy()
        v[:, 5] *= self.yaw
        return super().act(obs, replace(view, qvel=v))

    def servo(self, q, dq, imu, gyro, tau, target, lateral):
        y = self.net(self.sensor.read(q, dq, imu, gyro, tau))
        self.predictions.append(y)
        risk, ratio, dx, dy, squeeze, damper = map(float, y)
        out = super().servo(q, dq, imu, gyro, tau, target, lateral)
        # Blend fresh estimates only after observing an entire 200 ms window.
        if self.age >= 40 and self.loaded and self.ratio > 0.025:
            self.dm += 0.018 * (self.nom * np.clip(ratio, 0.01, 0.135) - self.dm)
            self.dx += 0.01 * (np.clip(dx, 0.12, 0.48) - self.dx)
            self.dy += 0.01 * (np.clip(dy, -0.07, 0.07) - self.dy)
            self.yaw = max(0.65, min(1, damper - 0.04 * risk))
            boost = self.nom * min(0.25, max(0, squeeze - 1) + 0.06 * risk)
            force = np.outer([-boost, boost], self.d.xmat[1].reshape(3, 3)[:, 1])
            out[self.ids] += (self.last[1] @ force.ravel()) / plant.KP[self.ids]
        else:
            self.yaw = 1.0
        return out


def identity():
    code = b"".join(
        (UP / "controller" / name).read_bytes()
        for name in ("controller.py", "estimator.c", "plan.c", "robot.h")
    )
    code += b"".join(
        (HERE / name).read_bytes()
        for name in ("residual_v2.py", "shock_features.py", "predictor.py", "neural.py")
    )
    return dict(
        source_sha256=hashlib.sha256(code).hexdigest(),
        source_bytes=len(code),
        weights_sha256=sha(ROOT / "shock.npz"),
    )


def run_net(base, seed, mode, folder):
    expected = json.loads(
        (HERE.parents[1] / "results/cross_load/net/freeze.json").read_text()
    )
    assert identity() == expected["identity"]
    policy = []

    def create(ctrl):
        policy.append(Learned(ctrl))
        return policy[0]

    folder.mkdir(exist_ok=True, parents=True)
    # Bind the controller for this worker only. Reuse v2's complete sensor and audit loop.
    with (
        TemporaryDirectory(dir=folder) as tmp,
        patch.object(run_v2, "ResidualV2", create),
    ):
        row = run_v2.run(base, seed, mode, Path(tmp))
        name = row["trajectory"].replace("-v2.npz", "-learned.npz")
        dest = folder / name
        with np.load(Path(tmp) / row["trajectory"]) as old:
            np.savez_compressed(dest, **dict(old), predictions=policy[0].predictions)
    row.update(controller="learned", trajectory=name, sha256=sha(dest), **identity())
    return row


if __name__ == "__main__":
    evidence = HERE.parents[1] / "results/cross_load/net"
    evidence.mkdir(parents=True, exist_ok=True)
    info = json.loads((ROOT / "train.json").read_text())
    assert len(info["inputs"]) == 120
    for path, digest in info["inputs"].items():
        _, robot, filename = path.split("/")
        assert (
            robot in ("booster_k1", "unitree_g1", "unitree_h1_2")
            and 0 <= int(filename.split("-")[0]) < 20
        )
        assert sha(Path(".cache/shock_data") / robot / filename) == digest
    verified = Predictor().verify()
    with (evidence / "freeze.json").open("x") as f:
        json.dump(
            dict(identity=identity(), training=info, parity_max_abs=verified),
            f,
            indent=2,
        )
    print("Max parity error", verified)
