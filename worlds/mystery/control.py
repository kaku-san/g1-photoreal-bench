"""Controllers receive only robot coordinates and wrist forces, never the plant or its parameters."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from policies.wbc_balance import ease
from worlds.warehouse.physics import Transfer

from .scene import HALF, MODES, make


@lru_cache(maxsize=1)
def nominal_model():
    return make(
        dict(half=HALF, offset=[0.0, 0.0, 0.0], mass=2.0, fraction=0.0, friction=1.2)
    )


class Policy(Transfer):
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.probing = mode in ("dwell", "probe", "recover")
        self.samples = []
        self.estimate = None
        self.boost = 0.0
        self.alarm = 0
        self.trigger = -1
        self.skew = 0.0

        self.current = 0
        self.extra = 0.0
        m = nominal_model()
        self.initial = mj.MjData(m)
        super().__init__(m, self.initial, None, True)

    def targets(self, t, init=False):
        self.t = t
        if self.probing and t > 1.85:
            t = 1.85 + (t - 1.85) * 0.83 / 1.9 if t < 3.75 else t - 1.07
        self.path_time = t
        super().targets(t, init)
        if self.probing and 1.85 <= self.current / 600 < 2.8:
            self.phase = "Weigh"

    def arms_ik(self, yaw, x, y, z, iterations):
        # Decelerate before first contact. Stop closing on bilateral feedback.
        t = self.t
        if self.measured is None and t < 1.4:
            y = (
                0.206
                - 0.035 * ease((t - 0.89) / 0.23)
                - 0.004 * ease((t - 1.09) / 0.30)
            )
        if self.probing:
            z += (
                0.030 * ease((t - 1.85) / 0.52)
                + 0.137 * ease((t - 2.80) / 0.95)
                - 0.167 * ease((self.path_time - 1.85) / 0.83)
            )
        super().arms_ik(yaw, x, y, z, iterations)

    def command(self, qpos, qvel, forces, step):
        self.current = step
        d = self.initial
        d.qpos[:50] = qpos
        d.qvel[:49] = qvel
        for side, v in zip(("left", "right"), forces):
            d.sensor(side + "_force").data[:] = v
        load = float(sum(self.load))
        extra = 0.0
        if self.mode == "strong":
            extra = 6.0
        if self.mode == "adaptive" or self.probing:
            extra = float(np.clip(0.35 * (load - 6.0), 0.0, 6.0))
        if self.probing:
            if 1530 <= step < 1668:
                self.samples.append(self.load.copy())
            if step == 1668:
                L, R = np.median(self.samples, axis=0)
                self.estimate = float((L + R) / 9.81)
                self.skew = float((L - R) / max(1.0, L + R))
            if self.estimate is not None and self.mode != "dwell":
                extra = float(
                    np.clip(5 * (self.estimate - 2.2) + 4 * abs(self.skew), -3, 6)
                )
                if self.mode == "recover" and 1680 <= step < 3800:
                    # A change in load sharing or lost normal pressure while carrying
                    # triggers a local, time-limited squeeze. No simulator contact IDs.
                    drift = abs(
                        (self.load[0] - self.load[1]) / max(1.0, load) - self.skew
                    )
                    risk = load > 6 and (drift > 0.20 or min(self.press) < 19)
                    self.alarm = self.alarm + 1 if risk else 0
                    if self.alarm >= 6:
                        if self.trigger < 0:
                            self.trigger = step
                        self.boost = 5.0
                    self.boost = max(0.0, self.boost - 0.018)
                    extra = min(10.0, extra + self.boost)
        self.extra = extra
        return super().act(d, step, extra)
