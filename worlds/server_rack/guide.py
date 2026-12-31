"""Optional left-hand cable routing during the first part of the insertion."""

import mujoco as mj
import numpy as np

from .control import Controller, ease
from .geometry import GAP, LENGTH, PORT


class CableGuide(Controller):
    """Catch slack with the left index before the right hand loads the socket."""

    def __init__(self, m):
        super().__init__(m, "heuristic")
        self.idx = np.arange(3, 10)
        self.lower, self.upper = m.jnt_range[self.idx].T
        self.index = m.body("left_hand_index_1_link").id
        self.home = np.array([-0.76, -0.10, -0.84, 0.72, 0, 0.22, -0.04])
        self.arm.d.qpos[self.idx] = self.home
        self.relief = 0.0
        self.motors = np.flatnonzero(np.isin(self.arm.order, self.idx))

    def reset(self, d):
        # Set the initial left arm posture before any dynamics or measurements.
        arm = self.arm
        arm.solve(self.origin - [0.024, 0, 0], steps=140)
        self._left(0.0, steps=80)
        d.qpos[: arm.m.nu] = arm.d.qpos[: arm.m.nu]
        mj.mj_forward(arm.m, d)
        self.act(d, 0.0)

    def _left(self, t, steps=4):
        arm = self.arm
        k, m = arm.d, arm.m
        # The power lead exits 5 mm behind the grip. Advance the slack as the
        # plug starts sliding, then clear the lead before the latch engages.
        advance = 0.053 * ease(t - 0.56)
        reach = ease((t - 0.08) / 0.52) * (1 - ease((t - 1.14) / 0.64))
        target = PORT - [
            LENGTH + GAP + 0.005 + 0.010 - advance + self.relief,
            0.004,
            0.116,
        ]
        target += (1 - reach) * np.array([-0.045, 0.066, 0])
        jac = arm.j[:3]
        for _ in range(steps):
            mj.mj_kinematics(m, k)
            mj.mj_comPos(m, k)
            pad = k.xpos[self.index] + k.xmat[self.index].reshape(3, 3) @ [
                0.041,
                0.004,
                0,
            ]
            mj.mj_jac(m, k, jac, None, pad, self.index)
            J = jac[:, self.idx]
            q = k.qpos[self.idx]
            centre = 0.003 * (self.home - q)
            dq = centre + J.T @ np.linalg.solve(
                J @ J.T + 0.00018 * np.eye(3), target - pad - J @ centre
            )
            k.qpos[self.idx] = np.clip(
                q + np.clip(dq, -0.04, 0.04), self.lower + 0.005, self.upper - 0.005
            )

    def act(self, d, t):
        super().act(d, t)
        force = d.sensor("left_index_touch").data[0]
        self.relief = np.clip(self.relief + 0.0001 * (force - 0.2), 0, 0.006)
        self._left(t)
        a = self.motors
        joints = self.arm.order[a]
        ctrl = self.arm.d.qpos[joints] + d.qfrc_bias[joints] / self.arm.gain[a]
        d.ctrl[a] = np.clip(ctrl, *self.arm.m.actuator_ctrlrange[a].T)
