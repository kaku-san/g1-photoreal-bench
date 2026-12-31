"""Policy-side sensors only. No scene model, carton state, task IDs, or force labels."""

import mujoco as mj
import numpy as np
import controller as cb


class Features:
    def __init__(self, nominal):
        self.m = m = nominal
        self.r = r = cb.describe(m)
        self.d = mj.MjData(m)
        self.ids = np.where(np.asarray(r.kind) == cb.ARM)[0]
        self.M = np.empty((m.nv, m.nv))
        self.mass = float(m.body_mass.sum())
        self.previous = None
        self.local = None
        assert len(self.ids) % 2 == 0 and len(self.ids) <= 14

    def read(self, q, dq, imu, gyro, tau):
        d, m, r, ids = self.d, self.m, self.r, self.ids
        d.qpos[3:7] = imu
        d.qpos[7:] = q
        d.qvel[3:6] = gyro
        d.qvel[6:] = dq
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_crb(m, d)
        mj.mj_fullM(m, d, self.M)
        mj.mj_rne(m, d, 0, d.qfrc_bias)
        arms = np.zeros((2, 7))
        if self.previous is not None:
            vel, bias, H = self.previous
            res = tau[ids] - bias - H @ ((d.qvel - vel) * 200.0)
            arms[:, : len(ids) // 2] = res.reshape(2, -1) / (self.mass * r.len)
        self.previous = d.qvel.copy(), d.qfrc_bias[6 + ids], self.M[6 + ids]
        wrists = [r.track[10], r.track[13]]
        if self.local is None:
            self.local = []
            for i, b in enumerate(wrists):
                pt = [
                    0.285 * r.len,
                    (1 - 2 * i) * max(0.122 * r.len, 0.103),
                    0.105 * r.len,
                ]
                self.local.append(
                    d.xmat[b].reshape(3, 3).T
                    @ (d.xmat[1].reshape(3, 3) @ pt - d.xpos[b])
                )
        pts = [
            d.xpos[b] + d.xmat[b].reshape(3, 3) @ p
            for b, p in zip(wrists, self.local, strict=True)
        ]
        return np.concatenate(
            [
                arms.ravel(),
                imu,
                gyro,
                [np.linalg.norm(pts[0] - pts[1]), self.mass, r.len],
            ]
        ).astype("f")
