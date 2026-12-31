"""Onboard load estimate and grip reflex. No simulator state, condition, seed or payload inputs."""

from dataclasses import replace

import mujoco as mj
import numpy as np
from cbwbt import plant


class Residual:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.m = m = ctrl.nominal
        self.d = mj.MjData(m)
        self.r = r = ctrl.robot
        self.ids = np.flatnonzero(np.array(r.kind) == 3)
        self.J = np.zeros((2, 3, m.nv))
        self.M = np.zeros((m.nv, m.nv))
        self.nom = m.body_mass.sum()
        self.dm = 0.075 * self.nom
        self.dx = 0.285 * r.len
        self.dy = 0.0
        self.impact = 0.0
        self.last = None
        self.cal = None
        self.loaded = 1.0
        # Planner copies the estimated mass centers into its private rollout.
        # Apply a first-moment correction there only, never to plant dynamics.
        predict = ctrl.planner.act

        def balance(est, sent, fields, lag, start):
            pos = est.model.body_ipos[r.torso]
            old = pos.copy()
            pos[:2] += (
                0.65
                * self.dm
                * self.nom
                / (self.nom + self.dm)
                / m.body_mass[r.torso]
                * np.array([self.dx, self.dy])
            )
            try:
                return predict(est, sent, fields, lag, start)
            finally:
                pos[:] = old

        ctrl.planner.act = balance

    def act(self, obs, view):
        # Move the desired upper body back over the instantaneous support.
        # The original iLQR uses these torso and root references for capture feedback.
        q, p, v = view.qpos.copy(), view.pos.copy(), view.qvel.copy()
        yaw = 2 * np.arctan2(q[:, 6], q[:, 3])
        x, y = -self.dm / (self.nom + self.dm) * np.array([self.dx, self.dy])
        shift = np.column_stack(
            (x * np.cos(yaw) - y * np.sin(yaw), x * np.sin(yaw) + y * np.cos(yaw))
        )
        q[:, :2] += shift
        p[:, [0, 7, 8, 9, 10, 11, 12, 13], :2] += shift[:, None, :]
        v[:, 5] *= 1 - 0.35 * self.impact
        self.ref = view.qpos[0, 7:]
        return self.ctrl.act(obs, replace(view, qpos=q, pos=p, qvel=v)), [
            self.dm,
            self.dx,
            self.dy,
            self.impact,
        ]

    def servo(self, q, dq, imu, gyro, tau, target):
        # Local drive loop, 200 Hz. Estimate wrist forces from the motor torque
        # unexplained by unloaded arm inverse dynamics.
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
        R = d.xmat[1].reshape(3, 3)
        if self.cal is None:
            self.cal = []
            for i, b in enumerate([r.track[10], r.track[13]]):
                pt = np.array(
                    [
                        0.285 * r.len,
                        (1 - 2 * i) * max(0.122 * r.len, 0.103),
                        0.105 * r.len,
                    ]
                )
                self.cal.append((b, d.xmat[b].reshape(3, 3).T @ (R @ pt - d.xpos[b])))
        pts = []
        for i, (b, local) in enumerate(self.cal):
            pt = d.xpos[b] + d.xmat[b].reshape(3, 3) @ local
            pts.append(R.T @ pt)
            mj.mj_jac(m, d, self.J[i], None, pt, b)
        A = self.J.reshape(6, -1)[:, 6 + ids].T
        if self.last is not None:
            vel, B, bias, H = self.last
            residual = tau[ids] - bias - H @ ((d.qvel - vel) * 200)
            F = np.linalg.solve(B.T @ B + 0.00004 * np.eye(6), B.T @ residual).reshape(
                2, 3
            )
            weight = F[:, 2].clip(0, self.nom * 1.2)
            total = weight.sum()
            mom = weight @ np.array(pts)[:, :2] / max(1, total)
            self.dm += 0.105 * (np.clip(total / 9.81, 0, 0.135 * self.nom) - self.dm)
            if total > 0.12 * self.nom:
                self.dx += 0.04 * (mom[0] - self.dx)
                self.dy += 0.035 * (mom[1] - self.dy)
            jerk = np.linalg.norm(gyro - vel[3:6])
            self.impact = max(
                0.91 * self.impact,
                min(1, jerk * 2 + abs(total - 9.81 * self.dm) / (self.nom * 1.8)),
            )
        H = self.M[6 + ids]
        bias = d.qfrc_bias[6 + ids]
        self.last = (d.qvel.copy(), A, bias.copy(), H)
        # The opposing squeeze cancels in net force. Restore posture about the
        # nominal grasp while allowing the motor speed and torque limits to bind.
        span = pts[0][1] - pts[1][1]
        if span < 2 * max(0.122 * r.len, 0.103) - 0.020 * r.len:
            self.loaded = 0.0
        # Scale preload down on small hands to limit impulsive squeeze.
        gain = min(1.0, r.len**0.45)
        grip = (
            self.loaded
            * self.nom
            * (0.87 + min(0.55, self.dm / self.nom * 2.8))
            * gain
            * (1 + 0.21 * self.impact)
        )
        F = np.array([[0, -grip, 0], [0, grip, 0]]) @ R.T
        share = np.clip(0.65 * self.dy / max(0.10, span), -0.10, 0.10)
        F[:, 2] += 9.81 * self.dm * np.array([0.5 + share, 0.5 - share])
        drive = bias + A @ F.ravel()
        drive += H[:, 6 + ids] @ (3300 * (self.ref[ids] - q[ids]) - 85 * dq[ids])
        out = target.copy()
        out[ids] = q[ids] + (drive + plant.KD[ids] * dq[ids]) / plant.KP[ids]
        return out
