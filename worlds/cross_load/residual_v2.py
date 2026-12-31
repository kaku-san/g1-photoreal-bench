"""Onboard load estimate and grip reflex. No simulator state, condition, seed or payload inputs."""

from dataclasses import replace

import mujoco as mj
import numpy as np
from cbwbt import plant


class ResidualV2:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.m = m = ctrl.nominal
        self.d = mj.MjData(m)
        self.r = r = ctrl.robot
        self.ids = np.flatnonzero(np.array(r.kind) == 3)
        self.J = np.zeros((2, 3, m.nv))
        self.M = np.zeros((m.nv, m.nv))
        self.nom = m.body_mass.sum()
        self.dm = 0.09 * self.nom
        self.dx = 0.285 * r.len
        self.dy = 0.0
        self.impact = 0.0
        self.last = None
        self.cal = None
        self.loaded = 1.0
        self.ratio = 0.09
        self.shock = 0.0
        self.previous = None
        self.z0 = None
        self.age = 0
        # Planner copies the estimated mass centers into its private rollout.
        # Apply a first-moment correction there only, never to plant dynamics.
        predict = ctrl.planner.act

        def balance(est, sent, fields, lag, start):
            pos = est.model.body_ipos[r.torso]
            old = pos.copy()
            pos[:2] += (
                (1.02 + 0.09 * self.heavy)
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
        if self.z0 is None:
            self.z0 = q[0, 2]
        h = self.heavy = np.clip((self.ratio - 0.07) / 0.05, 0, 1)
        # Reduce squat excursion, leaving foot targets and final yaw intact.
        dz = np.maximum(self.z0 - q[:, 2] - 0.026 * self.r.len, 0) * 0.27 * h
        q[:, 2] += dz
        upper = [0, 7, 8, 9, 10, 11, 12, 13]
        p[:, upper, 2] += dz[:, None]
        v[:, 2] *= 1 - 0.10 * h
        x, y = -self.ratio / (1 + self.ratio) * np.array([self.dx, self.dy])
        x *= 1 + 0.2 * h
        shift = np.column_stack(
            (x * np.cos(yaw) - y * np.sin(yaw), x * np.sin(yaw) + y * np.cos(yaw))
        )
        q[:, :2] += shift
        p[:, upper, :2] += shift[:, None, :]
        v[:, 5] *= (1 - 0.35 * self.impact) * (1 - 0.12 * h)
        self.ref = view.qpos[0, 7:]
        return self.ctrl.act(obs, replace(view, qpos=q, pos=p, qvel=v)), [
            self.dm,
            self.dx,
            self.dy,
            self.impact,
        ]

    def servo(self, q, dq, imu, gyro, tau, target, lateral):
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
        self.age += 1
        if self.previous is not None:
            prev, ay = self.previous
            slew = 200 * np.max(abs(tau[ids] - prev)) / (r.len * self.nom)
            jerk = 200 * abs(lateral - ay)
            self.shock = max(0.90 * self.shock, min(1, slew / 30 + jerk / 800))
        self.previous = tau[ids].copy(), lateral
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
            alpha = 0.15 if self.age < 60 else 0.009
            self.ratio += alpha * (self.dm / self.nom - self.ratio)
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
        # Symmetric force floor acts before a shock can be sensed.
        floor = (1.06 + 2.2 * self.ratio) * min(1, r.len**0.35)
        ramp = min(1, self.age / 32)
        grip = (
            self.loaded
            * self.nom
            * (
                (1 - ramp) * 1.10 * min(1, r.len**0.45)
                + ramp * (floor + 0.18 * self.shock)
            )
        )
        F = np.array([[0, -grip, 0], [0, grip, 0]]) @ R.T
        share = np.clip(0.65 * self.dy / max(0.10, span), -0.10, 0.10)
        F[:, 2] += (
            9.81
            * (0.5 * self.dm + 0.5 * self.nom * self.ratio)
            * np.array([0.5 + share, 0.5 - share])
        )
        drive = bias + A @ F.ravel()
        drive += H[:, 6 + ids] @ (
            4500 * (self.ref[ids] - q[ids]) - (112 + 10 * self.shock) * dq[ids]
        )
        out = target.copy()
        out[ids] = q[ids] + (drive + plant.KD[ids] * dq[ids]) / plant.KP[ids]
        return out
