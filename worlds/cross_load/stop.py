"""Secondary validation of the internal rail. The 200 Hz referee and controllers stay frozen."""

import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from . import run as harness
from .scene import OUT, ROBOT, setup


class EndStop:
    """Split only a crossing step into free motion, internal impact and remaining motion."""

    def __init__(self):
        self.impacts = 0
        self.peak = 0.0
        self.loss = 0.0

    def mj_step(self, m, d):
        start = d.qpos.copy()
        mj.mj_step(m, d)
        end = d.qpos[-1]
        lo, hi = m.jnt_range[-1]
        assert m.joint("rail").qposadr[0] == m.nq - 1 and np.allclose(
            [lo, hi], [-0.07, 0.07]
        )
        if end > hi or end < lo:
            # Inelastic collision on the passive slide only. The entire free carton
            # reacts through its coupled inertia. No generalized impulse on the robot.
            dt = m.opt.timestep
            speed = d.qvel[-1]
            until = ((hi if end > hi else lo) - start[-1]) / speed
            assert -1e-9 <= until <= dt + 1e-9 and speed * end > 0
            until = np.clip(until, 0, dt)
            M = np.empty((m.nv, m.nv))
            mj.mj_fullM(m, d, M)
            A = M[-7:, -7:]
            unit = np.eye(7)[-1]
            inv = np.linalg.solve(A, unit)
            before = d.qvel[-7:].copy()
            after = before - inv * (speed / inv[-1])
            # Zero impulse on the six free-base modes and non-increasing kinetic energy.
            assert np.max(abs((A @ (after - before))[:6])) < 1e-9
            loss = 0.5 * (before @ A @ before - after @ A @ after)
            assert loss >= -1e-10
            self.loss += loss
            self.impacts += 1
            mj.mj_integratePos(m, start, d.qvel, until)
            d.qvel[-7:] = after
            mj.mj_integratePos(m, start, d.qvel, dt - until)
            d.qpos[-8:] = start[-8:]
        self.peak = max(self.peak, abs(d.qpos[-1]))
        assert self.peak <= 0.07000000001


if __name__ == "__main__":
    base = setup()
    for phase, seeds in [("baseline", range(10)), ("paired", range(300, 310))]:
        if phase == "baseline" and ROBOT == "booster_t1":
            continue
        folder = OUT / "stops" / phase
        for seed in seeds:
            for patch in [False] if phase == "baseline" else [False, True]:
                stop = EndStop()
                # Local worker only. Bind the step function in the harness namespace,
                # leaving the native engine, planner, sensors and referee untouched.
                harness.mj = SimpleNamespace(mj_step=stop.mj_step)
                row = harness.run(base, seed, "sliding_load", folder, patch)
                row.update(
                    impacts=stop.impacts,
                    dissipated_J=stop.loss,
                    travel_mm=round(stop.peak * 1000, 8),
                )
                (folder / row["trajectory"]).with_suffix(".json").write_text(
                    json.dumps(row)
                )
                print(
                    ROBOT,
                    phase,
                    seed,
                    patch,
                    row["pass_strict"],
                    stop.impacts,
                    flush=True,
                )
