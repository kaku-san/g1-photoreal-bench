"""Local CPU demonstration generation. Never run a learning optimizer on the Mac."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.record import sha
from policies.heuristic_v2 import CafePolicy
from worlds.cafe import physics

ROOT = Path(".cache/cafe-teacher")
SENSORS = ("left_force", "left_torque", "right_force", "right_torque")


def observe(m, d):
    return np.r_[
        d.qpos[: m.nu], np.concatenate([d.sensor(name).data for name in SENSORS])
    ].astype("f")


def gather(seed):
    assert 0 <= seed < 80
    dst = ROOT / f"{seed:03}.npz"
    if dst.exists():
        return seed, "cached"
    # Reuse the exact compiled plant for retries, reset all state in physics.run.
    base = physics.model(seed)
    native = physics.model
    engine = physics.mj
    physics.model = lambda _: base
    try:
        attempts = []

        class Tap:
            def mj_step(self, m, d):
                if len(actions) % 30 == 0:
                    poses.append(d.qpos.copy())
                    state.append(observe(m, d))
                if len(actions) % 10 == 0:
                    commands.append(d.ctrl.copy())
                actions.append(None)
                engine.mj_step(m, d)

            def __getattr__(self, k):
                return getattr(engine, k)

        physics.mj = Tap()
        for i, (reactive, pace, seat, squeeze) in enumerate(
            [
                (False, 1.04, 0.011, 0),
                (True, 1.04, 0.011, 0),
                (True, 1.14, 0.008, 0.04),
                (True, 0.94, 0.014, 0.06),
                (False, 1.1, 0.014, 0.08),
                (True, 1.12, 0.018, 0.11),
                (True, 0.89, 0.018, 0.01),
                (True, 1.02, 0.006, 0.105),
                (False, 0.91, 0.006, 0.12),
            ]
            + [
                (False, 1.04, 0.011, 0),
                (True, 1.04, 0.011, 0),
                (False, 1.04, 0.011, 0),
                (True, 1.1, 0.01, 0.04),
                (False, 0.97, 0.013, 0.02),
                (False, 1.09, 0.013, 0.05),
                (True, 1.04, 0.008, 0),
                (False, 1.04, 0.011, 0),
            ]
            + [
                (True, pace, seat, sq)
                for pace in (1.04, 0.94, 1.12)
                for seat, sq in ((0.011, 0), (0.024, 0.075), (0.020, 0.115), (0.025, 0))
            ]
        ):

            class Teacher(CafePolicy):
                def __init__(self, pace=pace, seat=seat, squeeze=squeeze, **kw):
                    super().__init__(**kw)
                    self.pace, self.seat, self.squeeze = pace, seat, squeeze

                def act(self, obs, t, t_wall=None, i=i):
                    # Extra clearance from neighboring cans during finger closure.
                    if i >= 17 and "rim" in obs and t >= 1.49:
                        obs = dict(obs, rim=None, right_force=np.zeros(3))
                    if 9 <= i < 17 and "rim" in obs:
                        amt = (0.008, 0.009, 0.014, 0.015, 0.018, 0.022, 0.021, 0.027)[
                            i - 9
                        ]
                        off = amt * np.clip((1.49 - t) / 0.09, 0.0, 1.0)
                        obs = dict(obs, rim=obs["rim"] - [off, 0, 0])
                    return super().act(obs, t, t_wall)

            physics.CafePolicy = Teacher
            poses, state, actions, commands = [], [], [], []
            out = ROOT / f"traces/{seed:03}/{i}"
            if (out / "results.json").exists():
                continue
            result = physics.run(out, seed, "heuristic" if reactive else "oracle")
            attempts.append([i, bool(result["verified"]), result["sha256"]])
            (out / "teacher.json").write_text(
                json.dumps([reactive, pace, seat, squeeze])
            )
            if result["verified"]:
                assert len(state) == 112 and len(commands) == 336
                with dst.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(
                        f,
                        seed=seed,
                        pose=poses,
                        state=state,
                        action=np.asarray(commands).reshape(112, 93),
                        trial=i,
                        verified=True,
                        trace_sha=sha(out / "trajectories.npz"),
                    )
                dst.with_suffix(".partial").replace(dst)
                return seed, i
        return seed, "failed"
    finally:
        physics.model = native
        physics.mj = engine
        physics.CafePolicy = CafePolicy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", default=",".join(map(str, range(80))))
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for x in pool.map(gather, map(int, args.seeds.split(","))):
            print(*x, flush=True)
