"""Collect one fixed overhead approach per training seed without replaying any test start."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.audit import score
from scripts.cafe_teacher import observe
from worlds.cafe import physics

ROOT = Path(".cache/learning/high")


def gather(seed):
    assert 0 <= seed < 80
    folder = ROOT / "recordings" / str(seed)
    dest = ROOT / f"{seed:03d}.npz"
    if dest.exists():
        assert score(folder)["verified"]
        return seed, True
    poses, states, commands = [], [], []
    engine = physics.mj

    class Recorder:
        tick = 0

        def __getattr__(self, k):
            return getattr(engine, k)

        def mj_step(self, m, d):
            if self.tick % 30 == 0:
                poses.append(d.qpos.copy())
                states.append(observe(m, d))
            if self.tick % 10 == 0:
                commands.append(d.ctrl.copy())
            self.tick += 1
            engine.mj_step(m, d)

    if (folder / "results.json").exists():
        assert not score(folder)["verified"]
        return seed, False
    with patch.object(physics, "mj", Recorder()):
        verdict = physics.run(folder, seed, "heuristic")
    assert score(folder)["verified"] == verdict["verified"]
    if verdict["verified"]:
        assert len(poses) == 112 and len(commands) == 336
        with np.load(folder / "trajectories.npz") as tr:
            np.testing.assert_array_equal(tr["ctrl"], np.array(commands))
        np.savez_compressed(
            dest,
            pose=poses,
            state=states,
            action=np.array(commands).reshape(112, 93),
            seed=seed,
            verified=True,
            trace_sha=verdict["sha256"],
        )
    return seed, verdict["verified"]


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        for seed, ok in pool.map(gather, range(80)):
            print(seed, ok, flush=True)
