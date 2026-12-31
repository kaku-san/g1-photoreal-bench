"""Independent 20-pair follow-up. Same frozen law, no retuning after the pilot."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scripts.warehouse_discovery import ROOT, OUT, candidate, run, score, sha
from core.leaderboard import write


def pair(seed):
    paths = [ROOT / "repeat" / mode / str(seed) for mode in ("tactile", "load_grip")]
    for i, p in enumerate(paths):
        if not (p / "results.json").is_file():
            if i:
                candidate(p, seed)
            else:
                run(p, seed, "tactile")
    a, b = [json.loads((p / "meta.json").read_text()) for p in paths]
    assert (
        a["spec"] == b["spec"]
        and not a["known_dimensions"]
        and not b["known_dimensions"]
    )
    assert b["driver_sha256"] == sha("scripts/warehouse_discovery.py")
    left, right = map(score, paths)
    with (
        np.load(paths[0] / "trajectories.npz") as x,
        np.load(paths[1] / "trajectories.npz") as y,
    ):
        first = int(np.flatnonzero(y["grip_delta"] > 0)[0])
        for key in ("qpos", "qvel", "ctrl", "sensors"):
            assert np.array_equal(x[key][: first // 10], y[key][: first // 10])
    row = dict(
        seed=seed,
        first_delta_step=first,
        baseline=left["verified"],
        load_grip=right["verified"],
        baseline_gaps=left["unsupported_steps"],
        load_grip_gaps=right["unsupported_steps"],
        baseline_sha256=left["sha256"],
        load_grip_sha256=right["sha256"],
    )
    print(seed, row["baseline"], row["load_grip"], flush=True)
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        trials = list(pool.map(pair, range(300, 320)))
    write(OUT / "repeat.csv", trials)
    print(
        {
            k: sum(r[k] for r in trials)
            for k in ["baseline", "load_grip", "baseline_gaps", "load_grip_gaps"]
        }
    )
