"""Replay a frozen fine-tune with exactly the existing arm policy and scoring loop."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from worlds.cross_load import neural, predictor, run_v2
from worlds.cross_load.audit import sha
from worlds.cross_load.scene import ROBOT, setup
from worlds.cross_load.seal_v2 import verify

DEST = Path(".cache/learning/carry")
ROUND = "shock-r2"


def refined(base, seed, mode, folder):
    metadata = json.loads(Path(f"results/refinement/{ROUND}.json").read_text())
    policy = []

    def bind(ctrl):
        policy.append(neural.Learned(ctrl))
        return policy[0]

    source = neural.identity()
    assert source["weights_sha256"] == metadata["parent"]
    source["weights_sha256"] = metadata["sha256"]
    with (
        patch.object(predictor, "ROOT", predictor.ROOT.with_name(ROUND)),
        patch.object(run_v2, "ResidualV2", bind),
        TemporaryDirectory(dir=folder) as tmp,
    ):
        assert sha(predictor.ROOT / "shock.npz") == source["weights_sha256"]
        row = run_v2.run(base, seed, mode, Path(tmp))
        dest = folder / row["trajectory"].replace("-v2.npz", f"-{ROUND}.npz")
        with np.load(Path(tmp) / row["trajectory"]) as data:
            np.savez_compressed(dest, **dict(data), predictions=policy[0].predictions)
    row.update(controller=ROUND, trajectory=dest.name, sha256=sha(dest), **source)
    return row


def main():
    verify()
    base = setup()
    with patch.object(predictor, "ROOT", predictor.ROOT.with_name(ROUND)):
        print("export parity", predictor.Predictor().verify(), flush=True)
    folder = DEST / ROUND
    folder.mkdir(exist_ok=True, parents=True)
    for start in [600, 900]:
        for seed in range(start, start + 10):
            for mode in ["rigid_load", "sliding_load"]:
                for arm in [ROUND] if start == 600 else [ROUND, "learned", "v2"]:
                    side = folder / f"{ROBOT}-{seed}-{mode}-{arm}.json"
                    if (
                        side.exists()
                        and sha(side.with_suffix(".npz"))
                        == json.loads(side.read_text())["sha256"]
                    ):
                        continue
                    fn = {ROUND: refined, "learned": neural.run_net, "v2": run_v2.run}[
                        arm
                    ]
                    row = fn(base, seed, mode, folder)
                    assert (
                        row["travel_mm"] <= 70.000001
                        and row["trajectory"] == side.with_suffix(".npz").name
                    )
                    side.write_text(json.dumps(row))
                    print(ROBOT, seed, mode, arm, int(row["pass_strict"]), flush=True)


if __name__ == "__main__":
    main()
