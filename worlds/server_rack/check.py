"""Exercise offline rejection paths by modifying copies of one good trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from core.audit import score

from .audit import audit_trial


def check(folder):
    if not score(folder)["verified"]:
        raise ValueError("The reference must be verified before running these checks.")
    meta = json.loads((folder / "meta.json").read_text())
    with np.load(folder / "trajectories.npz", allow_pickle=False) as data:
        original = {
            k: data[k]
            for k in (
                "watch_xpos",
                "watch_xquat",
                "watch_wrench",
                "contacts",
                "qfrc_applied",
            )
        }

    def reject(reason, **changes):
        result = audit_trial(original | changes, meta)
        if result["verified"] or reason not in result["errors"]:
            raise AssertionError(f"Missed {reason}: {result}")
        print("rejected", reason)

    idx = meta["watch"].index("plug")
    f = original["watch_wrench"].copy()
    pull = np.flatnonzero(f[:, idx, 0] < 0)
    tick = pull[50]
    f[tick, idx] = 0
    reject("pull", watch_wrench=f)
    pos = original["watch_xpos"].copy()
    pos[tick, idx, 0] -= 0.012
    reject("depth", watch_xpos=pos)
    angle = original["watch_xquat"].copy()
    angle[tick, idx] = [np.cos(0.05), 0, np.sin(0.05), 0]
    reject("angle", watch_xquat=angle)
    c = original["contacts"]
    reject("unsupported", contacts=c[c[:, 0] != tick])
    gi = c[:, 1:3].astype(int)
    names = np.asarray(meta["body_names"])[np.asarray(meta["geom_bodyid"])[gi]]
    latch = np.isin(names, ["latch_-1", "latch_1"]).any(1)
    reject("no_latch_load", contacts=c[~latch])
    over = c.copy()
    over[np.flatnonzero(latch)[0], 9] = 36.0
    reject("force", contacts=over)
    appended = np.zeros((1, c.shape[1]))
    appended[0, 0] = tick
    appended[0, 1] = meta["geom_names"].index("pull_flange")
    appended[0, 2] = next(
        k for k, name in enumerate(meta["geom_names"]) if name.startswith("die_")
    )
    reject("collision", contacts=np.vstack((c, appended)))
    hand = np.char.startswith(names, "right_hand").any(1)
    appended[0] = c[np.flatnonzero(hand)[0]]
    appended[0, 0] = tick
    reject("hand_support", contacts=np.vstack((c, appended)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
