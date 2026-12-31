"""Regenerate the original café arm commands without loading a world or any object state."""

from pathlib import Path
from zipfile import ZipFile
import json, hashlib, sys
import cv2
import numpy as np
from policies.vision_pose import Tracker, ring
from policies.heuristic_v2 import CafePolicy


def generate(folder):
    tracker = Tracker()
    control = CafePolicy(reactive=False)
    control.act({}, 0.0)
    poses = []
    with ZipFile(folder / "observations.zip") as archive:
        for line in (folder / "observations.jsonl").read_text().splitlines():
            row = json.loads(line)
            step = row["step"]
            assert step == 10 * len(poses)

            def read(channel):
                blob = archive.read(f"{step:05}/{channel}.png")
                assert hashlib.sha256(blob).hexdigest() == row["sha256"][channel]
                return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)

            point = ring(
                read("head")[:, :, ::-1],
                read("depth") * 1.0e-4,
                tuple(map(np.array, row["camera"])),
                row["fovy"],
            )
            for k in range(step, step + 30, 10):
                t = k / 600
                poses.append(
                    control.act(
                        {"rim": tracker.update(t, point if k == step else None)}, t
                    )
                )
    return np.asarray(poses)


def verify(folder):
    # Nothing from the NPZ file reaches the controller, including the comparison commands.
    regenerated = generate(folder)
    with np.load(folder / "trajectories.npz") as recording:
        controls = recording["ctrl"]
        assert regenerated.shape == controls.shape
        err = float(np.max(abs(regenerated - controls)))
        assert err < 1e-6, err
        print(folder, len(controls), "control samples, maximum absolute error", err)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["showcase/cafe", "showcase/canister-contact"]:
        verify(Path(name))
