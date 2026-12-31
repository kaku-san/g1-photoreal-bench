"""Independent consistency checks on trajectories. Never modifies source recordings."""

from pathlib import Path
import json, csv
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation
from scene import model, W
from functools import lru_cache


@lru_cache(maxsize=2)
def ids(kind):
    m = model(kind)
    return [m.body(i).name for i in range(m.nbody)], m.geom_bodyid.copy()


def verify(path):
    info = json.loads((path / "results.json").read_text())
    names, body = ids(info["kind"])
    file = path / "trajectories.npz"
    with np.load(file, allow_pickle=False) as tr:
        t = tr["time"]
        pos = tr["xpos"]
        rot = tr["xquat"]
        assert np.allclose(np.diff(t), 1 / 60) and np.isclose(t[-1], info["clock_time"])
        assert np.isfinite(tr["qpos"]).all() and np.allclose(
            np.linalg.norm(rot, axis=-1), 1, atol=1e-6
        )
        assert np.max(np.ptp(pos[:, names.index("pelvis")], axis=0)) < 1e-10
        item = names.index("item")
        cups = pos[:, item]
        R = Rotation.from_quat(rot[:, item], scalar_first=True).as_matrix()
        local = np.einsum("fnj,fjk->fnk", pos[:, item + 1 :] - cups[:, None], R)
        assert local.shape[1] == info["beads"]
        outside = (
            (np.linalg.norm(local[:, :, :2], axis=-1) > 0.037)
            | (local[:, :, 2] < -0.005)
            | (local[:, :, 2] > 0.095)
        )
        assert outside[0].sum() == 0 and np.array_equal(
            np.maximum.accumulate(outside, axis=0).sum(axis=1), tr["spill"]
        )
        c = tr["contacts"]
        pairs = body[c[:, 1:3].astype(int)]
        other = np.where(pairs[:, 0] == item, pairs[:, 1], pairs[:, 0])
        force = (c[:, 9] > 1e-5) & (pairs == item).any(axis=1)

        def load(test):
            ok = force & np.isin(other, [j for j, n in enumerate(names) if test(n)])
            return np.bincount(c[ok, 0].astype(int), weights=c[ok, 9], minlength=len(t))

        hand = load(lambda n: n.startswith("right_hand") or n == W)
        dest = load(lambda n: n == "dest")
        stable = (
            tr["tilt"][-1] < 10 and np.all(dest[-20:] > 0) and np.all(hand[-20:] == 0)
        )
        opposing = (load(lambda n: "right_hand_thumb" in n) > 0) & (
            load(lambda n: "right_hand_index" in n or "right_hand_middle" in n) > 0
        )
        carried = np.any(opposing & (cups[:, 2] > 0.825))
        overlap = np.count_nonzero((hand > 0) & (dest > 0))
        if info["verified"]:
            assert (
                stable
                and carried
                and info["clean_transfer"]
                and not info["early_loss"]
                and not info["retouch"]
            ), path
        return dict(
            run=str(path),
            item=info["kind"],
            seed=info["seed"],
            moving=info["moving"],
            hz=info.get("hz", 600),
            frames=len(t),
            spill=info["beads_spilled"],
            clean=info["clean_transfer"],
            verified=info["verified"],
            loaded_overlap_frames=overlap,
            opposing_lift=bool(carried),
            final_stable=bool(stable),
            live_requested=info["live"],
            live_received=len(info["decisions"]),
            time_s=info["clock_time"],
            wall_s=round(info["wall_time"], 3),
            lag_ms=info["max_lateness_ms"],
            sha256=sha256(file.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    files = sorted(p for p in Path("runs").rglob("results.json") if not (p.parent / "meta.json").exists())
    if not files:
        for f in sorted(Path("examples").glob("*/results.json")):
            print(verify(f.parent))
        raise SystemExit(0)
    runs = [verify(p.parent) for p in files]
    target = "runs/audit.csv"
    with open(target, "w") as out:
        w = csv.DictWriter(out, list(runs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(runs)
    print(len(files), "verified files")
    for row in runs:
        if row["verified"] and not row["loaded_overlap_frames"]:
            print("No sampled overlap", row["run"])
