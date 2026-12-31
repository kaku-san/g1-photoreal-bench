"""Trial identification, time and translation only. Never change simulated poses."""

from pathlib import Path

CACHE = Path(".cache/cross-bounded")
SHOTS = {
    "lineup": [
        ("booster_k1", 300, "residual", -1.54),
        ("unitree_g1", 300, "residual", -0.53),
        ("booster_t1", 300, "residual", 0.49),
        ("unitree_h1_2", 300, "residual", 1.48),
    ],
    "compare": [
        ("unitree_h1_2", 306, "stock", -1.11),
        ("unitree_h1_2", 306, "residual", 1.11),
    ],
}
STILLS = {"lineup": 77, "compare": 88}


def trace(spec):
    r, seed, arm, _ = spec
    return CACHE / f"{r}-{seed}-sliding_load-{arm}.npz"
