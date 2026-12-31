"""Close development before reading any held-out result with the second controller."""

import json
from .freeze import HERE, BASE, UP, OUT, check
from .audit import sha, identity

SEAL = OUT / "v2" / "freeze.json"
ROBOTS = ("booster_k1", "unitree_g1", "unitree_h1_2", "booster_t1")


def stamp():
    code = identity(UP / "controller", HERE / "residual_v2.py")
    assert code["source_bytes"] <= 93788 + 8000
    return dict(
        v2=code,
        sha256={
            str(p.relative_to(BASE)): sha(p)
            for p in [
                HERE / "residual_v2.py",
                HERE / "run_v2.py",
                HERE / "stop.py",
                HERE / "seal_v2.py",
                HERE / "sweep_v2.py",
                OUT / "freeze.json",
                OUT / "paired.csv",
                OUT / "stops/paired.csv",
            ]
        },
        development=list(ROBOTS[:3]),
        untuned=ROBOTS[-1],
        pilot_seeds=list(range(6)),
        old_panel="300–309, 4 robots, 2 load types. v0 and v1 reused from 83185b5.",
        fresh_panel="600–609, 4 robots, 2 load types plus empty. All arms use the same initial states and seeds.",
        decision="Pilot C retained for upright performance and strict passes on development starts. No changes after sealing.",
    )


def verify():
    if json.loads(SEAL.read_text()) != stamp():
        raise RuntimeError("V2 seal mismatch")


if __name__ == "__main__":
    check()
    SEAL.parent.mkdir(exist_ok=True, parents=True)
    with SEAL.open("x") as f:
        json.dump(stamp(), f, indent=2)
