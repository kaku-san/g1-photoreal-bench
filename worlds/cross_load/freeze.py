"""Seal development before opening the one-robot holdout."""

import json
import subprocess
from pathlib import Path

from .audit import identity, sha

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "results/cross_load"
UP = BASE / ".cache/cbwbt_blog/code_cross"
HERE = Path(__file__).resolve().parent


def stamp():
    sources = [
        *map(
            lambda name: HERE / name, ["scene.py", "audit.py", "run.py", "residual.py"]
        ),
        BASE / "scripts/cross_compile.py",
        BASE / "scripts/cross_sweep.sh",
        OUT / "baseline.csv",
    ]
    return {
        "cbwbt": subprocess.check_output(
            ["git", "-C", UP, "rev-parse", "HEAD"], text=True
        ).strip(),
        "gmr": subprocess.check_output(
            ["git", "-C", BASE / ".cache/cross-gmr", "rev-parse", "HEAD"], text=True
        ).strip(),
        "stock": identity(UP / "controller"),
        "residual": identity(UP / "controller", HERE / "residual.py"),
        "sha256": {str(p.relative_to(BASE)): sha(p) for p in sources},
        "dev": ["booster_k1", "unitree_g1", "unitree_h1_2"],
        "unseen_for_loaded_trials": "booster_t1",
        "development_seeds": list(range(10)),
        "evaluation_seeds": list(range(300, 310)),
        "protocol": "Three dev robots with rigid and sliding loads. T1 adds empty. Stock and residual on each. No retuning.",
        "strict": "Complete all 1280 ticks, upright, squat, swing, support shift, final double support, yaw within 15 deg of 90. Loaded also requires uninterrupted opposing support, no other body contact, no drop and <=25 deg tilt.",
    }


def check():
    expected = json.loads((OUT / "freeze.json").read_text())
    if stamp() != expected:
        raise RuntimeError("Source or baseline differs from frozen manifest")
    print("Verified frozen experiment", expected["residual"])


if __name__ == "__main__":
    with (OUT / "freeze.json").open("x") as f:
        json.dump(stamp(), f, indent=2)
