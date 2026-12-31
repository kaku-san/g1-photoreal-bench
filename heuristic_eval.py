"""Run the development or held-out split, keeping every trajectory locally."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import hashlib
from heuristic import controller
from record import run
from scene import model

ROOT = Path(__file__).resolve().parent
FILES = ["record.py", "policy.py", "scene.py", "fixtures.py", "skills.json"]


def source_hash():
    return hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in FILES)).hexdigest()


# Compute once, when the worker imports the simulator.
LOADED_HASH = source_hash()


def trial(args):
    name, seed = args
    settings = controller(name)
    path = ROOT / "runs" / "heuristic" / name / f"{seed:02d}"
    meta = path / "metadata.json"
    spec = dict(
        variant=name,
        seed=seed,
        moving=seed % 2 == 0,
        config=settings,
        simulator_sha256=LOADED_HASH,
    )
    if (path / "results.json").exists():
        if not meta.exists() or json.loads(meta.read_text()) != spec:
            raise ValueError(
                f"{path} differs from this version, retain old run elsewhere"
            )
        return
    run(path, seed=seed, moving=spec["moving"], cfg=settings)
    meta.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "held"])
    parser.add_argument("variants", nargs="+")
    opts = parser.parse_args()
    seeds = range(1, 9) if opts.split == "dev" else range(9, 13)
    if opts.split == "held":
        selection = ROOT / "heuristic-results" / "selection.json"
        if not selection.exists():
            parser.error("Run heuristic_report.py on development runs first.")
        if set(opts.variants) != {
            "original",
            json.loads(selection.read_text())["winner"],
        }:
            parser.error(
                "Evaluate only original and the frozen winner on held-out positions."
            )
    # Build the shared mesh cache before workers start.
    model("coffee")
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(trial, [(v, s) for v in opts.variants for s in seeds]))
