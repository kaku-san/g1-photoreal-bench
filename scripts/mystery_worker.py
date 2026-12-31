"""Run sealed seed blocks. Upload an archive and its cumulative index atomically."""

import json
import multiprocessing as mp
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

from core.record import sha, encode
from scripts.stress_worker import upload
from worlds.mystery.run import ROOT, block
from worlds.mystery.scene import MODES


def archive(groups, rows):
    name = f"batch-{len(rows):04d}.zip"
    with zipfile.ZipFile(name, "w", allowZip64=True) as z:
        for group in groups:
            for path in sorted((ROOT / "test" / str(group[0]["seed"])).rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(ROOT / "test"))
    digest = sha(name)
    for group in groups:
        rows[str(group[0]["seed"])] = dict(
            runs=json.loads(json.dumps(group, default=encode, allow_nan=False)),
            file=name,
            sha256=digest,
            source=os.environ["DIGEST"],
            commit=os.environ["REV"],
        )
    upload([name], rows)


if __name__ == "__main__":
    start = time.monotonic()
    seeds = list(map(int, os.environ["SEEDS"].split(",")))
    rows = {}
    pending = []
    with ProcessPoolExecutor(
        int(os.getenv("WORKERS", "30")), mp_context=mp.get_context("spawn")
    ) as pool:
        jobs = [pool.submit(block, (i, "test", MODES)) for i in seeds]
        for job in as_completed(jobs):
            pending.append(job.result())
            if len(pending) >= 16 or not rows or len(rows) + len(pending) == len(seeds):
                archive(pending, rows)
                pending.clear()
                print("seconds", round(time.monotonic() - start), flush=True)
