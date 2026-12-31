"""Verify batches in private storage and recover the exact pre-update wrist estimate."""

import hashlib
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path


def verify_raw(raw):
    import numpy as np

    with np.load(io.BytesIO(raw)) as npz:
        f = npz["telemetry"]
        # command() consumes the last completed filter state, then the servo
        # updates that state. The logger writes AFTER this update.
        v = np.median(f[1529:1667, :2], axis=0)
        mass = float(v.sum() / 9.81)
        imbalance = float((v[0] - v[1]) / max(1.0, v.sum()))
        request = float(np.clip(5 * (mass - 2.2) + 4 * abs(imbalance), -3, 6))
        assert abs(request - f[1668, 4]) < 1e-12
        return dict(estimate=mass, imbalance=imbalance, request=request)


def check_batch(path, items):
    with open(path, "rb") as f:
        assert {hashlib.file_digest(f, "sha256").hexdigest()} == {
            b["sha256"] for b in items.values()
        }
    out = {}
    with zipfile.ZipFile(path) as z:
        for seed, b in items.items():
            for row in b["runs"]:
                for filename, key in [
                    ("meta.json", "meta_sha256"),
                    ("trajectories.npz", "sha256"),
                ]:
                    raw = z.read(f"{seed}/{row['mode']}/{filename}")
                    assert hashlib.sha256(raw).hexdigest() == row[key]
                if row["mode"] == "probe":
                    out[seed] = verify_raw(raw)
                    out[seed]["sha256"] = row["sha256"]
    assert len(out) == len(items)
    return out


def worker():
    import huggingface_hub as h

    repo = os.environ["REPO"]
    prefix = os.environ["PREFIX"]
    rows = {}
    while len(rows) < 500:
        rev = h.dataset_info(repo).sha
        data = json.loads(
            Path(
                h.hf_hub_download(
                    repo, prefix + "/scores.json", repo_type="dataset", revision=rev
                )
            ).read_text()
        )
        batches = {}
        for s, b in data.items():
            if s not in rows:
                batches.setdefault(b["file"], {})[s] = b
        if not batches:
            time.sleep(15)
            continue
        for i, (name, items) in enumerate(batches.items()):
            for attempt in range(3):
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        p = h.hf_hub_download(
                            repo,
                            prefix + "/" + name,
                            repo_type="dataset",
                            revision=rev,
                            cache_dir=tmp,
                        )
                        records = check_batch(p, items)
                    rows.update(records)
                    if i % 5 == 0 or i == len(batches) - 1:
                        h.upload_file(
                            repo_id=repo,
                            repo_type="dataset",
                            path_in_repo=prefix + "/wrist.json",
                            path_or_fileobj=json.dumps(rows, allow_nan=False).encode(),
                        )
                        print("checked", len(rows), flush=True)
                    break
                except Exception as e:
                    print(type(e).__name__, flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(4)


def launch():
    import huggingface_hub as h

    repo = h.whoami()["name"] + "/g1-worldbench-runs"
    assert h.dataset_info(repo).private
    hw = next(m for m in h.list_jobs_hardware() if m.name == "cpu-upgrade")
    assert hw.unit_label == "minute" and hw.unit_cost_usd * 15 <= 0.008
    script = (
        "set -eu\npip install -q huggingface_hub==2.9.0 numpy\npython -u - <<'PYCODE'\n"
        + Path(__file__).read_text()
        + "\nPYCODE\n"
    )
    for first in (10000, 10500):
        prefix = f"mystery-9c1903be-{first}"
        record = Path(".cache") / (prefix + ".verify")
        if record.exists():
            continue
        assert h.file_exists(repo, prefix + "/scores.json", repo_type="dataset")
        job = h.run_job(
            image="python:3.12-slim-bookworm",
            command=["bash", "-c", script],
            secrets={"HF_TOKEN": h.get_token()},
            env=dict(
                REPO=repo,
                PREFIX=prefix,
                HF_HUB_DISABLE_PROGRESS_BARS="1",
                OPENBLAS_NUM_THREADS="1",
                HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
            ),
            flavor=hw.name,
            timeout="15m",
            name="audit-" + prefix,
            attempts=1,
        )
        record.write_text(job.id)
        print(job.id, flush=True)


if __name__ == "__main__":
    import sys

    if "--launch" in sys.argv:
        launch()
    elif "PREFIX" in os.environ and "REPO" in os.environ:
        worker()
