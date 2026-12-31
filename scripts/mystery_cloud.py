"""Private HF CPU execution. Dry-run by default. One invocation per shard."""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

import huggingface_hub as hf

from scripts.hf_batch import entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--part", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    paths = [
        "core/__init__.py",
        "core/record.py",
        "core/robot.py",
        "core/audit.py",
        "policies/__init__.py",
        "policies/wbc_balance.py",
        "worlds/__init__.py",
        "worlds/warehouse/__init__.py",
        "worlds/warehouse/physics.py",
        "worlds/warehouse/stage.py",
        "worlds/warehouse/audit.py",
        "scripts/__init__.py",
        "scripts/stress_worker.py",
        "scripts/mystery_worker.py",
    ]
    paths += [
        "worlds/mystery/" + f + ".py"
        for f in ("__init__", "scene", "control", "run", "audit")
    ]
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if args.launch:
        for p in paths + [
            "scripts/hf_batch.py",
            "scripts/mystery_cloud.py",
            "results/mystery/PROTOCOL.md",
        ]:
            assert Path(p).read_bytes() == subprocess.check_output(
                ["git", "show", rev + ":" + p]
            )
    paths.append("upstream/g1.xml")
    paths.extend(
        p.as_posix()
        for p in sorted(Path("upstream/assets").iterdir())
        if p.suffix.lower() in (".obj", ".stl")
    )
    archive = Path(".cache/mystery.zip")
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths:
            z.write(p)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(rev, digest, flush=True)
    if not args.launch:
        return
    base = 10000 + args.part * 500
    prefix = f"mystery-{rev[:8]}-{base}"
    repo = hf.whoami()["name"] + "/g1-worldbench-runs"
    record = Path(".cache") / (prefix + ".job")
    assert not record.exists()
    assert hf.dataset_info(repo).private
    assert not hf.file_exists(repo, prefix + "/scores.json", repo_type="dataset")
    hardware = next(x for x in hf.list_jobs_hardware() if x.name == "cpu-performance")
    assert hardware.unit_label == "minute" and hardware.unit_cost_usd * 29 <= 0.95
    remote = "sources/" + digest + ".zip"
    if not hf.file_exists(repo, remote, repo_type="dataset"):
        hf.upload_file(
            path_or_fileobj=archive,
            path_in_repo=remote,
            repo_id=repo,
            repo_type="dataset",
        )
    env = dict(
        REPO=repo,
        PREFIX=prefix,
        SEEDS=",".join(map(str, range(base, base + 500))),
        REV=rev,
        ARCHIVE=remote,
        DIGEST=digest,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    script = (
        entry.split('if [ "$MUJOCO_GL"')[0].replace(" opencv-python-headless", "")
        + "python -u -m scripts.mystery_worker"
    )
    job = hf.run_job(
        image="python:3.12-slim-bookworm",
        command=["bash", "-c", script],
        secrets={"HF_TOKEN": hf.get_token()},
        env=env,
        flavor=hardware.name,
        timeout="29m",
        name="g1-" + prefix,
        attempts=1,
    )
    record.write_text(job.id)
    print(job.id, job.url, flush=True)


if __name__ == "__main__":
    main()
