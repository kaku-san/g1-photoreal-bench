"""Versioned continuation of private jobs. No charge unless --launch is specified."""

import argparse
import json
import re
import shutil
import zipfile
from decimal import Decimal
from pathlib import Path

from scripts.hf_private import BOOT, CACHE, IMAGE, digest


def run(args):
    import huggingface_hub as hf

    api = hf.HfApi()
    name = args.name
    assert re.fullmatch("(shock|cafe)-r[2-9][0-9]*", name)
    task = name.split("-")[0]
    dest = CACHE / name
    dest.mkdir(exist_ok=True)
    marker = dest / "job.json"
    parent = json.loads((CACHE / (task + "-job.json")).read_text())
    repo = parent["repo"]
    assert api.dataset_info(repo).private
    if args.download:
        job = json.loads(marker.read_text())
        assert repo == job["repo"]
        info = api.dataset_info(repo, files_metadata=True)
        assert info.private
        for f in info.siblings:
            if not f.rfilename.startswith(job["prefix"] + "/"):
                continue
            rel = Path(f.rfilename).relative_to(job["prefix"])
            assert len(rel.parts) == 1 and ".." not in rel.parts
            out = dest / rel
            if out.is_file() and f.lfs and digest(out) == f.lfs.sha256:
                continue
            src = hf.hf_hub_download(
                repo, f.rfilename, repo_type="dataset", revision=info.sha
            )
            if f.lfs:
                assert digest(src) == f.lfs.sha256
            shutil.copyfile(src, out)
        print(api.inspect_job(job_id=job["id"]).status.stage, info.sha)
        return
    if marker.exists():
        raise RuntimeError("Already submitted")
    base = CACHE / (task + ".zip")
    assert digest(base) == parent["sha256"]
    module = "refine_" + task
    arc = dest / "input.zip"
    with (
        zipfile.ZipFile(base) as src,
        zipfile.ZipFile(arc, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z,
    ):
        for n in src.namelist():
            if task == "shock" and n != "scripts/hf_private.py":
                z.writestr(n, src.read(n))
        for path in ["scripts/hf_private.py", f"scripts/{module}.py", *args.extra]:
            assert re.fullmatch("scripts/[a-z0-9_]+[.]py", path)
            z.write(path)
        weight = "shock.npz" if task == "shock" else "act.safetensors"
        assert (
            digest(CACHE / task / weight)
            == json.loads((CACHE / task / "train.json").read_text())["sha256"]
        )
        for n in [weight, "train.json"] + (["norms.npz"] if task == "cafe" else []):
            if task == "shock" or n != "act.safetensors":
                z.write(CACHE / task / n, "prior/" + n)
        if task == "cafe":
            z.write("policies/vision_pose.py")
            z.write(CACHE / task / "dataset-hashes.json", "prior/dataset-hashes.json")
            z.writestr(
                "parent.json",
                json.dumps(dict(archive=parent["sha256"], prefix=parent["prefix"])),
            )
        z.writestr(
            "plan.json",
            json.dumps(dict(name=name, minutes=args.minutes, variant=args.variant)),
        )
    dg = digest(arc)
    prefix = "runs/" + name + "-" + dg[:16]
    print("Input", name, dg, arc.stat().st_size, flush=True)
    if not args.launch:
        return
    assert 3 <= args.minutes <= 60
    hw = next(x for x in api.list_jobs_hardware() if x.name == args.gpu)
    assert hw.unit_label == "minute" and hw.unit_cost_micro_usd > 0
    price = Decimal(hw.unit_cost_micro_usd) / 1000000
    remote = "sources/" + dg + ".zip"
    assert api.dataset_info(repo).private
    api.upload_file(
        path_or_fileobj=arc, path_in_repo=remote, repo_id=repo, repo_type="dataset"
    )
    env = dict(
        REPO=repo,
        TASK=task,
        PREFIX=prefix,
        ARCHIVE=remote,
        DIGEST=dg,
        MODULE=module,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    if not __debug__:
        raise RuntimeError("No optimized execution")
    assert api.dataset_info(repo).private
    credit = api.get_credits()
    assert credit.billing_mode == "prepaid"
    available = Decimal(str(credit.balance_usd))
    assert (
        available <= Decimal(str(args.ceiling))
        and price * (args.minutes + 1) <= available
    ), (available, price)
    assert not any(
        j.status.stage in ("SCHEDULING", "RUNNING", "QUEUED", "PENDING")
        for j in api.list_jobs()
    )
    with (dest / "submission.lock").open("x") as f:
        f.write(dg)
    job = hf.run_job(
        image=IMAGE,
        command=["bash", "-c", BOOT],
        env=env,
        secrets={"HF_TOKEN": hf.get_token()},
        flavor=args.gpu,
        timeout=f"{args.minutes}m",
        name="g1-worldbench-" + name,
        attempts=1,
    )
    record = dict(
        id=job.id,
        repo=repo,
        prefix=prefix,
        sha256=dg,
        before=str(available),
        price_per_minute=str(price),
        minutes=args.minutes,
        gpu=args.gpu,
    )
    marker.write_text(json.dumps(record, indent=2))
    print(job.url, record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--minutes", type=int, default=8)
    ap.add_argument("--ceiling", type=str, default="2.083474")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--gpu", choices=["l4x1", "a10g-large"], default="l4x1")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--download", action="store_true")
    run(ap.parse_args())
