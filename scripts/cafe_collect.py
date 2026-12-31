"""Download immutable private checkpoints and evaluation shards. Never publish raw data."""

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

from scripts.hf_private import CACHE, digest


def sync():
    import huggingface_hub as hf

    j = json.loads((CACHE / "cafe-job.json").read_text())
    dest = CACHE / "cafe"
    dest.mkdir(exist_ok=True)
    repo = j["repo"]
    state = hf.inspect_job(job_id=j["id"]).status.stage
    info = hf.dataset_info(repo, files_metadata=True)
    assert info.private
    files = [f for f in info.siblings if f.rfilename.startswith(j["prefix"] + "/")]
    for f in sorted(
        files,
        key=lambda f: (
            not f.rfilename.endswith(".json"),
            f.rfilename.endswith(".safetensors"),
            f.rfilename,
        ),
    ):
        name = Path(f.rfilename).name
        out = dest / name
        if out.exists() and name != "scores.json" and out.stat().st_size == f.size:
            continue
        path = hf.hf_hub_download(
            repo, f.rfilename, repo_type="dataset", revision=info.sha
        )
        tmp = out.with_suffix(out.suffix + ".download")
        shutil.copyfile(path, tmp)
        assert tmp.stat().st_size == f.size
        if f.lfs:
            assert f.lfs.sha256 == digest(tmp)
        tmp.replace(out)
        print("saved", name, flush=True)
    for z in sorted(dest.glob("eval-*.zip")):
        flag = z.with_suffix(".checked")
        if flag.exists():
            continue
        with zipfile.ZipFile(z) as arc:
            for n in arc.namelist():
                p = Path(n)
                assert (
                    len(p.parts) == 3
                    and p.parts[0] == "held"
                    and 100 <= int(p.parts[1]) < 200
                )
                assert p.name in [
                    "audit.csv",
                    "state.npy",
                    "results.json",
                    "trajectories.npz",
                    "meta.json",
                ]
                arc.extract(n, dest)
        flag.write_text(digest(z))
    print("stage", state, "shards", len(list(dest.glob("eval*.zip"))), flush=True)
    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    for i in range(66):
        state = sync()
        if not args.wait or state not in ("RUNNING", "SCHEDULING", "QUEUED", "PENDING"):
            if state == "COMPLETED":
                sync()
            break
        time.sleep(55)
