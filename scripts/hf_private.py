"""Explicit, one-attempt private-dataset jobs following scripts/hf_batch.py."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

IMAGE = "pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime"
CACHE = Path(".cache/learning")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


BOOT = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if [ "$TASK" = cafe ]; then
 export START_TIME=$(date +%s)
 apt-get update -qq
 apt-get install -y -qq --no-install-recommends libgl1 libegl1 libglvnd0 libgles2 libglib2.0-0 libegl-mesa0 libgl1-mesa-dri ffmpeg >/dev/null
 pip install -q --disable-pip-version-check 'huggingface_hub==0.35.3' 'datasets==4.1.1' 'numpy>=2.1,<2.3' 'scipy>=1.14,<2' mujoco==3.3.2 opencv-python-headless==4.11.0.86 draccus==0.10.0 safetensors einops 'av==15.1.0' jsonlines 'accelerate>=1.10,<2' 'diffusers==0.35.2' 'deepdiff<9' 'gymnasium<2' termcolor imageio pyserial 'packaging<26'
 pip install -q --no-deps lerobot==0.4.4
 export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/10_nvidia.json
 echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' >/tmp/10_nvidia.json
 if ! python -c 'import mujoco as mj; gl=mj.GLContext(128,128); gl.make_current(); gl.free()'; then
  unset __EGL_VENDOR_LIBRARY_FILENAMES
 fi
 python -c 'import mujoco as mj;gl=mj.GLContext(128,128); gl.make_current();from OpenGL import GL;print("EGL renderer",GL.glGetString(GL.GL_RENDERER)); gl.free()'
else
 pip install -q --disable-pip-version-check 'huggingface_hub==2.9.0'
fi
mkdir -p /tmp/arena
cd /tmp/arena
python - <<'PYBOOT'
import hashlib,os,zipfile,huggingface_hub as h
assert h.dataset_info(os.environ['REPO']).private
p=h.hf_hub_download(os.environ['REPO'],os.environ['ARCHIVE'],repo_type='dataset')
with open(p,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==os.environ['DIGEST']
with zipfile.ZipFile(p) as z:z.extractall()
PYBOOT
python -u -m "scripts.$MODULE" --worker
"""


def private():
    import huggingface_hub as hf

    repo = os.environ["REPO"]
    assert hf.dataset_info(repo).private
    return repo


def upload(paths, stage):
    import huggingface_hub as hf

    repo = private()
    ops = [
        hf.CommitOperationAdd(
            path_in_repo=os.environ["PREFIX"] + "/" + str(k), path_or_fileobj=str(v)
        )
        for k, v in paths.items()
    ]
    hf.HfApi().create_commit(
        repo_id=repo, repo_type="dataset", operations=ops, commit_message=stage
    )


def submit(task, module, files, launch):
    import huggingface_hub as hf

    assert task in ("shock", "cafe")
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / f"{task}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, path in sorted(files.items()):
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            z.write(path, name)
    dg = digest(archive)
    print(task, len(files), archive.stat().st_size, dg, flush=True)
    if not launch:
        return
    marker = CACHE / f"{task}-job.json"
    if marker.exists():
        raise RuntimeError("Job already submitted. Check it before requesting a retry.")
    repo = hf.whoami()["name"] + "/g1-worldbench-" + task + "-private"
    hf.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    assert hf.dataset_info(repo).private
    remote = "sources/" + dg + ".zip"
    prefix = "runs/" + dg[:16]
    hf.upload_file(
        path_or_fileobj=archive, path_in_repo=remote, repo_id=repo, repo_type="dataset"
    )
    env = dict(
        REPO=repo,
        PREFIX=prefix,
        ARCHIVE=remote,
        DIGEST=dg,
        MODULE=module,
        TASK=task,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    assert hf.dataset_info(repo).private
    timeout = "15m" if task == "shock" else "60m"
    job = hf.run_job(
        image=IMAGE,
        command=["bash", "-c", BOOT],
        secrets={"HF_TOKEN": hf.get_token()},
        env=env,
        flavor="l4x1" if task == "shock" else "a10g-large",
        timeout=timeout,
        name="g1-worldbench-" + task,
        attempts=1,
    )
    marker.write_text(
        json.dumps(
            dict(repo=repo, id=job.id, prefix=prefix, sha256=dg, timeout=timeout),
            indent=2,
        )
    )
    print(job.id, job.url, flush=True)


def retrieve(task):
    import huggingface_hub as hf

    job = json.loads((CACHE / f"{task}-job.json").read_text())
    repo = job["repo"]
    assert hf.dataset_info(repo).private
    dest = CACHE / task
    for name in hf.list_repo_files(repo, repo_type="dataset"):
        if not name.startswith(job["prefix"] + "/"):
            continue
        out = dest / Path(name).relative_to(job["prefix"])
        if out.name.startswith("dataset-"):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copyfile(hf.hf_hub_download(repo, name, repo_type="dataset"), out)
    print(dest, flush=True)
