"""Launch a private, time-bounded Hugging Face Job. Explicit --launch required."""
from pathlib import Path
import argparse,hashlib,zipfile,os
import huggingface_hub as hf

entry="""set -eu
apt-get update -qq
apt-get install -y -qq --no-install-recommends libgl1 libegl1 libglvnd0 libgles2 libosmesa6 libglib2.0-0 >/dev/null
pip install -q --disable-pip-version-check huggingface_hub==2.9.0 mujoco==3.3.2 'numpy>=2.1,<3' 'scipy>=1.14,<2' opencv-python-headless
mkdir -p /tmp/arena
cd /tmp/arena
python - <<'PYBOOT'
import os,zipfile,hashlib,huggingface_hub as hf
p=hf.hf_hub_download(os.environ['REPO'],os.environ['ARCHIVE'],repo_type='dataset')
assert hashlib.sha256(open(p,'rb').read()).hexdigest()==os.environ['DIGEST']
with zipfile.ZipFile(p) as z:z.extractall()
PYBOOT
if [ "$MUJOCO_GL" = egl ]; then
 export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/10_nvidia.json
 echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /tmp/10_nvidia.json
 if ! python -c 'import mujoco as m;c=m.GLContext(640,360);c.make_current();c.free()'; then export MUJOCO_GL=osmesa; fi
fi
echo backend "$MUJOCO_GL"
python -u -m scripts.stress_worker
"""
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--prefix',required=True)
    parser.add_argument('--seeds',default=','.join(map(str,range(100,200))))
    parser.add_argument('--heuristic',action='store_true')
    a=parser.parse_args()
    repo=hf.whoami()['name']+'/g1-worldbench-runs'
    archive=Path('.cache')/(a.prefix+'.zip')
    paths=['core/__init__.py','core/record.py','core/robot.py','core/vision.py','core/stress.py','core/audit.py','policies/__init__.py','policies/vision_pose.py','policies/heuristic_v2.py','worlds/__init__.py','worlds/cafe/__init__.py','worlds/cafe/physics.py','worlds/cafe/audit.py','fixtures.py','scripts/stress_worker.py','upstream/g1.xml']
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in paths:z.write(p)
        for p in sorted(Path('upstream/assets').iterdir()):
            if p.suffix.lower() in ('.obj','.stl'):z.write(p)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if not a.launch:return
    hf.create_repo(repo,repo_type='dataset',private=True,exist_ok=True)
    assert hf.dataset_info(repo).private
    remote='sources/'+digest+'.zip'
    hf.upload_file(path_or_fileobj=archive,path_in_repo=remote,repo_id=repo,repo_type='dataset')
    env=dict(REPO=repo,PREFIX=a.prefix,SEEDS=a.seeds,ARCHIVE=remote,DIGEST=digest,
        MUJOCO_GL='osmesa' if a.heuristic else 'egl',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='1',
        CONDITIONS='heuristic' if a.heuristic else 'oracle vision')
    job=hf.run_job(image='python:3.12-slim-bookworm',command=['bash','-c',entry],secrets={'HF_TOKEN':hf.get_token()},
        env=env,flavor='cpu-upgrade' if a.heuristic else 'l4x1',timeout='45m' if a.heuristic else '65m',
        name='g1-worldbench-'+a.prefix,attempts=1)
    print(job.id,job.url,flush=True)
if __name__=='__main__':main()
