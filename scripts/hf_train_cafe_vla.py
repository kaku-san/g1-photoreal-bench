"""Private ACT adaptation. CPU data collection, CUDA fine-tuning and EGL evaluation."""

import argparse
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from scripts.hf_private import digest, private, retrieve, submit, upload

BASE = "lerobot/act_aloha_sim_transfer_cube_human"
REV = "27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"
CHUNK = 16
FRAMES = 112
TASK = "Lift the moving cup, slide the tray, seat the cup and release."
VIEWS = ["observation.images.head", "observation.images.right_wrist"]


def teacher_files():
    from core.audit import score
    from scripts.cafe_teacher import ROOT

    manifest = []
    files = {}
    for seed in range(80):
        p = ROOT / f"{seed:03}.npz"
        with np.load(p) as f:
            assert (
                f["seed"] == seed
                and f["state"].shape == (112, 43)
                and f["action"].shape == (112, 93)
            )
            trace = ROOT / "traces" / f"{seed:03}" / str(int(f["trial"]))
            verdict = score(trace)
            assert (
                verdict["verified"]
                and verdict["seed"] == seed
                and verdict["sha256"] == str(f["trace_sha"])
            )
            with np.load(trace / "trajectories.npz") as tr:
                np.testing.assert_array_equal(tr["ctrl"], f["action"].reshape(336, 31))
            trials = list(trace.parent.glob("*/results.json"))
            manifest.append(
                dict(
                    seed=seed,
                    attempts=len(trials),
                    recipe=json.loads((trace / "teacher.json").read_text()),
                    trial=int(f["trial"]),
                    sha256=digest(p),
                    trace=verdict["sha256"],
                )
            )
        files["demos/" + p.name] = p
    dst = Path(".cache/teacher-hashes.json")
    dst.write_text(json.dumps(manifest, indent=2))
    files["teacher-hashes.json"] = dst
    print(
        "Audited",
        len(manifest),
        "training starts",
        sum(r["attempts"] for r in manifest),
        "attempts",
        flush=True,
    )
    return files


def dataset(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        v: dict(
            dtype="image", shape=(128, 128, 3), names=["height", "width", "channels"]
        )
        for v in VIEWS
    }
    features.update(
        {
            "observation.state": dict(dtype="float32", shape=(43,), names=None),
            "action": dict(dtype="float32", shape=(93,), names=None),
            "source_seed": dict(dtype="int64", shape=(1,), names=None),
        }
    )
    return LeRobotDataset.create(
        repo_id="local/cafe_g1",
        fps=20,
        root=root,
        robot_type="unitree_g1",
        features=features,
        use_videos=False,
        image_writer_threads=2,
    )


def add_demo(ds, seed, im, s, a):
    assert 0 <= seed < 80
    for i in range(len(im)):
        ds.add_frame(
            {
                VIEWS[0]: im[i, 0],
                VIEWS[1]: im[i, 1],
                "observation.state": s[i].astype("f"),
                "action": a[i].astype("f"),
                "source_seed": np.array([seed], dtype=np.int64),
                "task": TASK,
            }
        )
    ds.save_episode()


def make_model():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACT

    inp = {v: PolicyFeature(FeatureType.VISUAL, (3, 128, 128)) for v in VIEWS}
    inp["observation.state"] = PolicyFeature(FeatureType.STATE, (44,))
    cfg = ACTConfig(
        input_features=inp,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (93,))},
        chunk_size=CHUNK,
        n_action_steps=1,
        pretrained_backbone_weights=None,
        use_vae=False,
        dropout=0.05,
        device="cuda",
        push_to_hub=False,
    )
    return ACT(cfg)


def pixels(x):
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def predict(net, ims, state):
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    return net({OBS_IMAGES: [pixels(ims[:, 0]), pixels(ims[:, 1])], OBS_STATE: state})[
        0
    ]


def worker():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import huggingface_hub as hf
    import mujoco as mj
    import torch
    from safetensors.torch import load_file, save_file

    from core.audit import score
    from core.record import dump
    from scripts.cafe_runtime import evaluate, render_demo

    t0 = time.monotonic() - (time.time() - float(os.environ["START_TIME"]))
    assert torch.cuda.is_available() and os.environ["MUJOCO_GL"] == "egl"
    torch.set_num_threads(1)
    torch.manual_seed(21)
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu = torch.cuda.get_device_name()
    print("GPU", gpu, "EGL", mj.__version__, flush=True)
    private()
    net = make_model()
    pre = hf.hf_hub_download(BASE, "model.safetensors", revision=REV)
    weights = load_file(pre)
    target = net.state_dict()
    copied = {
        k.removeprefix("model."): v
        for k, v in weights.items()
        if k.removeprefix("model.") in target
        and v.shape == target[k.removeprefix("model.")].shape
    }
    ncopy = sum(v.numel() for v in copied.values())
    print("pretrained", len(copied), ncopy, flush=True)
    assert ncopy > 15000000
    net.load_state_dict(copied, strict=False)
    del weights
    net.cuda()
    # The image backbone is fixed. Both camera views share its weights.
    net.backbone.requires_grad_(False)
    net.backbone.eval()
    Path("views").mkdir()
    manifest = json.loads(Path("teacher-hashes.json").read_text())
    assert [r["seed"] for r in manifest] == list(range(80))
    for r in manifest:
        assert digest("demos/%03d.npz" % r["seed"]) == r["sha256"]
    ds = dataset(Path("dataset"))
    S = []
    A = []
    I = []
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for seed in pool.map(render_demo, range(80)):
            im = np.load(f"views/{seed:03}.npy")
            with np.load(f"demos/{seed:03}.npz") as f:
                s, a = f["state"], f["action"]
            add_demo(ds, seed, im, s, a)
            S.append(s)
            A.append(a)
            I.append(torch.from_numpy(im).cuda())
            if seed % 5 == 0:
                print("converted", seed + 1, round(time.monotonic() - t0), flush=True)
    ds.finalize()
    assert ds.meta.total_episodes == 80 and ds.meta.total_frames == 8960
    # Keep the usable LeRobot directory tree at the private dataset root.
    datasets = {
        str(p.relative_to("dataset")): p
        for p in Path("dataset").rglob("*")
        if p.is_file() and p.relative_to("dataset").parts[0] in ("data", "meta")
    }
    assert (
        any(k.endswith(".parquet") for k in datasets) and "meta/info.json" in datasets
    )
    dump(Path("dataset-hashes.json"), {k: digest(p) for k, p in datasets.items()})
    hf.HfApi().create_commit(
        repo_id=private(),
        repo_type="dataset",
        operations=[
            hf.CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v))
            for k, v in datasets.items()
        ],
        commit_message="80 audited LeRobot training episodes at 20 Hz",
    )
    print("dataset published privately", round(time.monotonic() - t0), flush=True)
    x = torch.tensor(np.stack(S), device="cuda", dtype=torch.float32)
    a = torch.tensor(np.stack(A), device="cuda", dtype=torch.float32)
    im = torch.stack(I)
    del I
    sm = x.mean((0, 1))
    ss = x.std((0, 1)).clamp_min(0.02)
    am = a.mean((0, 1))
    ast = a.std((0, 1)).clamp_min(0.015)
    x = ((x - sm) / ss).clamp(-5, 5)
    a = (a - am) / ast
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00008, weight_decay=1e-4)
    net.train()
    net.backbone.eval()
    losses = []
    # Keep time for simulation even if converting images was unusually slow.
    limit = min(1600, max(200, 2100 - (time.monotonic() - t0)))
    t1 = time.monotonic()
    for step in range(8000):
        ep = torch.randint(80, (48,), device="cuda")
        j = torch.randint(112, (48,), device="cuda")
        obs = torch.cat([x[ep, j], (j[:, None] / 111.0 - 0.5) * 3], 1)
        idx = j[:, None] + torch.arange(CHUNK, device="cuda")
        y = a[ep[:, None], idx.clamp(max=111)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = predict(net, im[ep, j], obs)
            err = (out.float() - y).abs().mean(2)
            loss = (err * (idx < 112)).sum() / (idx < 112).sum() + 0.3 * err[
                :, 0
            ].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 250 == 0:
            losses.append([step, float(loss.detach())])
            print("ACT update", losses[-1], round(time.monotonic() - t0), flush=True)
            assert np.isfinite(losses[-1][1])
            if time.monotonic() - t1 > limit:
                break
    net.eval()
    save_file(
        {k: v.contiguous() for k, v in net.state_dict().items()}, "act.safetensors"
    )
    np.savez(
        "norms.npz",
        sm=sm.cpu().numpy(),
        ss=ss.cpu().numpy(),
        am=am.cpu().numpy(),
        ast=ast.cpu().numpy(),
    )
    info = dict(
        sha256=digest("act.safetensors"),
        normalization=digest("norms.npz"),
        source=BASE,
        revision=REV,
        pretrained_sha=digest(pre),
        archive_sha256=os.environ["DIGEST"],
        transferred=ncopy,
        steps=step + 1,
        loss=losses,
        gpu=gpu,
        episodes=80,
        train=[0, 79],
        eval=[100, 199],
        policy_hz=20,
        action_hz=60,
        physics_hz=600,
    )
    dump(Path("train.json"), info)
    upload(
        {
            n: n
            for n in [
                "act.safetensors",
                "norms.npz",
                "train.json",
                "dataset-hashes.json",
                "teacher-hashes.json",
            ]
        },
        "Frozen ACT before held-out evaluation",
    )
    print("checkpoint uploaded", round(time.monotonic() - t0), flush=True)
    # No demonstration or object state reaches the deployed controller.
    del x, a, im, opt

    @torch.no_grad()
    def act(images, state, k):
        imgs = torch.from_numpy(images).cuda().unsqueeze(0)
        z = ((torch.from_numpy(state).cuda() - sm) / ss).clamp(-5, 5)
        obs = torch.cat([z, z.new_tensor([(k / 111.0 - 0.5) * 3])])[None, :]
        output = predict(net, imgs, obs)[0, 0] * ast + am
        return output.cpu().numpy().reshape(3, 31)

    rows = []
    last = 0

    def archive():
        nonlocal last
        path = f"eval-{last + 100}-{len(rows) + 99}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for r in rows[last:]:
                for p in Path("held/%03d" % r["seed"]).iterdir():
                    z.write(p)
        last = len(rows)
        dump(Path("scores.json"), rows)
        upload(
            {"scores.json": "scores.json", path: path},
            f"Audited {last} held-out starts",
        )

    for seed in range(100, 200):
        if seed >= 130 and time.monotonic() - t0 > 2880:
            break
        verdict = evaluate(seed, act)
        assert score(Path(f"held/{seed:03}"))["verified"] == verdict["verified"]
        rows.append(verdict)
        print(
            "held",
            seed,
            verdict["verified"],
            verdict["final_stable"],
            round(time.monotonic() - t0),
            flush=True,
        )
        if len(rows) in (1, 5, 10, 20, 30) or len(rows) % 10 == 0:
            archive()
    if last != len(rows):
        archive()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.worker:
        worker()
    elif args.download:
        retrieve("cafe")
    else:
        files = teacher_files()
        for n in [
            "core/__init__.py",
            "core/record.py",
            "core/robot.py",
            "core/stress.py",
            "core/audit.py",
            "policies/__init__.py",
            "policies/heuristic_v2.py",
            "worlds/__init__.py",
            "worlds/cafe/__init__.py",
            "worlds/cafe/physics.py",
            "worlds/cafe/audit.py",
            "fixtures.py",
            "scripts/cafe_teacher.py",
            "scripts/cafe_runtime.py",
            "scripts/hf_train_cafe_vla.py",
            "scripts/hf_private.py",
            "upstream/g1.xml",
        ]:
            files[n] = n
        for p in Path("upstream/assets").iterdir():
            if p.suffix.lower() in (".obj", ".stl"):
                files[str(p)] = p
        submit("cafe", "hf_train_cafe_vla", files, args.launch)
