"""Fine-tune ACT as a residual on camera-aligned imitation. Train only with the private 0–79 set."""

import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from scripts.hf_private import digest, private, upload


def read(f):
    return json.loads(Path(f).read_text())


def acquire():
    import huggingface_hub as h

    repo = private()
    prior = read("prior/train.json")
    parent = read("parent.json")

    def get(name, hash_):
        f = h.hf_hub_download(repo, name, repo_type="dataset")
        assert digest(f) == hash_
        return f

    assert prior["archive_sha256"] == parent["archive"]
    arc = get("sources/" + parent["archive"] + ".zip", parent["archive"])
    with zipfile.ZipFile(arc) as a:
        for f in a.namelist():
            assert not Path(f).is_absolute() and ".." not in Path(f).parts
            if f != "scripts/hf_private.py":
                a.extract(f)
    return get(parent["prefix"] + "/act.safetensors", prior["sha256"]), get


def basis(xy):
    # Coordinates scaled relative to the center of the camera workspace.
    u, v = ((xy - np.array([0.372, -0.248])) / 0.07).T
    return np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], -1)


def load(get, variant):
    import cv2
    import pyarrow.parquet as pq

    if variant in ("overhead", "smooth"):
        from scripts.refine_overhead import load_high

        return fit_map(*load_high())
    from scripts.hf_train_cafe_vla import VIEWS
    from worlds.cafe.physics import model

    cv2.setNumThreads(1)
    im = np.empty((80, 112, 2, 128, 128, 3), np.uint8)
    seen = np.zeros((80, 112), bool)
    for filename, h in sorted(read("prior/dataset-hashes.json").items()):
        if not filename.startswith("data/"):
            continue
        pf = pq.ParquetFile(get(filename, h))
        for batch in pf.iter_batches(
            columns=["episode_index", "frame_index", *VIEWS], batch_size=100
        ):
            for r in batch.to_pylist():
                e, k = r["episode_index"], r["frame_index"]
                assert 0 <= e < 80 and 0 <= k < 112 and not seen[e, k]
                for i, v in enumerate(VIEWS):
                    buf = r[v]["bytes"]
                    im[e, k, i] = cv2.imdecode(np.frombuffer(buf, np.uint8), 1)[
                        :, :, ::-1
                    ]
                seen[e, k] = True
    assert seen.all()
    states, actions, positions, accept = [], [], [], []
    manifest = read("teacher-hashes.json")
    assert [r["seed"] for r in manifest] == list(range(80))
    # Cup is the free body just before the 28 beans in all layouts.
    for e, row in enumerate(manifest):
        path = f"demos/{e:03}.npz"
        assert digest(path) == row["sha256"]
        with np.load(path) as d:
            assert int(d["seed"]) == e and bool(d["verified"])
            actions.append(d["action"])
            states.append(d["state"])
            xy = d["pose"][:, -29 * 7 : -29 * 7 + 2].copy()
            if e == 0:
                m = model(e)
                assert m.jnt_qposadr[m.body("item").jntadr[0]] == m.nq - 29 * 7
            # No cup measurement after the pre-lift alignment.
            xy[29:] = xy[28]
            positions.append(xy)
            if (variant == "high" and row["trial"] == 1) or (
                variant != "high" and row["trial"] == 0
            ):
                accept.append(e)
    x, a, xy = map(np.stack, (states, actions, positions))
    return fit_map(im, x, a, xy, accept)


def fit_map(im, x, a, xy, accept):
    import torch

    # One approach family avoids averaging incompatible wrist paths. No scripted IK targets.
    design = np.array([basis(xy[:, t]) for t in range(112)])
    coeff = []
    for t, b in enumerate(design):
        f = b[accept]
        coeff.append(
            np.linalg.solve(f.T @ f + np.eye(f.shape[1]) * 0.002, f.T @ a[accept, t])
        )
    coeff = np.stack(coeff)
    mean = np.einsum("teb,tbj->etj", design, coeff)
    delta = a - mean
    scale = delta[accept].std(axis=0).clip(0.001, 0.06)
    print(
        "Private examples",
        len(accept),
        "trajectory fit error",
        np.abs(delta[accept]).mean(),
        flush=True,
    )
    np.savez("geometry.npz", coeff=coeff, scale=scale, accept=accept)
    return tuple(
        torch.tensor(
            d[accept], device="cuda", dtype=torch.uint8 if d is im else torch.float32
        )
        for d in (im, x, delta / scale)
    )


def train(ckpt, get, variant):
    import torch
    from safetensors.torch import load_file, save_file

    from scripts.hf_train_cafe_vla import CHUNK, make_model, predict

    assert torch.cuda.is_available()
    torch.manual_seed(31)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = make_model()
    net.load_state_dict(load_file(ckpt))
    net.cuda().train()
    net.backbone.requires_grad_(False)
    net.backbone.eval()
    im, x, y = load(get, variant)
    prior = read("prior/train.json")
    assert digest("prior/norms.npz") == prior["normalization"]
    with np.load("prior/norms.npz") as z:
        sm, ss = [torch.tensor(z[n], device="cuda") for n in ["sm", "ss"]]
    x = ((x - sm) / ss).clamp(-5, 5)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=4e-5)
    history = []
    for step in range(1, 4001):
        ep = torch.randint(len(x), (40,), device="cuda")
        t = torch.randint(112, (40,), device="cuda")
        obs = torch.cat(
            [
                x[ep, t] + 0.04 * torch.randn_like(x[ep, t]),
                (t[:, None] / 111 - 0.5) * 3,
            ],
            1,
        )
        ix = t[:, None] + torch.arange(CHUNK, device="cuda")
        target = y[ep[:, None], ix.clamp_max(111)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predict(net, im[ep, t], obs)
            err = (pred.float() - target).abs().mean(-1)
            loss = (err * (ix < 112)).sum() / (ix < 112).sum() + 0.8 * err[:, 0].mean()
            if variant == "smooth":
                # Match changes in the normalized expert correction. Exclude padded ticks.
                diff = (pred.float() - target).diff(dim=1).abs().mean(-1)
                valid = ix[:, 1:] < 112
                loss = loss + 0.5 * (diff * valid).sum() / valid.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 500 == 0:
            history.append([step, float(loss.detach())])
            print("Update", history[-1], flush=True)
            assert np.isfinite(history[-1][1])
    net.eval()
    save_file(
        {k: v.contiguous() for k, v in net.state_dict().items()}, "act.safetensors"
    )
    meta = dict(
        seeds=np.load("geometry.npz")["accept"].tolist(),
        parent=prior["sha256"],
        weights=digest("act.safetensors"),
        geometry=digest("geometry.npz"),
        steps=step,
        loss=history,
        archive=os.environ["DIGEST"],
        variant=variant,
    )
    Path("fit.json").write_text(json.dumps(meta, indent=2))
    upload(
        {n: n for n in ("geometry.npz", "fit.json", "act.safetensors")},
        "Freeze ACT residual before validation",
    )
    return net, sm, ss


def capture(renderer, camera, size, depth=False):
    import mujoco as mj

    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    renderer.update_scene(camera, camera="head_cam", scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    w, h = size
    rgb = np.empty((h, w, 3), np.uint8)
    z = np.empty((h, w), np.float32) if depth else None
    rect = mj.MjrRect(0, 0, w, h)
    ctx = renderer._mjr_context
    mj.mjr_render(rect, renderer.scene, ctx)
    mj.mjr_readPixels(rgb, z, rect, ctx)
    return rgb[::-1], z[::-1]


def rollout(seed, arm, act, gain):
    import mujoco as mj

    from core.audit import score
    from core.record import Recorder
    from core.stress import sample_seed, velocity
    from policies.vision_pose import Tracker, ring
    from scripts.cafe_runtime import HZ, CafePolicy, model, observe, rgb

    assert 80 <= seed < 200 and os.environ["MUJOCO_GL"] == "egl"
    s = sample_seed(seed)
    m = model(seed)
    d = mj.MjData(m)
    reset = CafePolicy()
    d.ctrl[:] = reset.act({}, 0.0)
    d.qpos[: m.nu] = reset.ik.k.qpos
    del reset
    mj.mj_forward(m, d)
    watch = ["item", "tray"] + [f"clutter{i}" for i in range(s["clutter_count"])]
    out = Path(f"roll/{arm}/{seed:03}")
    rec = Recorder(
        m,
        out,
        "cafe",
        seed,
        arm,
        meta={"stress": s, "Hz_policy": 20, "gain": gain},
        watch=watch,
    )
    slide = m.joint("slide").dofadr[0]
    item = m.body("item").id
    beans = np.array([m.body(f"drop{k}_{j}").id for k in range(4) for j in range(7)])
    pulse = round(s["impulse_time"] * HZ)
    camera = mj.MjData(m)
    inputs = []
    tracker = Tracker()
    fovy = float(m.cam("head_cam").fovy[0])
    m.vis.quality.offsamples = 0
    xy = np.array([0.372, -0.248])
    track = []
    with mj.Renderer(m, height=128, width=128) as renderer:
        for k in range(3360):
            if k % 30 == 0:
                t = k // 30
                camera.qpos[:] = d.qpos
                mj.mj_forward(m, camera)
                state = observe(m, d)
                inputs.append(state)
                if t <= 28:
                    rgb0, z = capture(renderer, camera, (640, 360), True)
                    near = m.vis.map.znear * m.stat.extent
                    far = m.vis.map.zfar * m.stat.extent
                    depth = near * far / (near + z * (far - near))
                    pose = (
                        camera.cam("head_cam").xpos.copy(),
                        camera.cam("head_cam").xmat.reshape(3, 3).copy(),
                    )
                    pt = tracker.update(t / 20, ring(rgb0, depth, pose, fovy))
                    if pt is not None:
                        xy = np.clip(pt[:2], [0.22, -0.34], [0.52, -0.16])
                track.append(xy.copy())
                u = act(rgb(renderer, camera) if gain else None, state, t, xy, gain)
                assert u.shape == (3, 31) and np.isfinite(u).all()
            if k % 10 == 0:
                d.ctrl[:] = u[k % 30 // 10]
            d.qfrc_applied[slide] = np.clip(
                375 * (velocity(s, k / HZ) - d.qvel[slide]), -72, 72
            )
            d.xfrc_applied[item, 0] = (
                s["impulse_ns"] * HZ / 12 if pulse <= k < pulse + 12 else 0
            )
            mj.mj_step(m, d)
            rec.capture(d, arm)
            rec.rows["bean_xpos"].append(d.xpos[beans].astype(np.float32))
    np.save(out / "state.npy", inputs)
    np.save(out / "camera_xy.npy", track)
    verdict = rec.finish()
    assert score(out)["verified"] == verdict["verified"]
    return verdict


def aligned_mean(history, chunk, t):
    """Use only predictions of the current tick from the last four observations."""
    if t == 0:
        history.clear()
    history.insert(0, chunk)
    del history[4:]
    return np.mean([part[age] for age, part in enumerate(history)], axis=0)


def worker():
    ckpt, get = acquire()
    import torch

    from core.record import dump
    from scripts.hf_train_cafe_vla import predict

    plan = read("plan.json")
    net, sm, ss = train(ckpt, get, plan["variant"])
    with np.load("geometry.npz") as z:
        coeff, scale = z["coeff"], z["scale"]

    history = []

    @torch.no_grad()
    def policy(images, state, t, xy, gain):
        output = basis(xy) @ coeff[t]
        if gain:
            imgs = torch.from_numpy(images).cuda()[None]
            x = ((torch.from_numpy(state).cuda() - sm) / ss).clamp(-5, 5)
            obs = torch.cat((x, x.new_tensor([(t / 111 - 0.5) * 3])))[None]
            chunk = predict(net, imgs, obs)[0]
            if plan["variant"] == "smooth":
                delta = aligned_mean(history, chunk[:4].cpu().numpy(), t)
            else:
                delta = chunk[0].cpu().numpy()
            output += gain * scale[t] * delta.clip(-2, 2)
        return output.reshape(3, 31)

    start = float(os.environ["START_TIME"])
    rows = []

    def batch(arm, gain, seeds):
        folder = f"{arm}-{seeds[0]}-{seeds[-1]}.zip"
        with zipfile.ZipFile(folder, "w") as z:
            for seed in seeds:
                row = rollout(seed, arm, policy, gain)
                rows.append(row)
                for p in Path(f"roll/{arm}/{seed:03}").iterdir():
                    z.write(p)
                print(
                    arm,
                    seed,
                    row["verified"],
                    round(row["peak_lift_mm"], 1),
                    round(time.time() - start),
                    flush=True,
                )
        dump(Path("scores.json"), rows)
        upload({n: n for n in (folder, "scores.json")}, "Audit " + folder)

    # The validation panel is disjoint from the historical test set.
    validation = range(80, 90)
    gains = {"map": 0.0, "full": 1.0, "half": 0.5}
    ranks = {}
    for arm, gain in gains.items():
        batch(arm, gain, validation)
        sub = [r for r in rows if r["mode"] == arm]
        ranks[arm] = [
            sum(int(r[k]) for r in sub)
            for k in ("verified", "final_stable", "opposing_lift")
        ]
    # Compare a selected nonzero correction against the learned map alone on identical starts.
    best = max(["full", "half"], key=lambda a: ranks[a])
    dump(Path("selection.json"), dict(validation=ranks, arm=best, gain=gains[best]))
    upload({"selection.json": "selection.json"}, "Lock gain before test")
    for lo in range(100, 200, 10):
        # Reserve time for both arms of each evaluation batch.
        if (
            plan["variant"] == "smooth"
            and time.time() - start > plan["minutes"] * 60 - 260
        ):
            return
        for arm in (best, "map"):
            if (
                plan["variant"] != "smooth"
                and time.time() - start > plan["minutes"] * 60 - 220
            ):
                return
            batch(arm, gains[arm], range(lo, lo + 10))


if __name__ == "__main__":
    worker()
