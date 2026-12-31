"""CUDA only. Train a 40-tick predictor on dev trajectories and export for CPU inference."""

import argparse, json, os
from pathlib import Path
import numpy as np
from scripts.hf_private import digest, submit, upload, retrieve

ROBOTS = ("booster_k1", "unitree_g1", "unitree_h1_2")
CONDITIONS = ("rigid_load", "sliding_load")


def inputs(root):
    for robot in ROBOTS:
        for seed in range(20):
            for mode in CONDITIONS:
                p = root / robot / f"{seed}-{mode}.npz"
                with np.load(p, allow_pickle=False) as z:
                    assert (
                        str(z["robot"]) == robot
                        and int(z["seed"]) == seed
                        and str(z["mode"]) == mode
                    )
                    x, y = z["x"], z["y"]
                    assert (
                        x.shape == (len(y), 24)
                        and y.shape[1] == 6
                        and np.isfinite(x).all()
                        and np.isfinite(y).all()
                    )
                yield p, seed, x, y


def worker():
    import torch
    import torch.nn as nn
    from time import monotonic

    t = monotonic()
    assert torch.cuda.is_available()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    gpu = "cuda"
    print("device", torch.cuda.get_device_name(), flush=True)
    splits = [[], []]
    traces = {}
    for p, seed, x, y in inputs(Path("samples")):
        splits[int(seed >= 18)].append((x, y))
        traces[str(p)] = digest(p)
    x0 = np.concatenate([x for x, _ in splits[0]])
    mu = x0.mean(0)
    std = x0.std(0).clip(1e-4)
    shift = np.array([0, 0.08, 0.28, 0, 1, 1], dtype="f")
    scale = np.array([1, 0.04, 0.09, 0.04, 0.2, 0.32], dtype="f")

    def group(pairs):
        xx = []
        yy = []
        idx = []
        n = 0
        for x, y in pairs:
            # Left padding only. A window never crosses a trajectory boundary.
            xx.append(
                np.pad(((x - mu) / std).clip(-7, 7), ((39, 0), (0, 0)), mode="edge")
            )
            yy.append((y - shift) / scale)
            idx.append(n + np.arange(len(x)))
            n += len(x) + 39
        x, y, j = [torch.from_numpy(np.concatenate(a)).to(gpu) for a in (xx, yy, idx)]
        return x, y, j

    train, val = map(group, splits)

    def batch(data, i):
        x, y, j = data
        return x[j[i, None] + torch.arange(40, device=gpu)].transpose(1, 2), y[i]

    layers = []
    schedule = [(3, 1), (3, 2), (3, 4), (3, 8), (3, 4), (2, 1)]
    for k, d in schedule:
        layers.extend([nn.Conv1d(32 if layers else 24, 32, k, dilation=d), nn.ReLU()])
    net = nn.Sequential(*layers, nn.Conv1d(32, 6, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2500)
    pos = torch.where(train[1][:, 0] > 0)[0]
    assert len(pos) > 0
    for step in range(2500):
        ix = torch.cat(
            [
                torch.randint(len(train[1]), (224,), device=gpu),
                pos[torch.randint(len(pos), (32,), device=gpu)],
            ]
        )
        x, y = batch(train, ix)
        pred = net(x).squeeze(2)
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred[:, 0], y[:, 0]
        ) + 2 * nn.functional.smooth_l1_loss(pred[:, 1:], y[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        sched.step()
        if step % 250 == 0:
            print(step, float(loss.detach()), flush=True)
        if monotonic() - t > 550:
            break
    net.eval()
    with torch.no_grad():
        pred = torch.cat(
            [
                net(batch(val, i)[0]).squeeze(2)
                for i in torch.arange(len(val[1]), device=gpu).split(512)
            ]
        )
        xcheck = batch(val, torch.arange(4, device=gpu))[0].cpu().numpy()
        flag = pred[:, 0] > 0
        truth = val[1][:, 0] > 0
        extra = dict(
            tp=int((flag & truth).sum()),
            fp=int((flag & ~truth).sum()),
            fn=int((~flag & truth).sum()),
            tn=int((~flag & ~truth).sum()),
        )
    weights = {
        "mu": mu,
        "std": std,
        "scale": scale,
        "shift": shift,
        "dilations": [d for _, d in schedule] + [1],
    }
    for j, conv in enumerate(net[::2]):
        weights[f"w{j}"] = conv.weight.detach().cpu().numpy()
        weights[f"b{j}"] = conv.bias.detach().cpu().numpy()
    np.savez("shock.npz", **weights)
    np.savez("parity.npz", x=xcheck, y=pred[:4].cpu().numpy())
    size = Path("shock.npz").stat().st_size
    assert size < 500000
    info = dict(
        inputs=traces,
        dataset_sha256=os.environ["DIGEST"],
        training_windows=len(train[1]),
        training_positives=len(pos),
        validation_windows=len(val[1]),
        train_seeds=[0, 17],
        validation_seeds=[18, 19],
        validation=extra,
        updates=step + 1,
        parameters=sum(p.numel() for p in net.parameters()),
        weight_bytes=size,
        sha256=digest("shock.npz"),
        parity_sha256=digest("parity.npz"),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    Path("train.json").write_text(json.dumps(info, indent=2))
    print(size, extra, flush=True)
    upload(
        {x: x for x in ("shock.npz", "parity.npz", "train.json")},
        "Dev TCN and inference parity check",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.worker:
        worker()
    elif args.download:
        retrieve("shock")
    else:
        root = Path(".cache/shock_data")
        files = {
            n: n for n in ["scripts/hf_train_cross_net.py", "scripts/hf_private.py"]
        }
        for p, *_ in inputs(root):
            files["samples/" + str(p.relative_to(root))] = p
        assert len(files) == 122
        submit("shock", "hf_train_cross_net", files, args.launch)
