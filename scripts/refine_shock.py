"""Fine-tune before the first support interruption. No held-out rollouts in the bundle."""

import json
import os
from pathlib import Path

import numpy as np

from scripts.hf_private import digest, upload
from scripts.hf_train_cross_net import inputs


def worker():
    import torch
    from torch import nn

    assert torch.cuda.is_available()
    torch.manual_seed(41)
    prior = json.loads(Path("prior/train.json").read_text())
    assert prior["sha256"] == digest("prior/shock.npz")
    with np.load("prior/shock.npz") as z:
        weights = dict(z)
    layers = []
    for i, d in enumerate(weights["dilations"]):
        w = weights[f"w{i}"]
        layer = nn.Conv1d(w.shape[1], len(w), w.shape[2], dilation=int(d))
        layer.load_state_dict(
            dict(weight=torch.from_numpy(w), bias=torch.from_numpy(weights[f"b{i}"]))
        )
        layers.extend((layer, nn.ReLU()))
    net = nn.Sequential(*layers[:-1]).cuda()
    sets = [[], []]
    for p, seed, x, y in inputs(Path("samples")):
        assert digest(p) == prior["inputs"][str(p)]
        # First positive means the first loss is exactly nine ticks ahead (except padded end).
        pos = np.flatnonzero(y[:, 0] > 0)
        end = min(len(y), int(pos[0]) + 9) if len(pos) else len(y)
        if end <= 39:
            continue
        xx = ((x[:end] - weights["mu"]) / weights["std"]).clip(-7, 7)
        yy = (y[39:end] - weights["shift"]) / weights["scale"]
        sets[int(seed >= 18)].append(
            (
                torch.tensor(xx, device="cuda").unfold(0, 40, 1),
                torch.tensor(yy, device="cuda"),
            )
        )
    (X, Y), (V, T) = [tuple(torch.cat(a) for a in zip(*s, strict=True)) for s in sets]
    pos = torch.where(Y[:, 0] > 0)[0]
    assert len(pos) > 0 and T[:, 0].sum() > 0
    opt = torch.optim.AdamW(net.parameters(), lr=0.00018)
    history = []
    best = -1

    @torch.no_grad()
    def evaluate(step):
        nonlocal best
        pred = torch.cat([net(z).squeeze(2) for z in V.split(512)])
        hit = pred[:, 0] > 0
        truth = T[:, 0] > 0
        tp = int((truth & hit).sum())
        fp = int((~truth & hit).sum())
        fn = int((truth & ~hit).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        history.append(dict(step=step, tp=tp, fp=fp, fn=fn, f1=f1))
        print(history[-1], flush=True)
        if f1 > best:
            best = f1
            for j, layer in enumerate(net[::2]):
                weights[f"w{j}"] = layer.weight.detach().cpu().numpy()
                weights[f"b{j}"] = layer.bias.detach().cpu().numpy()
            np.savez("shock.npz", **weights)
            np.savez("parity.npz", x=V[:12].cpu().numpy(), y=pred[:12].cpu().numpy())

    evaluate(0)
    for step in range(1, 3001):
        ix = torch.cat(
            [
                torch.randint(len(Y), (224,), device="cuda"),
                pos[torch.randint(len(pos), (32,), device="cuda")],
            ]
        )
        y = Y[ix]
        pred = net(X[ix]).squeeze(2)
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred[:, 0], y[:, 0]
        ) + nn.functional.smooth_l1_loss(pred[:, 1:], y[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 300 == 0:
            evaluate(step)
    meta = dict(
        history=history,
        selection=max(history, key=lambda x: x["f1"]),
        train=[0, 17],
        validation=[18, 19],
        parent=prior["sha256"],
        sha256=digest("shock.npz"),
        parity_sha256=digest("parity.npz"),
        weight_bytes=Path("shock.npz").stat().st_size,
        archive=os.environ["DIGEST"],
        training_windows=len(Y),
        validation_windows=len(T),
    )
    Path("train.json").write_text(json.dumps(meta, indent=2))
    upload(
        {n: n for n in ("shock.npz", "parity.npz", "train.json")},
        "Pre-gap checkpoint selected on development seeds 18 and 19",
    )


if __name__ == "__main__":
    worker()
