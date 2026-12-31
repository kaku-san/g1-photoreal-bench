"""Independent PyTorch CPU forward-pass comparison. Never updates weights."""

import numpy as np
import torch

from worlds.cross_load.predictor import ROOT, Predictor

torch.set_num_threads(1)
p = Predictor()
with (
    np.load(ROOT / "parity.npz") as data,
    np.load(ROOT / "shock.npz") as z,
    torch.no_grad(),
):
    x = torch.tensor(data["x"])
    for i, d in enumerate(z["dilations"]):
        x = torch.nn.functional.conv1d(
            x, torch.tensor(z[f"w{i}"]), torch.tensor(z[f"b{i}"]), dilation=int(d)
        )
        if i < 6:
            x = x.relu()
    cpu = x.squeeze(2).numpy()
    pred = np.stack([p.logits(y.T) for y in data["x"]])
    np.testing.assert_allclose(pred, cpu, rtol=1e-5, atol=1e-5)
    print("CPU PyTorch vs NumPy", abs(cpu - pred).max(), "CUDA vs NumPy", p.verify())
