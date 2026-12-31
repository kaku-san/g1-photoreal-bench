"""Valid, dilated convolutions over a trailing 40-sample window. NumPy inference only."""

import json
from pathlib import Path

import numpy as np

from .audit import sha

ROOT = Path(".cache/learning/shock")


class Predictor:
    def __init__(self):
        info = json.loads((ROOT / "train.json").read_text())
        assert info["sha256"] == sha(ROOT / "shock.npz")
        assert info["parity_sha256"] == sha(ROOT / "parity.npz")
        assert (ROOT / "shock.npz").stat().st_size == info["weight_bytes"] < 500000
        with np.load(ROOT / "shock.npz") as z:
            self.mu, self.std, self.shift, self.scale = [
                z[k] for k in ("mu", "std", "shift", "scale")
            ]
            self.params = []
            for j, d in enumerate(z["dilations"]):
                w = z[f"w{j}"]
                # matrix has (lag, input) rows and output columns
                self.params.append(
                    (
                        w.transpose(2, 1, 0).reshape(-1, len(w)).copy(),
                        z[f"b{j}"],
                        int(d),
                        w.shape[-1],
                    )
                )
        self.history = None

    def logits(self, seq):
        for i, (w, b, d, k) in enumerate(self.params):
            n = len(seq) - (k - 1) * d
            joined = np.concatenate([seq[t * d : t * d + n] for t in range(k)], axis=1)
            seq = joined @ w + b
            if i < len(self.params) - 1:
                np.maximum(seq, 0, out=seq)
        assert seq.shape == (1, 6)
        return seq[0]

    def verify(self):
        with np.load(ROOT / "parity.npz") as sample:
            result = np.stack([self.logits(x.T) for x in sample["x"]])
            # CUDA and CPU kernels differ slightly in accumulation precision.
            np.testing.assert_allclose(result, sample["y"], rtol=.001, atol=.001)
            return float(np.max(abs(result - sample["y"])))

    def __call__(self, x):
        frame = ((x - self.mu) / self.std).clip(-7, 7)
        if self.history is None:
            self.history = np.tile(frame, (40, 1))
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame
        y = self.logits(self.history) * self.scale + self.shift
        y[0] = 1 / (1 + np.exp(-np.clip(y[0], -40.0, 40.0)))
        return y
