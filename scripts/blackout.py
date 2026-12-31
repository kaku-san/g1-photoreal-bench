"""Train mechanical signals through a differentiable impulse-response model."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.special import softmax, expit
from worlds.blackout.physics import TYPES, SLOTS, basis, simulate, pulses, T

OUT = Path("results/blackout")
LIMIT = 0.30
METHODS = ["silence", "position", "random", "learned", "constrained"]
DIM = T // 10


def disturbances(n, rng):
    # One or two unrelated taps at the sender's end. The dispatcher should ignore them.
    other = np.zeros((n, SLOTS))
    for i in range(n):
        times = rng.choice(SLOTS, rng.integers(1, 3), replace=False)
        other[i, times] = rng.uniform(0.4, 1.65, len(times))
    jitter = rng.integers(-2, 3, (n, 5))
    indices = np.arange(DIM)[None, None, :] - jitter[:, :, None]
    noise = rng.normal(0, 0.10, indices.shape)
    return other, indices, noise


def observe(A, p, dist):
    other, idx, noise = dist
    n = len(A)
    drives = np.concatenate([np.broadcast_to(p, (n, 4, SLOTS)), other[:, None, :]], 1)
    sensors = drives @ A.transpose(0, 2, 1)
    return (
        np.take_along_axis(sensors, np.clip(idx, 0, DIM - 1), 2)
        * ((idx >= 0) & (idx < DIM))
        + noise
    )


def peak(B, p, grad=False):
    out = B @ p.astype("f").T
    choice = np.argmax(np.abs(out), axis=1)
    force = np.take_along_axis(out, choice[:, None, :], 1)[:, 0]
    if not grad:
        return abs(force)
    der = B[np.arange(len(B))[:, None], choice] * np.sign(force[:, :, None])
    return abs(force), der


def train(A, B, method):
    rng = np.random.default_rng(1701)
    raw = rng.normal(-0.65, 0.65, (4, SLOTS))
    w = np.zeros((DIM + 1, 5))
    x = [raw, w]
    m = [np.zeros_like(t) for t in x]
    v = [np.zeros_like(t) for t in x]
    fixed = {
        "silence": np.zeros_like(raw),
        "position": np.eye(SLOTS)[[1, 4, 7, 10]] * 1.1,
        "random": 2 * expit(raw),
    }
    n = len(A)
    for t in range(1, 181):
        p = fixed.get(method, 2 * expit(raw))
        dist = disturbances(n, rng)
        obs = observe(A, p, dist)
        probs = softmax(obs @ w[:-1] + w[-1], axis=2)
        g = (probs - np.eye(5)[None]) / (n * 5)
        gw = (
            np.vstack([obs.reshape(-1, DIM).T @ g.reshape(-1, 5), g.sum(axis=(0, 1))])
            + 0.0004 * w
        )
        gp = np.zeros_like(p)
        if method not in fixed:
            idx = dist[1][:, :4]
            d = g[:, :4] @ w[:-1].T
            src = np.zeros_like(d)
            np.put_along_axis(src, idx % DIM, d * ((idx >= 0) & (idx < DIM)), axis=2)
            gp = (src @ A).sum(axis=0)
            if method == "constrained":
                travel, der = peak(B, p, True)
                # Soft safety margin below the common evaluation threshold.
                gp += (
                    np.mean(
                        160 * np.maximum(0, travel - 0.23)[:, :, None] * der, axis=0
                    )
                    / 4
                )
            gp *= p * (1 - p / 2)
        for j, (a, delta) in enumerate(zip(x, (gp, gw))):
            m[j] = 0.9 * m[j] + 0.1 * delta
            v[j] = 0.999 * v[j] + 0.001 * delta**2
            a -= 0.045 * m[j] / (1 - 0.9**t) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
    return fixed.get(method, 2 * expit(raw)), w


def classify(obs, w):
    return np.argmax(obs @ w[:-1] + w[-1], axis=2)


def run():
    blocks = []
    for j, kind in enumerate(TYPES[:2]):
        a, b = basis(kind, range(100 + 100 * j, 132 + 100 * j), thin=5)
        blocks.append((a, b))
    A = np.concatenate([a for a, b in blocks])
    width = max(b.shape[1] for a, b in blocks)
    B = np.concatenate(
        [np.pad(b, ((0, 0), (0, width - b.shape[1]), (0, 0))) for a, b in blocks]
    )
    models = {k: train(A, B, k) for k in METHODS}
    (OUT / "policies.json").write_text(
        json.dumps(
            {k: [p.tolist(), w.tolist()] for k, (p, w) in models.items()}, indent=1
        )
        + "\n"
    )
    rows = []
    for j, kind in enumerate(TYPES):
        for start in range(1000 * (j + 1), 1000 * (j + 1) + 100, 10):
            seeds = list(range(start, start + 10))
            a, b = basis(kind, seeds)
            dist = disturbances(10, np.random.default_rng(18000 + start))
            for name, (p, w) in models.items():
                obs = observe(a, p, dist)
                pred = classify(obs, w)
                swapped = classify(observe(a, np.roll(p, 1, axis=0), dist), w)
                disconnected = classify(dist[2], w)
                maxima = peak(b, p)
                if start % 1000 == 0:
                    # Check all four drives on a fresh integrator with no basis expansion.
                    _, direct, strain = simulate(kind, [start] * 4, pulses(p))
                    np.testing.assert_allclose(
                        direct.reshape(4, DIM, 10).mean(2), p @ a[0].T, atol=1e-10
                    )
                    np.testing.assert_allclose(
                        abs(strain).max((1, 2)), maxima[0], atol=1e-6
                    )
                for i, s in enumerate(seeds):
                    for y in range(5):
                        move = float(maxima[i, y]) if y < 4 else None
                        rows.append(
                            dict(
                                world=kind,
                                seed=s,
                                method=name,
                                target=y,
                                prediction=int(pred[i, y]),
                                mm=move,
                                swapped=int(swapped[i, y]),
                                cut=int(disconnected[i, y]),
                            )
                        )
    with (OUT / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def analyze(rows):
    assert (
        len(rows)
        == len({(r["world"], r["seed"], r["method"], r["target"]) for r in rows})
        == 7500
    )
    stats = {}
    for k in TYPES:
        stats[k] = {}
        for m in METHODS:
            group = [r for r in rows if r["world"] == k and r["method"] == m]
            active = [r for r in group if int(r["target"]) < 4]
            empty = [r for r in group if int(r["target"]) == 4]
            assert len(active) == 400 and len(empty) == 100

            def correct(r):
                return int(r["prediction"]) == int(r["target"])

            stats[k][m] = dict(
                correct=sum(map(correct, active)),
                false_dispatch=sum(int(r["prediction"]) != 4 for r in empty),
                breaches=sum(float(r["mm"]) > LIMIT for r in active),
                clean=[
                    sum(correct(r) and float(r["mm"]) <= lim for r in active)
                    for lim in (0.24, LIMIT, 0.36)
                ],
                cut_correct=sum(int(r["cut"]) == int(r["target"]) for r in active),
                cut_stopped=sum(int(r["cut"]) == 4 for r in active),
                follows_swapped=sum(
                    int(r["swapped"]) == (int(r["target"]) - 1) % 4 for r in active
                ),
            )
    return stats


if __name__ == "__main__":
    stats = analyze(run())
    (OUT / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    for name, values in stats.items():
        for k, v in values.items():
            print(name, k, v["correct"], v["breaches"], v["clean"], v["false_dispatch"])
