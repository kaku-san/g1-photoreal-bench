"""Installation-time reference recordings and a nuisance rejection test."""

import csv, json
import numpy as np
from scripts.blackout import (
    OUT,
    DIM,
    TYPES,
    basis,
    peak,
    observe,
    disturbances,
    classify,
)

P = np.zeros((4, 12))
for i, taps in enumerate([(0, 2, 6, 10), (0, 3, 7, 9), (1, 4, 6, 11), (1, 3, 8, 10)]):
    P[i, list(taps)] = 0.68
INSTALL = np.vstack([P, 0.68 * np.eye(12)[0]])


def record(a, rng):
    # Average of eight independent noisy recordings of each known input.
    return INSTALL @ a.transpose(0, 2, 1) + rng.normal(
        0, 0.10 / np.sqrt(8), (len(a), 5, DIM)
    )


def shift(arr, n):
    out = np.roll(arr, n, axis=-1)
    if n > 0:
        out[..., :n] = 0
    if n < 0:
        out[..., n:] = 0
    return out


def decode(obs, templates):
    matches = np.stack([shift(templates[:, :4], i) for i in range(-2, 3)], axis=2)
    err = ((obs[:, :, None, None, :] - matches[:, None]) ** 2).sum(-1).min(-1)
    # One or two stray impacts at arbitrary slots with unknown strengths.
    atoms = np.stack([shift(templates[:, 4], i) for i in range(-2, 58)], axis=1)
    rem = obs.copy()
    for _ in range(2):
        strength = np.clip(
            rem @ atoms.transpose(0, 2, 1) / (atoms**2).sum(-1)[:, None, :],
            0,
            1.65 / 0.68,
        )
        loss = (
            (rem[:, :, None, :] - strength[:, :, :, None] * atoms[:, None]) ** 2
        ).sum(-1)
        j = loss.argmin(-1)
        rem -= atoms[np.arange(len(obs))[:, None], j] * np.take_along_axis(
            strength, j[:, :, None], axis=2
        )
    return np.where(err.min(-1) + 0.12 < (rem**2).sum(-1), err.argmin(-1), 4)


def run():
    data = json.loads((OUT / "policies.json").read_text())
    p, w = map(np.array, data["constrained"])
    pooled = np.concatenate(
        [
            record(
                basis(kind, range(n, n + 32), thin=10)[0], np.random.default_rng(n + 65)
            )
            for kind, n in [("span", 100), ("ring", 200)]
        ]
    ).mean(0, keepdims=True)
    rows = []
    for j, kind in enumerate(TYPES):
        for start in range(5000 + j * 1000, 5100 + j * 1000, 10):
            seeds = range(start, start + 10)
            a, b = basis(kind, seeds)
            dist = disturbances(10, np.random.default_rng(19000 + start))
            local = record(a, np.random.default_rng(21000 + start))
            install = peak(b, INSTALL).max(-1)
            for m in ["constrained", "pooled", "local"]:
                patterns = p if m == "constrained" else P
                obs = observe(a, patterns, dist)
                if m == "constrained":
                    pred = classify(obs, w)
                    cut = classify(dist[2], w)
                else:
                    templates = local if m == "local" else np.repeat(pooled, 10, axis=0)
                    pred = decode(obs, templates)
                    cut = decode(dist[2], templates)
                travel = peak(b, patterns)
                for i, s in enumerate(seeds):
                    for target in range(5):
                        rows.append(
                            dict(
                                world=kind,
                                seed=s,
                                method=m,
                                target=target,
                                pred=int(pred[i, target]),
                                cut=int(cut[i, target]),
                                peak_mm=float(travel[i, target]) if target < 4 else 0,
                                installation_mm=float(install[i])
                                if m == "local"
                                else 0,
                            )
                        )
    with (OUT / "followup.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def analyze(rows):
    assert (
        len(rows) == len({(r["seed"], r["method"], r["target"]) for r in rows}) == 4500
    )
    result = {}
    for k in TYPES:
        result[k] = {}
        for m in ["constrained", "pooled", "local"]:
            subset = [r for r in rows if r["world"] == k and r["method"] == m]
            calls = [r for r in subset if int(r["target"]) < 4]
            assert len(calls) == 400 and len(subset) == 500
            correct = [r for r in calls if int(r["target"]) == int(r["pred"])]
            missed = sum(int(r["pred"]) == 4 for r in calls)
            result[k][m] = dict(
                correct=len(correct),
                missed=missed,
                wrong=400 - len(correct) - missed,
                false_dispatch=sum(
                    int(r["pred"]) != 4 for r in subset if int(r["target"]) == 4
                ),
                cut_dispatch=sum(int(r["cut"]) != 4 for r in calls),
                calibration_violations=len(
                    {r["seed"] for r in calls if float(r["installation_mm"]) > 0.30}
                ),
                clean=[
                    sum(
                        max(float(r["peak_mm"]), float(r["installation_mm"])) <= t
                        for r in correct
                    )
                    for t in [0.24, 0.30, 0.36]
                ],
            )
    return result


if __name__ == "__main__":
    stats = analyze(run())
    (OUT / "followup.json").write_text(json.dumps(stats, indent=2) + "\n")
    for k, v in stats.items():
        print(k, v)
