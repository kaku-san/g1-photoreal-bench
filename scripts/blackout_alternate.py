"""Matched four-window test of alternating messages vs repeating."""

import csv, json
import numpy as np
from scripts.blackout import OUT, TYPES, disturbances, observe, peak, basis
from scripts.blackout_calibration import shift, P, record
from scripts.blackout_retry import decide


def difference(stream, ref):
    diff = (stream[0] + stream[2] - stream[1] - stream[3]) * 0.5
    expected = ref - np.roll(ref, -1, axis=1)
    templates = np.stack([shift(expected, i) for i in range(-2, 3)], axis=2)
    err = ((diff[:, :, None, None, :] - templates[:, None]) ** 2).sum(-1).min(-1)
    ok = (err.min(-1) < 1.45) & (err.min(-1) + 0.12 < (diff**2).sum(-1))
    return np.where(ok, err.argmin(-1), 4)


def block(kind, start):
    seeds = range(start, start + 10)
    a, b = basis(kind, seeds)
    rng = np.random.default_rng(start + 7000)
    ref = record(a, rng)[:, :4]
    install = peak(b, P).max(1)
    source, idx, noise = disturbances(10, rng)
    dist = [(source, idx, noise)] + [
        (source, idx, rng.normal(0, 0.10, noise.shape)) for _ in range(3)
    ]
    test = {}
    for m in ["repeat", "alternate"]:
        codes = [P, np.roll(P, -1, axis=0) if m == "alternate" else P] * 2
        signal = np.stack([observe(a, c, d) for c, d in zip(codes, dist)])
        test[m] = [signal]
    # Common periodic knocks overlaid on the signal. Their timing is fixed over
    # all four windows for a given destination, without an extra sensor draw.
    nuisance = source[:, None, :] @ a.transpose(0, 2, 1)
    knocks = np.take_along_axis(
        np.broadcast_to(nuisance, (10, 4, 75)), idx[:, :4].clip(0, 74), 2
    ) * ((idx[:, :4] >= 0) & (idx[:, :4] < 75))
    stray = []
    for style in ["drift", "independent"]:
        streams = []
        for t in range(4):
            d = disturbances(10, rng)
            if style == "drift":
                # Relative alignment in samples at the receiver (one slot = 5 samples).
                d = (
                    source * rng.uniform(0.8, 1.2, (10, 1)),
                    idx + rng.integers(-5, 6, (10, 1, 1)),
                    d[2],
                )
            streams.append(observe(a, P, d)[:, 4])
        stray.append(np.stack(streams))
    for m in test:
        clean = test[m][0]
        active = clean[:, :, :4, :]
        streams = np.concatenate(
            [
                active,
                active + 0.35 * knocks[None],
                clean[:, :, 4:5],
                stray[0][:, :, None],
                stray[1][:, :, None],
            ],
            axis=2,
        )
        decoded = decide(streams, ref)[1] if m == "repeat" else difference(streams, ref)
        for j, seed in enumerate(seeds):
            for col in range(11):
                kind_case = (
                    ["quiet", "periodic"][col // 4]
                    if col < 8
                    else ["steady", "drift", "independent"][col - 8]
                )
                y = col % 4 if col < 8 else 4
                travel = None
                if y < 4:
                    signals = P[[y, (y + 1) % 4]] if m == "alternate" else P[[y]]
                    if col >= 4:
                        signals = signals + 0.35 * source[j]
                    travel = max(
                        float(install[j]), float(peak(b[j : j + 1], signals).max())
                    )
                yield dict(
                    world=kind,
                    seed=seed,
                    method=m,
                    case=kind_case,
                    target=y,
                    pred=int(decoded[j, col]),
                    mm=travel,
                )


def analyze(rows):
    assert (
        len(rows)
        == len({(r["seed"], r["method"], r["case"], r["target"]) for r in rows})
        == 6600
    )
    summary = {}
    for k in TYPES:
        summary[k] = {}
        for method in ("repeat", "alternate"):
            s = [r for r in rows if r["world"] == k and r["method"] == method]
            group = {}
            for c in ("quiet", "periodic", "steady", "drift", "independent"):
                one = [r for r in s if r["case"] == c]
                if c in ("quiet", "periodic"):
                    assert len(one) == 400
                    good = [r for r in one if int(r["pred"]) == int(r["target"])]
                    miss = sum(int(r["pred"]) == 4 for r in one)
                    group[c] = dict(
                        clean=sum(float(r["mm"]) <= 0.30 for r in good),
                        miss=miss,
                        wrong=400 - len(good) - miss,
                        breach=sum(float(r["mm"]) > 0.30 for r in one),
                    )
                else:
                    assert len(one) == 100
                    group[c] = sum(int(r["pred"]) != 4 for r in one)
            summary[k][method] = group
    return summary


if __name__ == "__main__":
    rows = [
        r
        for j, k in enumerate(TYPES)
        for s in range(11000 + j * 1000, 11100 + j * 1000, 10)
        for r in block(k, s)
    ]
    results = analyze(rows)
    with (OUT / "alternation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "alternation.json").write_text(json.dumps(results, indent=2) + "\n")
    for k, v in results.items():
        print(k, v)
