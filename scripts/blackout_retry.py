"""Repeat low-power signals and test stale calibration in fresh structures."""

import csv
import json

import numpy as np

from scripts.blackout import OUT, TYPES, disturbances, observe, peak
from scripts.blackout_calibration import P, record, shift
from worlds.blackout.physics import basis


def decide(stream, ref):
    templates = np.stack([shift(ref, i) for i in range(-2, 3)], axis=2)

    def score(o):
        err = ((o[:, :, None, None, :] - templates[:, None]) ** 2).sum(-1).min(-1)
        return np.where(err.min(-1) + 0.12 < (o**2).sum(-1), err.argmin(-1), 4)

    votes = np.stack([score(o) for o in stream])
    winner = score(np.mean(stream, axis=0))
    return votes[0], np.where((votes == winner).sum(0) >= 3, winner, 4)


def run():
    rows = []
    for j, kind in enumerate(TYPES):
        for start in range(8000 + j * 1000, 8100 + j * 1000, 10):
            seeds = range(start, start + 10)
            a, b = basis(kind, seeds)
            rng = np.random.default_rng(start + 30000)
            ref = record(a, rng)[:, :4]
            install = peak(b, P).max(1)
            source, idx, noise = disturbances(10, rng)
            disturbances4 = [(source, idx, noise)] + [
                (source, idx, rng.normal(0, 0.10, noise.shape)) for _ in range(3)
            ]
            for stiffness in [1.0, 0.8]:
                A, B = (
                    (a, b)
                    if stiffness == 1.0
                    else basis(kind, seeds, first_link=stiffness)
                )
                limits = peak(B, P)
                first, repeat = decide([observe(A, P, d) for d in disturbances4], ref)
                for i, s in enumerate(seeds):
                    for y in range(5):
                        rows.append(
                            dict(
                                world=kind,
                                seed=s,
                                stiffness=stiffness,
                                target=y,
                                once=int(first[i, y]),
                                repeat=int(repeat[i, y]),
                                mm=max(
                                    float(install[i]),
                                    float(limits[i, y]) if y < 4 else 0,
                                ),
                            )
                        )
    with (OUT / "retries.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def analyze(rows):
    assert (
        len(rows)
        == len({(r["seed"], r["stiffness"], r["target"]) for r in rows})
        == 3000
    )
    stats = {}
    for k in TYPES:
        stats[k] = {}
        for stiffness in [1.0, 0.8]:
            for key in ["once", "repeat"]:
                sub = [
                    r
                    for r in rows
                    if r["world"] == k and float(r["stiffness"]) == stiffness
                ]
                calls = [r for r in sub if int(r["target"]) != 4]
                ok = [r for r in calls if int(r["target"]) == int(r[key])]
                miss = sum(int(r[key]) == 4 for r in calls)
                assert len(sub) == 500 and len(calls) == 400
                stats[k][key + str(stiffness)] = dict(
                    clean=sum(float(r["mm"]) <= 0.3 for r in ok),
                    miss=miss,
                    wrong=400 - len(ok) - miss,
                    excess=sum(float(r["mm"]) > 0.3 for r in calls),
                    false=sum(int(r[key]) != 4 for r in sub if int(r["target"]) == 4),
                )
    return stats


if __name__ == "__main__":
    s = analyze(run())
    (OUT / "retries.json").write_text(json.dumps(s, indent=2) + "\n")
    for k, v in s.items():
        print(k, v)
