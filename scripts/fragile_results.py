"""Postprocess the separate carton pilot. Features use wrist channels only."""

import json, csv
import numpy as np
from scipy.special import expit
from scripts.fragile_probe import TRAIN, TEST, ARCS, ROOT, OUT
from scripts.mystery_warning import fit, features, CUTOFF


def run():
    rows = []
    for s in [*TRAIN, *TEST]:
        states = []
        for loose in [0, 1]:
            with np.load(ROOT / f"{s}-{loose}.npz") as d:
                states.append(str(d["state"]))
                base = d["prefix"]
                for a in ARCS:
                    z = np.vstack((base, d[str(a)]))
                    gaps = (z[:, 8] < 0.1) & (z[:, 9:11].min(axis=1) < 0.1)
                    rail = np.abs(z[:, 4] - z[0, 4])
                    r = dict(
                        seed=s,
                        loose=loose,
                        arc=a,
                        mass_kg=float(d["mass"]),
                        shift_mm=rail.max(),
                        pre_mm=rail[:1440].max(),
                        lift_mm=(z[-1, 7] - z[0, 7]) * 1000,
                        gaps=int(gaps.sum()),
                    )
                    w = z[-CUTOFF:, :4]
                    noise = np.random.default_rng([s, loose, 90]).normal(size=w.shape)
                    for amount in (0, 0.25, 0.5, 1.0):
                        r[amount] = features(w + amount * noise)
                    rows.append(r)
        assert states[0] == states[1]
    summary = {}
    for a in ARCS:
        train = [r for r in rows if r["seed"] in TRAIN and r["arc"] == a]
        test = [r for r in rows if r["seed"] in TEST and r["arc"] == a]
        off, coef = fit(
            np.array([r[0.25] for r in train]), np.array([r["loose"] for r in train])
        )

        def success(r, n=0.25):
            return int(expit(off + np.dot(r[n], coef)) >= 0.5) == r["loose"]

        for r in train + test:
            r["prob_loose"] = float(expit(off + np.dot(r[0.25], coef)))
        summary[a] = dict(
            correct=[sum(success(r, n) for r in test) for n in (0, 0.25, 0.5, 1.0)],
            disturbed=sum(bool(r["shift_mm"] > 10) for r in test),
            pre=sum(bool(r["pre_mm"] > 10) for r in test),
            clean_pairs=[
                sum(
                    all(
                        success(r)
                        and r["shift_mm"] <= t
                        and r["lift_mm"] >= 20
                        and not r["gaps"]
                        for r in test
                        if r["seed"] == s
                    )
                    for s in TEST
                )
                for t in (5, 10, 20)
            ],
        )
    (OUT / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (OUT / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            [k for k in rows[0] if isinstance(k, str)],
            extrasaction="ignore",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    print(summary)


if __name__ == "__main__":
    run()
