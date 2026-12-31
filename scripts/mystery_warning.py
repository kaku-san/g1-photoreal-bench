"""Exploratory offline prediction from wrist traces. No model drives the robot."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from core.record import dump, sha
from scripts.mystery_packing import SEEDS, ROOT
from worlds.warehouse.audit import audit_trial
from scripts.mystery_results import OUT

CUTOFF = 1590  # 2.65 s, before the 2.72 s turn
FEATURES = (
    "total_load",
    "load_variation",
    "imbalance",
    "imbalance_variation",
    "min_pressure",
    "pressure_variation",
)


def features(trace):
    """All inputs are filtered robot wrist channels from the last 350 ms of lift."""
    w = trace[CUTOFF - 210 : CUTOFF, :4]
    assert w.shape == (210, 4)
    load = w[:, 0] + w[:, 1]
    skew = (w[:, 0] - w[:, 1]) / np.maximum(load, 1.0)
    low = np.min(w[:, 2:4], axis=1)
    return [
        float(x)
        for x in (
            np.median(load),
            np.std(load),
            abs(np.median(skew)),
            np.std(skew),
            np.min(low),
            np.std(low),
        )
    ]


def extract(seed, condition):
    folder = ROOT / "packing" / str(seed) / condition
    r = json.loads((folder / "results.json").read_text())
    assert sha(folder / "trajectories.npz") == r["sha256"]
    meta = json.loads((folder / "meta.json").read_text())
    # Reuse exact audit events, including cases where shelf contact never occurs.
    gaps = []

    def observe(frame, event, arg):
        if event == "return" and frame.f_code is audit_trial.__code__:
            gaps.extend(np.flatnonzero(frame.f_locals["loss"]).tolist())

    with np.load(folder / "trajectories.npz") as data:
        x = features(data["telemetry"])
        old = sys.getprofile()
        try:
            sys.setprofile(observe)
            audit_trial(data, meta)
        finally:
            sys.setprofile(old)
    assert len(gaps) == r["unsupported_steps"]
    return dict(
        seed=seed,
        condition=condition,
        split="train" if seed < 2200 else "test",
        first_gap_tick=gaps[0] if gaps else -1,
        **dict(zip(FEATURES, x)),
    )


def fit(x, y):
    # One fixed ridge penalty, including no penalty on the intercept.
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = np.column_stack([np.ones(len(y)), (x - center) / scale])

    def loss(w):
        t = z @ w
        return np.logaddexp(0.0, t).sum() - y @ t + 0.5 * w[1:] @ w[1:], z.T @ (
            expit(t) - y
        ) + np.r_[0.0, w[1:]]

    opt = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    assert opt.success
    coef = opt.x[1:] / scale
    return (opt.x[0] - center @ coef), coef


def metrics(y, p):
    n = int(y.sum())
    auc = (
        (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        if 0 < n < len(y)
        else None
    )
    return dict(
        brier=round(float(np.mean((p - y) ** 2)), 5),
        auc=round(float(auc), 5) if auc is not None else None,
        alerts=int((p >= 0.5).sum()),
        true_alerts=int(((p >= 0.5) & (y == 1)).sum()),
    )


def learn(rows):
    assert [(int(r["seed"]), r["condition"]) for r in rows] == [
        (s, c) for s in SEEDS for c in ("original", "damped")
    ]
    # Exclude cases where the first failure already happened by prediction time.
    ok = [r for r in rows if not 0 <= int(r["first_gap_tick"]) < CUTOFF]
    x = np.array([[float(r[k]) for k in FEATURES] for r in ok])
    y = np.array([int(r["first_gap_tick"]) >= CUTOFF for r in ok], dtype=int)
    train = np.array([int(r["seed"]) < 2200 for r in ok])
    test = ~train
    output = dict(
        cutoff_tick=CUTOFF,
        excluded_early=len(rows) - len(ok),
        training=int(train.sum()),
        evaluation=int(test.sum()),
        train_events=int(y[train].sum()),
        test_events=int(y[test].sum()),
        models={},
    )
    output["models"]["constant"] = dict(
        rate=float(y[train].mean()),
        **metrics(y[test], np.full(test.sum(), y[train].mean())),
    )
    for name, size in [("load", 1), ("wrists", len(FEATURES))]:
        intercept, coef = fit(x[train, :size], y[train])
        p = expit(intercept + x[test, :size] @ coef)
        output["models"][name] = dict(
            intercept=round(float(intercept), 8),
            coef={k: round(float(v), 8) for k, v in zip(FEATURES, coef)},
            **metrics(y[test], p),
        )
    return output


if __name__ == "__main__":
    path = OUT / "wrist_features.csv"
    if "--extract" in sys.argv:
        rows = [extract(s, c) for s in SEEDS for c in ("original", "damped")]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open() as f:
        stats = learn(list(csv.DictReader(f)))
    if "--extract" in sys.argv:
        dump(OUT / "warning.json", stats)
    else:
        old = json.loads((OUT / "warning.json").read_text())
        for m in ("constant", "load", "wrists"):
            for k in ("auc", "brier", "alerts", "true_alerts"):
                assert old["models"][m][k] == stats["models"][m][k]
    print(stats)
