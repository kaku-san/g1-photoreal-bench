"""Repeat the same frozen checkout with ten new synthetic rush groups."""

import csv
from pathlib import Path

from core.record import dump

from .counter import checkout
from .service import run


def experiment(baseline=False, fresh=False):
    rows = []
    out = Path("results/kirana/service") / (
        "initial" if baseline else "fresh" if fresh else "clearance"
    )
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(1200, 1210) if fresh else range(1100, 1110):
        meta = run(seed, baseline=baseline)
        dump(
            out / f"orders-{seed}.json",
            {
                "tickets": meta["tickets"],
                "results": meta["results"],
                "receipts": checkout(meta),
            },
        )
        for o, r in zip(meta["tickets"], meta["results"]):
            rows.append(
                dict(
                    seed=seed,
                    guest=o["guest"],
                    lane=o["lane"],
                    order=o["order"],
                    requested=" ".join(map(str, r["requested"])),
                    received=" ".join(map(str, r["received"])),
                    arrival=o["arrival"],
                    distance=o["dest"],
                    speed=o["speed"],
                    steps=r["steps"],
                    lift_cm=r["lift_cm"],
                    tilt_deg=r["tilt_deg"],
                    retouch_at=r["retouch_at"],
                    release_at=r["release_at"],
                    min_pelvis_cm=r["min_pelvis_cm"],
                    lowest_at=r["lowest_at"],
                    final_basket_deg=r["final_basket_deg"],
                    both_pads_pct=r["both_pads_pct"],
                    **r["checks"],
                    passed=r["passed"],
                )
            )
        print(seed, sum(r["passed"] for r in rows), "of", len(rows), flush=True)
    with (out / "trials.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--baseline", action="store_true")
    variant.add_argument("--fresh", action="store_true")
    experiment(**vars(parser.parse_args()))
