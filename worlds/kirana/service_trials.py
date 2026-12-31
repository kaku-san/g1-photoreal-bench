"""Repeat the same frozen checkout with ten new synthetic rush groups."""

import csv
import json
from pathlib import Path

from core.record import dump

from .counter import checkout
from .service import SimulationReset, plan, run


def experiment(baseline=False, fresh=False, bagging=False, spaced=False, resume=False):
    rows = []
    out = Path("results/kirana/service") / (
        "initial" if baseline else "fresh" if fresh else "clearance"
    )
    seeds = range(1200, 1210) if fresh else range(1100, 1110)
    if bagging or spaced:
        out = Path("results/kirana/thaila") / ("spaced" if spaced else "fresh")
        seeds = range(1300, 1310)
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = out / f"orders-{seed}.json"
        if resume and path.exists():
            meta = json.loads(path.read_text())
            if "error" not in meta and checkout(meta) != meta["receipts"]:
                raise ValueError(f"Invalid recorded checkout in {path}")
        else:
            try:
                meta = run(seed, baseline=baseline, bagging=bagging, spaced=spaced)
                record = {
                    "tickets": meta["tickets"],
                    "results": meta["results"],
                    "receipts": checkout(meta),
                }
            except SimulationReset as exc:
                if not (bagging or spaced):
                    raise
                from .thaila import order_stock

                tickets = plan(seed)
                order_stock(tickets, spaced)
                record = meta = {"tickets": tickets, "error": str(exc), "receipts": []}
            dump(path, record)
        if "error" in meta:
            for o in meta["tickets"]:
                rows.append(
                    {
                        "seed": seed,
                        "guest": o["guest"],
                        "order": o["order"],
                        "lane": o["lane"],
                        "requested": " ".join(
                            map(str, sorted(v["id"] for v in o["items"]))
                        ),
                        "error": meta["error"],
                    }
                )
            print(seed, meta["error"], flush=True)
            continue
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
        print(
            seed,
            sum(bool(r.get("passed")) for r in rows),
            "of",
            sum("passed" in r for r in rows),
            flush=True,
        )
    with (out / "trials.csv").open("w") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--baseline", action="store_true")
    variant.add_argument("--fresh", action="store_true")
    variant.add_argument("--bagging", action="store_true")
    variant.add_argument("--spaced", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Use existing per-seed records for an interrupted batch",
    )
    experiment(**vars(parser.parse_args()))
