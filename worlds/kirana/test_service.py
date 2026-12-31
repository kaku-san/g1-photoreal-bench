"""Offline checks against the published checkout records."""

import csv
import json
import unittest
from pathlib import Path

from .counter import allocate, checkout
from .service import plan

BASE = Path("results/kirana/service")


class ServiceTests(unittest.TestCase):
    def test_allocation(self):
        # First arrival can use either counter, second needs stock held only in 1.
        guests = [{"items": [{"id": k}], "order": k, "arrival": k} for k in [1, 2]]
        stores = [
            {"lane": 1, "slots": [{"id": 1}, {"id": 2}]},
            {"lane": 2, "slots": [{"id": 1}]},
        ]
        self.assertEqual([x["order"] for x in allocate(guests, stores)], [2, 1])
        with self.assertRaises(ValueError):
            allocate(guests, stores[:1])

    def test_wrong_guest_or_contents(self):
        meta = json.loads((BASE / "updated/meta.json").read_text())
        meta["results"][0]["received"].pop()
        self.assertEqual(
            next(r for r in checkout(meta) if r["lane"] == 1)["simulation_rupees"], 0
        )
        meta["results"][1]["guest"] = "Wrong person"
        with self.assertRaises(ValueError):
            checkout(meta)

    def test_replays(self):
        for path in [BASE / "film", BASE / "updated"]:
            meta = json.loads((path / "meta.json").read_text())
            self.assertEqual(
                checkout(meta), json.loads((path / "receipts.json").read_text())
            )
            for order in meta["tickets"]:
                del order["events"]
            self.assertEqual(meta["tickets"], plan(meta["seed"]))

    def test_trials(self):
        def read(key):
            with (BASE / key / "trials.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 50)
            for seed in sorted({r["seed"] for r in rows}):
                record = json.loads((BASE / key / f"orders-{seed}.json").read_text())
                self.assertEqual(checkout(record), record["receipts"])
                for o, r, row in zip(
                    record["tickets"],
                    record["results"],
                    [v for v in rows if v["seed"] == seed],
                    strict=True,
                ):
                    self.assertEqual(row["order"], str(o["order"]))
                    self.assertEqual(row["passed"], str(r["passed"]))
                    self.assertEqual(
                        sorted(v["id"] for v in o["items"]), r["requested"]
                    )
                    self.assertEqual(
                        sorted(map(int, row["received"].split())), r["received"]
                    )
            return rows

        first, second, other = map(read, ["initial", "clearance", "fresh"])
        self.assertEqual(sum(r["passed"] == "True" for r in first), 48)
        for a, b in zip(first, second, strict=True):
            for k in [
                "seed",
                "lane",
                "guest",
                "order",
                "requested",
                "distance",
                "speed",
                "arrival",
            ]:
                self.assertEqual(a[k], b[k])
        self.assertTrue(
            {r["seed"] for r in first}.isdisjoint({r["seed"] for r in other})
        )
        self.assertEqual(sum(len(r["received"].split()) for r in second + other), 351)
        self.assertTrue(
            all(r["passed"] == "True" and r["retouch_at"] == "" for r in second + other)
        )
