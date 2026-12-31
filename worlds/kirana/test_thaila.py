"""Check the pack ledger independently of the delivery verdict."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from .counter import bagged_in_sequence, checkout
from .service import plan
from .thaila import order_stock

ROOT = Path("results/kirana/thaila")


def read(key):
    return json.loads((ROOT / key / "meta.json").read_text())


class ThailaTests(unittest.TestCase):
    def test_control(self):
        movie, control = read("film"), read("control")
        with (
            np.load(ROOT / "film/controls.npz") as a,
            np.load(ROOT / "control/controls.npz") as b,
        ):
            np.testing.assert_array_equal(a["start"], b["start"])
        expected = plan(42)
        order_stock(expected)
        for key, data in [("film", movie), ("control", control)]:
            for o in data["tickets"]:
                del o["events"]
            self.assertEqual(data["tickets"], expected)
            entries = [v for r in data["results"] for v in r["bagging"]]
            self.assertEqual(len(entries), 18)
            self.assertEqual(
                sum(e["entered_s"] is not None for e in entries),
                18 if key == "film" else 0,
            )
            self.assertEqual(
                sum(r["passed"] for r in data["results"]), 5 if key == "film" else 0
            )
            self.assertEqual(
                checkout(read(key)),
                json.loads((ROOT / key / "receipts.json").read_text()),
            )

    def test_corrupt_record_never_billed(self):
        for field, value in [
            ("contact_s", None),
            ("contact_s", 99),
            ("travel_cm", 6.49),
            ("entered_s", 0),
            ("sku", -1),
        ]:
            meta = read("film")
            event = meta["results"][0]["bagging"][0]
            event[field] = value
            self.assertFalse(
                bagged_in_sequence(meta["tickets"][0], meta["results"][0]["bagging"])
            )
            row = next(row for row in checkout(meta) if row["lane"] == 1)
            self.assertFalse(row["delivered"])
            self.assertEqual(row["simulation_rupees"], 0)

    def test_paired(self):
        for key in ("fresh", "spaced"):
            with (ROOT / key / "trials.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 50)
            for seed in range(1300, 1310):
                data = json.loads((ROOT / key / f"orders-{seed}.json").read_text())
                expected = plan(seed)
                order_stock(expected, spaced=key == "spaced")
                if "error" in data:
                    self.assertEqual(data["tickets"], expected)
                    self.assertEqual(data["receipts"], [])
                    invalid = [q for q in rows if q["seed"] == str(seed)]
                    self.assertEqual(len(invalid), 5)
                    for row in invalid:
                        self.assertEqual(row["error"], data["error"])
                        self.assertEqual(row["passed"], "")
                    continue
                self.assertEqual(checkout(data), data["receipts"])
                for o, r, row in zip(
                    data["tickets"],
                    data["results"],
                    [q for q in rows if q["seed"] == str(seed)],
                    strict=True,
                ):
                    self.assertEqual(str(r["passed"]), row["passed"])
                    self.assertEqual(str(o["order"]), row["order"])
                    self.assertEqual(r["passed"], all(r["checks"].values()))
                    self.assertEqual(
                        r["checks"]["bagged_by_hand"],
                        bagged_in_sequence(o, r["bagging"]),
                    )
                    del o["events"]
                self.assertEqual(data["tickets"], expected)
