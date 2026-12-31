"""Independent playback, motion, evidence and channel controls."""

import unittest
import json
import csv
import numpy as np
from scripts import (
    blackout as first,
    blackout_calibration as second,
    blackout_retry as third,
    blackout_alternate as last,
)
from worlds.blackout.physics import simulate, pulses, basis, TYPES
from studio.blackout import replay


class Checks(unittest.TestCase):
    def test_reports(self):
        for module, stem, name in [
            (first, "trials", "results"),
            (second, "followup", "followup"),
            (third, "retries", "retries"),
            (last, "alternation", "alternation"),
        ]:
            with (first.OUT / (stem + ".csv")).open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(
                module.analyze(records),
                json.loads((first.OUT / (name + ".json")).read_text()),
            )

    def test_transmission(self):
        for kind in TYPES:
            a, b = basis(kind, [12345])
            code = np.random.default_rng(15).uniform(0, 2, (4, 12))
            x, acc, delta = simulate(kind, [12345] * 4, pulses(code))
            np.testing.assert_allclose(
                acc.reshape(4, 75, 10).mean(-1), code @ a[0].T, atol=1e-10
            )
            np.testing.assert_allclose(
                first.peak(b, code)[0], abs(delta).max((1, 2)), atol=1e-6
            )
            _, off, _ = simulate(kind, [12345], np.zeros((1, 750)))
            self.assertFalse(off.any())
            self.assertFalse(np.allclose(basis(kind, [12345], first_link=0.8)[0], a))

    def test_reproduction(self):
        _, out = replay()
        self.assertEqual([r[2] for r in out], [4, 2])
        with (first.OUT / "alternation.csv").open() as f:
            saved = list(csv.DictReader(f))
        for k, start in zip(TYPES, [11000, 12000, 13000]):
            got = list(last.block(k, start))
            for row, ref in zip(
                got,
                [r for r in saved if int(r["seed"]) in range(start, start + 10)],
                strict=True,
            ):
                for key in ["method", "case", "target", "pred", "seed"]:
                    self.assertEqual(str(row[key]), ref[key])

    def test_reject_identical_windows(self):
        noise = np.random.default_rng(7).normal(size=(1, 1, 5, 75))
        templates = np.random.default_rng(42).normal(size=(1, 4, 75))
        self.assertTrue(
            (last.difference(np.repeat(noise, 4, axis=0), templates) == 4).all()
        )
