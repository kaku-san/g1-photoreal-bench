"""Compact coffee transfer settings for the simulated G1, in SI units and radians."""

import json
from pathlib import Path


def controller(variant):
    baseline = dict(
        x=0.109,
        y=0.052,
        rim=0.023,
        thumb=-0.12,
        bend=-0.96,
        curl=1.04,
        tip=0.87,
        pace=1.0,
        lift=0.087,
        seat=0.0,
    )
    if variant == "original":
        return baseline
    if variant in ("seated", "gentle"):
        fit = Path(__file__).with_name("heuristic-results") / "fit.json"
        seat = json.loads(fit.read_text())["extra_offset_mm"] * 0.001
        # Second candidate: remove the 2 mm margin to reduce landing force.
        if variant == "gentle":
            seat = max(0.0, seat - 0.002)
        return dict(baseline, seat=seat)
    raise ValueError(variant)
