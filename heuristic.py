"""Compact coffee transfer settings for the simulated G1, in SI units and radians."""

import json
from pathlib import Path


def controller(variant):
    baseline = dict(x=.109, y=.052, rim=.023, thumb=-.12, bend=-.96,
                    curl=1.04, tip=.87, pace=1., lift=.087, seat=0.)
    if variant == "original":
        return baseline
    if variant in ('seated', 'gentle'):
        fit = Path(__file__).with_name('heuristic-results') / 'fit.json'
        seat = json.loads(fit.read_text())['extra_offset_mm'] * .001
        # Second candidate: remove the 2 mm margin to reduce landing force.
        if variant == 'gentle':
            seat = max(0., seat - .002)
        return dict(baseline, seat=seat)
    raise ValueError(variant)
