"""From project root run .venv/bin/python -m results.discovery.evidence."""
import csv
import json
from pathlib import Path

import numpy as np

from core.audit import score

ROOT = Path('runs/worldbench/cafe')
OUT = Path('results/discovery')


def trace(folder):
    info = json.loads((folder / 'meta.json').read_text())
    names = info['body_names']
    verdict = score(folder)
    with np.load(folder / 'trajectories.npz') as a:
        z = a['watch_xpos'][:, 0, 2]
        c = a['contacts']
        i, j = np.asarray(info['geom_bodyid'])[c[:, 1:3].astype(int)].T
        item = names.index('item')

        def load(prefix):
            matches = np.array([name.startswith(prefix) for name in names])
            mask = (matches[i] & (j == item)) | (matches[j] & (i == item))
            return np.bincount(c[mask, 0].astype(int), weights=c[mask, 9], minlength=len(z))

        hand = load(('right_hand_', 'right_wrist_yaw_link'))
        tray = load('tray')
        gaps = np.flatnonzero(np.maximum.accumulate(z > .825) & (hand <= .001)
                              & (tray <= .001) & (load('source') <= .001))
        assert len(gaps) == verdict['unsupported_steps']
        sensor = info['sensor_adr'][info['sensor_names'].index('right_force')] + 2
        force = a['sensors'][:, sensor]
        first = np.flatnonzero(tray > .001)
        row = dict(seed=info['seed'], mode=info['mode'], verified=verdict['verified'],
                   land_step=first[0] if len(first) else '', gaps=' '.join(map(str, gaps)),
                   min_fz_N=round(force[234:270].min(), 3),
                   seat_mm=round(a['release_trace'][-1, 2]*1000, 3) if 'release_trace' in a else 11,
                   peak_tilt_deg=round(verdict['peak_tilt_deg'], 3), path=str(folder),
                   sha256=verdict['sha256'])
        return row, [(info['seed'], info['mode'], k, hand[k], tray[k], force[k//10])
                     for k in range(2340, 2820)]


if __name__ == '__main__':
    with (OUT / 'events.csv').open('w') as summary, (OUT / 'contact.csv').open('w') as timeline:
        stamps = csv.writer(timeline)
        stamps.writerow(['seed', 'mode', 'step', 'hand_N', 'tray_N', 'wrist_fz_N_at_prior_10_step_boundary'])
        folders = [ROOT / 'smoke/heuristic' / f'{seed:03}' for seed in (3,5,7,0,1,2)]
        folders += sorted(p.parent for p in (ROOT / 'discovery').glob('*/*/*/results.json'))
        for index, path in enumerate(folders):
            row, values = trace(path)
            if not index:
                table = csv.DictWriter(summary, fieldnames=row)
                table.writeheader()
            table.writerow(row)
            stamps.writerows(values)
