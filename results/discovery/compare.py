"""Verify paired inputs, pre-intervention states, and current source provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np

from core.record import dump, sha

OUT = Path('results/discovery')
ROOT = Path('runs/worldbench/cafe/discovery/paired')


def read(path):
    return json.loads(path.read_text())


def compare(seed):
    left, right = [ROOT / mode / str(seed) for mode in ('heuristic', 'compliant_release')]
    m, n = [read(p / 'meta.json') for p in (left, right)]
    assert m['stress'] == n['stress'] and m['mujoco'] == n['mujoco']
    files = ['policies/heuristic_v2.py', 'policies/discovery.py',
             'core/robot.py', 'core/record.py', 'core/audit.py',
             'worlds/cafe/physics.py', 'worlds/cafe/audit.py']
    for src in files:
        if src == 'worlds/cafe/physics.py':
            # Recorder hashes disk each trial, unlike the single Python import.
            old = sha(OUT / 'physics_at_import.py.txt')
            new = sha(src)
            assert m['sources'][src] == (old if seed <= 208 else new)
            assert n['sources'][src] == (old if seed < 208 else new)
        elif src == 'core/audit.py':
            # The historical runner predates the one-word mystery registration.
            # Require byte-for-byte equality after reversing only that addition.
            legacy = Path(src).read_bytes().replace(b"'server_rack','mystery')",b"'server_rack')")
            assert m['sources'][src] == n['sources'][src]
            assert m['sources'][src] in (sha(src),hashlib.sha256(legacy).hexdigest())
        else:
            assert m['sources'][src] == n['sources'][src] == sha(src), src
    assert n['driver_sha256'] == sha('scripts/discovery.py')
    with np.load(left / 'trajectories.npz') as a, np.load(right / 'trajectories.npz') as b:
        for field in ('qpos', 'qvel', 'ctrl', 'sensors'):
            assert np.array_equal(a[field][:237], b[field][:237]), (seed, field)
        first = np.flatnonzero(np.any(a['ctrl'] != b['ctrl'], axis=1))
    u, v = [read(p / 'results.json') for p in (left, right)]
    return dict(seed=seed, baseline=u['verified'], candidate=v['verified'],
                first_changed_control_s=float(first[0]/60) if len(first) else None,
                unsupported=[u['unsupported_steps'], v['unsupported_steps']],
                peak_tilt_deg=[u['peak_tilt_deg'], v['peak_tilt_deg']])


if __name__ == '__main__':
    rows = [compare(i) for i in range(200, 210)]
    dump(OUT / 'pairs.json', dict(
        baseline=sum(r['baseline'] for r in rows),
        candidate=sum(r['candidate'] for r in rows),
        gains=[r['seed'] for r in rows if r['candidate'] and not r['baseline']],
        losses=[r['seed'] for r in rows if r['baseline'] and not r['candidate']],
        rows=rows))
