"""Offline diagnostics and a paired, tactile-only release experiment."""
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from core.audit import score
from core.record import Recorder, dump, sha
from worlds.warehouse.physics import Transfer, run, sample_seed, build_mjcf
from worlds.warehouse.audit import audit_trial

ROOT = Path('runs/worldbench/warehouse')
OUT = Path('results/warehouse_discovery')


def inspect_trial(folder):
    # Capture existing audit arrays at return, without duplicating its thresholds.
    data = {}
    def collect(frame, event, arg):
        if frame.f_code is audit_trial.__code__ and event == 'return':
            a = frame.f_locals
            gaps = np.flatnonzero(a['loss'])
            bay = a['bay']
            data.update(gaps=gaps, first_bay=int(np.flatnonzero(bay > 1)[0]),
                        peak_bay=bay.max(), samples=[])
            for k in gaps:
                data['samples'].append(dict(step=k, palm_N=[v[k] for v in a['hands']],
                                            shelf_N=bay[k-1:k+2]))
    old = sys.getprofile()
    try:
        sys.setprofile(collect)
        result = score(folder)
    finally:
        sys.setprofile(old)
    assert result['unsupported_steps'] == len(data['gaps'])
    return dict(seed=result['seed'], verified=result['verified'], **data)


if __name__ == '__main__' and sys.argv[1] == 'inspect':
    dev = [inspect_trial(ROOT / 'matched/tactile' / str(i)) for i in range(100, 110)]
    dump(OUT / 'dev.json', dev)
    for row in dev:
        print(row['seed'], row['gaps'], row['first_bay'], row['samples'][:1])


class LoadGrip(Transfer):
    """Tighten grip under vertical load, unwind as the shelf takes weight."""
    def act(self, d, step, delta=0):
        # Use previous tick's filtered, hand-weight-corrected wrist loads.
        self.extra = float(np.clip(0.35 * (sum(self.load) - 6.0), 0.0, 6.0))
        return super().act(d, step, self.extra)


def candidate(folder, seed):
    spec = sample_seed(seed)
    m = mj.MjModel.from_xml_string(build_mjcf(spec))
    d = mj.MjData(m)
    controller = LoadGrip(m, d, None, True)
    watch = ['box', 'trolley', 'pelvis', 'left_ankle_roll_link',
             'right_ankle_roll_link', 'shelf']
    rec = Recorder(m, folder, 'warehouse', seed, 'load_grip',
                   meta=dict(spec=spec, torque_limits=m.actuator_forcerange.copy(),
                             known_dimensions=False, foot_friction=1.0,
                             driver_sha256=sha(__file__)), watch=watch)
    for step in range(4380):
        d.ctrl[:] = controller.act(d, step)
        rec.rows['grip_delta'].append(controller.extra)
        mj.mj_step(m, d)
        rec.capture(d, controller.phase)
    return rec.finish()


if __name__ == '__main__' and sys.argv[1] == 'paired':
    import json
    rows = []
    for seed in range(220, 226):
        paths = [ROOT / 'discovery' / mode / str(seed) for mode in ('tactile', 'load_grip')]
        baseline = run(paths[0], seed, 'tactile')
        trial = candidate(paths[1], seed)
        a, b = [json.loads((p / 'meta.json').read_text()) for p in paths]
        assert a['spec'] == b['spec'] and not (a['known_dimensions'] or b['known_dimensions'])
        for name in ('worlds/warehouse/physics.py', 'worlds/warehouse/audit.py',
                     'policies/wbc_balance.py', 'core/record.py', 'core/audit.py'):
            assert a['sources'][name] == b['sources'][name] == sha(name)
        with np.load(paths[0] / 'trajectories.npz') as x, np.load(paths[1] / 'trajectories.npz') as y:
            first = int(np.flatnonzero(y['grip_delta'] > 0)[0])
            for key in ('qpos', 'qvel', 'ctrl', 'sensors'):
                assert np.array_equal(x[key][:first//10], y[key][:first//10])
        rows.append(dict(seed=seed, first_delta_step=first, tactile=baseline, load_grip=trial))
        dump(OUT / 'paired.json', rows)
        print(seed, [(r['verified'], r['unsupported_steps']) for r in (baseline, trial)], flush=True)
