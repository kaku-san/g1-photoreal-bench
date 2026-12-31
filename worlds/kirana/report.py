"""Summarize matched stores. Python 3 and numpy."""
from pathlib import Path
import csv, json
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root/'results/kirana'
def report(filename, policies, seeds, baseline):
    rows = list(csv.DictReader((out/filename).open()))
    assert len(rows) == len(policies)*2*len(seeds)
    rng = np.random.default_rng(31)
    indices = rng.integers(0, len(seeds), size=(10000, len(seeds)))
    results = {}
    for rush in ('false','true'):
        group = results[rush] = {}
        for policy in policies:
            values = [r for r in rows if r['policy']==policy and r['rush']==rush]
            assert [int(r['seed']) for r in values] == list(seeds)
            assert all(int(r['orders'])==320 for r in values)
            rate = np.array([float(r['onTime'])/3.2 for r in values])
            if policy == baseline:
                reference = rate
            delta = rate - reference
            bounds = np.percentile(delta[indices].mean(axis=1), [2.5,97.5])
            entry = group[policy] = {k:round(np.mean([float(r[k]) for r in values]).item(),3)
                                       for k in list(values[0])[3:]}
            entry.update(pct=round(rate.mean().item(),3), gain=round(delta.mean().item(),3),
                         ci=bounds.round(3).tolist(), wins=int(sum(delta>0)), ties=int(sum(delta==0)),
                         losses=int(sum(delta<0)))
            print(rush,policy, *(entry[k] for k in ('pct','gain','ci','wins','median','p90','walk','setup','refills')))
    return results

if __name__ == '__main__':
    stats = report('shifts.csv',['fixed','frequency','pairs','light'],range(1100,1200),'fixed')
    (out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    dispatch = report('dispatch.csv',['pairs','dispatch'],range(2100,2200),'pairs')
    (out/'dispatch.json').write_text(json.dumps(dispatch,indent=2)+'\n')
    guard = report('guard.csv',['pairs','dispatch','guarded'],range(4100,4200),'pairs')
    (out/'guard.json').write_text(json.dumps(guard,indent=2)+'\n')
