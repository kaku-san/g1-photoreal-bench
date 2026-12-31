# How far should the wrist lower the cup?

Astra 6.3 worked as a coding agent here. It inspected simulated trajectories, wrote a small rule, tested it, then revised it after checking landing force. The executable policy at evaluation time is ordinary Python. No model inference is needed during this experiment. This is separate from any live-supervision study.

![Two rows comparing the timing of finger and table contact for moving seed 02](contact-timeline.png)

In moving trial 02 the original hand let go while the cup was still above the table. For two samples the simulator measured neither finger nor table support. The revised hand kept contact for 11 samples after the cup reached the target. The bead and upright checks alone gave both trials the same score.

## Development results

| Extra descent | Verified | Clean landings | Median sampled peak load |
|---|---:|---:|---:|
| 0 mm | 0/8 | 8/8 | 7.68 N |
| 12 mm | 8/8 | 8/8 | 14.80 N |
| 10 mm | 8/8 | 8/8 | 8.26 N |

The 10 mm setting retained the verified placements and reduced the median sampled peak by 44% relative to the first correction. Its median was still above the original. Both corrections affect the desired wrist height. Neither changes the finger force limits or teleports the cup.

## Held-out results

On four new positions, two stationary and two moving, the original verified 0/4 and the frozen 10 mm revision verified 4/4. All eight trials landed upright with all 28 beads aboard. Median sampled landing peaks were 8.26 N and 9.40 N respectively. Four tests provide limited evidence about other positions.

## What changed

The original G1 port used the Phase 10 target, 23 mm below the rim, plus the Public Skills settings. A successful pickup could still end in an early drop. At the end of the lowering motion the palm target had reached its intended height, but the cup base could still be above the destination. This is a new simulation with a different arm and hand. The earlier tabletop scores do not transfer to this test.

* **Original.** Zero extra descent. Measure the cup base height in the last 60 Hz frame of finger contact in the placement phase. See [fit.json](fit.json).
* **Seated.** Round the largest measured gap up to the next millimeter, add a 2 mm tracking margin, then cap the result at 12 mm. This moves the wrist target down through the last part of the descent. The cup and fingers are free to push back against the target.
* **Gentle.** Remove the extra 2 mm margin, since the seated runs increased the sampled table load. All other controller settings are unchanged.

Select the revision with the most verified transfers on seeds 1–8. Break ties using the lower median of the eight peak sampled table forces. Freeze the choice in [selection.json](selection.json) before running seeds 9–12.

## Reading the evidence

Each trial starts from one cup position. Seeds vary x and y within 24 and 22 mm of nominal, respectively. Odd seeds use a stationary platform. Even seeds use the moving platform. The trials share the same 83 mm cup and 28 free beads. All moving runs use the positive direction of the existing drive function. The arm gets simulator pose feedback. We did not randomize perception, cup shape or friction. The clock is simulated and runs for 5.6 seconds after settling.

A clean landing requires an upright settled placement without a tip, drop below the defined height or spilled bead. A verified transfer also requires release, withdrawal and no recorded early loss or retouch. The independent contact check looks for at least one 60 Hz observation with both finger contact and cup-to-destination normal force. Force is the peak frame sum of cup-to-destination normal forces. Brief peaks may fall between recorded frames. This is a comparison of simulation settings, not a hardware safety measurement.

[Summary](summary.json) · [Trials, raw trajectory paths and SHA-256 hashes](trials.csv) · [Controller](../heuristic.py)

## Reproduce

Run from the project root after setup. The driver reuses matching finished runs. Each trajectory and its metadata stay in `runs/heuristic/<variant>/<seed>/`. The report checks matched initial states and equal trajectory prefixes. In the first run, the recorder gained an optional 300 Hz mode while persistent evaluation workers were active. Their already-loaded recorder used 600 Hz throughout. The metadata sampled source files on disk before each trial, so five rows show the later on-disk digest. We preserved both digests. For every seed, the control commands, states, recorded contacts, tilt, phase, digit counts, targets and spill counts were byte-identical between variants until immediately before the additional descent began. We checked these stored trajectories without rerunning the simulations. The driver now captures the source digest once per worker at import. Use a fresh checkout or archive previous runs before changing the simulator.

```sh
.venv/bin/python heuristic_eval.py dev original
.venv/bin/python heuristic_fit.py
.venv/bin/python heuristic_eval.py dev seated gentle
.venv/bin/python heuristic_report.py
winner=$(.venv/bin/python -c 'import json; print(json.load(open("heuristic-results/selection.json"))["winner"])')
.venv/bin/python heuristic_eval.py held original "$winner"
.venv/bin/python heuristic_report.py
.venv/bin/python heuristic_timeline.py
```
