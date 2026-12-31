# Warehouse tactile grip pilot

The archived tactile runs on 100–109 passed 3/10. All 16 unsupported steps came before the first shelf load above 1 N. Nine were at steps 1204–1261 (2.01–2.10 s), shortly after lift began. Seed 100 lost the left palm at step 1678 while the right still carried 25.63 N of normal force. Seed 101 lost the right palm at step 1207 with 24.83 N on the left. Simply delaying shelf release would miss these events.

The candidate inherits the blind transfer controller. It feeds the previous 600 Hz tick’s summed vertical wrist load, filtered and corrected for hand weight by the baseline, into the existing grip adjustment. Above 6 N of total load, each additional newton adds 0.35 N to the grasp command, capped at 6 N of extra squeeze per palm. The command relaxes when the shelf takes the weight. The original squeeze envelope still gates it. Neither controller receives box dimensions or camera input.

For development diagnostics, the script observes local arrays at return from the original offline audit, then checks the event count against its verdict. No thresholds or physics were changed. The paired run checks identical specifications and relevant source hashes, and compares the recorded joint state, controls and wrist sensors through the full 10-step blocks preceding the first positive adjustment.

## Reproduce

From the project root with the matched tactile archives present, use a fresh discovery output folder. The recorder refuses to overwrite trajectories.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.warehouse_discovery inspect
.venv/bin/python -m scripts.warehouse_discovery paired
```

The files `dev.json` and `paired.json` contain development gap indices and paired audit results respectively. Each run under `runs/worldbench/warehouse/discovery` includes metadata, trajectory and audit hashes in the evidence bundle. The candidate also records the driver hash and a 600 Hz `grip_delta` trace.

## Fresh starts 220–225

The baseline passed 4/6 and the candidate passed 5/6. Seed 220 changed from failure to success, removing two unsupported steps. Seed 223 dropped from five unsupported steps to one at step 2356 during the pivot, which still fails. All other runs passed. Only one paired verdict changed. This small sample cannot establish a general advantage. Keep this pilot separate from the leaderboard.

All 12 trajectories were scored again after the paired run. The file `events.json` contains those per-run diagnostics from `inspect_trial` on each fresh trial folder.

## Independent repeat on 20 further starts

We froze the same wrist-load rule after the six-start pilot and ran seeds 300–319. Both variants had identical starts, unknown carton dimensions and hidden mass. No Astra observer was involved during execution.

| Controller | Verified | Physics steps missing required support |
|---|---:|---:|
| Original tactile | 11/20 | 33 |
| Load-sensitive squeeze | 16/20 | 5 |

Five individual starts improved (302, 305, 315, 316, 317). None regressed. The intervention still failed on 303, 314, 318 and 319. A step is 1/600 s. The counts sum over trials and need not be consecutive. These observations concern one workcell and one control law. With only five discordant pairs, the exact two-sided paired sign test yields 0.0625. This is a promising direction for a larger test.

[Paired results and trajectory hashes](repeat.csv) · [Frozen control rule](../../scripts/warehouse_discovery.py) · [Repeat driver](../../scripts/warehouse_repeat.py)

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.warehouse_repeat
```
