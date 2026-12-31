# A moving café cup, two hands and an ACT checkpoint

[Trial rows](cafe_neural_eval.csv) · [Counts and SHA-256 hashes](cafe_neural_summary.json) · [Original baseline leaderboard](worldbench_leaderboard.csv) · [Referee](../worlds/cafe/audit.py)

## Full comparison, seeds 100–199

| Controller | Opposing lift | Stable cup at end | Clean landing | Strict pass | Median peak lift |
|---|---:|---:|---:|---:|---:|
| Fine-tuned ACT | 7 | 1 | 0 | 0 | 0.98 mm |
| Vision heuristic | 100 | 100 | 75 | 75 | 95.26 mm |
| Reactive heuristic with exact rim position | 100 | 100 | 91 | 84 | 94.06 mm |
| Plain oracle | 100 | 100 | 73 | 73 | 95.31 mm |

**ACT usually missed the grasp.** The right hand or wrist touched the cup in 69 starts. In 19 the thumb and at least one finger pressed against it at the same time. Nine registered that grip above 25 mm of lift, even for a single tick. Seven accumulated the required 300 ticks (half a second) of opposing grip above that height. One cup ended stable. The model spilled beans on five starts. [Tick counts for every ACT start](cafe_act_contacts.csv) use the original contact threshold of 0.001 N per contact group. A total of 300 ticks can include separate intervals.

The reactive baseline shows why we keep two scores. Seven clean landings had unsupported intervals totaling one to nine ticks per run. Seeds 170 and 197 each failed on just one 1.67 ms sample. No score threshold was relaxed for the learned policy.

## First 30 starts, seeds 100–129

These starts are part of the 100 above. The [initial report](https://github.com/kaku-san/g1-photoreal-bench/tree/27ad009/results) was published while the other starts were running.

| Controller | Opposing lift | Stable cup at end | Clean landing | Strict pass | Median peak lift |
|---|---:|---:|---:|---:|---:|
| Fine-tuned ACT | 2 | 1 | 0 | 0 | 1.59 mm |
| Vision heuristic | 30 | 30 | 25 | 25 | 95.24 mm |
| Reactive heuristic with exact rim position | 30 | 30 | 28 | 27 | 93.67 mm |
| Plain oracle | 30 | 30 | 23 | 23 | 95.30 mm |

On seed 128, ACT lifted the cup 95.4 mm, seated it, released it and retained all 28 beans. The audit found contact with clutter on 388 physics steps. The cup ended stable, but the run missed both clean and strict criteria. On seed 115 it lifted the cup and lost support for 47 physics steps. The first 30 runs included 21 touches, three opposed grips and two qualifying lifts. This explains why low spill counts on their own are a poor measure of handling.

## What gets counted

A **stable cup** remains settled on the tray with the hand clear for the final half-second. For this comparison a **clean landing** also requires the tray to reach its target, no spilled beans and zero clutter-contact steps. This is a descriptive metric computed identically for every row. The original **strict** verdict additionally requires at least half a second of opposing lift in total, coordinated two-hand support, release without retouch, tilt and height bounds, and no unsupported in-flight tick at 600 Hz. Café scoring differs from the 200 Hz carton test.

The original [100-start table](worldbench_leaderboard.csv) has three separate entries. The reactive controller (mode `heuristic`) uses the true rim position and force-dependent grip and scores 84/100. The vision controller (`vision`) estimates the rim and scores 75/100. The plain controller (`oracle`) sees the true rim but lacks the reactive route and scores 73/100. Only the ACT starts were newly simulated. We matched the archived baseline rows by seed and used the same physics, motion of the counter, impulse and audit code. Control rates and available observations differ. This compares complete systems.

## Training and test separation

1. **Collect demonstrations on CPU.** We replayed seeds 0–79. We tried the existing teacher, a reactive approach, and retries with different pace, seating, grip and clearance settings. The teacher had access to cup geometry. It took 216 attempts to retain 80 passes, one per seed. We checked the original 600 Hz verdicts and matched all 336 actuator commands per episode to the recorded trajectories. Neither failed attempts nor test states entered training.
2. **Render the training views on the remote job.** Each pre-action simulation pose was rendered through the head and right wrist cameras with MuJoCo 3.3.2 and EGL. The private LeRobot v3 dataset has 8,960 observations at 20 Hz. Each has two 128 × 128 RGB images, 31 robot joint positions, two wrist force and torque readings (12 scalars), and a 93-value action holding three successive 31-motor commands. The dataset includes source seed for auditing. The policy does not read it.
3. **Transfer ACT.** The [pretrained ALOHA model](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f) supplied 34,185,792 shape-compatible parameter and buffer values. We used LeRobot 0.4.4, kept the visual backbone fixed, adapted the state and output layers for G1, and fine-tuned the deterministic ACT transformer on one A10G for 8,000 updates. State includes a normalized clock. The model predicts 16 observation intervals at a time. We execute the first interval of three targets and replan. This is a task-specific visuomotor policy with no language input.
4. **Freeze and run closed loop.** The job stored the checkpoint and training-only normalizers before opening the test seeds. The same reset pose initializes each simulation. All commands in the scored episode come from ACT. True poses, impulses, scene seeds and referee values stay outside the observation boundary. No frozen test result is used for tuning. SmolVLA was optional and was not run.
5. **Recheck independently.** The worker calls the existing [core audit](../core/audit.py) on every full rollout. The local collector checks archive hashes and replays the audit on downloaded data, including verification of the seeded disturbance parameters within floating-point tolerance. Full trajectories, weights, RGB data and job credentials stay out of the public repository. The comparison shows one training recipe on one task. It cannot establish the relative quality of ACT and other policy families.

## Reproduction

Use the repository's MuJoCo 3.3.2 Python environment, local robot assets, and a Python 3.12 launcher with `huggingface_hub==2.9.0`, NumPy, SciPy and MuJoCo. The job script pins its own learning environment. The dry run reads the accepted traces and creates the archive locally. Only an explicit `--launch` requests paid compute. The private job owner can fetch results using the local job record.

```bash
.venv/bin/python -m scripts.cafe_teacher --workers 3
python -m scripts.hf_train_cafe_vla
# For an existing private job
python -m scripts.cafe_collect --wait
.venv/bin/python -m scripts.cafe_compare 100
```

See [teacher](../scripts/cafe_teacher.py), [camera and rollout code](../scripts/cafe_runtime.py), [ACT training](../scripts/hf_train_cafe_vla.py) and [private launcher](../scripts/hf_private.py). Archive SHA-256 values identify the exact submitted bundles. Generated ZIP metadata, simulation timing and numerical platform differences can change file hashes on a rerun.

## Check the public release without a GPU

Run these commands from the repository root with Python 3.11 or newer. The verifier checks the recorded case IDs, splits, contact counts and summaries for both experiments. Repeating the physics audit requires the original private trajectories.

```bash
shasum -a 256 -c results/learning.sha256
python3 scripts/verify_learning.py
```

[Submitted source and weight hashes](training_provenance.json) refer to the exact private job archives. [Release hashes](learning.sha256) cover the public files. The shock trainer was reformatted after submission. Its training function has the same Python syntax tree. The shared launcher evolved between jobs, and a later change moved its EGL preflight check into the café branch. For this reason the launcher hashes differ.
