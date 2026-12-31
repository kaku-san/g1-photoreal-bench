# Can a humanoid tell how to carry a sealed box?

**The small lift helped. Using the weight estimate to change the grip added no clear benefit.** On the same 1,000 cartons, a direct lift with load feedback passed 449 times. Lifting in two stages passed 532 times. With the same two-stage motion and a new grip based on the estimated weight, the count was 528.

[Watch the paired replay](../../gallery/mystery.mp4) · [Frozen protocol](https://github.com/kaku-san/g1-photoreal-bench/blob/0a307881acd04847b5b04e8eaa7101f7427f47d8/results/mystery/PROTOCOL.md) · [All 6,000 trial records](trials.csv) · [Six complete recordings](../../showcase/mystery) · [Reproduce](#reproduce)

[![A recorded 3.70 kg carton moves from a trolley to a shelf. Its hidden weight slides on the left and is restrained on the right.](../../gallery/mystery.png)](../../gallery/mystery.mp4)

### What the robot knew

A standing Unitree G1 takes a carton off a trolley, turns its torso and sets the carton on a shelf. Every carton looks the same. We change the mass, how far its center of mass is from the middle, how slippery its surface is and whether a weight can slide inside. The robot knows the route. It receives its own pose, joint velocities and wrist forces. It never receives the true contents, the material budget, the simulator's contact list or a success signal.

All six strategies use the same balance controller, grip pressure adjustment and hand pads. We wrote the control rules. There is no VLA, Astra, walking or camera-based planning in this experiment. The only model trained here is the separate warning model below.

A **placement** means the robot set the carton down and let go on the shelf. **Verified** adds the existing [warehouse checks](../../worlds/warehouse/audit.py), including standing balance, no outside assistance and continuous support. When neither the trolley nor the shelf supports the box, both hands must maintain opposing contact. Even one missed check at 600 Hz fails. **Clean** also limits internal rail excursion and the highest 50 ms average of contact force per hand. A force limit is a scoring proxy. The virtual box cannot actually crush.

## 1 · Does feeling the weight improve the transfer?

Each row includes all 1,000 matched starts, including drops. The last two columns repeat scoring after changing only the force limits. The nominal budgets are 33 N per hand for fragile and mixed cases and 54 N otherwise.

| Strategy | Placed | Verified | Clean | 10% stricter | 10% looser |
|---|---:|---:|---:|---:|---:|
| Standard grip | 892 | 465 | 465 | 336 | 465 |
| Stronger grip | 926 | 539 | 488 | 403 | 539 |
| Live load feedback | 929 | 548 | 449 | 412 | 548 |
| Two-stage lift with live feedback | 930 | 601 | **532** | **458** | **601** |
| Same lift with estimated weight and imbalance | 923 | 593 | 528 | 454 | 593 |
| Estimate plus a grip reflex | 923 | 595 | 518 | 454 | 594 |

![Clean transfers and results by carton family](../../gallery/mystery-results.svg)

The **two-stage lift** raises the hands about 3 cm, holds briefly, then completes the lift more slowly. That changes the acceleration profile and adds 1.07 s before the turn. The comparison cannot separate those two effects. Both short-lift controllers receive the same wrist signals. Only one uses the estimated mass and left/right imbalance to replace the grip adjustment. Their payload positions and wrist telemetry matched up to that decision on all 1,000 starts.

![Five matched comparisons showing both gains and regressions](../../gallery/mystery-pairs.svg)

- The two-stage lift turned **91 failures into passes** and lost 8 passes relative to direct live feedback. The net improvement was **8.3 percentage points**, with a 95% paired interval of 6.6 to 10.0. Compare [a gain](../../showcase/mystery/10512) and [a regression](../../showcase/mystery/10521).
- Acting on the estimate gained one pass and lost five compared with the identical lift. The difference was −0.4 points (interval −0.9 to 0.0, adjusted p = 0.438). This small difference leaves the value of other estimation methods open.
- The extra reflex activated 404 times. It gained zero clean transfers and lost ten. It can squeeze harder briefly. It cannot retrieve a dropped box.
- Live feedback beat standard grip on verification by 83 cases, then lost 99 of its verified transfers to the force rule. Its comparison with a stronger constant grip changes direction when the budget moves. The two-stage lift leads at all three budgets.

**Could it weigh the carton?** The median wrist readings gave a mean absolute error of 124 g, with 728 of 1,000 estimates within 100 g. In an exploratory split, the 913 cartons that rose at least 20 mm had 53 g mean absolute error. The 87 that rose less had 865 g error. If the trolley still supports a carton, the wrists can feel only part of the load. This association does not establish why every estimate failed.

[Statistics and all five tests](stats.json) · [Controller code](../../worlds/mystery/control.py) · [Scene generator](../../worlds/mystery/scene.py) · [Scorer](../../worlds/mystery/audit.py)

## 2 · Could the packaging matter more?

All six strategies scored zero on both the freely sliding and combined challenge families. We ran two additional studies with **different starts**. These tests use direct live feedback throughout. Their scores stay separate from the six-way comparison.

**90 matched pairs.** Increasing resistance to sliding raised clean transfers from 19 to 58. It gained 39 and lost none. Median internal travel range fell from 156.6 mm to 0.08 mm. The result differed by family.

| Condition | Original | Restrained |
|---|---:|---:|
| Freely sliding weight | 0/30 | 28/30 |
| Weight on a stronger spring | 19/30 | 30/30 |
| Heavy, slippery and shifting | 0/30 | 0/30 |

**30 fresh heavy, slippery cartons.** We tested four combinations, with the same robot movement rules. Grippier palms got every carton onto the shelf, but all 30 transfers still had a support gap. Combining the grippier palms with the restraint kept support throughout in 28 cases. The other two cartons landed too, but missed two checks and one check respectively.

![Every matched result for the four grip and packing combinations](../../gallery/mystery-packing.svg)

| Change | Released on shelf | Clean |
|---|---:|---:|
| Original | 13/30 | 0/30 |
| Restrained load only | 12/30 | 0/30 |
| Grippier palms only | 30/30 | 0/30 |
| Both changes | 30/30 | **28/30** |

The two changes together gained 93.3 percentage points over either alone (paired bootstrap interval 83.3 to 100). The sample deliberately concentrates on difficult cases. **28/30 is not a general success rate.** These interventions model very strong damping and a particular friction setting. Both need physical validation.

[Additional test designs](EXPLORATORY.md) · [180 packing runs](packing.csv) · [120 follow-up runs](interaction.csv) · [Packing statistics](packing.json) · [Four-way analysis](interaction.json)

## 3 · Can a learned warning arrive in time?

We trained a small logistic regression to estimate the probability of a first support gap after 2.65 s, just before turning. It sees 350 ms of filtered wrist readings. We split by carton design, keeping the two conditions of a pair together. Of 180 packing runs, 60 had already lost support before the decision. These were all the heavy, slippery cases. They remain failures in the packing study. The warning task had 80 eligible training runs and 40 held-out runs, with 16 later failures.

| Predictor | Correct warnings | False alarms | Brier loss ↓ | ROC AUC ↑ |
|---|---:|---:|---:|---:|
| Training failure rate | 0/16 | 0 | 0.244 | 0.500 |
| Vertical load alone | 7/16 | 7 | **0.237** | 0.602 |
| Six wrist features | 7/16 | 9 | 0.250 | **0.628** |

Brier loss measures average squared probability error. AUC measures how often a riskier case ranks above a safer case. At a 50% alert threshold, the larger model missed nine failures and raised nine false alarms. It ran offline and never changed a command. **The next experiment should detect a bad grip during the initial lift**, while the trolley can still support the carton. Test a controlled set-down and second grasp against stopping and continuing, on fresh starts.

[Feature table](wrist_features.csv) · [Model coefficients and scores](warning.json) · [Training code](../../scripts/mystery_warning.py)

## Reproduce

From the repository root on Python 3.12 with uv, Git, FFmpeg and ffprobe installed, run the following commands. The setup step downloads the pinned G1 model and dependencies. The check runs locally without a GPU, a Hugging Face account or any private recordings.

```sh
sh setup.sh
./scripts/check_mystery.sh
.venv/bin/python -m scripts.mystery_charts
```

For a new six-way comparison on one previously published start, use the command below. No paid compute is launched. It writes around 60 MB under `runs/mystery/example/10512`. Use a new tag for fresh output. The full sweep uses `--first 10000 --count 1000` and about 60 GB.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m worlds.mystery.run --first 10512 --count 1 --workers 1 --tag example
```

The [two-stage replay](../../showcase/mystery/10512) can be compared with the fresh run. Floating-point contact simulations can diverge across hardware. Check verdicts and event times before comparing the paths. The study uses MuJoCo 3.3.2, a G1 model from [Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9) and this repository's [balance controller](../../policies/wbc_balance.py), [warehouse](../../worlds/warehouse) and [mystery controllers](../../worlds/mystery).

- Rebuild the packing panel with `python -m scripts.mystery_packing`, and the four-way follow-up with `python -m scripts.mystery_interaction`, using the project environment. The local intervention files record the effective settings. Run `python -m scripts.mystery_warning --extract` after generating the packing panel to extract features and fit the warning model. The standard check refits from the public feature table.
- Render the paired diagnostic film with `python -m studio.mystery_replay` using the published 2003 recordings and FFmpeg. This needs Arial and Courier New on macOS or Liberation fonts on Linux. The two internal load markers are explanatory overlays driven by recorded rail coordinates. Red marks are computed at physics frequency. This is a wireframe reconstruction, with a short hold at the end.
- The public [archive manifest](evidence.json) records hashes and seed membership. A second pass checked the archive hashes and each raw trajectory and metadata file for all 6,000 runs. Six complete examples are published. The remaining raw archives are private. Every scorecard, the analysis and the simulator code are public.

### What changed after the freeze?

The [protocol commit](https://github.com/kaku-san/g1-photoreal-bench/commit/0a307881acd04847b5b04e8eaa7101f7427f47d8) preceded the main test. Two interrupted submissions encountered a JSON upload issue. The [execution commit](https://github.com/kaku-san/g1-photoreal-bench/commit/9c1903be11dfece533d21dd29a501a9bc7efe2ba) fixed serialization and shortened the timeout. No partial block was mixed into the 1,000 matched cases.

The logger stores filtered force after each update. The decision uses the previous completed update. The [archive audit](../../scripts/mystery_archive.py) reconstructed the exact input window from each probe recording and verified all 1,000 resulting commands at tick 1668. The public table preserves the original diagnostic as `post_filter_mass_kg` alongside the corrected `mass_estimate_kg`. The largest difference was 30.2 g. The short-lift branches shared the same recorded pre-decision signals. Seed metadata checks now allow an absolute difference of 10⁻¹⁴ for cross-platform rounding. Neither correction changes commands, physics, or transfer scores.

### Limits

The population is an equal mixture of ten designed stress cases. A single match uses one generated carton, and the six methods are paired observations. The bootstrap resamples entire pairs within families. The 6,000 runs do not represent 6,000 independent cartons. The controller receives simulated robot state and idealized wrist feedback. Short support gaps are sensitive to numerical contacts and the chosen threshold. Hand contact, actuator loads, and applied forces have different recording rates. The agency of the robot is limited to feedback around a known route. Unknown geometry, real sensors, walking with a load, long-horizon recovery and physical validation remain open.
