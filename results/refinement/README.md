# Fine-tuning log

The original releases remain available in the [carton](../cross_load/v2) and [café](../CAFE_ACT.md) reports. This log separates development checks from simulation outcomes. All scores come from MuJoCo.

## Round 2 · Earlier grip warnings

**Better prediction did not improve strict carrying.** On 80 new loaded starts the fine-tuned controller passed 16. The first network passed 17 and the non-neural controller passed 16. No controller kept uninterrupted opposing palm contact through a successful sliding-load trial in either panel.

| Controller | Old starts 600–609, strict /80 | New starts 900–909, strict /80 | New, no drop /80 | New T1, strict /20 |
|---|---:|---:|---:|---:|
| v2 hand-written feedback | 24 | 16 | 58 | 6 |
| v2 with original TCN | 21 | 17 | 58 | 6 |
| v2 with fine-tuned TCN | 21 | 16 | 56 | 6 |

The original network could receive credit for recognizing a gap that had already started. For this round we trimmed each training and validation recording before the first loss, removed the initial incomplete history and kept the same 200 ms input and ten-tick prediction horizon. We continued from the frozen 72,950-byte checkpoint for 3,000 updates on an L4. We used only K1, G1 and H1-2, with seeds 0–17 for training and 18–19 for selection. The T1 never entered the optimizer or selection.

On 6,575 validation windows the original network caught 9 of the 63 positive windows with 26 false alarms. The highest validation F1 occurred at update 2,700, with 26 true alarms, 26 false alarms and 37 misses. F1 rose from 0.184 to 0.452. These overlapping windows can describe the same incident. The selection metric favors the candidate on this validation set. It cannot establish a benefit for the whole robot.

We froze the weights in [88ed119](https://github.com/kaku-san/g1-photoreal-bench/commit/88ed119) before the paired simulations. All motor feedback, action blending, travel stops, and 200 Hz scoring rules stayed fixed. Each panel contains four robots × ten seeds × two loads per controller. The old v2 and original network rows for seeds 600–609 come from the original release. The other 320 trials were newly simulated. T1 is held out of fitting throughout, including when the test results are disappointing.

[Training curve and hashes](shock-r2.json) · [Matched rows](carry-r2.csv) · [Counts](carry-r2-summary.json) · [Trainer](../../scripts/refine_shock.py) · [Audit wrapper](../../scripts/round_carry.py)

## Round 2 · Camera-aligned café transfers

The original ACT policy qualified for just seven lifts in 100 trials. Can it learn a small correction to a simpler predictor of where the hands should go?

The second fit selects 55 of the original 80 successful episodes that used the same approach. For each moment in the sequence, a quadratic regression estimates joint commands from the horizontal cup position. Training uses the recorded positions as labels for alignment. During simulation, the robot estimates the position from a marked rim in calibrated RGB and depth images. After 1.4 seconds it retains the last position. ACT receives two RGB images, wrist signals, joint positions and a clock to predict corrections to these commands. This approach has extra sensing and a fixed schedule. It does not isolate the effect of additional gradient updates alone.

The comparison includes the fitted map with the correction disabled. Seeds 80–89 select the strength of the ACT correction using strict passes, then stable cups, then qualifying lifts. The historical test set starts at seed 100. Only complete pairs enter the comparison.

[ACT trainer and rollout](../../scripts/refine_cafe.py) · [Private job launcher](../../scripts/round_job.py) · [Score reconstruction](../../scripts/report_round.py)

## Reproduction and privacy

The follow-up consumes the original owner's private archives in `.cache/learning`. Private weights, images, raw trajectories and account details stay out of Git. The source archives and checkpoints have SHA-256 fingerprints. Launching a paid job requires the explicit launch flag, a positive prepaid balance, no concurrent jobs, and enough remaining credit to cover the full timeout plus one minute. Original training scripts and published results are preserved. Use the original Python environments and run from the repository root.

```bash
# Existing jobs only. No new training.
.cache/launch/bin/python -m scripts.round_job shock-r2 --download
scripts/round_carry.sh
.venv/bin/python -m scripts.report_round carry-r2
shasum -a 256 -c results/refinement/SHA256SUMS
```

## Round 3 protocol · Move above the clutter

We ran one fixed reactive teacher on each training seed from 0 to 79 and retained the 63 passes. The teacher sees the exact rim during demonstration collection. It raises the open hand above the neighboring objects before descending. The 17 failures stay out of optimization. The next candidate starts from the original 80-episode ACT checkpoint with this new set for the second fit. The same regression and visual correction architecture allows a comparison with the lower approach. Both the approach and the set of successful demonstrations differ. We cannot attribute the difference to height alone.

The candidate uses the same 80–89 validation set to select between two nonzero gains, then attempts paired starts beginning at 100 with the correction enabled and disabled. The initial panel is the first 30 full pairs. Partial batches and unpaired results stay outside headline totals. A shared test set supports paired comparisons but becomes weaker evidence of generalization with repeated reuse. No test trajectory or test score enters the optimizer.

[Demonstration collector](../../scripts/cafe_high_demos.py) · [Collection manifest](overhead-demos.json) · [GPU image preparation](../../scripts/refine_overhead.py)

For a private checkout with access to the original runs, these commands regenerate demonstrations, check status and reconstruct scores from finished jobs. They do not launch GPU training.

```bash
.venv/bin/python -m scripts.cafe_high_demos
.cache/launch/bin/python -m scripts.round_status cafe-r2
.cache/launch/bin/python -m scripts.round_job cafe-r2 --download
.venv/bin/python -m scripts.report_round cafe-r2
```

## Matched café results

Each row uses the same starts within its panel. A clean landing requires a stable cup, correct tray placement, no spills and no clutter contact. Strict scoring adds the original grip, support and release checks. Each camera-aligned controller uses a quadratic map from the measured rim position and task time to 31 joint commands. Only the rows marked **+ ACT** add neural corrections to that map.

### cafe-r2 · Lower approach

**100 matched starts**, seeds 100–199. The target is 100 pairs. 0 additional unmatched attempts are excluded. The first 30, when available, are a subset. Validation used seeds 80–89 and selected a correction multiplier of 0.5.

[Rows](cafe-r2.csv) · [Training metadata, validation and counts](cafe-r2-summary.json)

| Controller · 100 starts | Opposing lift | Clean | Strict |
|---|---:|---:|---:|
| Original ACT | 7 | 0 | 0 |
| Vision heuristic | 100 | 75 | 75 |
| Reactive with exact rim | 100 | 91 | 84 |
| Plain oracle | 100 | 73 | 73 |
| Fitted map | 100 | 75 | 75 |
| Fitted map **+ ACT** | 100 | 74 | 74 |

Relative to the map alone, the ACT results included 0 additional wins and 1 additional losses under the strict rule.

| Controller · 30 starts | Opposing lift | Clean | Strict |
|---|---:|---:|---:|
| Original ACT | 2 | 0 | 0 |
| Vision heuristic | 30 | 25 | 25 |
| Reactive with exact rim | 30 | 28 | 27 |
| Plain oracle | 30 | 23 | 23 |
| Fitted map | 30 | 25 | 25 |
| Fitted map **+ ACT** | 30 | 24 | 24 |

Relative to the map alone, the ACT results included 0 additional wins and 1 additional losses under the strict rule.

### cafe-r3 · Overhead approach

**40 matched starts**, seeds 100–139. The target is 100 pairs. 10 additional unmatched attempts are excluded. The first 30, when available, are a subset. Validation used seeds 80–89 and selected a correction multiplier of 1.0.

[Rows](cafe-r3.csv) · [Training metadata, validation and counts](cafe-r3-summary.json)

| Controller · 40 starts | Opposing lift | Clean | Strict |
|---|---:|---:|---:|
| Original ACT | 3 | 0 | 0 |
| Vision heuristic | 40 | 33 | 33 |
| Reactive with exact rim | 40 | 38 | 37 |
| Plain oracle | 40 | 31 | 31 |
| Fitted map | 40 | 38 | 36 |
| Fitted map **+ ACT** | 40 | 38 | 35 |

Relative to the map alone, the ACT results included 1 additional wins and 2 additional losses under the strict rule.

| Controller · 30 starts | Opposing lift | Clean | Strict |
|---|---:|---:|---:|
| Original ACT | 2 | 0 | 0 |
| Vision heuristic | 30 | 25 | 25 |
| Reactive with exact rim | 30 | 28 | 27 |
| Plain oracle | 30 | 23 | 23 |
| Fitted map | 30 | 28 | 27 |
| Fitted map **+ ACT** | 30 | 28 | 26 |

Relative to the map alone, the ACT results included 1 additional wins and 2 additional losses under the strict rule.

The new systems use depth, calibration, a colored rim and a time-indexed movement fit. Comparing them with the original RGB policy measures all these changes together. The comparison with the map alone isolates the contribution of the ACT correction. The original baselines are archived. These results do not establish performance on hardware or on cups without a marked rim.
