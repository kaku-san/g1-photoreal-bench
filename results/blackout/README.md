# Blackout · can a robot send a rescue call through a pipe?

A scout has found someone in passage C. A sealed door blocks its view of the supply dispatcher. Radio is down. Can it use a shared structure to say **send the cart to C**, and can the dispatcher tell a genuine call from a pump knocking?

[![Replay of a scout alternating its taps across a branching structure](../../gallery/blackout.png)](../../gallery/blackout.mp4)

[Watch the 15-second replay](../../gallery/blackout.mp4) · [Mechanical simulator](../../worlds/blackout/physics.py) · [Final decisions](alternation.csv)

**Scope.** This is a simulated communication experiment. We give the source a destination. A force actuator, connected masses, springs, dampers and an accelerometer model the link between the two stations. We score a dispatch decision. There is no full robot, floodwater, physical delivery, victim detection, voice, radio propagation, G1 controller or VLA in the simulation. The scene in the film illustrates the idea. Its waveforms and exaggerated node movements come from the solver for case 13000 with interference. We selected this case because repetition missed C and alternation found it.

## The practical result

Sending the same pattern four times makes it harder to distinguish a call from periodic machinery. We tried alternating two patterns. The receiver subtracts one average from the other. A steady knock tends to cancel. Four distinct changes in rhythm encode four routes. Each method gets four 1.5-second windows and the same number and strength of taps. Each window begins from rest, with a shared listening schedule and small clock jitter.

Calls below are correct destinations **within the simulated motion budget** during periodic interference. Each layout uses 100 fresh structures, four calls apiece. A no-call case contains only unrelated knocks.

| Layout | Repeat | Alternate | Wrong route, repeat → alternate | False dispatches on 100 steady no-call cases |
|---|---:|---:|---:|---:|
| Straight span | 395/400 | 390/400 | 0 → 0 | 26 → 0 |
| Ring with a second path | 366/400 | 385/400 | 0 → 0 | 9 → 0 |
| Branched line with heavy side members | 229/400 | 283/400 | 0 → 3 | 5 → 0 |

On the branched line, 98 calls improved and 44 regressed. The net gain was 13.5 percentage points. The 95% exploratory interval was 6.5 to 20.75 points, resampling 100 structures with all four routes together. The alternating system missed 87 calls, misrouted three and exceeded the motion limit 38 times. These categories overlap.

**Why zero steady false alarms is insufficient.** The simulator repeats the same underlying interference in those windows, which favors subtraction. Once timing and amplitude drifted, the alternating system dispatched on 8 of 300 no-call cases. With independently drawn knocks, it dispatched on 3 of 300. Repetition had zero false alarms in both of those harder conditions. Both signal and receiver changed. This experiment does not isolate which change helped more.

The 0.30 mm limit is an illustrative budget on the largest relative displacement of neighboring nodes. We never model actual fracture or establish a safe operating limit. Calibration assumes access to the structure and 32 known recordings. These results do not justify autonomous emergency dispatch.

## How we got here

1. **Learn a signal.** We jointly optimized four sets of 12 pulse amplitudes and a linear receiver using simulated gradients on 32 spans and 32 rings. The fifth receiver output means stay put. The receiver sees noisy acceleration only. Maximizing recognition alone got 393/400 span calls right, yet all 400 crossed the displacement limit. Penalizing excessive movement gave 327 clean calls. On the unseen branching layout it produced only 75. Cutting the constrained signal left nine correct guesses there. [Design](PROTOCOL.md) · [Results](results.json) · [Learned parameters](policies.json) · [Rows](trials.csv)
2. **Listen during installation.** We switched to a hand-designed tap code and measured each layout's response. The calibrated receiver scored 388/400 on spans but 59/400 on branches. It rejected too many genuine calls. [Design](FOLLOWUP.md) · [Results](followup.json) · [Rows](followup.csv)
3. **Repeat calls.** We changed the detector, compared one and four windows and weakened one connection by 20% after calibration. On unchanged branches, requiring three votes reduced false alarms but also reduced clean calls from 257 to 219. [Design](RETRY.md) · [Results](retries.json) · [Rows](retries.csv)
4. **Alternate rhythms.** The final comparison above used new structures and measured steady, drifting and independent disturbances. We programmed this code and receiver. The first experiment's learned model did not generate it. [Design](ALTERNATION.md) · [Results](alternation.json) · [Rows](alternation.csv)

Each panel was specified before its own evaluation. Follow-ups use findings from earlier panels. Counts across conditions share physical systems and windows. There are 1,200 distinct evaluation structures across all panels. Comparisons across panels mix changes in controllers and cases.

## What is original here?

Researchers have studied [acoustic transmission through pipelines](https://www.sciencedirect.com/science/article/pii/S0041624X17300471) and [learned communication for cooperating agents](https://arxiv.org/abs/1810.01155). Our contribution is a small reproducible test combining unseen mechanical layouts, connection motion limits, false dispatches, and a changing signaling pattern. We have no evidence of a world first.

A useful next physical experiment would be a benchtop test with a spare pipe, a small exciter, an accelerometer and four indicator lights. Change the mounting after calibration. Keep any real equipment disconnected. Measure missed calls, errors and unintended activations during recorded machinery noise.

## Reproduce locally

Using the repository's Python 3.12 environment, run the following from the root. These commands train the first model and regenerate the four panels locally. The film also requires FFmpeg and Arial or Liberation Sans.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.blackout
.venv/bin/python -m scripts.blackout_calibration
.venv/bin/python -m scripts.blackout_retry
.venv/bin/python -m scripts.blackout_alternate
.venv/bin/python -m unittest worlds.blackout.test_blackout
.venv/bin/python -m studio.blackout
```

The tests recompute published summaries, check motion against direct integration, replay 30 final structures and confirm the difference receiver rejects identical windows. Trial records use routes 0–3 for A–D and 4 for silence or no dispatch. To reproduce the exploratory interval, take alternate minus repeat clean flags for each matched periodic call, average the four differences per structure, then use NumPy default_rng(558) to sample 10,000 groups of 100 of those averages with replacement. Report the 2.5th and 97.5th percentiles of group means.
