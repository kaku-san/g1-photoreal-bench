# Does an early warning help a humanoid keep its grip?

Four humanoids begin with a free carton between their palms. Each has 6.4 seconds to squat, turn 90° in alternating steps and shift weight. The carton has no attachment to the robot. In the sliding condition 55% of the load travels on a passive rail with hard travel bounds of ±70 mm. A pass requires a normal force above 0.1 N on both sides at every 5 ms physics sample, plus the original motion, tilt and contact checks. [Read the scoring rules and end-stop limitations](../README.md#protocol).

**The strongest result came from the second hand-written controller.** It gained five strict passes on 80 new loaded starts compared with v1. All five gains were rigid cartons. Adding the learned correction to v2 lost three of those 24 passes, with no new successes.

## New starts · seeds 600–609

| Controller | Strict /80 | Rigid /40 | Sliding /40 | No drop /80 | K1 upright at 8–12% /12 | T1 strict /20 | Empty /40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original CBWBT | 0 | 0 | 0 | 0 | 12 | 0 | 40 |
| v1 | 19 | 19 | 0 | 56 | 5 | 4 | 40 |
| **v2** | **24** | **24** | 0 | **59** | 4 | **7** | 40 |
| v2 + learned correction | 21 | 21 | 0 | 55 | 4 | 6 | 40 |

## Original starts · seeds 300–309

| Controller | Strict /80 | Rigid /40 | Sliding /40 | No drop /80 | K1 upright at 8–12% /12 | T1 strict /20 |
|---|---:|---:|---:|---:|---:|---:|
| Original CBWBT | 0 | 0 | 0 | 0 | 12 | 0 |
| v1 | 19 | 18 | 1 | **58** | 3 | 4 |
| **v2** | **23** | **22** | 1 | 57 | **6** | **7** |
| v2 + learned correction | 20 | 20 | 0 | **58** | 6 | 7 |

These are two separate sets of starts. Each has ten seeds for each robot and load type. We reused 160 stock and v1 recordings from [83185b5](https://github.com/kaku-san/g1-photoreal-bench/commit/83185b5) on the original starts. The other 640 recordings are new. The original results informed the research question, so use the fresh set to judge replication. Matching checks compare the initial position and velocity arrays, payload mass and draw of friction across all four controllers. No hardware tests were performed.

### What changed

- The [v2 controller](../../../worlds/cross_load/residual_v2.py) adds 6,868 bytes to the upstream 93,788 bytes. It replaces the 5,600-byte v1 patch. It reacts to changes in motor torque and lateral accelerometer readings, adds damping and maintains an opposing squeeze after a short ramp. Above an estimated load of 7% of robot mass it adjusts the center-of-mass correction, reduces squat depth and dampens the target turn rate. Neither controller sees the actual slider or mass. The 200 Hz local loop uses ideal simulated drive and inertial readings. v2 adds an ideal lateral accelerometer channel.
- We compared seven parameter sets on three development robots using seeds 0–5. The selected variant kept 35/36 robots upright with 8/36 strict passes. The [controller freeze](https://github.com/kaku-san/g1-photoreal-bench/commit/f846f78) came first. A [missing import](https://github.com/kaku-san/g1-photoreal-bench/commit/0c8578f) was restored before the first evaluation tick. The controller hash stayed identical. The Booster T1 had no tuning runs or training examples. It had already appeared in the earlier study, so zero-shot here means **no T1 adaptation**.
- The [learned controller](../../../worlds/cross_load/neural.py) adds a temporal convolutional network to the frozen v2 reflex. This measures the incremental effect of its predictions. The network blends mass and offset estimates, increases grip and slows yaw after a 40-sample history. The original iLQR planner and the arm servo still control the robot.
- The [private L4 run](../net/freeze.json) trained from scratch for 2,500 updates on v1 rollouts from K1, G1 and H1-2. Each robot contributed both load types at seeds 0–19. Training used 0–17 and validation used 18–19. Each input contains 200 ms of arm torque residuals, orientation, gyro, estimated palm span, robot mass and length. Training labels include future loss of support within ten ticks, true external mass and horizontal offsets. Corrective squeeze and yaw labels are hand-designed functions of future palm force and gap risk. There is no claim that these actions are optimal. True payload values and contact forces never enter the deployed network.
- The 17,030-parameter export took 72,950 bytes. Its validation windows yielded 227 true alarms, 119 false alarms, 325 missed alarms and 12,911 correct negatives. The windows overlap, including some gaps already underway. These counts measure window classification, not distinct impacts or guaranteed advance warning. Four exported windows agreed with NumPy to within 0.00229 in raw output units on GPU and 0.000004 using PyTorch CPU. The small parity fixture does not test every possible input.

### Why the videos can mislead

On the new starts v2 kept 30/40 sliding cartons from dropping. It passed 0/40. In 27/40 sliding starts the first force gap came one tick after an internal stop impulse. The remaining 13 first gaps had other timing. This association cannot establish causation. One short force gap is enough to fail, even if the carton stays between the hands. Allowing a single-tick maximum interruption would give 21/40 sliding passes for each augmented controller, holding the other checks fixed. The official score always uses zero gaps.

The lighter robot also shows why replication matters. On the original K1 heavy subset, v2 reduced failures of the upright check from 9/12 to 6/12. On the new subset it increased them from 7/12 to 8/12. We have no evidence of a reliable heavy-load fix. The published four-robot film replays the original v1 study and its one sliding success, not a v2 or learned win.

### Data and reproduction

[Original matched CSV](../neural_paired.csv) · [Fresh matched CSV](fresh.csv) · [Complete comparison](summary.json) · [v2 hashes](freeze.json) · [Network and training hashes](../net/freeze.json)

Follow the [base setup](../README.md#reproduce) first. Run commands from the repository root. The private training ZIP, weights and neural rollout files stay out of Git. Neural CSV trajectory names are local paths under results/cross_load, included to identify each recording by its SHA-256. The v2 and fresh non-neural traces are in Git. Reproducing the neural component requires training a new network or access to the private export. The original hashes are specific to the published run.

```bash
scripts/cross_v2.sh
scripts/cross_training_data.sh
# Dry run. Only --launch submits a paid job.
python -m scripts.hf_train_cross_net
# With the job owner's local job record and authorized private access
python -m scripts.hf_train_cross_net --download
python -m scripts.shock_parity
scripts/cross_v2.sh --net
.cache/cross-env/bin/python -m worlds.cross_load.compare_v2 --build
.cache/cross-env/bin/python -m worlds.cross_load.compare_v2
```

The frozen version check intentionally rejects a different neural checkpoint. Use a separate checkout and a new manifest for a new experiment. The CPU evaluation uses the same MuJoCo and CBWBT installation as the original experiment. See [upstream credits](../README.md#credits).
