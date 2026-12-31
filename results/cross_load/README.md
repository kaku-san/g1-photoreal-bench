# Cross-Embodiment Loaded

[Both shots · 12.8 seconds](../../gallery/cross-load.mp4) · [Four humanoids](../../gallery/cross-load-lineup.mp4) · [Stock vs v1](../../gallery/cross-load-compare.mp4) · [Film SHA-256](films.sha256) · [v2 and learned follow-up](v2/README.md)

The replays show the original bounded-rail v1 trials. To package the two clips after rendering, run `scripts/cross_release.sh` at the repository root. To refresh the static showcase and its media, run `.cache/cross-env/bin/python -m scripts.showcase`.

**Can a controller that balances four different humanoids also keep a carton between their hands?** The original tracker finished all 30 empty development trials. It dropped all 60 loaded cartons, losing two-sided support within 15–20 ms. The next planner update arrives at 20 ms.

[![Four simulated robots carrying 5% of their respective mass](../../gallery/cross-load-lineup.png)](../../gallery/cross-load-lineup.png)

These are four independent runs placed in one warehouse for comparison. All four kept the carton on seed 300. Each had at least one 5 ms interruption of opposing palm support. The label shows the longest interruption. All four therefore failed the strict test.

## Fresh starts with a bounded rail

Both versions see the same initial pose, friction draw, mass fraction, reference and sensor noise sequence per pair. Each cell covers ten starts. The original controller scored 0/10 in every loaded cell. The last column counts any kept carton, even if the motion or grip failed.

| Robot | Role in this study | Patched rigid | Patched sliding | Patched, no drop |
|---|---|---:|---:|---:|
| Booster K1 · 18.71 kg | Development | 2/10 | 0/10 | 9/20 |
| Unitree G1 · 34.38 kg | Development | 7/10 | 0/10 | 15/20 |
| Unitree H1-2 · 66.98 kg | Development | 5/10 | 1/10 | 14/20 |
| Booster T1 · 35.18 kg | Held out for loaded trials | 4/10 | 0/10 | 20/20 |
| **Total** | | **18/40** | **1/40** | **58/80** |

[![Matched strict passes with bounded travel](../../gallery/cross-load-bounded.svg)](../../gallery/cross-load-bounded.svg)

**The trade-off was real.** The patch raised strict passes from 0/80 to 19/80, while motion passes fell from 80/80 to 67/80. Nine patched runs failed the upright check, all on the K1. Median cumulative foot slip rose from 122 to 159 mm. Strict passes by load were 15/32 at 5% body mass, 4/24 at 8%, and 0/24 at 12%. Ten starts per group give limited evidence. These are repeated simulated starts on one task, with some factors shared across groups.

[![H1-2 matched pair at 2.93 seconds](../../gallery/cross-load-compare.png)](../../gallery/cross-load-wire.png)

**One successful sliding run.** The H1-2 pair on seed 306 started with a 3.35 kg carton. The left robot lost support at 20 ms. The right robot kept both palms engaged, with a peak tilt of 3.22°. Its slider traveled just 57.43 mm from center. It never hit a stop. [Original trace](stops/paired/unitree_h1_2-306-sliding_load-stock.npz) · [Patched trace](stops/paired/unitree_h1_2-306-sliding_load-residual.npz) · [Wireframe](../../gallery/cross-load-wire.png)

Gold arrows show the resultant force on the carton from each palm. Green arrows show the ground force on each foot, including the foot behind the fallen carton. The arrows use the recorded three-dimensional directions and logarithmic lengths. The white marker is the combined robot and payload center of mass, even after a drop. Force labels show summed normal loads on the left and right pads. The displayed margin is instantaneous.

## The result depends on the end stops

[The first run](paired.csv) used MuJoCo's native soft joint limits. They were set to ±70 mm, but the maximum measured excursion was 86.08 mm. Of 15 initially successful sliding runs, 14 passed 70 mm. We retained those files. After seeing the issue, we repeated **every sliding condition** with a [passive internal end stop](../../worlds/cross_load/stop.py). No controller, seed or criterion changed. The bounded analysis reuses the same rigid and empty runs. This is a post-evaluation sensitivity check, not a second untouched holdout.

| Patched sliding runs | Strict | Longest gap ≤5 ms, other rules unchanged | No drop |
|---|---:|---:|---:|
| [Native limits](../../gallery/cross-load-results.svg) | 15/40 | 20/40 | 28/40 |
| [Bounded to ±70 mm](stops/paired.csv) | 1/40 | 20/40 | 28/40 |

The second column after strict is diagnostic only. A gap means a normal load at or below 0.1 N on either side. It does not necessarily mean visible separation. **A single 5 ms sample can reverse a verdict.** An impact can also redistribute loads within that step. This experiment cannot establish what a higher-rate contact solver or real hand would measure.

The validation step splits a crossing tick at the estimated impact time. It applies an inelastic internal rail impulse through the coupled free-body inertia and integrates the remainder. The six free-base generalized impulses are checked against zero and kinetic energy may not increase. It applies no force to the robot and never pins the carton. This is an operator-split approximation. Palm forces are sampled from the MuJoCo solve before the internal impulse and respond on the next tick. The extra stop is a change to the simulated plant only. [Raw checks and both summaries](summary.json)

## Protocol

1. **Verify the port.** Each robot completed a 500-command upstream empty example on seed 0. The example includes waist rotation. We created a separate foot-turning task for this study. The T1 had this compatibility check only before freezing. The upstream CBWBT authors used T1 during their own development.
2. **Create one motion by geometry.** At 50 Hz, generate a squat, alternating pivot steps totaling 90°, and a final forward weight shift. Solve foot targets and arm reach from each model, using the same rule. Every run starts in the carry pose. Picking a box up from a shelf, navigation and unloading are outside this experiment.
3. **Isolate the load.** The planner receives the unloaded robot only. The physical plant adds four simulated rubber contacts per terminal arm link. A free-joint box starts between them with 0.45 mm pad preload. No welds, equality constraints, gravity compensation, external assistance or attachment to the hands. The contact uses `condim=4` with sliding and torsional friction. The internal block is 55% of carton mass. In the rigid case it is part of the box at center. In the sliding case it can move laterally on an unpowered, undamped rail.
4. **Pair starts.** Mass fractions cycle through 5%, 8% and 12% by seed modulo three. Surface friction is sampled uniformly in [0.6, 1.1]. The development sweep used seeds 0–9. The [freeze commit](https://github.com/kaku-san/g1-photoreal-bench/commit/297be0f) preceded all loaded T1 work. Fresh seeds 300–309 pair both controllers on three development models and the T1. The T1 also scored 10/10 empty for each controller. The T1 is unseen for our loaded tuning only.
5. **Measure at 200 Hz.** The [referee](../../worlds/cross_load/audit.py) requires 1,280 ticks, pelvis up-axis above 0.55, pelvis height above 56% of its start, and net pelvis yaw within 15° of 90°. Squat depth must reach 39 mm and each ankle’s vertical excursion 12 mm, scaled by leg length relative to the X2. Both feet must take turns unloading while the other supports weight, then regain support at the end. Loaded trials require both palm loads above threshold on every tick, peak tilt ≤25°, no other robot contact and no drop. A drop means floor contact or a carton center more than 0.20 scaled meters below the pelvis. The simulation stops early on a severe fall.
6. **Keep diagnostics separate.** The signed support margin measures the horizontal center of mass against the current ground contact hull. Negative values occur during motion. Unsupported samples are recorded separately. Slip integrates horizontal contact-point speed at the force-weighted center on each loaded foot and reports the larger total. Neither diagnostic is a hard pass threshold.

## What changed in the controller

| Source | Bytes |
|---|---:|
| Upstream controller.py, estimator.c, plan.c and robot.h | 93,788 |
| [Residual feedback](../../worlds/cross_load/residual.py) | +5,600 |
| **Combined controller source** | **99,388** |

The [manifest](freeze.json) records SHA-256 digests, source order, experiment files and dependency revisions. Sizes count source files, excluding the simulation, robot models, references, build adapter and compiled libraries. Apple Clang requires three nested GCC helpers to be lifted into static functions with explicit parameters. The [build adapter](../../scripts/cross_compile.py) does that in a generated file outside the source directory. Clang ignores the GCC-specific optimize attribute. Both controllers share this port. The generated estimator source is 31,196 bytes (SHA-256 `7ddbdc10f9fdaf4242211fe8f0b410cd8a2bebc702e2834febfb7aea2a604f90`). Counting that instead of the 30,969-byte original gives 94,015 and 99,615 bytes, with the same 5,600-byte difference. Linux binary equivalence has not been established.

The baseline follows the prescribed arm pose but has no explicit squeezing controller. The patch estimates the forces left over after subtracting unloaded arm dynamics from measured motor torque. It filters the vertical forces into a mass estimate, starting at 7.5% of robot mass. Their weighted application points approximate the forward and lateral load offsets. Those estimates shift the torso target and the planner's internal mass center. Gyro changes and force discrepancies damp the requested yaw rate and increase squeeze. A local drive loop replaces the arm motor targets while retaining the original whole-body planner for balance.

**This compares systems.** The original tracker gets noisy encoders and an IMU at 50 Hz with four sensor samples per command. The patch also uses ideal local joint positions, velocities, IMU orientation, gyro and measured actuator torque at 200 Hz. These are simulated onboard signals, without additional drive telemetry noise or delay. True package mass, friction, slider position, simulator contact forces and scores never enter the policy. The task knows the palm geometry and initial grasp. The test cannot isolate the effect of the observer from the faster loop, extra sensors or commanded squeeze. Both controllers run on CPU without a neural network. No hardware performance or novelty claim is implied.

## Data

- [90 original development trials](baseline.csv) and [180 fresh runs](paired.csv) cover 90 matched pairs including empty T1. In the original soft-limit study the patch passed 33/80 loaded trials, including 7/20 on T1.
- [30 bounded development repeats](stops/baseline.csv) and [80 bounded fresh repeats](stops/paired.csv) repeat sliding trials only. Across both studies there are 380 archived NPZs, not 380 independent starts.
- [Summary](summary.json) contains the original results at the top level and the sensitivity run under `bounded_rail`. [Upstream examples](verify/) have separate reports. During patch development we also ran diagnostic pilots on development seeds. They are not counted as fresh trials.

Each CSV row links a trajectory relative to this directory, its SHA-256 and the controller hash. NPZ data contains `qpos`, `qvel`, motor torque `tau`, Cartesian contact `forces`, `centers`, `normals`, `com` and `metrics` at 200 Hz. Force columns are left foot, right foot, left palm, right palm. Metric columns are pelvis height, pelvis up, yaw, tilt, carton height, ground and non-pad flags, margin in mm, left/right slip speeds and ankle heights. Sliding qpos ends in rail displacement in meters. `targets` and `observer` are 50 Hz. The observer records estimated mass, forward and lateral offsets and impact response. Patched `commands` provide 200 Hz targets. Stored arrays are float32. Scoring uses the full precision simulation.

## Reproduce

Run from the repo root. Use a separate checkout for recomputation because the sweep writes to the published paths. Exact trajectories can vary by platform or native time guard.

```bash
./scripts/cross_setup.sh
./scripts/cross_verify.sh
.cache/cross-env/bin/python -m worlds.cross_load.report check
.cache/cross-env/bin/python -m worlds.cross_load.summarize
.cache/cross-env/bin/python -m worlds.cross_load.validation
```

The last two commands verify the archived traces and regenerate both charts and summaries. To regenerate the simulations, run `./scripts/cross_sweep.sh baseline`, then `./scripts/cross_sweep.sh paired`, then the summary command and `./scripts/cross_stops.sh`. The paired script rejects changes to the frozen source or development CSV. Use the published baseline CSV when verifying the frozen experiment if a local simulation differs. The verification examples go to `.cache/cross-check`.

### Render locally on Apple Silicon

With the cross environment above, run the main [setup](../../setup.sh) and `.venv/bin/python scripts/fetch_pbr.py` once for the studio. Blender 5.2 with Metal, FFmpeg and ffprobe are required. The export fetches G1 visual meshes on first use. All required assets were cached on the development Mac.

```bash
./batch_cross_load.sh --stills
./batch_cross_load.sh --smoke
./batch_cross_load.sh
```

The last command resumes two 192-frame sequences at 16 samples per pixel, composes the force overlay and wireframe transition, then verifies the 384-frame 1920×1080, 30 fps film before publishing it locally as `gallery/cross-load.mp4`. The four-frame smoke test uses the same encoder and decoder. The lineup uses bounded seed 300 and the comparison uses bounded seed 306. The camera takes the nearest recorded tick. Wireframes use simplified hulls. Mesh smoothing, visor inserts, lighting, pallet racks and labels are visual only. The film uses the recorded poses, never a new scripted outcome.

### Credits

[Fengze Xie and Yuyang Wang, CBWBT](https://github.com/fxxie2/cbwbt_blog/tree/064905b23bf6bed5b646fec45d0df22d769df7ab/code_cross) supplied the tracker, estimator, motor tables, reference tools and standardized robot conversion. [GMR](https://github.com/YanjieZe/GMR/tree/25f56db79ac411258b377b6d4ccba0c8ff3372ac) supplied model files from [Booster Robotics](https://www.booster.tech/) and [Unitree](https://www.unitree.com/). Meshes are fetched separately under upstream terms. This project adapts its [earlier sliding carton](../../worlds/mystery/scene.py). [MuJoCo](https://github.com/google-deepmind/mujoco), NumPy and SciPy power the trials. [Blender](https://www.blender.org/), [Poly Haven](../pbr-manifest.json), Pillow, OpenCV and FFmpeg power the replay. [Argon Robotics](https://argonrobotics.ai/simreal) inspired the wireframe presentation.
