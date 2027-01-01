# G1-WorldBench

## [Cross-Embodiment Loaded · Can four humanoids keep hold of a shifting load?](results/cross_load)

[![Booster K1, Unitree G1, Booster T1 and Unitree H1-2 carrying free cartons in four recorded simulations](gallery/cross-load-lineup.png)](gallery/cross-load.mp4)

[**Watch both shots in 1080p**](gallery/cross-load.mp4) · [Four-robot lineup](gallery/cross-load-lineup.mp4) · [Stock vs v1](gallery/cross-load-compare.mp4) · [Inspect the 5 ms gap](gallery/cross-load-gap.png) · [Read the follow-up](results/cross_load/v2)

**[Interactive showcase](docs/index.html)** · Open `docs/index.html` in a local checkout to scrub the films, inspect all four force traces and switch between test sets. The videos and charts are included in `docs/media`. [Film checksums](results/cross_load/films.sha256)

**All four kept their cartons. All four failed this trial.** On seed 300, each lost opposing palm force for at least one 5 ms physics step. A 30 fps film can hide that gap.

In the original experiment, a 5,600-byte feedback patch took a CPU-only controller from **0 to 19 strict passes in 80 matched loaded starts** with a bounded rail. The robots avoided a drop in **58 of 80** trials. The held-out Booster T1 dropped none and passed just **4 of 20**. Nine K1 runs failed the upright check. The original controller tracked the motion empty-handed and had no dedicated grip feedback.

[![Same H1-2, seed 306 and sliding payload. The stock tracker dropped it and the patched controller completed the turn.](gallery/cross-load-compare.png)](gallery/cross-load-compare.mp4)

This is the **only** strict sliding pass with the bounded rail. The H1-2 carried 3.35 kg. The internal block traveled 57.4 mm, short of the end stop. Across all 40 sliding starts, replacing the simulator’s soft stops with an enforced 70 mm travel limit changed strict passes from **15 to 1**. Both versions of the rail yielded 28 carries without drops. That difference matters when interpreting a single replay.

[**Results and limitations**](results/cross_load) · [Matched chart](gallery/cross-load-bounded.svg) · [Physics overlay](gallery/cross-load-wire.png) · [Frozen patch](worlds/cross_load/residual.py) · [380 recordings and scores](results/cross_load#data) · [Render the film](batch_cross_load.sh)


### Does a learned warning improve the carry?

[![Strict passes on 80 new loaded starts](gallery/cross-load-four-way.png)](results/cross_load/v2)

The CPU-only v2 patch passed **24/80**, up from 19/80 for v1. Adding a small network trained to predict grip loss brought the score to 21/80. All 24 v2 passes were rigid cartons. On the 40 sliding starts, v2 avoided 30 drops but passed none. All controllers passed the 40 empty checks. The films above show the original v1 trials.

[Methods and limitations](results/cross_load/v2) · [Original starts](results/cross_load/neural_paired.csv) · [Fresh starts](results/cross_load/v2/fresh.csv) · [Frozen network hashes](results/cross_load/net/freeze.json)

[**Fine-tuning log**](results/refinement) · Better early warnings did not improve the carry. On the lower approach across 100 paired café starts, the fitted movement map scored **75 clean landings and 75 strict passes**. Adding ACT scored **74 on both measures**. Both lifted and settled all 100 cups. Every failure involved clutter contact. The one extra miss with ACT came on start 128, where the audit recorded seven ticks of contact.

**Overhead approach, all 100 pairs.** After refitting on demonstrations that approach the cup from above, the map alone reached **92 clean landings and 87 strict passes**. Clutter contact fell from 25 trials to 8, but 7 trials had a gap in support. Adding ACT gave **93 clean and 86 strict**. It rescued three strict failures and introduced four. Neither version spilled. The two approaches used different demonstration sets, so the gain cannot be attributed to height alone. [Compare the same starts across rounds](results/refinement#where-did-the-failures-move).

**Final café comparison.** Averaging ACT predictions kept clean landings at **93/100**, but strict passes fell from **86 to 85**. The overhead map alone still led on continuous support and strict success with **87/100**. All three overhead policies placed every cup without a simulated spill. Brief losses of contact explain why clean landings can fail the stricter test. [See the three starts that changed](results/refinement#what-changed-on-the-last-100-starts).

## Three photoreal Cycles worlds

**The box landed on the shelf in all ten supervised trials. Only three passed.** In the other seven, the robot briefly lost the required two-sided grip. The shortest gap lasted one physics step, about 1.7 milliseconds. You can miss it even in slow motion.

[**Watch the 30-second film · 1080p at 30 fps**](gallery/worldbench-flagship-1080p.mp4) · [Run it yourself](REPRODUCE.md) · [All scores](results/worldbench_leaderboard.csv) · [Five downloadable recordings](showcase) · [Original café study](V1.md)

**Original café replays · 1080p at 30 fps**

Cup [multi-camera](gallery/cup2-1080p.mp4) · [external](gallery/cup2-external-1080p.mp4)

Bottle [multi-camera](gallery/bottle2-1080p.mp4) · [external](gallery/bottle2-external-1080p.mp4)

[![Two Dex3 fingers pressing a power connector into a simulated rack. Open the 30-second film.](gallery/server-rack.png)](gallery/worldbench-flagship-1080p.mp4)

We built three simulated tasks for the Unitree G1 and Dex3 hands. Each asks a question a final image can't answer. Did the fingers keep supporting the glass? Did the latch hold after the hand withdrew? Did the robot keep both feet planted while lifting a heavy carton?

| Full replay · 1080p at 30 fps | What the hands did | What the audit found in this example |
|---|---|---|
| [Server rack · 4 s](gallery/server-rack-1080p.mp4) | Push a loose connector along a shelf. Guide slack in an 18-link cable with the other hand. | [15.55 mm minimum engagement](showcase/server_rack/results.json) under a 2 N pull for half a second. Peak contact force was 10.85 N. |
| [Café · 5.6 s](gallery/cafe-v2-1080p.mp4) | Track a moving glass, slide the tray into place with the other hand and release. | [94 mm lift](showcase/cafe/results.json) with all 28 beans retained and no unsupported interval. |
| [Warehouse · 7.3 s](gallery/warehouse-1080p.mp4) | Squeeze a carton between palms, pivot and unload a wheeled trolley without stepping. | [3.89 kg lifted 170 mm](showcase/warehouse/results.json). The smallest center-of-mass margin was 22 mm. |

These are selected replays of local controllers. The film identifies each one and ends with two failed development trials. The individual clips play at simulation speed. The film retimes each task to fit its chapter. The robot sees simpler MuJoCo camera images during simulation. Cycles draws the replays afterward.

Smaller 12 fps previews · [Film](gallery/worldbench-flagship.mp4) · [Server rack](gallery/server-rack.mp4) · [Café](gallery/cafe-v2.mp4) · [Warehouse](gallery/warehouse.mp4)

| [Café](worlds/cafe) | [Warehouse](worlds/warehouse) |
|---|---|
| [![Glass and tray](gallery/cafe-v2.png)](gallery/cafe-v2-1080p.mp4) | [![G1 standing on both feet beside a trolley](gallery/warehouse.png)](gallery/warehouse-1080p.mp4) |

## Mystery Sliding-Load Box · 6,300 trials

[![Mystery carton transfer](gallery/mystery.png)](results/mystery)

**6,300 new simulations.** The G1 lifted identical-looking cartons with different weights, surfaces and moving contents. A short first lift improved clean transfers from **449 to 532 out of 1,000**. Using the estimated weight to adjust grip yielded 528. The extra motion helped more than the estimate.

The hardest cases needed two changes. Grippier hands alone put 30 of 30 heavy, slippery boxes on the shelf, yet every run briefly lost support. Restraining the contents as well produced **28 clean transfers** on those same 30 starts.

[**Read the study and charts**](results/mystery) · [Paired replay](gallery/mystery.mp4) · [Public recordings](showcase/mystery) · [All six controllers](results/mystery/trials.csv) · [Check the results](results/mystery#reproduce)

[![Four combinations of palm friction and cargo restraint on 30 fresh cartons](gallery/mystery-packing.svg)](results/mystery)

These are simulated, standing transfers using wrist feedback. The earlier Astra study uses a different task mix and evaluation protocol.

## What made the biggest difference?

On 100 identical café starts, giving the controller the true position of the rim produced **73 passes**. Tracking the marked rim in camera images produced **75**. The largest improvement came from changing the movement. The hand approached from above the clutter, tightened in response to load and slip, and withdrew vertically. That version passed **84** times. It still received the true rim position. The test measures the combined changes and cannot tell us how much each one helped.

After 80 passing demonstrations, ACT touched the cup in 69 of the 100 held-out starts. It met the opposing lift requirement seven times. It recorded **zero clean landings and zero strict passes**. The reactive controller made 91 clean landings, seven with a gap in support.

[**Where did ACT lose the cup?**](results/CAFE_ACT.md) · [Matched café rows](results/cafe_neural_eval.csv) · [Counts and hashes](results/cafe_neural_summary.json) · [Verify both experiments offline](results/CAFE_ACT.md#check-the-public-release-without-a-gpu)

![One square per seed for the three café controllers](gallery/cafe-stress.svg)

In the [ten development starts](results/worldbench_development.csv), tracking passed 9, known position passed 8 and the high approach passed 7. Their ranking changed on the larger test.

The new route reduced collisions from 27 to 9. Nine runs had support gaps, and two failed both checks. No method spilled a bean in these 300 trials. The test was more sensitive to contact and clearance than to spills. The glass holds rigid particles, so this result says little about carrying liquid coffee.

## Did GPT-6.3 Astra help?

**The total stayed at 30 of 40 with or without supervision.** Each pair started from the same recorded robot and world configuration. The local controller continued moving while Astra reviewed one synchronized set of head and wrist images plus sensor readings at startup. It could change carry timing and seating depth, grip pressure or the rack push limit. Only the local controller generated joint commands. This experiment used no VLA weights.

![Paired results showing passes, on-time replies and individual gains and losses](gallery/supervision.svg)

| Task | Local | Local + Astra | What actually happened |
|---|---:|---:|---|
| Café | 17/20 | 17/20 | 18 replies changed commands. Both controllers failed starts 114–116. |
| Rack | 10/10 | 10/10 | All 10 replies missed the 2.63 s deadline. Every command stayed identical to local control. |
| Warehouse | 3/10 | 3/10 | Nine replies changed commands. Start 100 improved and 106 regressed. |

[Paired commands, response times and hashes](results/worldbench_paired.csv) · [Control records](results/worldbench_controls.csv) · [58 review logs](results/worldbench_reviews.jsonl) · [Every row of the main study](results/worldbench_trials.csv)

The warehouse controller that **knew the carton dimensions** passed 9/10 with a fixed grip and 10/10 with feedback. The supervision study withheld those dimensions from both controllers. Both had to estimate the grasp from contact. All variants had a fixed workcell layout and hidden payload mass and center of mass. Comparing 10/10 with 3/10 would mix up the effects of geometry and supervision.

For the café pairs we reran the local controller at the supervisor’s 1.00 s fallback carry duration. The wider stress test used 1.04 s. For the rack, each pair reuses the local tactile trial. The main table therefore has **390 trials**, plus **30 additional matched controls**. The 40 pairs overlap that table.

### What happened after contact?

The first review happens before pickup. [Median reply times](results/worldbench_stats.json) were 2.40 s for café, 3.06 s for warehouse and 3.29 s for rack. The rack gives a reply only 2.63 s to arrive. In a [second pilot](results/worldbench_contact.csv), Astra saw a new image and sensor readings near contact on three starts per world. **All nine second replies missed their deadlines.** The startup adjustment still applied to three warehouse runs. A stronger computer or faster model could change the timing. A 5.6-second café trial took 12.45 seconds of wall time at the median. Both clocks constrained the first reply. These measurements describe this particular agent bridge on a busy Mac. They do not establish a hard real-time control rate.

**What Astra actually saw on warehouse start 100** · Each image stacks the head camera over the two wrists. These are the original inputs from the two-review pilot.

| Before moving | 2.35 seconds into the lift sequence |
|---|---|
| ![Initial head and wrist images](gallery/warehouse-review.png) | ![In-contact head and wrist images](gallery/warehouse-contact.png) |

Astra first asked for 3.5 N more grip. The controller applied it. After seeing the lift it requested 3.8 N, but the reply took 3.67 seconds against a 3.25-second budget. The local controller kept the initial adjustment and completed the transfer.

### What the offline experiments taught us

* [Café release](results/discovery) · Astra inspected force traces and proposed reducing pressure as the glass landed. The rule went from 3/6 to 5/6 on selected development cases. On ten fresh starts the original and revised controllers each passed 8/10, with identical verdicts.
* [Warehouse grip](results/warehouse_discovery) · Losses often began on lift-off. A separate controller tightened its grip as the wrists took the load. It improved from 4/6 to 5/6 on fresh pilot starts. On [20 more starts](results/warehouse_discovery/repeat.csv), the same frozen rule improved **11/20 to 16/20** and reduced the number of physics steps with missing support from **33 to 5**. This was a local control change, independent of online supervision.
* [Rack retention](worlds/server_rack) · Removing the latch springs let the connector pull free. The audit rejected it. All three local variants passed the ten normal starts, so this range of offsets leaves little room to distinguish controllers.

## How the simulation works

```mermaid
flowchart LR
    O[Camera pixels and joint and wrist sensors] --> C[Local controller]
    O --> S[Optional Astra review]
    S -->|Bounded settings before deadline| C
    C -->|Actuator targets| M[MuJoCo at 600 Hz]
    M --> O
    M --> E[Recorded poses and contact loads]
    E --> A[Independent audit]
    E --> B[Blender replay]
    A --> R[Results and failure examples]
    B --> R
```

* **What we specified** — the workcell, approach paths, grip phases, inverse kinematics, force adjustments, camera calibration and scoring thresholds. These are specialized controllers. There was no neural training or hardware deployment.
* **What the camera supplied** — the café tracker fits a circle to a colored rim using head RGB and depth. It updates the approach until 1.49 s. The wrists provide extra views for the supervisor. [Replay the pixels](scripts/replay_pixels.py) to regenerate all 336 commands for both a pass and a collision without reading the object state.
* **What physics supplied** — the effects of friction, gravity, cable bending, wheel motion and changing support. No payload is attached to a hand by a weld or equality constraint. The café and rack have a fixed lower body. The warehouse has a free pelvis, 12 actuated leg joints and added rubber palm pads. G1 maintains a stance without walking.
* **What we measured** — the [offline audit](core/audit.py) checks watched contact loads at 600 Hz. The archive stores full poses and controls at 60 Hz and camera frames at 20 Hz when enabled. [Joint speed checks](core/limits.py) compare recorded speeds with the [Unitree URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf) at 60 Hz. They cannot exclude shorter peaks.

## Start here

```sh
git clone https://github.com/kaku-san/g1-photoreal-bench.git
cd g1-photoreal-bench
./setup.sh
.venv/bin/python -m scripts.verify_release
.venv/bin/python -m scripts.replay_pixels
.venv/bin/python -m worlds.base server_rack bimanual --first 100
```

See [the reproduction guide](REPRODUCE.md) for the full sweep, controls, hardware, credit use, missing API telemetry, source assets and render settings. The raw archive is local with private Hugging Face storage for the cloud runs. The public repo includes five full recordings, all main trial scorecards and separate pilot results. The original study remains available at [feabc22](https://github.com/kaku-san/g1-photoreal-bench/tree/feabc22). See the [v1 glass replay](gallery/legacy-glass.mp4) and [external](gallery/glass-main.png), [head](gallery/glass-head.png) and [wrist](gallery/glass-wrist.png) stills with the new studio.

## Credits and scope

The model comes from [Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge) and [Unitree](https://www.unitree.com/opensource). Setup fetches those files separately under their upstream terms. We used [MuJoCo](https://github.com/google-deepmind/mujoco), NumPy, SciPy, OpenCV, Pillow, [Blender](https://www.blender.org/), [Poly Haven CC0 materials](https://polyhaven.com/license), [FFmpeg](https://ffmpeg.org/) and [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs). The release builds on [our earlier manipulation benchmark](https://github.com/kaku-san/robot-manipulation-bench) and [learning guide](https://github.com/kaku-san/robot-manipulation-bench-guide).

[Argon Robotics](https://argonrobotics.ai/simreal) inspired the rack presentation. [Kratik Lodha](https://x.com/kratikl_/status/2132503533442482439) and the [EgoViz-120 box task](https://data.humaid.co/open-source/egoviz-120/clips/unloading-and-placing-box-on-shelf-7115c084e3af17ba6cef28ed54e2f564) inspired the warehouse design. [Frank Dou](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/PlayGround_Reconstruction) and [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree) inspired the replay and controller experiments. These are independent simulations, with no head-to-head results against those projects, π0.5 or GR00T. Dream-1 was skipped because we could not verify access. Dishwashing, Dex5-S, scanned rooms, navigating crowded aisles with cargo and hardware validation remain future work.

## Exploratory Side Studies

### [Live kirana simulation · Five G1s pick from fixed shelves](results/kirana/shelf)

Run **`./Shelf.command`** on a [configured Mac](results/kirana/shelf#run-the-shop). Follow one robot as it walks to the rack, grips each requested packet, packs a thaila and carries it to the customer’s counter. Press **N** for new orders, **R** to repeat or **0** to see all five G1s.

[![G1 carrying two packets away from the shelf at Nukkad Kirana](results/kirana/shelf/carry.png)](results/kirana/shelf)

**9 of 10 orders** passed on two development runs. The shelves, bag stands and counters stay still. Each G1 uses a simulated wrist gripper and known product slots. [See the failed pickup, checks and recorded positions](results/kirana/shelf#what-happened).

### [Earlier experiment · G1s sweep groceries from feed trays](results/kirana/thaila)

[**Watch the shop film**](gallery/kirana-thaila.mp4) · [Hand sweep on and off](gallery/kirana-thaila-compare.mp4) · [All five orders, uncut](gallery/kirana-thaila-uncut.mp4) · [Try a new shift](results/kirana/thaila#try-a-new-shift)

[![A G1 slides a packet of Assam tea into Ravi’s thaila](gallery/kirana-thaila.png)](gallery/kirana-thaila.mp4)

With the feed running alone, **0 of 18 packets** entered a bag. When the G1s swept the same packets across the tray edge, **18 of 18** landed inside and **all five orders** reached their assigned counters. The robots carry open, stiff-sided bags. On [45 matched orders](results/kirana/thaila#when-the-next-pack-gets-in-the-way), spacing the trays 7 cm farther apart raised deliveries from **33 to 45**. A simulator reset left five more orders unscored at the original spacing.

### [Nukkad Kirana · From a customer order to a loaded handoff](results/kirana/service)

[**Inside the store**](gallery/kirana-orders.mp4) · [Five robots and all five orders, uncut](gallery/kirana-orders-uncut.mp4) · [Watch the release fix](gallery/kirana-release.mp4) · [Run a fresh shift](results/kirana/service#run-a-new-shift)

[![G1 delivering a basket to Ravi at Nukkad Kirana](gallery/kirana-orders.png)](gallery/kirana-orders.mp4)

Five Unitree G1s lift baskets, walk across the store and deliver them to guests’ pickup trays in one simulation. Stock dispensers pack the groceries. The first release passed **48/50** orders. Moving the palms farther apart and waiting for clearance produced **50/50** on the same orders and **50/50** on fresh ones. Customers are animated. The benchmark measures the contents and stability of baskets on the trays in fixed lanes.

### [Five Unitree G1s walk to pickup at Nukkad Kirana](results/kirana/walk)

[**Watch the walk**](gallery/kirana-walk.mp4) · [One continuous shot with step counts and foot forces](gallery/kirana-walk-contacts.mp4) · [Run the simulation and inspect the scores](results/kirana/walk)

[![Unitree G1s walking to the pickup stations](gallery/kirana-walk.png)](gallery/kirana-walk.mp4)

All five robots walked over three meters and stopped within 5.2 cm of their targets. With different starting positions and headings, **48 of 50** passed every check. Two moved too much in the final second. The robots follow known lanes and stop empty-handed at the pads.

### [Standing carton transfers](results/kirana/g1)

[**Watch the five G1s with live force readings**](gallery/kirana-g1-audit.mp4) · [Blender close-ups](gallery/kirana-g1.mp4) · [45 transfer scores and controller code](results/kirana/g1)

[![A simulated G1 lifting a packed snack order](gallery/kirana-g1.png)](gallery/kirana-g1.mp4)

Five humanoids share one MuJoCo scene. Each takes a packed grocery order from a trolley and sets it on a pickup shelf. Keeping the palms 8 mm lower through placement raised strict passes from **6/10 to 8/10** on ten fresh cartons. Both controllers delivered all ten. The difference was continuous two-hand support. This is a standing transfer test.

[Separate grid scheduling experiment](results/kirana) · [Play the offline order simulator](https://github.com/kaku-san/g1-photoreal-bench/raw/refs/heads/main/results/kirana/index.html)

**Blackout and probing** · [Can a scout signal through a pipe during a blackout?](results/blackout) · [Watch the 15-second replay](gallery/blackout.mp4) · [Can a G1 detect loose cargo without disturbing it?](results/fragile_probe)
