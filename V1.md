# G1 café transfers

Can a standing Unitree G1 pick up an open cup from a moving counter, carry it and set it down without letting go too early?

[Watch the three-camera replay](gallery/cafe.mp4) · [External view](gallery/external.mp4) · [Contact overlay](gallery/contact.png) · [Results for each start](results/timed.csv)

![One instant during the cup transfer, from an external camera, the head and the right wrist](gallery/cameras.png)

**The first version dropped the cup the last few millimeters.** It landed upright and kept all 28 beads. Watching the score alone would have missed the problem. The contact records showed a gap between the fingers letting go and the counter taking the weight. Lowering the wrist target another centimeter gave the counter time to support the cup.

## What changed

The right hand uses a thumb and two fingers. MuJoCo computes their contact with a free cup or capped bottle. The pelvis and legs stay fixed. The source counter moves on a prescribed track. The robot has access to the simulated object position, known object type and wrist position. An inverse kinematics solver turns wrist targets into joint targets. Limited actuators drive the joints. The object has no hidden attachment to the hand.

The [previous tabletop benchmark](https://github.com/kaku-san/robot-manipulation-bench/tree/df18da60c8bb45929b3d31cca029cd93f0068dd5/cafe) supplied the objects, movement pattern and [Public Skills](skills.json). These are 24 numbers derived from 301 demonstrations, 167 bottle and 134 mug. For each object there are ten speed samples and two thresholds controlling closure and release. The approach path, finger posture, tracking logic and scoring were programmed. No new VLA or reinforcement learning model was trained.

The primary grip target follows the archived Phase 10 geometry, 23 mm below the lip. The proposed 15 mm setting was also tried once. The cup stayed upright but the hand touched it again. That single test cannot establish an optimal grip depth. The extra 10–11 mm in the experiments below applies only during **placement**.

## Two ways of using Astra

**1. Improve the code before the trial.** GPT-6.3 Astra examined the logs and tested three settings on eight positions each. Lowering the target 12 mm secured all placements but increased the peak force. Lowering it 10 mm worked just as often with less force. After freezing that choice, the original verified 0/4 and the revision verified 4/4 on new cup starts, two stationary and two moving. [Read the experiment](heuristic-results/README.md) and [inspect the 32 trials](heuristic-results/trials.csv).

![A gap in support in the original trial and overlapping contact after the change](heuristic-results/contact-timeline.png)

**2. Give one instruction while the clock runs.** All four conditions used the same three moving development starts. The simulator ran at 300 physics steps per simulated second. The first 660 recorded joint-position frames match exactly across conditions for each seed. These replayed starts are separate from the held-out test.

| Controller | Extra descent | Carry duration | Upright, no loss | Verified |
|---|---:|---:|---:|---:|
| Original G1 port | 0 mm | 1.00 s | 3/3 | 0/3 |
| Revised offline | 10 mm | 1.00 s | 3/3 | 3/3 |
| Fixed comparison | 11 mm | 1.00 s | 3/3 | 3/3 |
| Live Astra + controller | 11 mm | 1.05–1.11 s | 3/3 | 3/3 |

Astra read numerical cup position, velocity and wrist telemetry during a nine-second moving observation period. Each [decision](results/clock-choices.json) arrived 3.35–3.44 seconds after launch, before the 5.6-second manipulation sequence. Astra retained the default 11 mm descent and adjusted carry duration. The local controller handled every joint command. No images went to Astra. This test does not establish an advantage from live supervision or measure in-flight reactions to slips.

The selected runs finished in about 14.60 seconds each. The clock never waited for a decision. Individual frames ran up to 126 ms late. Earlier overloaded runs fell behind by seconds and one missed its decision. Their [logs](results/rt-choices.json) and [all recording hashes](results/archive.csv) remain available. **61 recordings include diagnostics and repeats.** The table covers 12 trials.

## How to check a transfer

* **Clean** requires a lift with opposing finger contact, no counted spill, no drop below the height limit, peak tilt at most 45°, and ten consecutive 20 Hz checks with stable, upright placement in the destination and the hand off.
* **Verified** adds release, withdrawal, no unsupported interval detected during transfer and no subsequent touch. The [independent audit](audit.py) checks opposing loaded contacts during lift, destination support at the end and bead positions. Contact samples can miss events between frames.
* **Coffee** consists of 28 independent spheres. This tests retention of loose contents. It cannot predict real fluid sloshing. The bottle is capped. There is no hardware or walking test.

The [preview cup](examples/cup/results.json) rose 91.39 mm, tilted at most 1.77° and retained all beads. The [bottle](examples/bottle/results.json) rose 85.27 mm. Both passed verification. Compare the [early release](examples/early-release/results.json). These illustrative runs use 600 Hz physics and no live supervisor. All three include 60 Hz trajectory files with poses, commands, phases, spill counts and contacts. Contact rows store frame, two geometry IDs, position, normal and force components from the last physics substep.

## Reproduce on Apple Silicon

Use Git, uv, Python 3.12, Blender 5.2 with Metal and FFmpeg. Run from the repository root. Setup downloads the pinned G1 assets separately. The clip and example data can be viewed without setup.

```sh
./setup.sh
.venv/bin/python record.py runs/new-cup --cfg '{"seat":0.010}'
.venv/bin/python record.py runs/new-bottle --kind bottle
.venv/bin/python audit.py
./stills.sh
./batch.sh
```

The scripts render the saved examples. Blender replays the MuJoCo poses offline using Cycles, AgX and denoising. The café and lighting are visual scenery. The wire overlay approximates the mesh outlines and draws recorded contact points. The preview uses 12 fps. The batch renders both objects at 30 fps, with 1920×1080 external views, 960×540 head and wrist views and 1080p composites in `gallery/`. Existing frame files are reused. Set `BLENDER` to override the executable.

The [heuristic study](heuristic-results/README.md#reproduce) has its own commands. To audit the original full experiment, unpack the companion `g1-recordings.zip` at the project root in a fresh copy. Run `.venv/bin/python audit.py` and compare `runs/audit.csv` with `results/archive.csv`. Run `.venv/bin/python benchmark.py` to check matched starts and rebuild the timing table. The three packaged examples alone cannot rebuild that table.

For a new live test, launch `.venv/bin/python record.py runs/new-live --live --wait 9 --hz 300 --seed 2`. An external agent must read `obs.json` and atomically rename its JSON reply to `action.json` in the run folder. The recorder accepts one reply and logs when it applied. Without an agent it continues on defaults. Check the decisions list before counting a supervised trial. No API credentials or model client are bundled.

## Credits

[Unitree G1 and Dex3 model via Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9) · [Tabletop sources and demonstration credits](https://github.com/kaku-san/robot-manipulation-bench/blob/df18da60c8bb45929b3d31cca029cd93f0068dd5/cafe/ten/CREDITS.md) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [Blender](https://www.blender.org/) with bundled interior HDRI · [FFmpeg](https://ffmpeg.org/). The [heuristic search](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree) and [offline replay](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/PlayGround_Reconstruction) projects inspired the approach. Dream-1 was skipped because access and credits could not be verified.
