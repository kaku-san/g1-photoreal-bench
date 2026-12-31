# Five Unitree G1s at Nukkad Kirana

[**Watch all five robots in one shot**](../../../gallery/kirana-g1-audit.mp4) · [Blender close-ups](../../../gallery/kirana-g1.mp4) · [All 45 transfer scores](transfers.csv) · [Physics code](../../../worlds/kirana/g1.py)

[![Five Unitree G1 humanoids in front of Nukkad Kirana](../../../gallery/kirana-g1-wide.png)](../../../gallery/kirana-g1.mp4)

The job is to lift a sealed grocery carton from a wheeled cart, turn with both hands supporting it and release it onto the customer's pickup shelf. The five robots share **one MuJoCo simulation** with 215 actuators. Each has its own free base, trolley, carton and station. They stand in place 1.39 m apart. They do not walk the aisles, collect individual items or pass cartons to one another.

The [shop scheduler](../) supplies five order tickets from store 2100 at 11:25 into the shift. Each ticket maps to an already packed box with an assumed mass of 450 g plus 450 g per item. The physical trials vary box size and center of mass. Contents do not move inside the box. The store backdrop is scenery. The feet, floor, hands, palm pads, cart, carton and pickup rack take part in the physics.

## What actually worked?

The **uncut MuJoCo video** shows the revised controller, with all five transfers passing on the development set. The **Blender film** shows the earlier load-responsive controller on the same five orders. All five boxes arrived, but only four met the continuous support requirement. Both videos follow recorded joint or body states. The Blender view changes cameras. The MuJoCo overlay samples pad forces, height and shelf contact at 30 fps. The audit checks every physics tick at 600 Hz.

| Controller | Development cartons 500–504 | Fresh cartons 800–809 |
|---|---:|---:|
| Original tactile controller | 4/5 | — |
| Increase grip with measured wrist load | 4/5 | 6/10 |
| Slow the initial squeeze | 2/5 | — |
| Grip 8 mm lower, restore height during lift | 0/5 | — |
| Grip 8 mm lower, keep that offset through placement | **5/5** | **8/10** |

The five development orders informed the changes. The ten fresh cartons kept the same tickets, weights, fixtures and controller timing. Two additional cartons passed and none regressed. Both methods still failed the strict contact check at station 4 on cartons 803 and 808. **All ten fresh cartons reached the shelf under both controllers.** This small paired test measures continuity of support, not faster service or general success in a store.

### Why change the hands by 8 mm?

At tick 1074, about 1.79 seconds into the first load-responsive run, the dosa carton had 13.3 N of left-pad force, no right-pad force and no measurable cart or shelf support. Both pads and the cart registered force on the next tick. One missing tick counts as a failure even though the carton never visibly dropped. See [original forces](load-04.csv) and [revised forces](keep-04.csv).

Lowering the hand path slightly as the palms closed helped seat the carton. Cancelling that offset during lift made the robot put the carton down from too high, with 17–24 unsupported ticks in each development transfer. Keeping the offset through release worked better. This was a hand-coded change made after inspecting failures. The result has not been validated on hardware.

[![G1 placing a snack order](../../../gallery/kirana-g1.png)](../../../gallery/kirana-g1.mp4)

## What controls the robots?

The existing G1 [whole-body balance controller](../../../policies/wbc_balance.py) and [tactile transfer skill](../../../worlds/warehouse/physics.py) plan an approach and pivot using known station locations. Wrist feedback sets grip width and adjusts force. The [load-sensitive variant](../../../scripts/warehouse_discovery.py) increases pressure as the hands take weight. No neural policy, remote planner, object weld or external lifting force runs here. MuJoCo computes motion and contact at 600 Hz. All five local controllers use the shared world's robot state and wrist sensors. The [independent audit](../../../worlds/warehouse/audit.py) uses privileged contact and body data after the run, checking balance, torque, sustained opposing support, transfer and stable release. A passing carton must stay inside the shelf boundary without hand contact for the final half-second.

### Inspect the included replay

Use [the repository setup](../../../setup.sh) for the pinned Lucky Robots / Unitree G1 model and MuJoCo. The [recording](trajectories.npz) contains joint states and actuator commands at 60 Hz for the revised five-carton run. [Metadata](meta.json) contains carton specifications and order tickets. No original mesh files are bundled. Run these commands at the repository root. On macOS use mjpython for the interactive viewer. On Linux use the virtual environment's python instead.

```sh
# Orbit with the mouse. 1–5 select a robot, 0 returns to the wide shot. Space pauses.
.venv/bin/mjpython -m worlds.kirana.replay results/kirana/g1

# Simulate again with live visualization in a new output directory.
.venv/bin/mjpython -m worlds.kirana.g1 --keep --live --out runs/kirana/live
```

### Reproduce the nine scenes

Node.js supplies the same five tickets. The simulation and contact checks run locally on CPU. Use fresh output directories. The commands below write local recordings under runs and regenerate the published metrics.

```sh
.venv/bin/python -m worlds.kirana.g1 --out runs/kirana/std
for mode in load soft settle keep; do
  .venv/bin/python -m worlds.kirana.g1 --out runs/kirana/$mode --$mode
done
for seed in 800 805; do
  for mode in load keep; do
    .venv/bin/python -m worlds.kirana.g1 --out runs/kirana/$mode-$seed --seed $seed --$mode
  done
done
.venv/bin/python -m worlds.kirana.check
.venv/bin/python -m worlds.kirana.replay runs/kirana/keep --out runs/kirana/forces.mp4
```

To reproduce the Blender film, use the [studio setup](../../../REPRODUCE.md) with Metal, Poly Haven maps and Chrome installed. The coffee export provides just the shared G1 mesh cache. The motion comes entirely from the five-robot run.

```sh
mkdir -p .cache
.venv/bin/python scripts/fetch_pbr.py
.venv/bin/python export.py coffee
uv run --no-project --with playwright python worlds/kirana/paint.py
blender -b --factory-startup -t 6 --python-exit-code 1 -P studio/render.py -- --run runs/kirana/load --out frames/kirana/cut --cams main --width 1152 --samples 4 --start 0 --end 479 --stride 4
ffmpeg -framerate 15 -pattern_type glob -i 'frames/kirana/cut/main/*.png' -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart runs/kirana/closeups.mp4
```

Model credits go to [Unitree](https://www.unitree.com/opensource) and [Lucky Robots](https://github.com/luckyrobots/g1-manipulation-challenge). The simulation uses [MuJoCo](https://github.com/google-deepmind/mujoco). Rendering uses Blender, [Poly Haven materials](../../pbr-manifest.json), original store signage, OpenCV and FFmpeg. The earlier [warehouse study](../../warehouse_discovery) supplied the starting controller.
