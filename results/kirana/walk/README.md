# Walking to pickup at Nukkad Kirana

[**Watch the store film**](../../../gallery/kirana-walk.mp4) · [All five in one continuous shot with foot forces](../../../gallery/kirana-walk-contacts.mp4) · [Source code](../../../worlds/kirana/walk.py)

[![A simulated Unitree G1 steps toward the green pickup pads](../../../gallery/kirana-walk.png)](../../../gallery/kirana-walk.mp4)

Five Unitree G1s start together in one MuJoCo world. Each has seven seconds to walk to its green pad and settle with both feet on the ground. In the continuous shot, watch the green and yellow bars switch as weight moves between feet. The camera looks over their shoulders, so G1-5 is on the left.

## How close did they get?

| G1 | Forward travel | Left + right steps | Distance from pad center at end |
|---|---:|---:|---:|
| 1 | 3.06 m | 7 + 7 | 5.11 cm |
| 2 | 3.08 m | 8 + 8 | 2.08 cm |
| 3 | 3.10 m | 7 + 7 | 4.28 cm |
| 4 | 3.06 m | 8 + 7 | 5.06 cm |
| 5 | 3.09 m | 7 + 7 | 2.78 cm |

All five passed in the [filmed run](walk.csv). No robot fell, hit a fixture or collided with another robot. Both films show this same run at normal simulation speed.

We then changed the starting positions by up to 15 cm forward or backward, 16 cm sideways and 12° of heading. The layout and policy stayed fixed. Across [ten more five-robot scenes](starts.csv), all 50 robots finished within 8.33 cm of their targets. **48 of 50 passed every check.** Eight of ten scenes had five passes. G1-4 in seed 912 and G1-2 in seed 914 had final-second motion bounds of 37.02 and 32.64 mm, above our 30 mm limit. Both stayed upright. These trials test small changes on one flat floor.

## Who controls the steps?

1. Our [navigation code](../../../worlds/kirana/walk.py) knows each robot's simulated position and orientation, its lane and a target 3.10 m down the floor. It requests forward, lateral and turning speeds. The starts are staggered and the speed caps vary. Inside 7.5 cm it requests zero velocity.
2. Each robot runs the same pretrained [Lucky Robots G1 walking policy](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9) at 50 Hz with its own joint state, velocities, gravity direction, previous action and velocity request. The policy supplies leg and waist targets. The arms hold the default walking pose. We did no additional training.
3. MuJoCo simulates the actuators, free pelvis, gravity and contacts at 200 Hz. After initialization only the actuator targets drive the robots. Blender adds the store decor and camera cuts during replay. The trolleys, cartons, pickup shelves and floor are in the physics scene.

The robots follow clear lanes using simulator coordinates. They have no camera-based navigation or obstacle avoidance. This walk ends empty-handed at the pads. The [standing carton transfer](../g1) starts from a different stance and remains a separate experiment.

## How we verify the motion

The [audit](../../../worlds/kirana/walk_audit.py) starts with the initial pose and replays the actuator commands in a fresh physics simulation. It compares poses, ankle positions, pelvis positions and foot loads against the [recording](trajectories.npz). The continuous video samples the original force traces at 25 fps.

A step requires the foot to unload below 2 N for at least 100 ms, rise at least 25 mm, advance at least 60 mm and load above 20 N within 50 ms of landing. Each robot must take at least ten alternating steps and keep its pelvis above 65 cm. Any robot-to-robot, robot-to-fixture or non-foot robot-to-floor contact fails the shared scene. During the last second, each foot must stay above 20 N, the pelvis must stay within 10 cm of the pad center horizontally and its horizontal bounding-box diagonal must stay below 30 mm.

## Run locally

From the repository root, use [setup.sh](../../../setup.sh) to fetch the pinned G1 model and dependencies. The recording can be checked and viewed without running the neural network.

```sh
./setup.sh
.venv/bin/python -m worlds.kirana.walk_audit results/kirana/walk
# macOS with uv Python
export DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')"
.venv/bin/mjpython -m worlds.kirana.walk_view
```

Press **1–5** to follow one robot, **0** for the wide view and **Space** to pause. On Linux omit the library export and use the virtual environment's python instead of mjpython.

For a fresh rollout, the [asset loader](../../../worlds/kirana/fetch_walk.py) extracts and verifies the original walker weights and configuration from the checkout. The weights remain local.

```sh
uv pip install --target .cache/walk-runtime --no-deps onnxruntime==1.32.0
export PYTHONPATH=.cache/walk-runtime
.venv/bin/mjpython -m worlds.kirana.walk --live --out runs/kirana/walk
.venv/bin/python -m worlds.kirana.walk_audit runs/kirana/walk
.venv/bin/python -m worlds.kirana.walk_trials
```

For a headless run, use python and omit `--live`. The last command regenerates the ten extra scenes and updates `starts.csv`. The base model and checkpoint come from the linked Lucky Robots project for the Unitree G1 with Dex3 hands. This is an independent simulation. No physical robot was tested.
