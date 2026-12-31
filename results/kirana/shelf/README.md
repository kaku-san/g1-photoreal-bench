# Nukkad Kirana · From the shelf to the customer

Five customers each request two products. Each G1 walks to a low rack, picks the two requested packets from three, drops them into an open thaila, lifts it between both palms and walks around the stand to the customer. The stand, shelf and counter are fixed. There is no conveyor.

| Pick one packet | Carry the loaded bag | Set it down at the counter |
|---|---|---|
| ![Wrist gripper lifts a packet](pick.png) | ![G1 walks around the stand](carry.png) | ![G1 releases a bag at the customer's counter](serve.png) |

## Run the shop

On a fresh checkout, install Node.js and uv. From the repository root run the following once.

```sh
./setup.sh
uv pip install --target .cache/walk-runtime --no-deps onnxruntime==1.32.0
```

On macOS open [Shelf.command](../../../Shelf.command) or run `./Shelf.command --seed 42`. On Linux with a display run `PYTHONPATH=.cache/walk-runtime .venv/bin/python -m worlds.kirana.shelf_view --seed 42`. Each run computes fresh physics and stays open after 28 simulated seconds.

| Key | Action |
|---|---|
| 1–5 | Follow a G1 and see its order. The camera moves closer while it picks. |
| 0 | See all five lanes. |
| C / F | Watch the rack / move the camera freely. |
| Space | Pause or continue. |
| R / N | Run the same shift again / start a new shift with randomized customers, tickets, slot assignments, packet masses, arrival times and counter distances. |

## What happened

| Development run | Clean orders | Outcome |
|---|---:|---|
| [42](42/shift.json) | 5/5 | All ten requested packets arrived. |
| [9068](9068/shift.json) | 4/5 | Ravi’s G1 lifted the coffee but missed the bag, disturbed the spare salt and never picked up the chips. The order earned zero simulated rupees. |

These two runs helped tune the controller. They do not estimate success on unseen store layouts. Try `./Shelf.command --seed 9068` and follow G1-1 to see the failure.

The [scorer](../../../worlds/kirana/shelf.py) checks shelf contact, both gripper jaws touching during a lift of at least 8 cm, then release with the packet center inside the bag. The spare must stay within 4 cm of its start throughout. Delivery also requires the correct contents throughout the loaded walk, contact with both palms beyond 2 m of forward bag travel, a standing robot and a bag resting upright near the center of the designated tray for the final check. The tray must support the bag for at least half a second clear of robot contact.

### What the robots know

The [Lucky Robots walking policy](https://github.com/luckyrobots/g1-manipulation-challenge) drives the legs of the simulated [Unitree G1](https://www.unitree.com/opensource). A programmed controller uses known slots, joint angles and simulator positions to aim the arms and check progress. A custom sliding two-jaw wrist attachment grips the products. Palm pads support the rigid, open bag. The robot does not read package labels or use stock G1 fingers for the pinch.

The three packets on each low shelf move under MuJoCo contact and gravity. The other [shop displays](../../../worlds/kirana/paint.py) and customers are scenery. Each robot has an assigned lane. Service ends when the robot releases the bag at the correct counter. The guest does not take it by hand.

### Inspect the evidence

```sh
export PYTHONPATH=.cache/walk-runtime
.venv/bin/python -m worlds.kirana.shelf --seed 42
.venv/bin/python -m worlds.kirana.shelf --seed 9068
.venv/bin/python -m unittest worlds.kirana.test_shelf
```

Headless runs write to `runs/kirana/shelf-<seed>`. The [viewer](../../../worlds/kirana/shelf_view.py) writes the order report to `runs/kirana/live-shelf-<seed>`. Rerunning the same seed replaces that run’s output.

[MuJoCo](https://github.com/google-deepmind/mujoco) steps at 400 Hz. Commands update at 50 Hz using [ONNX Runtime](https://onnxruntime.ai/) for walking. The reports record contact events during simulation. Replaying just the motor commands sometimes changed the outcome, so [42](42/states.npz) and [9068](9068/states.npz) store the measured positions directly. Each file has 560 rows of `qpos` at 20 Hz from 0.05 to 28 seconds. They support visual inspection and final position checks. Recompute the shift to inspect every contact between samples.
