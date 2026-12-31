# Warehouse box transfer

The G1 stands between a red cart at −39° and a steel shelf at +39°. It reaches for a carton, clamps both side faces, raises it, turns at the waist, carries it into the bay and releases it. The whole trial lasts 7.30 s. The seven phase labels identify scheduled motions. The audit ignores these labels and uses measured contacts and poses.

## Reproduce a trial

Run from the repository root after installing the v1 simulation dependencies and the upstream G1 model. Use a fresh output folder to preserve existing evidence.

```sh
.venv/bin/python -c 'from worlds.warehouse.physics import run; print(run("runs/warehouse-example", seed=10, mode="heuristic"))'
.venv/bin/python -m core.audit runs/warehouse-example
WAREHOUSE_TRIAL=runs/warehouse-example .venv/bin/python -m unittest worlds.warehouse.tests.test_contract -v
```

The tests inspect the physical model and deliberately corrupt copies of a real recording **in memory**. They check that even one missing left or right foot or palm support sample invalidates the trial. They also exercise the height, tip, slip, actuator limit, external force, center-of-mass and shelf checks.

## Mechanics

- The pelvis, cart and carton each have a free joint. The 43 G1 position actuators retain the upstream torque limits, including the 12 leg joints. Each foot uses the upstream sole capsules and sliding friction 1.0. The controller initializes the robot stance once. During integration it changes only actuator commands. There are no equality constraints, external wrenches or gravity compensation.
- The four unpowered, fixed-axis cart wheels have independent hinges, damping, bearing friction and rolling contact. The cart starts at rest. It may move in response to contact. The task tests a stationary biped pivot, without stepping or pushing the trolley.
- Each Dex3 has a modeled 38 × 32 × 70 mm rubber palm pad. The pad uses sliding friction 1.24, torsional friction 0.003 m and the wrist link's original inertial properties. Both hands hold a preset finger posture. The normal force comes from arm torque. The pads carry the carton by friction.
- The seeded rigid carton varies in mass from 1.5 to 4.0 kg and in full dimensions from 96–110 × 226–276 × 160–192 mm. Its inertial center varies by up to ±9, ±34 and ±20 mm along its local axes. Its diagonal inertia uses a cuboid approximation about that center. The dimensions and center shift appear in the evidence. The controller never receives the actual payload mass or center shift.
- The deck is 752 mm above the floor. The shelf is 804 mm high and its landing surface measures 264 × 520 mm. Shelf and trolley poses are known installation constants. Decorative barcodes, tape, trim and binder labels have no collisions. Structural surfaces and the wheel treads are physical.

## Controllers

All variants use a 120 Hz damped least-squares wrist IK solver, quintic interpolation and 600 Hz joint impedance control. The whole-body controller shifts the hips backward through ankle and hip motion and distributes foot reactions using a quasi-static center-of-pressure target. It converts desired reaction forces to joint torques with Jacobian transposes, then requests servo positions. The model's torque limits still apply. The scripted Tip/Clamp phase squeezes the sides while trying to minimize tilt.

| Mode | Geometry input | Load feedback |
| --- | --- | --- |
| `oracle` | Known carton dimensions and station geometry | Nominal 29 N side force, robot-only weight estimate |
| `heuristic` | Same as oracle | Independent filtered vertical wrist loads, weight transfer and integral squeeze adjustment limited to ±6 N |
| `tactile` | Known station geometry, nominal height and measured wrist gap after contact | Same as heuristic, with robot kinematics reconstructed from robot-only joint coordinates and velocities |
| `astra_vision` | Same as tactile, plus the shared live observer | Supervisory grip adjustments limited to ±6 N on top of tactile control |

The offline controllers are hand-designed. The tactile trial is a local test of the no-dimensions control path. It makes no model calls. Camera supervision requires the shared live provider. A successful local trial alone establishes no live-model result.

## Independent scoring

The recorder saves the contact manifold and watched body poses at all 4,380 physics steps. The archive also contains whole-scene state, sensors and actuator samples at 60 Hz. The scorecard reports several diagnostics beyond the pass conditions.

1. Require free payload, pelvis and trolley joints, no equality constraints, gravity compensation or recorded external assistance, and sampled torques within the declared actuator limits.
2. Require pelvis height above 680 mm, pelvis tilt below 15°, trolley tilt below 8°, both feet loaded by at least 1 N on every step and each foot moving less than 15 mm horizontally from its starting position. The projected center of mass must stay inside a conservative rectangle between the soles. During free carry the check includes the payload's actual inertial center.
3. Require an initially loaded deck, simultaneous hand and deck loading before lift, and at least 300 steps above 100 mm lift with both hands applying over 1 N. The two forces must act inward on opposite faces. Every step with less than 0.1 N of deck and shelf support requires at least 0.1 N from each correctly oriented hand contact.
4. Require simultaneous hand and shelf loading at touchdown. For the final 0.5 s the carton must remain independently supported on the shelf, clear of both hands, upright within 3° and stationary within 2 mm. The rotated footprint must fit completely inside the bay.

A pass describes this simulated contact task. It provides no hardware safety certification. Peak shelf force is reported separately and may exceed static weight substantially.

## Matched evaluation

The frozen comparison used seeds 100 through 109, with identical carton properties in each pair. Both controllers knew the dimensions. The ten sampled masses ranged from 1.900 to 3.956 kg. Mean diagnostics include failed trials.

| Controller | Verified | Mean peak tilt | Mean peak shelf load | Smallest CoM margin | Largest foot drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle geometry | 9/10 | 3.54° | 181.1 N | 10.97 mm | 3.35 mm |
| Wrist feedback | 10/10 | 1.08° | 78.2 N | 22.00 mm | 0.197 mm |

Oracle seed 100 missed the support condition for exactly one 600 Hz step. All twenty runs maintained two-foot support. Wrist feedback reduced mean peak tilt and shelf load in this sample. Ten matched starts are too few to establish a general success rate.

The local evidence is under `runs/worldbench/warehouse/held/<mode>/<seed>/`. The combined table is `runs/worldbench/warehouse/held/audit.csv`. To reproduce the matched evaluation in a new location, use the following command from the repository root.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from worlds.warehouse.physics import run
for mode in ("oracle", "heuristic"):
    for seed in range(100, 110):
        folder = Path("runs/warehouse-repeat") / mode / str(seed)
        print(seed, mode, run(folder, seed, mode)["verified"])
PY
```
